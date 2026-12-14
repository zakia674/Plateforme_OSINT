from fastapi import FastAPI, Depends, HTTPException, Request, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy.orm import Session
from typing import List, Dict, Any
import re
import asyncio
import logging
import traceback

# Charge .env avant tout import de service (variables SMTP, clés API, etc.)
try:
    from dotenv import load_dotenv as _load_dotenv
    _load_dotenv()
except ImportError:
    pass  # python-dotenv absent — les variables doivent être dans l'environnement système

from backend.models.database import SessionLocal
from backend.services.osint_cache import get_or_fetch, STATUS_UNAVAILABLE

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

from backend.models.database import get_db
from backend.models.models import Investigation, CollectedData, Alert
from backend.api.schemas import InvestigationCreate
from backend.auth.core import get_current_user

# ---------------------------------------------------------------------------
# Détection automatique du type de cible
# ---------------------------------------------------------------------------

_IP_RE     = re.compile(r"^\d{1,3}(\.\d{1,3}){3}$")
_EMAIL_RE  = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
_URL_RE    = re.compile(r"^https?://", re.IGNORECASE)
_PHONE_RE  = re.compile(r"^\+?\d[\d\s\-().]{6,20}$")
_DOMAIN_RE = re.compile(r"^(?!https?://)([a-zA-Z0-9]([a-zA-Z0-9\-]{0,61}[a-zA-Z0-9])?\.)+[a-zA-Z]{2,}$")
_MD5_RE    = re.compile(r"^[0-9a-fA-F]{32}$")
_SHA1_RE   = re.compile(r"^[0-9a-fA-F]{40}$")
_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")


def detect_target_type(value: str) -> str:
    """
    Détecte automatiquement le type d'une cible OSINT.
    Priorité : hash > url > email > ip > phone > domain > username
    """
    v = value.strip()
    # Hashes reconnus avant tout autre type (patterns non ambigus)
    if _MD5_RE.match(v) or _SHA1_RE.match(v) or _SHA256_RE.match(v):
        return "hash"
    if _URL_RE.match(v):
        return "url"
    if _EMAIL_RE.match(v):
        return "email"
    if _IP_RE.match(v):
        return "ip"
    if _PHONE_RE.match(v) and v.startswith("+"):
        return "phone"
    if _DOMAIN_RE.match(v):
        return "domain"
    return "username"

app = FastAPI(title="Plateforme OSINT", version="1.0.0")

@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.error("Unhandled exception on %s:\n%s", request.url, traceback.format_exc())
    return JSONResponse(
        status_code=500,
        content={"detail": str(exc), "type": type(exc).__name__}
    )

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173", "http://localhost:5174", "http://127.0.0.1:5174"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Routers platform-evolution + multi-tenant
# ---------------------------------------------------------------------------
from backend.api.routes.auth       import router as auth_router
from backend.api.routes.admin      import router as admin_router
from backend.api.routes.org_users  import router as org_users_router
from backend.api.routes.history    import router as history_router
from backend.api.routes.ioc_graph  import router as ioc_router
from backend.api.routes.monitoring import router as monitoring_router
from backend.api.routes.notifications import router as notifications_router
from backend.api.routes.ml_integrity  import router as ml_integrity_router
from backend.api.routes.reports import router as reports_router
from backend.api.routes.demo import public_router as demo_router, admin_router as demo_admin_router
from backend.api.routes.action_plan import router as action_plan_router
from backend.api.routes.threat_intel import router as threat_intel_router

app.include_router(auth_router)
app.include_router(admin_router)
app.include_router(demo_admin_router)
app.include_router(demo_router)
app.include_router(action_plan_router)
app.include_router(org_users_router)
app.include_router(history_router)
app.include_router(ioc_router)
app.include_router(monitoring_router)
app.include_router(notifications_router)
app.include_router(ml_integrity_router)
app.include_router(reports_router)
app.include_router(threat_intel_router)


@app.on_event("startup")
async def startup_event():
    """Démarre le scheduler de monitoring. Les tables sont gérées par la migration."""
    try:
        from backend.services.monitoring_scheduler import get_scheduler
        get_scheduler().start()
        import logging as _lg
        _lg.getLogger(__name__).info("[Startup] Monitoring scheduler démarré.")
    except Exception as exc:
        import logging as _lg2
        _lg2.getLogger(__name__).error("[Startup] Scheduler: %s", exc)


# ---------------------------------------------------------------------------
# Dispatcher : choisit les scrapers selon le type de cible
# ---------------------------------------------------------------------------

async def run_scrapers(target_type: str, target_value: str) -> List[Dict[str, Any]]:
    """
    Retourne une liste de résultats scraper pour la cible.
    Chaque résultat : { source, data_type, result }

    Le cache OSINT (OsintCacheService) est utilisé de façon transparente :
      FRESH       → résultat servi depuis la DB sans appel API
      MISS/STALE  → appel API puis sauvegarde en cache
      UNAVAILABLE → None retourné, jamais interprété comme bénin
    """
    collected = []
    # Session DB dédiée au cache (indépendante de la session FastAPI principale)
    _db = SessionLocal()

    async def _cached(
        source: str,
        data_type: str,
        coro,                    # coroutine déjà créée par l'appelant
        result_wrapper=None,
    ):
        """
        Passe la coroutine `coro` à get_or_fetch, ajoute le résultat à collected.
        result_wrapper(raw) → normalisation optionnelle post-fetch.
        Si result is None (API indisponible) → rien n'est ajouté.
        """
        result, cache_status = await get_or_fetch(
            db=_db,
            target=target_value,
            target_type=target_type,
            source=source,
            fetcher=coro,
        )
        if result is None:
            return
        if result_wrapper:
            result = result_wrapper(result)
        collected.append({
            "source"       : source,
            "data_type"    : data_type,
            "result"       : result,
            "cache_status" : cache_status,
        })

    try:
        if target_type == "ip":
            from backend.scrapers.shodan_scraper import ShodanScraper
            from backend.scrapers.virustotal_scraper import VirusTotalScraper
            from backend.scrapers.abuseipdb_scraper import AbuseIPDBScraper
            from backend.scrapers.otx_scraper import OTXScraper
            import asyncio as _asyncio

            shodan = ShodanScraper()
            vt     = VirusTotalScraper()
            abuse  = AbuseIPDBScraper()

            # Coroutines créées ici (une seule fois chacune)
            await _asyncio.gather(
                _cached("shodan",     "ip_scan",         shodan.process(target_value)),
                _cached("virustotal", "reputation_scan",  vt.process(target_value)),
                _cached("abuseipdb",  "abuse_report",     abuse.process(target_value)),
            )

            # OTX facultatif
            try:
                otx = OTXScraper()
                if otx.api_key:
                    def _wrap_otx(raw):
                        score = raw.get("otx_risk_score", 0) if isinstance(raw, dict) else 0
                        return {
                            "status": "success", "target": target_value,
                            "source": "OTXScraper",
                            "data": {
                                **(raw if isinstance(raw, dict) else {}),
                                "risk_score": score,
                                "risk_level": (
                                    "critical" if score >= 75 else
                                    "high"     if score >= 50 else
                                    "medium"   if score >= 25 else "low"
                                ),
                            },
                        }
                    await _cached(
                        "alienvault_otx", "threat_intelligence",
                        otx.query_ip(target_value),
                        result_wrapper=_wrap_otx,
                    )
            except Exception as e:
                logger.warning("OTX IP failed: %s", e)

        elif target_type == "domain":
            from backend.scrapers.virustotal_scraper import VirusTotalScraper
            from backend.scrapers.whois_scraper import WhoisScraper
            from backend.scrapers.abuseipdb_scraper import AbuseIPDBScraper
            from backend.scrapers.otx_scraper import OTXScraper
            from backend.scrapers.urlhaus_scraper import URLhausScraper
            import socket
            import asyncio as _asyncio

            vt    = VirusTotalScraper()
            whois = WhoisScraper()

            await _asyncio.gather(
                _cached("virustotal", "domain_scan",         vt.process_domain(target_value)),
                _cached("whois",      "domain_registration",  whois.process(target_value)),
            )

            async def _abuseipdb_domain():
                try:
                    resolved_ip = socket.gethostbyname(target_value)
                    abuse = AbuseIPDBScraper()
                    r, cs = await get_or_fetch(
                        _db, resolved_ip, "ip", "abuseipdb",
                        abuse.process(resolved_ip),
                    )
                    if r and isinstance(r, dict) and r.get("status") == "success":
                        r.setdefault("data", {})["resolved_from"] = target_value
                        collected.append({
                            "source": "abuseipdb", "data_type": "resolved_ip_check",
                            "result": r, "cache_status": cs,
                        })
                except Exception as e:
                    logger.warning("AbuseIPDB domain: %s", e)

            async def _otx_domain():
                try:
                    otx = OTXScraper()
                    if not otx.api_key:
                        return
                    def _wrap(raw):
                        score = raw.get("otx_risk_score", 0) if isinstance(raw, dict) else 0
                        return {
                            "status": "success", "target": target_value,
                            "source": "OTXScraper",
                            "data": {
                                **(raw if isinstance(raw, dict) else {}),
                                "risk_score": score,
                                "risk_level": (
                                    "critical" if score >= 75 else
                                    "high"     if score >= 50 else
                                    "medium"   if score >= 25 else "low"
                                ),
                            },
                        }
                    await _cached(
                        "alienvault_otx", "threat_intelligence",
                        otx.query_domain(target_value),
                        result_wrapper=_wrap,
                    )
                except Exception as e:
                    logger.warning("OTX domain: %s", e)

            async def _urlhaus_domain():
                try:
                    urlhaus = URLhausScraper()
                    if not urlhaus.api_key:
                        return
                    await _cached("urlhaus", "malicious_urls", urlhaus.query(target_value))
                except Exception as e:
                    logger.warning("URLhaus domain: %s", e)

            await _asyncio.gather(
                _abuseipdb_domain(), _otx_domain(), _urlhaus_domain()
            )

        elif target_type == "email":
            from backend.scrapers.email_scraper import EmailScraper
            email_scraper = EmailScraper()
            collected.append({
                "source": "email_osint", "data_type": "email_profile",
                "result": await email_scraper.process(target_value),
            })

        elif target_type == "username":
            from backend.scrapers.username_scraper import UsernameScraper
            username_scraper = UsernameScraper()
            collected.append({
                "source": "username_osint", "data_type": "social_accounts",
                "result": await username_scraper.process(target_value),
            })

        elif target_type == "hash":
            from backend.scrapers.virustotal_scraper import VirusTotalScraper
            vt = VirusTotalScraper()
            await _cached("virustotal", "hash_scan", vt.process_hash(target_value))

        elif target_type == "phone":
            from backend.scrapers.phone_scraper import PhoneScraper
            phone_scraper = PhoneScraper()
            collected.append({
                "source": "phone_osint", "data_type": "phone_profile",
                "result": await phone_scraper.process(target_value),
            })

        elif target_type == "url":
            from urllib.parse import urlparse
            from backend.scrapers.virustotal_scraper import VirusTotalScraper
            from backend.scrapers.urlhaus_scraper import URLhausScraper

            parsed_domain = urlparse(target_value).netloc or target_value
            vt = VirusTotalScraper()
            await _cached("virustotal", "url_scan", vt.process_domain(parsed_domain))
            try:
                urlhaus = URLhausScraper()
                await _cached("urlhaus", "malicious_urls", urlhaus.query(target_value))
            except Exception as e:
                logger.warning("URLhaus URL failed for %s: %s", target_value, e)

    finally:
        _db.close()

    return collected


def compute_global_score(scraper_results: List[Dict]) -> float:
    """Calcule le score de risque global en moyennant les scores des scrapers."""
    scores = []
    for item in scraper_results:
        result = item.get("result") or {}
        data = result.get("data", {}) if result.get("status") == "success" else {}
        score = data.get("risk_score", 0)
        if isinstance(score, (int, float)):
            scores.append(score)
    return round(sum(scores) / len(scores)) if scores else 0


def generate_alerts(inv_id, scraper_results: List[Dict], global_score: float) -> List[Alert]:
    """Génère les alertes selon les données collectées."""
    alerts = []

    for item in scraper_results:
        result = item.get("result") or {}
        data = result.get("data", {}) if result.get("status") == "success" else {}
        source = item["source"]
        risk_score = data.get("risk_score") or 0

        # Alerte URLhaus
        if source == "urlhaus":
            url_count  = data.get("urlhaus_url_count", 0)
            online     = data.get("urlhaus_online", 0)
            risk_score = data.get("risk_score") or 0
            if url_count > 0:
                severity = "critical" if online > 0 else "high" if risk_score >= 50 else "medium"
                alerts.append(Alert(
                    investigation_id=inv_id,
                    severity=severity,
                    alert_type="malicious_urls",
                    title=f"URLhaus : {url_count} URL(s) malveillante(s) détectée(s)",
                    description=(
                        f"{online} URL(s) encore en ligne. "
                        f"Famille malware : {data.get('malware_family') or 'N/A'}. "
                        f"Reporters : {', '.join(data.get('reporters', [])[:3]) or 'N/A'}."
                    ),
                    evidence={
                        "urlhaus_url_count": url_count,
                        "urlhaus_online":    online,
                        "malware_family":    data.get("malware_family", ""),
                        "tags":              data.get("tags", []),
                        "payloads":          data.get("payloads", []),
                        "first_seen":        data.get("first_seen", ""),
                    }
                ))

        # Alerte OTX
        if source == "alienvault_otx":
            pulse_count = data.get("otx_pulse_count", 0)
            otx_score   = data.get("otx_risk_score", 0)
            if pulse_count >= 3 or otx_score >= 25:
                severity = "critical" if otx_score >= 75 else "high" if otx_score >= 50 else "medium"
                adversaries = data.get("otx_adversaries", [])
                alerts.append(Alert(
                    investigation_id=inv_id,
                    severity=severity,
                    alert_type="threat_intelligence",
                    title=f"OTX : {pulse_count} pulse(s) de menace détecté(s)",
                    description=(
                        f"AlienVault OTX signale {pulse_count} rapport(s) de threat intelligence. "
                        f"Famille malware : {data.get('malware_family') or 'N/A'}. "
                        f"Adversaires : {', '.join(adversaries) if adversaries else 'N/A'}."
                    ),
                    evidence={
                        "otx_pulse_count":   pulse_count,
                        "otx_risk_score":    otx_score,
                        "malware_family":    data.get("malware_family", ""),
                        "threat_type":       data.get("threat_type", ""),
                        "tags":              data.get("tags", []),
                        "adversaries":       adversaries,
                        "first_seen":        data.get("first_seen", ""),
                    }
                ))

        # Alerte Whois
        if source == "whois":
            if data.get("recently_created"):
                alerts.append(Alert(
                    investigation_id=inv_id,
                    severity="high",
                    alert_type="recently_registered",
                    title="Domaine enregistré récemment",
                    description=f"Domaine créé il y a {data.get('domain_age_days', '?')} jour(s) — souvent associé à du phishing ou typosquatting.",
                    evidence={
                        "creation_date": data.get("creation_date"),
                        "domain_age_days": data.get("domain_age_days"),
                        "registrar": data.get("registrar"),
                    }
                ))
            if data.get("expiring_soon"):
                alerts.append(Alert(
                    investigation_id=inv_id,
                    severity="medium",
                    alert_type="domain_expiring",
                    title="Domaine expirant bientôt",
                    description=f"Le domaine expire dans moins de 30 jours ({data.get('expiration_date')}).",
                    evidence={"expiration_date": data.get("expiration_date")}
                ))

        # Alerte AbuseIPDB (IP directe ou résolue depuis domaine)
        if source == "abuseipdb":
            abuse_score = data.get("abuse_confidence_score", 0)
            total_reports = data.get("total_reports", 0)
            resolved_from = data.get("resolved_from")  # présent si IP résolue d'un domaine
            if abuse_score >= 25 or total_reports > 0:
                severity = "critical" if abuse_score >= 75 else "high" if abuse_score >= 50 else "medium"
                categories = data.get("abuse_categories", [])
                title = (
                    f"IP {data.get('ip')} (résolue depuis {resolved_from}) signalée (score: {abuse_score}/100)"
                    if resolved_from else
                    f"IP signalée sur AbuseIPDB (score: {abuse_score}/100)"
                )
                alerts.append(Alert(
                    investigation_id=inv_id,
                    severity=severity,
                    alert_type="abuse_reported",
                    title=title,
                    description=f"{total_reports} signalement(s) par {data.get('distinct_reporters', 0)} utilisateur(s). Catégories : {', '.join(categories[:3]) if categories else 'N/A'}",
                    evidence={
                        "abuse_score": abuse_score,
                        "total_reports": total_reports,
                        "resolved_ip": data.get("ip"),
                        "resolved_from": resolved_from,
                        "is_tor": data.get("is_tor", False),
                        "categories": categories,
                        "last_reported": data.get("last_reported_at"),
                    }
                ))

        # Alerte score élevé
        if risk_score >= 50:
            severity = "critical" if risk_score >= 75 else "high"
            alerts.append(Alert(
                investigation_id=inv_id,
                severity=severity,
                alert_type="risk_score",
                title=f"Risque {severity} détecté ({source})",
                description=f"Score de risque : {risk_score}/100",
                evidence={"source": source, "risk_score": risk_score}
            ))

        # Alerte fuites de données (email)
        if source == "email_osint":
            breach_count = data.get("breaches", {}).get("count", 0)
            if breach_count > 0:
                alerts.append(Alert(
                    investigation_id=inv_id,
                    severity="high" if breach_count >= 3 else "medium",
                    alert_type="data_breach",
                    title=f"{breach_count} fuite(s) de données détectée(s)",
                    description=f"L'email a été trouvé dans {breach_count} base(s) de données compromises.",
                    evidence={"breach_count": breach_count}
                ))

        # Alerte vulnérabilités (Shodan)
        if source == "shodan":
            vulns = data.get("vulnerabilities", [])
            if vulns:
                alerts.append(Alert(
                    investigation_id=inv_id,
                    severity="critical" if len(vulns) >= 3 else "high",
                    alert_type="vulnerabilities",
                    title=f"{len(vulns)} vulnérabilité(s) CVE détectée(s)",
                    description=f"CVEs : {', '.join(vulns[:5])}",
                    evidence={"cves": vulns, "count": len(vulns)}
                ))

        # Alerte VirusTotal positifs
        if source == "virustotal":
            malicious = data.get("malicious", 0)
            if malicious > 0:
                alerts.append(Alert(
                    investigation_id=inv_id,
                    severity="critical" if malicious >= 5 else "high",
                    alert_type="malware_detected",
                    title=f"{malicious} moteur(s) antivirus positif(s)",
                    description=f"VirusTotal : {malicious} moteurs détectent cette cible comme malveillante.",
                    evidence={"malicious": malicious, "suspicious": data.get("suspicious", 0)}
                ))

    return alerts


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/")
def root():
    return {"message": "Plateforme OSINT API", "version": "1.0.0"}


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.get("/settings/llm-info")
def get_llm_info():
    """Retourne la configuration LLM active lue depuis l'environnement."""
    import os
    provider = os.environ.get("LLM_PROVIDER", "mock").strip().lower()

    info = {"provider": provider}

    if provider == "ollama":
        info["model"]    = os.environ.get("OLLAMA_MODEL", "llama3.2")
        info["base_url"] = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")
        info["label"]    = f"Ollama — {info['model']} (local)"
    elif provider == "openai":
        info["model"] = "gpt-4o-mini"
        info["label"] = "OpenAI GPT-4o-mini"
    elif provider == "groq":
        info["model"] = os.environ.get("GROQ_MODEL", "llama3-8b-8192")
        info["label"] = f"Groq — {info['model']}"
    else:
        info["model"] = None
        info["label"] = "MockLLMProvider (développement)"

    return info


@app.post("/investigations")
async def create_investigation(
    investigation: InvestigationCreate,
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db),
    current_user = Depends(get_current_user),
):
    # Détection automatique du type si non fourni
    target_type = investigation.target_type or detect_target_type(investigation.target_value)

    # Valider le type de cible
    valid_types = ["ip", "domain", "email", "username", "phone", "url", "hash"]
    if target_type not in valid_types:
        raise HTTPException(
            status_code=400,
            detail=f"Type de cible invalide. Valeurs acceptées : {valid_types}"
        )

    # Org de l'utilisateur connecté (None pour SUPERADMIN)
    org_id = current_user.organization_id if current_user.role != "SUPERADMIN" else None

    # Créer l'investigation en base
    inv = Investigation(
        target_type=target_type,
        target_value=investigation.target_value,
        status="running",
        organization_id=org_id,
    )
    db.add(inv)
    db.commit()
    db.refresh(inv)

    # Lancer les scrapers selon le type (timeout global 60s)
    try:
        scraper_results = await asyncio.wait_for(
            run_scrapers(target_type, investigation.target_value),
            timeout=60.0
        )
    except asyncio.TimeoutError:
        logger.warning("[run_scrapers] timeout global 60s dépassé pour %s", investigation.target_value)
        scraper_results = []
    except Exception as e:
        inv.status = "failed"
        db.commit()
        raise HTTPException(status_code=500, detail=f"Erreur scraping : {str(e)}")

    # Sauvegarder les données collectées
    for item in scraper_results:
        # Défense contre un résultat malformé ou absent (cache corrompu, scraper erreur sans "data")
        # item["result"] peut être :
        #   {"status": "success", "data": {...}}  ← cas normal MISS/HIT/STALE
        #   {"status": "error",   "error": "..."}  ← scraper a échoué (pas de clé "data")
        #   None                                    ← filtré par _cached(), ne devrait pas arriver ici
        result = item.get("result") or {}
        data = result.get("data", {}) if result.get("status") == "success" else {}
        risk_level = data.get("risk_level", "low")

        collected = CollectedData(
            investigation_id=inv.id,
            source=item["source"],
            data_type=item["data_type"],
            raw_data=item["result"],
            processed_data=data,
            risk_level=risk_level,
            ai_confidence=1.0
        )
        db.add(collected)

    # ── Pipeline ML → SHAP → LLM ────────────────────────────────────────────
    ai_analysis = None
    ml_risk_score = None
    try:
        from backend.ai.ml_bridge import run_ml_llm_pipeline
        ai_analysis = run_ml_llm_pipeline(
            target=investigation.target_value,
            target_type=target_type,
            scraper_results=scraper_results,
        )
        # Le risk_score officiel vient du modèle ML pour IP/Domain/URL.
        # Pour les types OSINT-only (hash, email, username, phone) :
        #   risk_probability = None → on utilise osint_score à la place.
        raw_prob = ai_analysis.get("risk_probability")
        if raw_prob is not None:
            ml_risk_score = round(raw_prob * 100, 2)
        else:
            # Types OSINT-only : score vient du scraper, pas d'un modèle ML
            osint_score = ai_analysis.get("osint_score")
            ml_risk_score = float(osint_score) if osint_score is not None else None
        logger.info(
            "[ML] target=%s type=%s prob=%s label=%s level=%s pipeline=%s",
            investigation.target_value,
            target_type,
            raw_prob,
            ai_analysis.get("risk_label"),
            ai_analysis.get("risk_level"),
            ai_analysis.get("pipeline_version", "unknown"),
        )
    except Exception as e:
        logger.warning("[ML Bridge] pipeline failed, falling back to scraper score: %s", e)

    # Score global : ML en priorité, fallback sur moyenne scrapers
    global_score = ml_risk_score if ml_risk_score is not None else compute_global_score(scraper_results)

    # Génération des alertes (basée sur les données scrapers)
    alerts = generate_alerts(inv.id, scraper_results, global_score)
    for alert in alerts:
        db.add(alert)

    # Finaliser
    inv.status = "completed"
    inv.risk_score = global_score
    inv.ai_analysis = ai_analysis
    # Stocker risk_level issu du pipeline ML
    if ai_analysis and ai_analysis.get("risk_level"):
        inv.risk_level = ai_analysis["risk_level"]
    db.commit()
    db.refresh(inv)

    # ── Hook post-investigation (BackgroundTask) ─────────────────────────────
    # Normalisation de la cible + upsert TargetHistory + extraction IOC
    # Exécuté en arrière-plan pour ne pas ralentir la réponse
    from backend.services.target_normalizer import normalize_target, upsert_target_history
    from backend.services.ioc_extractor import extract_and_persist_ioc

    target_normalized = normalize_target(investigation.target_value, target_type)
    inv.target_normalized = target_normalized
    db.commit()

    def _post_investigation_hook(
        inv_id: str,
        target_norm: str,
        ttype: str,
        scrapers: List[Dict],
        risk_level: str,
        risk_score: float,
    ):
        import asyncio as _asyncio
        import uuid as _uuid
        from backend.models.database import SessionLocal
        bg_db = SessionLocal()
        try:
            upsert_target_history(bg_db, target_norm, ttype)
            extract_and_persist_ioc(bg_db, inv_id, scrapers)
            # ── Graphe IOC centré (Maltego-style) ───────────────────────────
            # Construit incrémentalement — fail-silent, ne bloque pas le pipeline
            # Utilise sa propre session DB pour éviter les conflits avec bg_db
            try:
                from backend.services.ioc_graph_builder import build_graph_from_investigation
                from backend.models.database import SessionLocal as _SL
                _graph_db = _SL()
                try:
                    build_graph_from_investigation(_graph_db, inv_id, scrapers)
                finally:
                    _graph_db.close()
            except Exception as _ge:
                import logging as _log
                import traceback as _tb
                _log.getLogger(__name__).error(
                    "[IOCGraph] build_graph echoue pour %s : %s | %s",
                    inv_id, _ge, _tb.format_exc()[-500:]
                )

            # ── Notifications selon sévérité ────────────────────────────────
            # LOW    → In-App uniquement
            # MEDIUM → In-App + Email
            # HIGH   → In-App + Email + Slack
            # CRITICAL → In-App + Email + Slack
            try:
                from backend.models.models import NotificationConfig, Investigation as _Inv
                from backend.services.notification_service import _send_slack, _send_email

                config = bg_db.query(NotificationConfig).first()
                inv_obj = bg_db.query(_Inv).filter_by(id=_uuid.UUID(inv_id)).first()
                curr_sev = (risk_level or "low").lower()

                class _FakeAlert:
                    id = _uuid.uuid4()
                    severity = curr_sev
                    event_type = "manual_investigation"
                    title = f"Investigation — {curr_sev.upper()} détecté"
                    description = f"Score : {risk_score:.1f}/100 — Niveau : {risk_level.upper()}"
                    current_score = risk_score
                    current_level = risk_level.upper()
                    previous_score = None
                    previous_level = None

                if config and curr_sev in ("medium", "high", "critical"):
                    loop = _asyncio.new_event_loop()
                    loop.run_until_complete(_send_email(_FakeAlert(), config, inv_obj))
                    loop.close()

                if config and config.slack_enabled and curr_sev in ("high", "critical"):
                    loop = _asyncio.new_event_loop()
                    loop.run_until_complete(_send_slack(_FakeAlert(), config, inv_obj))
                    loop.close()

            except Exception as exc:
                logger.warning("[Notify] Notification post-investigation échouée : %s", exc)
        finally:
            bg_db.close()

    background_tasks.add_task(
        _post_investigation_hook,
        str(inv.id),
        target_normalized,
        target_type,
        scraper_results,
        inv.risk_level or "low",
        inv.risk_score or 0.0,
    )

    return {
        "id": str(inv.id),
        "status": inv.status,
        "target_type": inv.target_type,
        "detected_type": target_type,
        "target": inv.target_value,
        "target_normalized": target_normalized,
        "risk_score": inv.risk_score,
        "scrapers_run": [item["source"] for item in scraper_results],
        "alerts_generated": len(alerts),
        # Résumé ML dans la réponse POST (le détail complet est sur GET /{id})
        # Pour les IPs : résumé du score A0 + sources OSINT séparées
        # Pour les autres types : résumé XGBoost OSINT classique
        "ml_result": (
            {
                # Score ML A0 (IP uniquement)
                "ip_ml_score"    : ai_analysis["ip_ml"].get("ip_ml_score")    if ai_analysis.get("ip_ml") else None,
                "ip_ml_label"    : ai_analysis["ip_ml"].get("ip_ml_label")    if ai_analysis.get("ip_ml") else None,
                "ip_ml_level"    : ai_analysis["ip_ml"].get("ip_ml_level")    if ai_analysis.get("ip_ml") else None,
                "ip_ml_threshold": ai_analysis["ip_ml"].get("ip_ml_threshold") if ai_analysis.get("ip_ml") else 0.50,
                "pipeline"       : "ip_a0_v1",
                # Sources OSINT indépendantes (résumé)
                "osint_sources"  : ai_analysis.get("osint_sources"),
            }
            if target_type == "ip" and ai_analysis else
            {
                # Score ML Domain (ExtraTrees lexical, seuil=0.45)
                "domain_ml_score"    : ai_analysis["domain_ml"].get("domain_ml_score")     if ai_analysis.get("domain_ml") else None,
                "domain_ml_label"    : ai_analysis["domain_ml"].get("domain_ml_label")     if ai_analysis.get("domain_ml") else None,
                "domain_ml_level"    : ai_analysis["domain_ml"].get("domain_ml_level")     if ai_analysis.get("domain_ml") else None,
                "domain_ml_threshold": ai_analysis["domain_ml"].get("domain_ml_threshold") if ai_analysis.get("domain_ml") else 0.45,
                "pipeline"           : "domain_extratrees_v1",
                # Sources OSINT indépendantes (résumé)
                "osint_sources"      : ai_analysis.get("osint_sources"),
            }
            if target_type == "domain" and ai_analysis else
            {
                # Score ML URL (XGBoost lexical, seuil=0.525)
                "url_ml_score"    : ai_analysis["url_ml"].get("url_ml_score")     if ai_analysis.get("url_ml") else None,
                "url_ml_label"    : ai_analysis["url_ml"].get("url_ml_label")     if ai_analysis.get("url_ml") else None,
                "url_ml_level"    : ai_analysis["url_ml"].get("url_ml_level")     if ai_analysis.get("url_ml") else None,
                "url_ml_threshold": ai_analysis["url_ml"].get("url_ml_threshold") if ai_analysis.get("url_ml") else 0.525,
                "pipeline"        : "url_xgboost_v1",
                # Sources OSINT indépendantes (résumé)
                "osint_sources"   : ai_analysis.get("osint_sources"),
            }
            if target_type == "url" and ai_analysis else
            {
                "risk_probability": ai_analysis.get("risk_probability"),
                "risk_label"      : ai_analysis.get("risk_label"),
                "risk_level"      : ai_analysis.get("risk_level"),
                "missing_features": ai_analysis.get("missing_features", []),
                "pipeline"        : "osint_xgb_v1",
            }
            if ai_analysis else None
        ),
    }


@app.get("/investigations")
def get_investigations(db: Session = Depends(get_db)):
    investigations = db.query(Investigation).order_by(Investigation.created_at.desc()).all()
    return [
        {
            "id": str(inv.id),
            "target_type": inv.target_type,
            "target_value": inv.target_value,
            "status": inv.status,
            "risk_score": inv.risk_score,
            "created_at": inv.created_at,
            "updated_at": inv.updated_at,
        }
        for inv in investigations
    ]


@app.get("/investigations/{investigation_id}")
def get_investigation(investigation_id: str, db: Session = Depends(get_db)):
    investigation = (
        db.query(Investigation)
        .filter(Investigation.id == investigation_id)
        .first()
    )
    if not investigation:
        raise HTTPException(status_code=404, detail="Investigation not found")

    collected_data = (
        db.query(CollectedData)
        .filter(CollectedData.investigation_id == investigation.id)
        .all()
    )
    alerts = (
        db.query(Alert)
        .filter(Alert.investigation_id == investigation.id)
        .all()
    )

    return {
        "investigation": {
            "id": str(investigation.id),
            "target_type": investigation.target_type,
            "target_value": investigation.target_value,
            "target_normalized": investigation.target_normalized,
            "status": investigation.status,
            "risk_score": investigation.risk_score,
            "risk_level": investigation.risk_level or (investigation.ai_analysis or {}).get("risk_level"),
            "created_at": investigation.created_at,
            "updated_at": investigation.updated_at,
        },
        "collected_data": [
            {
                "id": str(d.id),
                "source": d.source,
                "data_type": d.data_type,
                "risk_level": d.risk_level,
                "processed_data": d.processed_data,
                "collected_at": d.collected_at,
            }
            for d in collected_data
        ],
        "alerts": [
            {
                "id": str(a.id),
                "severity": a.severity,
                "alert_type": a.alert_type,
                "title": a.title,
                "description": a.description,
                "evidence": a.evidence,
                "created_at": a.created_at,
            }
            for a in alerts
        ],
        # Pipeline ML → SHAP → LLM complet
        "ai_analysis": investigation.ai_analysis,
    }


@app.get("/alerts")
def get_alerts(db: Session = Depends(get_db)):
    alerts = db.query(Alert).order_by(Alert.created_at.desc()).all()
    return [
        {
            "id": str(a.id),
            "investigation_id": str(a.investigation_id),
            "severity": a.severity,
            "alert_type": a.alert_type,
            "title": a.title,
            "description": a.description,
            "evidence": a.evidence,
            "created_at": a.created_at,
        }
        for a in alerts
    ]
