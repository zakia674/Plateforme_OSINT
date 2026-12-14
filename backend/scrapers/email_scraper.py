"""
Email OSINT Scraper - Sources 100% gratuites
- EmailRep.io       : réputation email (gratuit, sans clé)
- Holehe            : détection comptes sociaux (open-source, pip install holehe)
- Validation locale : format, domaine MX, domaines jetables
- Gravatar          : profil public lié à l'email
- LeakCheck.io      : fuites de données (10 req/jour gratuit)
"""
import re
import hashlib
import asyncio
import httpx
from typing import Dict, Any, List
from backend.scrapers.base_scraper import BaseScraper

# Liste de domaines email jetables courants
DISPOSABLE_DOMAINS = {
    "mailinator.com", "guerrillamail.com", "tempmail.com", "throwaway.email",
    "fakeinbox.com", "yopmail.com", "trashmail.com", "maildrop.cc",
    "sharklasers.com", "guerrillamailblock.com", "grr.la", "guerrillamail.info",
    "spam4.me", "dispostable.com", "mailnull.com", "spamgourmet.com",
    "trashmail.at", "trashmail.io", "temp-mail.org", "discard.email",
}


class EmailScraper(BaseScraper):
    """Scraper OSINT complet pour emails — sources gratuites uniquement"""

    def __init__(self):
        super().__init__({'rate_limit': 1})

    async def scrape(self, email: str) -> Dict[str, Any]:
        """Lance toutes les vérifications en parallèle."""
        results = await asyncio.gather(
            self._validate_format(email),
            self._check_emailrep(email),
            self._check_gravatar(email),
            self._run_holehe(email),
            self._check_leakcheck(email),
            return_exceptions=True
        )

        keys = ["validation", "emailrep", "gravatar", "holehe", "leakcheck"]
        return {
            "email": email,
            **{k: (v if not isinstance(v, Exception) else {"error": str(v)})
               for k, v in zip(keys, results)}
        }

    # ------------------------------------------------------------------
    # 1. Validation locale (offline)
    # ------------------------------------------------------------------

    async def _validate_format(self, email: str) -> Dict:
        """Validation format + domaine jetable (offline)."""
        regex = r'^[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}$'
        valid_format = bool(re.match(regex, email))
        domain = email.split("@")[-1].lower() if "@" in email else ""
        disposable = domain in DISPOSABLE_DOMAINS

        return {
            "valid_format": valid_format,
            "domain": domain,
            "disposable": disposable,
            "webmail": domain in {
                "gmail.com", "yahoo.com", "hotmail.com", "outlook.com",
                "icloud.com", "protonmail.com", "live.com", "msn.com"
            }
        }

    # ------------------------------------------------------------------
    # 2. EmailRep.io — réputation (gratuit, sans clé API)
    # ------------------------------------------------------------------

    async def _check_emailrep(self, email: str) -> Dict:
        """Vérifie la réputation via emailrep.io (gratuit)."""
        try:
            async with httpx.AsyncClient(timeout=10) as client:
                resp = await client.get(
                    f"https://emailrep.io/{email}",
                    headers={"User-Agent": "osint-platform/1.0 (security research)"}
                )
            if resp.status_code == 429:
                return {"error": "rate_limited", "note": "EmailRep.io limite les requêtes — réessayer dans quelques minutes"}
            if resp.status_code == 200:
                data = resp.json()
                return {
                    "reputation": data.get("reputation", "none"),
                    "suspicious": data.get("suspicious", False),
                    "references": data.get("references", 0),
                    "blacklisted": data.get("details", {}).get("blacklisted", False),
                    "malicious_activity": data.get("details", {}).get("malicious_activity", False),
                    "credentials_leaked": data.get("details", {}).get("credentials_leaked", False),
                    "data_breach": data.get("details", {}).get("data_breach", False),
                    "days_since_domain_creation": data.get("details", {}).get("days_since_domain_creation"),
                    "spam": data.get("details", {}).get("spam", False),
                }
            return {"error": f"HTTP {resp.status_code}"}
        except Exception as e:
            return {"error": str(e)}

    # ------------------------------------------------------------------
    # 3. Gravatar — profil public
    # ------------------------------------------------------------------

    async def _check_gravatar(self, email: str) -> Dict:
        """Vérifie si l'email a un profil Gravatar public."""
        try:
            email_hash = hashlib.md5(email.strip().lower().encode()).hexdigest()
            url = f"https://www.gravatar.com/{email_hash}.json"
            async with httpx.AsyncClient(timeout=8) as client:
                resp = await client.get(url)
            if resp.status_code == 200:
                data = resp.json()
                entry = data.get("entry", [{}])[0]
                return {
                    "has_gravatar": True,
                    "display_name": entry.get("displayName"),
                    "profile_url": entry.get("profileUrl"),
                    "avatar_url": f"https://www.gravatar.com/avatar/{email_hash}",
                    "about_me": entry.get("aboutMe"),
                    "urls": [u.get("value") for u in entry.get("urls", [])],
                }
            return {"has_gravatar": False}
        except Exception as e:
            return {"has_gravatar": False, "error": str(e)}

    # ------------------------------------------------------------------
    # 4. Holehe — détection comptes sociaux
    # ------------------------------------------------------------------

    async def _run_holehe(self, email: str) -> Dict:
        """Détecte les comptes sociaux liés à l'email via Holehe."""
        try:
            from holehe.core import get_functions, run_checks_on_email
            import trio

            modules = get_functions()
            results = []

            async def run():
                async with trio.open_nursery() as nursery:
                    await run_checks_on_email(email, modules, results, nursery)

            trio.run(run)

            found = [r for r in results if r.get("exists")]
            return {
                "accounts_found": len(found),
                "platforms": [r.get("name") for r in found],
                "details": [{"name": r.get("name"), "url": r.get("url")} for r in found],
            }
        except ImportError:
            return {"error": "holehe not installed. Run: pip install holehe"}
        except Exception as e:
            return {"error": str(e), "accounts_found": 0, "platforms": []}

    # ------------------------------------------------------------------
    # 5. LeakCheck.io — fuites de données (10 req/jour gratuit)
    # ------------------------------------------------------------------

    async def _check_leakcheck(self, email: str) -> Dict:
        """Vérifie les fuites via LeakCheck.io (10 req/jour gratuit, sans clé)."""
        try:
            async with httpx.AsyncClient(timeout=10) as client:
                resp = await client.get(
                    f"https://leakcheck.io/api/public?check={email}",
                    headers={"User-Agent": "osint-platform/1.0"}
                )
            if resp.status_code == 200:
                data = resp.json()
                if data.get("success"):
                    sources = data.get("sources", [])
                    return {
                        "found": data.get("found", False),
                        "breach_count": len(sources),
                        "sources": sources,
                    }
                return {"found": False, "breach_count": 0, "sources": []}
            return {"error": f"HTTP {resp.status_code}"}
        except Exception as e:
            return {"error": str(e), "found": False, "breach_count": 0}

    # ------------------------------------------------------------------
    # Parse
    # ------------------------------------------------------------------

    def parse(self, raw_data: Dict) -> Dict[str, Any]:
        """
        Agrège tous les résultats et calcule le score de risque.

        Règle fondamentale : absence de données ≠ risque faible.
        Si toutes les sources ont échoué (error/unavailable), on retourne
        risk_score=None et risk_level=None au lieu de LOW 0.
        """
        validation = raw_data.get("validation", {})
        emailrep   = raw_data.get("emailrep", {})
        gravatar   = raw_data.get("gravatar", {})
        holehe     = raw_data.get("holehe", {})
        leakcheck  = raw_data.get("leakcheck", {})

        # Détecter si chaque source a réellement fourni des données exploitables
        # (non une erreur ou dict vide sans champs utiles)
        emailrep_ok  = bool(emailrep and "error" not in emailrep and
                            any(k in emailrep for k in ("suspicious", "blacklisted", "reputation", "references")))
        leakcheck_ok = bool(leakcheck and "error" not in leakcheck and
                            "found" in leakcheck)
        holehe_ok    = bool(holehe and "error" not in holehe and
                            "accounts_found" in holehe)
        # La validation format est toujours disponible localement (pas d'API externe)
        validation_ok = bool(validation and "valid_format" in validation)

        any_source_ok = emailrep_ok or leakcheck_ok or holehe_ok or validation_ok

        risk_score = 0.0
        signals_found = 0  # compte les signaux positifs détectés

        # Format invalide
        if not validation.get("valid_format", True):
            risk_score += 30
            signals_found += 1

        # Email jetable
        if validation.get("disposable"):
            risk_score += 25
            signals_found += 1

        # Réputation suspecte (emailrep uniquement si disponible)
        if emailrep_ok:
            if emailrep.get("suspicious"):
                risk_score += 20
                signals_found += 1
            if emailrep.get("blacklisted"):
                risk_score += 30
                signals_found += 1
            if emailrep.get("malicious_activity"):
                risk_score += 25
                signals_found += 1
            if emailrep.get("credentials_leaked") or emailrep.get("data_breach"):
                risk_score += 20
                signals_found += 1

        # Fuites de données (leakcheck uniquement si disponible)
        breach_count = leakcheck.get("breach_count", 0) if leakcheck_ok else 0
        if leakcheck_ok and breach_count > 0:
            risk_score += min(breach_count * 10, 40)
            signals_found += 1

        risk_score = min(risk_score, 100)

        # Si aucune source externe n'a répondu ET aucun signal positif,
        # on ne peut pas conclure à "faible risque" — données insuffisantes.
        # Cas : aucune source disponible → UNKNOWN
        # Cas : seule la validation locale a répondu (aucune API externe) + aucun signal → UNKNOWN
        # Cas : des API ont répondu ET ont fourni des signaux → score calculé
        no_external_sources = not emailrep_ok and not leakcheck_ok and not holehe_ok
        if no_external_sources and signals_found == 0:
            # Aucune source externe + aucun signal positif (pas jetable, format valide)
            # → données insuffisantes pour conclure
            final_score = None
            final_level = None
        elif not any_source_ok:
            final_score = None
            final_level = None
        else:
            final_score = round(risk_score)
            final_level = (
                "critical" if risk_score >= 75 else
                "high"     if risk_score >= 50 else
                "medium"   if risk_score >= 25 else
                "low"
            )

        return {
            "email": raw_data.get("email"),
            "validation": validation,
            "reputation": emailrep,
            "gravatar": gravatar,
            "social_accounts": {
                "count": holehe.get("accounts_found", 0) if holehe_ok else None,
                "platforms": holehe.get("platforms", []) if holehe_ok else [],
                "details": holehe.get("details", []) if holehe_ok else [],
            },
            "data_breaches": {
                "found": leakcheck.get("found", False) if leakcheck_ok else None,
                "count": breach_count,
                "sources": leakcheck.get("sources", []) if leakcheck_ok else [],
            },
            # sources_available : liste des sources qui ont répondu
            "sources_available": {
                "emailrep":  emailrep_ok,
                "leakcheck": leakcheck_ok,
                "holehe":    holehe_ok,
            },
            "risk_score": final_score,
            "risk_level": final_level,
        }
