"""
backend/services/report_generator.py

Génération des rapports OSINT.

Rapport 1 — Individuel (manuel) :
  Lit Investigation + CollectedData + Alert déjà en DB.
  Aucun scraper, aucun recalcul.

Rapport 2 — Monitoring périodique :
  Lit MonitoredTarget (IP/Domain/URL uniquement) + Investigations historiques
  + MonitoringAlert sur la période last_report_date → now().
  Aucun scraper, aucun recalcul. Synthèse LLM sur données agrégées.
  Persiste un MonitoringReportSnapshot pour le graphique d'évolution inter-rapports.

Règle fondamentale :
  Ces fonctions sont en LECTURE SEULE sur la DB (sauf snapshot persisté à la génération).
  Elles ne modifient jamais last_report_date (géré par le job APScheduler).
"""
from __future__ import annotations

import json as _json
import logging
import re as _re
import uuid as _uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from sqlalchemy.orm import Session

logger = logging.getLogger(__name__)

# Types autorisés dans le monitoring (identique à monitoring.py)
MONITORING_ALLOWED_TYPES = {"ip", "domain", "url"}

# Sources OSINT par type de cible — évite d'afficher VT/Shodan pour un hash
OSINT_SOURCES_BY_TYPE: Dict[str, List[str]] = {
    "ip":       ["virustotal", "shodan", "abuseipdb", "alienvault_otx"],
    "domain":   ["virustotal", "whois", "abuseipdb", "alienvault_otx", "urlhaus"],
    "url":      ["virustotal", "urlhaus"],
    "hash":     ["virustotal"],
    "email":    ["email_osint"],
    "username": ["username_osint"],
    "phone":    ["phone_osint"],
}


# ---------------------------------------------------------------------------
# Rapport individuel
# ---------------------------------------------------------------------------

def build_individual_report(
    investigation,
    collected_data: list,
    alerts: list,
    ioc_relations: list = None,
    action_items: list = None,
) -> Dict[str, Any]:
    """
    Construit les données du rapport individuel depuis les objets DB.
    Lecture seule — aucun scraper, aucun recalcul.

    Args:
        investigation : objet Investigation SQLAlchemy
        collected_data: liste d'objets CollectedData
        alerts        : liste d'objets Alert liés à l'investigation

    Returns:
        dict prêt pour le rendu HTML/PDF
    """
    ai = investigation.ai_analysis or {}
    target_type = investigation.target_type or ""
    allowed_sources = OSINT_SOURCES_BY_TYPE.get(target_type, [])

    # Sources OSINT réellement disponibles pour ce type
    osint_results = []
    for cd in collected_data:
        if cd.source not in allowed_sources:
            continue
        pd = cd.processed_data or {}
        if not pd:
            continue
        osint_results.append({
            "source":     cd.source,
            "data_type":  cd.data_type,
            "risk_level": cd.risk_level,
            "data":       pd,
        })

    # ML disponible seulement pour IP/Domain/URL
    ml_available = target_type in ("ip", "domain", "url")
    pipeline_version = ai.get("pipeline_version", "")

    ml_section = None
    if ml_available:
        ip_ml     = ai.get("ip_ml") or {}
        domain_ml = ai.get("domain_ml") or {}
        url_ml    = ai.get("url_ml") or {}

        if pipeline_version == "ip_a0_v1":
            ml_section = {
                "model":       "XGBoost A0",
                "score":       ip_ml.get("ip_ml_score"),
                "label":       ip_ml.get("ip_ml_label"),
                "level":       ip_ml.get("ip_ml_level"),
                "threshold":   ip_ml.get("ip_ml_threshold"),
                "features":    ai.get("features_used"),
                "shap":        ai.get("shap_contributions"),
            }
        elif pipeline_version == "domain_extratrees_v1":
            ml_section = {
                "model":       "ExtraTrees Domain",
                "score":       domain_ml.get("domain_ml_score"),
                "label":       domain_ml.get("domain_ml_label"),
                "level":       domain_ml.get("domain_ml_level"),
                "threshold":   domain_ml.get("domain_ml_threshold"),
                "features":    ai.get("features_used"),
                "shap":        ai.get("shap_contributions"),
            }
        elif pipeline_version == "url_xgboost_v1":
            ml_section = {
                "model":       "XGBoost URL",
                "score":       url_ml.get("url_ml_score"),
                "label":       url_ml.get("url_ml_label"),
                "level":       url_ml.get("url_ml_level"),
                "threshold":   url_ml.get("url_ml_threshold"),
                "features":    ai.get("features_used"),
                "shap":        ai.get("shap_contributions"),
            }

    # LLM
    llm = ai.get("llm_analysis") or {}
    phases = llm.get("analysis_phases") or {}

    # IOC graph
    ioc_graph = []
    if ioc_relations:
        for r in ioc_relations:
            ioc_graph.append({
                "source_ioc":    r.source_ioc,
                "source_type":   r.source_type,
                "target_ioc":    r.target_ioc,
                "target_type":   r.target_type,
                "relation_type": r.relation_type,
                "osint_source":  r.osint_source,
            })

    # Plan d'action — fusion items DB + recommandations LLM
    plan_actions = []
    recs_llm = []
    ap_phase = phases.get("recommander") or {}
    if isinstance(ap_phase, dict):
        recs_llm = ap_phase.get("recommendations") or ap_phase.get("actions") or []
    elif isinstance(ap_phase, str) and ap_phase.strip():
        recs_llm = [ap_phase]

    for i, rec_text in enumerate(recs_llm[:8]):
        status = "todo"
        if action_items:
            match = next((it for it in action_items if it.item_index == i), None)
            if match:
                status = match.status
        plan_actions.append({
            "index":  i,
            "text":   str(rec_text)[:200],
            "status": status,
        })

    return {
        "generated_at": datetime.utcnow().isoformat(),
        "report_type":  "individual",
        "identity": {
            "investigation_id":  str(investigation.id),
            "target_value":      investigation.target_value,
            "target_type":       target_type,
            "target_normalized": investigation.target_normalized,
            "analysis_date":     investigation.created_at.isoformat() if investigation.created_at else None,
            "status":            investigation.status,
        },
        "risk": {
            "score":       investigation.risk_score,
            "level":       investigation.risk_level or ai.get("risk_level"),
            "osint_score": ai.get("osint_score"),
            "osint_notes": ai.get("osint_notes"),
        },
        "osint_sources": osint_results,
        "ml":   ml_section,
        "llm": {
            "user_explanation": llm.get("user_explanation"),
            "recommendation":   llm.get("recommendation") or llm.get("summary"),
            "action_plan":      ap_phase,
            "remediation":      phases.get("remedier"),
            "priority":         phases.get("prioriser"),
        },
        "alerts": [
            {
                "severity":    a.severity,
                "type":        a.alert_type,
                "title":       a.title,
                "description": a.description,
                "evidence":    a.evidence,
                "created_at":  a.created_at.isoformat() if a.created_at else None,
            }
            for a in alerts
        ],
        "ioc_graph":    ioc_graph,
        "action_plan":  plan_actions,
    }


# ---------------------------------------------------------------------------
# Rapport monitoring agrégé
# ---------------------------------------------------------------------------

def generate_monitoring_report_data(
    db: Session,
    config,
) -> Optional[Dict[str, Any]]:
    """
    Génère les données du rapport périodique de monitoring.
    Lecture seule. Aucun scraper, aucun recalcul.

    Période : config.last_report_date → now()
    Si last_report_date est None → premier rapport, toutes les données disponibles.
    La liste des cibles est interrogée au moment de l'appel (jamais figée).
    """
    from backend.models.models import (
        MonitoredTarget, Investigation, MonitoringAlert
    )

    now = datetime.utcnow()
    period_start = config.last_report_date  # None si premier rapport

    # ── Cibles actuellement dans le monitoring (IP/Domain/URL uniquement) ──
    targets = (
        db.query(MonitoredTarget)
        .filter(
            MonitoredTarget.status == "active",
            MonitoredTarget.target_type.in_(list(MONITORING_ALLOWED_TYPES)),
        )
        .order_by(MonitoredTarget.activated_at.asc())
        .all()
    )

    if not targets:
        logger.info("[Report] Aucune cible active dans le monitoring.")
        return None

    # ── Nouvelles cibles ajoutées pendant la période ──────────────────────
    new_targets = [
        t for t in targets
        if period_start is None or (t.activated_at and t.activated_at >= period_start)
    ]

    # ── Vue globale ────────────────────────────────────────────────────────
    type_counts = {"ip": 0, "domain": 0, "url": 0}
    level_counts = {"LOW": 0, "MEDIUM": 0, "HIGH": 0, "CRITICAL": 0, "UNKNOWN": 0}

    for t in targets:
        type_counts[t.target_type] = type_counts.get(t.target_type, 0) + 1
        level = _level_from_score(t.last_score)
        level_counts[level] = level_counts.get(level, 0) + 1

    # ── Historique par cible sur la période ───────────────────────────────
    target_histories = []
    for t in targets:
        # Respecter activated_at : ne pas aller avant l'ajout de la cible
        history_start = period_start
        if t.activated_at:
            if history_start is None or t.activated_at > history_start:
                history_start = t.activated_at

        query = (
            db.query(Investigation)
            .filter(
                Investigation.target_normalized == t.target_normalized,
                Investigation.status == "completed",
                Investigation.risk_score.isnot(None),
            )
        )
        if history_start:
            query = query.filter(Investigation.created_at >= history_start)

        invs = query.order_by(Investigation.created_at.asc()).all()
        target_histories.append({
            "target":        t,
            "investigations": invs,
            "history_start": history_start,
            "is_new":        t in new_targets,
        })

    # ── Alertes sur la période ────────────────────────────────────────────
    monitored_ids = [t.id for t in targets]
    # Index rapide id → target_value pour éviter les boucles O(n²)
    targets_index: Dict[str, str] = {str(t.id): t.target_value for t in targets}

    alert_query = db.query(MonitoringAlert).filter(
        MonitoringAlert.monitored_target_id.in_(monitored_ids)
    )
    if period_start:
        alert_query = alert_query.filter(MonitoringAlert.created_at >= period_start)
    period_alerts = alert_query.order_by(MonitoringAlert.created_at.desc()).all()

    # ── Détection des escalades (via MonitoringAlert) ─────────────────────
    # Une escalade = transition de niveau détectée par le monitoring.
    # Ne pas compter les cibles restant au même niveau.
    escalations = []
    seen_targets_escalated = set()
    for alert in period_alerts:
        if alert.event_type == "level_transition" and alert.previous_level and alert.current_level:
            if alert.previous_level != alert.current_level:
                target_id_str = str(alert.monitored_target_id)
                if target_id_str not in seen_targets_escalated:
                    seen_targets_escalated.add(target_id_str)
                    # Trouver la target_value
                    t_obj = next(
                        (t for t in targets if str(t.id) == target_id_str), None
                    )
                    escalations.append({
                        "target_value":   t_obj.target_value if t_obj else target_id_str,
                        "target_type":    t_obj.target_type if t_obj else "unknown",
                        "previous_level": alert.previous_level,
                        "current_level":  alert.current_level,
                        "previous_score": alert.previous_score,
                        "current_score":  alert.current_score,
                        "date":           alert.created_at.isoformat() if alert.created_at else None,
                    })

    # ── Statistiques alertes ──────────────────────────────────────────────
    alert_severity_counts = {"low": 0, "medium": 0, "high": 0, "critical": 0}
    for a in period_alerts:
        sev = (a.severity or "").lower()
        alert_severity_counts[sev] = alert_severity_counts.get(sev, 0) + 1

    # ── Cibles récemment ajoutées (section séparée) ───────────────────────
    new_targets_section = []
    for th in target_histories:
        if not th["is_new"]:
            continue
        t = th["target"]
        new_targets_section.append({
            "target_value":     t.target_value,
            "target_type":      t.target_type,
            "activated_at":     t.activated_at.isoformat() if t.activated_at else None,
            "last_score":       t.last_score,
            "last_level":       _level_from_score(t.last_score),
            "history_points":   len(th["investigations"]),
            "partial_history":  period_start is not None and t.activated_at is not None
                                and t.activated_at > period_start,
        })

    # ── Comparaison période précédente (si données disponibles) ──────────
    # On utilise uniquement les données déjà stockées — pas de recalcul.
    previous_period_info = None
    if period_start is not None:
        # Nombre de cibles ayant augmenté de niveau
        increased_count = len([e for e in escalations if _level_order(e["current_level"]) >
                                _level_order(e["previous_level"])])
        previous_period_info = {
            "period_start":    period_start.isoformat(),
            "escalation_count": len(escalations),
            "increased_count": increased_count,
        }

    # ── Synthèse LLM ──────────────────────────────────────────────────────
    llm_summary = _generate_llm_summary(
        targets_count=len(targets),
        level_counts=level_counts,
        escalations=escalations,
        alerts_count=len(period_alerts),
        new_targets_count=len(new_targets),
        period_start=period_start,
        period_end=now,
    )

    # ── Identifiant unique du rapport ──────────────────────────────────────
    short_id  = _uuid.uuid4().hex[:6].upper()
    report_id = f"RPT-{now.strftime('%Y-%m-%d')}-{short_id}"

    # ── Historique des snapshots (pour le graphique d'évolution) ──────────
    from backend.models.models import MonitoringReportSnapshot
    past_snapshots = (
        db.query(MonitoringReportSnapshot)
        .filter(MonitoringReportSnapshot.organization_id == (
            targets[0].organization_id if targets else None
        ))
        .order_by(MonitoringReportSnapshot.generated_at.desc())
        .limit(6)
        .all()
    )
    snapshot_history = [
        {
            "report_id":      s.report_id,
            "generated_at":   s.generated_at.isoformat(),
            "count_critical": s.count_critical,
            "count_high":     s.count_high,
            "count_medium":   s.count_medium,
            "count_low":      s.count_low,
            "total_targets":  s.total_targets,
            "avg_score":      s.avg_score,
        }
        for s in reversed(past_snapshots)
    ]

    # ── Score moyen ────────────────────────────────────────────────────────
    scores    = [t.last_score for t in targets if t.last_score is not None]
    avg_score = round(sum(scores) / len(scores), 2) if scores else None

    # ── Persister le snapshot ──────────────────────────────────────────────
    try:
        snap = MonitoringReportSnapshot(
            organization_id  = targets[0].organization_id if targets else None,
            report_id        = report_id,
            generated_at     = now,
            period_start     = period_start,
            period_end       = now,
            count_critical   = level_counts.get("CRITICAL", 0),
            count_high       = level_counts.get("HIGH", 0),
            count_medium     = level_counts.get("MEDIUM", 0),
            count_low        = level_counts.get("LOW", 0),
            count_unknown    = level_counts.get("UNKNOWN", 0),
            total_targets    = len(targets),
            avg_score        = avg_score,
            escalation_count = len(escalations),
            alert_count      = len(period_alerts),
            new_target_count = len(new_targets),
        )
        db.add(snap)
        db.commit()
        logger.info("[Report] Snapshot persisté : %s", report_id)
    except Exception as exc:
        logger.warning("[Report] Snapshot non persisté : %s", exc)
        db.rollback()

    # ── Label période ──────────────────────────────────────────────────────
    period_label = (
        f"du {period_start.strftime('%d/%m/%Y')} au {now.strftime('%d/%m/%Y')}"
        if period_start else
        f"jusqu'au {now.strftime('%d/%m/%Y')} (premier rapport)"
    )

    return {
        "generated_at":  now.isoformat(),
        "report_id":     report_id,
        "report_type":   "monitoring",
        "period": {
            "start":    period_start.isoformat() if period_start else None,
            "end":      now.isoformat(),
            "is_first": period_start is None,
            "label":    period_label,
        },
        "overview": {
            "total_monitored": len(targets),
            "by_type":         type_counts,
            "by_level":        level_counts,
            "avg_score":       avg_score,
            "previous_period": previous_period_info,
        },
        "escalations":      escalations,
        "alerts": {
            "total":       len(period_alerts),
            "by_severity": alert_severity_counts,
            "items": [
                {
                    "target_value":   targets_index.get(
                                          str(a.monitored_target_id),
                                          getattr(a, "target_value_cache", None) or "—"
                                      ),
                    "severity":       a.severity,
                    "event_type":     a.event_type,
                    "title":          a.title,
                    "previous_level": a.previous_level,
                    "current_level":  a.current_level,
                    "created_at":     a.created_at.isoformat() if a.created_at else None,
                }
                for a in period_alerts[:50]
            ],
        },
        "new_targets":      new_targets_section,
        "llm_summary":      llm_summary,
        "snapshot_history": snapshot_history,
        "target_details": [
            {
                "target_value":   th["target"].target_value,
                "target_type":    th["target"].target_type,
                "last_score":     th["target"].last_score,
                "last_level":     _level_from_score(th["target"].last_score),
                "baseline_score": th["target"].baseline_score,
                "activated_at":   th["target"].activated_at.isoformat() if th["target"].activated_at else None,
                "history_points": len(th["investigations"]),
                "history_start":  th["history_start"].isoformat() if th["history_start"] else None,
                "partial_history": th["is_new"] and period_start is not None,
                "timeline": [
                    {
                        "date":  inv.created_at.isoformat(),
                        "score": inv.risk_score,
                        "level": inv.risk_level or _level_from_score(inv.risk_score),
                    }
                    for inv in th["investigations"]
                    if inv.risk_score is not None
                ],
            }
            for th in target_histories
        ],
    }


def _generate_llm_summary(
    targets_count: int,
    level_counts: Dict[str, int],
    escalations: list,
    alerts_count: int,
    new_targets_count: int,
    period_start: Optional[datetime],
    period_end: datetime,
) -> str:
    """
    Génère une synthèse exécutive via le provider LLM configuré.
    Retourne un paragraphe de prose en français — jamais du JSON brut.
    """
    no_events = (len(escalations) == 0 and alerts_count == 0 and new_targets_count == 0)

    try:
        from backend.ai.llm_recommender import create_llm_provider

        period_label = (
            f"du {period_start.strftime('%d/%m/%Y')} au {period_end.strftime('%d/%m/%Y')}"
            if period_start else f"jusqu'au {period_end.strftime('%d/%m/%Y')} (premier rapport)"
        )

        critical_count   = level_counts.get("CRITICAL", 0)
        high_count       = level_counts.get("HIGH", 0)
        escalation_count = len(escalations)
        high_escalations = [
            e for e in escalations
            if _level_order(e["current_level"]) >= _level_order("HIGH")
        ]

        stats = (
            f"Rapport de monitoring OSINT — {period_label}.\n"
            f"Cibles surveillées : {targets_count} (IP/Domain/URL).\n"
            f"Répartition : CRITIQUE={critical_count}, ÉLEVÉ={high_count}, "
            f"MODÉRÉ={level_counts.get('MEDIUM', 0)}, FAIBLE={level_counts.get('LOW', 0)}.\n"
            f"Escalades de niveau : {escalation_count} (dont ÉLEVÉ/CRITIQUE : {len(high_escalations)}).\n"
            f"Alertes sur la période : {alerts_count}.\n"
            f"Nouvelles cibles : {new_targets_count}.\n"
        )
        if no_events:
            stats += "Aucun événement notable (escalade, alerte, nouvelle cible) sur la période.\n"
        if high_escalations:
            stats += "Principales escalades :\n"
            for e in high_escalations[:5]:
                stats += (
                    f"  - {e['target_value']} : {e['previous_level']} → {e['current_level']}"
                    f" (score : {e.get('current_score', 'N/A')})\n"
                )

        system_prompt = (
            "Tu es un analyste cybersécurité senior. "
            "Rédige un bref décisionnel en français de 3 à 5 phrases, en prose fluide, "
            "sans structure clé-valeur, sans bullet points, sans JSON. "
            "Couvre : situation générale, menaces importantes, "
            "évolutions préoccupantes, recommandations prioritaires. "
            "Si aucun événement notable n'est signalé, indique-le clairement. "
            "Réponds UNIQUEMENT avec le paragraphe de texte."
        )
        user_prompt = f"{stats}\nRédige maintenant le résumé exécutif en prose."

        provider = create_llm_provider()
        logger.info("[Report] LLM provider : %s", type(provider).__name__)
        raw = provider.generate(system_prompt=system_prompt, user_prompt=user_prompt)
        text = _clean_llm_prose(raw)
        return text if isinstance(text, str) and len(text) > 20 else raw

    except Exception as exc:
        logger.warning("[Report] LLM summary échoué : %s", exc)
        critical = level_counts.get("CRITICAL", 0)
        high     = level_counts.get("HIGH", 0)
        esc      = len(escalations)
        base = (
            f"Période analysée : {period_start.strftime('%d/%m/%Y') if period_start else 'début'} "
            f"→ {period_end.strftime('%d/%m/%Y')}. "
            f"{targets_count} cibles surveillées — {critical} CRITIQUE, {high} ÉLEVÉ. "
        )
        if no_events:
            return base + "Aucun événement notable sur la période."
        return base + f"{esc} escalade(s) détectée(s). {alerts_count} alerte(s) sur la période."


def _clean_llm_prose(raw: str) -> str:
    """
    Extrait un texte de prose depuis la réponse brute du LLM.
    Garantit que le résultat n'est jamais du JSON affiché brut.
    """
    raw = (raw or "").strip()
    try:
        obj = _json.loads(raw)
        if isinstance(obj, dict):
            for key in ("summary", "brief", "synthese", "résumé", "resume"):
                if key in obj and isinstance(obj[key], str) and len(obj[key]) > 10:
                    return obj[key].strip()
            parts = [str(v) for v in obj.values() if isinstance(v, str) and len(str(v)) > 5]
            if parts:
                return " ".join(parts)
        return str(obj)
    except (_json.JSONDecodeError, ValueError):
        pass

    match = _re.search(r'\{[^{}]{20,}\}', raw, _re.DOTALL)
    if match:
        try:
            obj = _json.loads(match.group())
            for key in ("summary", "brief", "synthese"):
                if key in obj and isinstance(obj[key], str):
                    return obj[key].strip()
        except (_json.JSONDecodeError, ValueError):
            pass

    clean = _re.sub(r'^\s*\{.*?\}\s*$', '', raw, flags=_re.DOTALL).strip()
    return clean if len(clean) > 20 else raw


# ---------------------------------------------------------------------------
# Envoi Slack du rapport
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Envoi Slack du rapport (Bot Token + files:write)
# ---------------------------------------------------------------------------

async def send_report_slack(report_data: Dict[str, Any], config, pdf_bytes: bytes) -> bool:
    """
    Envoie le rapport monitoring sur Slack :
      1. Upload du PDF via la nouvelle API files.getUploadURLExternal + files.completeUploadExternal
      2. Message de résumé dans #osint-alerts

    Utilise SLACK_BOT_TOKEN et SLACK_CHANNEL_ID depuis les variables d'environnement.
    Ne lit jamais le token depuis la DB — il est uniquement dans .env.

    Returns True si succès, False sinon.
    """
    import os, json, urllib.request, urllib.error, urllib.parse

    bot_token  = os.environ.get("SLACK_BOT_TOKEN", "")
    channel_id = os.environ.get("SLACK_CHANNEL_ID", "")

    if not bot_token:
        logger.warning("[Report] SLACK_BOT_TOKEN absent — envoi Slack ignoré.")
        return False
    if not channel_id:
        logger.warning("[Report] SLACK_CHANNEL_ID absent — envoi Slack ignoré.")
        return False

    now_str   = report_data["period"]["end"][:10]
    start_str = (report_data["period"]["start"] or "début")[:10]
    overview  = report_data["overview"]
    esc_count = len(report_data.get("escalations", []))
    alerts_count = report_data["alerts"]["total"]
    llm_summary  = report_data.get("llm_summary", "")

    level_line = (
        f"🔴 CRITIQUE:{overview['by_level'].get('CRITICAL',0)}  "
        f"🟠 ÉLEVÉ:{overview['by_level'].get('HIGH',0)}  "
        f"🟡 MODÉRÉ:{overview['by_level'].get('MEDIUM',0)}  "
        f"🟢 FAIBLE:{overview['by_level'].get('LOW',0)}"
    )

    filename    = f"rapport_monitoring_{now_str}.pdf"
    file_size   = len(pdf_bytes)

    import urllib.error, urllib.parse

    def _slack_api_json(endpoint: str, payload: dict, timeout: int = 60) -> dict:
        """Appel API Slack POST JSON (pour les endpoints qui l'acceptent)."""
        data = json.dumps(payload).encode("utf-8")
        req  = urllib.request.Request(
            f"https://slack.com/api/{endpoint}",
            data=data,
            headers={
                "Content-Type":  "application/json; charset=utf-8",
                "Authorization": f"Bearer {bot_token}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def _slack_api_form(endpoint: str, payload: dict, timeout: int = 60) -> dict:
        """Appel API Slack POST form-encoded (requis par files.getUploadURLExternal)."""
        data = urllib.parse.urlencode(payload).encode("utf-8")
        req  = urllib.request.Request(
            f"https://slack.com/api/{endpoint}",
            data=data,
            headers={
                "Content-Type":  "application/x-www-form-urlencoded",
                "Authorization": f"Bearer {bot_token}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def _get_upload_url(attempt: int) -> tuple:
        """Obtient l'URL d'upload Slack (form-encoded). Retourne (upload_url, file_id) ou lève."""
        logger.info("[Report] Slack getUploadURLExternal — tentative %d", attempt)
        try:
            step1 = _slack_api_form("files.getUploadURLExternal", {
                "filename": filename,
                "length":   file_size,
            }, timeout=60)
            if not step1.get("ok"):
                err = step1.get("error", "inconnu")
                logger.error("[Report] getUploadURLExternal erreur HTTP Slack : %s", err)
                raise RuntimeError(f"Slack API error: {err}")
            logger.info("[Report] getUploadURLExternal OK  file_id=%s", step1["file_id"])
            return step1["upload_url"], step1["file_id"]
        except urllib.error.URLError as exc:
            logger.error("[Report] getUploadURLExternal timeout/réseau : %s", exc)
            raise

    # ── Étape 1 : obtenir une URL d'upload (retry une fois sur timeout réseau) ──
    upload_url = None
    file_id    = None
    for attempt in range(1, 3):
        try:
            upload_url, file_id = _get_upload_url(attempt)
            break
        except urllib.error.URLError as exc:
            if attempt < 2:
                logger.warning("[Report] Retry getUploadURLExternal (tentative %d/2)…", attempt + 1)
            else:
                logger.error("[Report] getUploadURLExternal échec après 2 tentatives : timeout réseau")
                return False
        except Exception as exc:
            logger.error("[Report] getUploadURLExternal échec irrécupérable : %s", exc)
            return False

    # ── Étape 2 : uploader le PDF ─────────────────────────────────────────
    logger.info("[Report] Upload PDF vers Slack (%d bytes)…", file_size)
    try:
        put_req = urllib.request.Request(
            upload_url,
            data=pdf_bytes,
            headers={"Content-Type": "application/octet-stream"},
            method="POST",
        )
        with urllib.request.urlopen(put_req, timeout=60) as resp:
            if resp.status not in (200, 204):
                logger.error("[Report] Upload PDF : erreur HTTP status=%d", resp.status)
                return False
            logger.info("[Report] Upload PDF OK (status=%d)", resp.status)
    except urllib.error.URLError as exc:
        logger.error("[Report] Upload PDF : timeout/réseau : %s", exc)
        return False
    except Exception as exc:
        logger.error("[Report] Upload PDF : erreur inattendue : %s", exc)
        return False

    # ── Étape 3 : finaliser l'upload et le partager dans le canal ────────
    logger.info("[Report] Slack completeUploadExternal  channel=%s  file_id=%s", channel_id, file_id)
    try:
        summary_short = llm_summary[:300] + ("…" if len(llm_summary) > 300 else "")
        initial_comment = (
            f"📊 *Rapport Monitoring OSINT — {start_str} → {now_str}*\n"
            f"*{overview['total_monitored']} cibles* "
            f"(IP:{overview['by_type'].get('ip',0)} · "
            f"Dom:{overview['by_type'].get('domain',0)} · "
            f"URL:{overview['by_type'].get('url',0)})\n"
            f"{level_line}\n"
            f"*Escalades :* {esc_count}   *Alertes :* {alerts_count}\n"
            + (f"\n*Synthèse :* {summary_short}" if summary_short else "")
        )

        # completeUploadExternal accepte JSON
        step3 = _slack_api_json("files.completeUploadExternal", {
            "files":           [{"id": file_id, "title": filename}],
            "channel_id":      channel_id,
            "initial_comment": initial_comment,
        }, timeout=60)

        if not step3.get("ok"):
            err = step3.get("error", "inconnu")
            logger.error("[Report] completeUploadExternal erreur HTTP Slack : %s", err)
            return False

        logger.info("[Report] PDF rapport envoyé sur Slack (channel=%s  file_id=%s).", channel_id, file_id)
        return True

    except urllib.error.URLError as exc:
        logger.error("[Report] completeUploadExternal : timeout/réseau : %s", exc)
        return False
    except Exception as exc:
        logger.error("[Report] completeUploadExternal : erreur inattendue : %s", exc)
        return False


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _level_from_score(score: Optional[float]) -> str:
    if score is None:
        return "UNKNOWN"
    if score >= 75:
        return "CRITICAL"
    if score >= 50:
        return "HIGH"
    if score >= 25:
        return "MEDIUM"
    return "LOW"


_LEVEL_ORDER = {"UNKNOWN": 0, "LOW": 1, "MEDIUM": 2, "HIGH": 3, "CRITICAL": 4}


def _level_order(level: Optional[str]) -> int:
    return _LEVEL_ORDER.get((level or "").upper(), 0)
