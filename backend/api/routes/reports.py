"""
backend/api/routes/reports.py

Endpoints pour les deux types de rapports OSINT.

Rapport 1 — Individuel (GET /reports/{investigation_id}/export) :
  Lecture seule. Aucun scraper, aucun recalcul.
  Tous les types de cibles (IP, Domain, URL, Hash, Email, Username, Phone).

Rapport 2 — Monitoring agrégé (GET /reports/monitoring/export) :
  Lecture seule. IP/Domain/URL uniquement.
  Ne modifie PAS last_report_date (effet de bord interdit sur GET).
  La mise à jour de last_report_date est faite par le job APScheduler.

Configuration rapport périodique (GET/PUT /reports/monitoring/config) :
  Active/désactive le rapport, définit la fréquence, l'envoi Slack.
"""
from __future__ import annotations

import logging
import uuid as _uuid
from datetime import datetime
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Response
from pydantic import BaseModel
from sqlalchemy.orm import Session

from backend.models.database import get_db
from backend.models.models import (
    Alert, CollectedData, Investigation, MonitoredTarget,
    MonitoringAlert, NotificationConfig,
)

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/reports", tags=["reports"])


# ---------------------------------------------------------------------------
# Schémas
# ---------------------------------------------------------------------------

class ReportConfigUpdate(BaseModel):
    report_enabled:       bool = False
    report_frequency:     str  = "weekly"   # daily | weekly | monthly
    report_slack_enabled: bool = False


# ---------------------------------------------------------------------------
# Routes fixes /monitoring/* — déclarées AVANT /{investigation_id}/export
# pour éviter que la route paramétrée capture /monitoring/export etc.
# ---------------------------------------------------------------------------

@router.get("/monitoring/export")
def export_monitoring_report(db: Session = Depends(get_db)):
    """
    Génère et retourne le rapport de monitoring agrégé.
    Lecture seule — ne modifie PAS last_report_date.
    Retourne PDF si ReportLab disponible, sinon HTML.
    """
    config = db.query(NotificationConfig).first()
    if not config:
        config = NotificationConfig()

    from backend.services.report_generator import generate_monitoring_report_data
    report_data = generate_monitoring_report_data(db, config)

    if not report_data:
        raise HTTPException(
            status_code=404,
            detail="Aucune cible IP/Domain/URL active dans le monitoring.",
        )

    from backend.services.report_renderer import render_monitoring_html, html_to_pdf
    html = render_monitoring_html(report_data)
    try:
        pdf = html_to_pdf(html)
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc))

    date_str = datetime.utcnow().strftime("%Y%m%d_%H%M")
    return Response(
        content=pdf,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="rapport_monitoring_{date_str}.pdf"'},
    )


@router.get("/monitoring/preview")
def preview_monitoring_report(db: Session = Depends(get_db)):
    """
    Retourne un aperçu léger du rapport monitoring (période + compteurs uniquement).
    Le détail complet (escalades, alertes, timeline, cibles) est réservé au PDF.
    Lecture seule — pas d'effet de bord, pas d'appel Ollama.
    """
    from backend.services.report_generator import MONITORING_ALLOWED_TYPES, _level_from_score
    from datetime import datetime

    targets = (
        db.query(MonitoredTarget)
        .filter(
            MonitoredTarget.status == "active",
            MonitoredTarget.target_type.in_(list(MONITORING_ALLOWED_TYPES)),
        )
        .all()
    )

    if not targets:
        return {
            "available": False,
            "message": "Aucune cible IP/Domain/URL active dans le monitoring.",
        }

    config = db.query(NotificationConfig).first()
    now = datetime.utcnow()
    period_start = config.last_report_date if config else None

    type_counts  = {"ip": 0, "domain": 0, "url": 0}
    level_counts = {"LOW": 0, "MEDIUM": 0, "HIGH": 0, "CRITICAL": 0, "UNKNOWN": 0}
    for t in targets:
        type_counts[t.target_type] = type_counts.get(t.target_type, 0) + 1
        lvl = _level_from_score(t.last_score)
        level_counts[lvl] = level_counts.get(lvl, 0) + 1

    return {
        "available": True,
        "data": {
            "period": {
                "start":    period_start.isoformat() if period_start else None,
                "end":      now.isoformat(),
                "is_first": period_start is None,
            },
            "overview": {
                "total_monitored": len(targets),
                "by_type":         type_counts,
                "by_level":        level_counts,
            },
        },
    }


@router.get("/monitoring/config")
def get_report_config(db: Session = Depends(get_db)):
    """Retourne la configuration du rapport périodique."""
    config = db.query(NotificationConfig).first()
    if not config:
        return {
            "report_enabled":       False,
            "report_frequency":     "weekly",
            "report_slack_enabled": False,
            "last_report_date":     None,
            "slack_configured":     False,
        }
    return {
        "report_enabled":       config.report_enabled,
        "report_frequency":     config.report_frequency or "weekly",
        "report_slack_enabled": config.report_slack_enabled,
        "last_report_date":     config.last_report_date.isoformat() if config.last_report_date else None,
        "slack_configured":     bool(config.slack_webhook_enc),
    }


@router.put("/monitoring/config")
def update_report_config(
    update: ReportConfigUpdate,
    db: Session = Depends(get_db),
):
    """
    Met à jour la configuration du rapport périodique.
    Replanifie le job APScheduler si la fréquence change.
    """
    if update.report_frequency not in ("daily", "weekly", "monthly"):
        raise HTTPException(
            status_code=400,
            detail="report_frequency doit être 'daily', 'weekly' ou 'monthly'.",
        )

    config = db.query(NotificationConfig).first()
    if not config:
        config = NotificationConfig()
        db.add(config)

    config.report_enabled       = update.report_enabled
    config.report_frequency     = update.report_frequency
    config.report_slack_enabled = update.report_slack_enabled
    db.commit()

    # Replanifier le job APScheduler
    try:
        from backend.services.monitoring_scheduler import get_scheduler
        get_scheduler().reschedule_report_job()
    except Exception as exc:
        logger.warning("[Reports] Reschedule job échoué : %s", exc)

    return {
        "success":          True,
        "report_enabled":   config.report_enabled,
        "report_frequency": config.report_frequency,
        "message":          "Configuration sauvegardée.",
    }


@router.get("")
def list_available_reports(db: Session = Depends(get_db)):
    """
    Retourne les investigations disponibles pour l'export individuel.
    Triées par date décroissante, uniquement les investigations complètes.
    """
    invs = (
        db.query(Investigation)
        .filter(Investigation.status == "completed")
        .order_by(Investigation.created_at.desc())
        .limit(200)
        .all()
    )

    config = db.query(NotificationConfig).first()

    return {
        "individual_reports": [
            {
                "investigation_id": str(i.id),
                "target_value":     i.target_value,
                "target_type":      i.target_type,
                "risk_score":       i.risk_score,
                "risk_level":       i.risk_level,
                "created_at":       i.created_at.isoformat() if i.created_at else None,
            }
            for i in invs
        ],
        "monitoring_report": {
            "last_report_date": config.last_report_date.isoformat() if config and config.last_report_date else None,
            "report_enabled":   config.report_enabled if config else False,
            "report_frequency": config.report_frequency if config else "weekly",
        },
    }


# ---------------------------------------------------------------------------
# Rapport individuel — déclaré EN DERNIER pour ne pas capturer les routes
# fixes ci-dessus (FastAPI matche dans l'ordre de déclaration).
# /{investigation_id} est un segment générique : "monitoring" serait capturé
# si cette route était déclarée avant /monitoring/*.
# ---------------------------------------------------------------------------

@router.get("/{investigation_id}/export")
def export_individual_report(
    investigation_id: str,
    db: Session = Depends(get_db),
):
    """
    Génère et retourne le rapport individuel.
    Lecture seule — aucun scraper, aucun recalcul, aucun effet de bord.
    Retourne PDF si ReportLab disponible, sinon HTML.
    """
    try:
        inv_uuid = _uuid.UUID(investigation_id)
    except ValueError:
        raise HTTPException(status_code=400, detail="Format UUID invalide.")

    inv = db.query(Investigation).filter(Investigation.id == inv_uuid).first()
    if not inv:
        raise HTTPException(status_code=404, detail="Investigation introuvable.")

    if inv.status != "completed":
        raise HTTPException(
            status_code=422,
            detail=f"Investigation non terminée (statut : {inv.status}). Rapport indisponible.",
        )

    collected = (
        db.query(CollectedData)
        .filter(CollectedData.investigation_id == inv_uuid)
        .all()
    )
    alerts = (
        db.query(Alert)
        .filter(Alert.investigation_id == inv_uuid)
        .all()
    )

    # IOC relations pour le graphe
    from backend.models.models import IocRelation
    ioc_relations = (
        db.query(IocRelation)
        .filter(IocRelation.investigation_id == inv_uuid)
        .limit(80)
        .all()
    )

    # Plan d'action depuis ai_analysis
    from backend.models.models import ActionPlanItem
    action_items = (
        db.query(ActionPlanItem)
        .filter(ActionPlanItem.investigation_id == inv_uuid)
        .order_by(ActionPlanItem.item_index)
        .all()
    )

    from backend.services.report_generator import build_individual_report
    from backend.services.report_renderer import render_pdf_individual
    report_data = build_individual_report(inv, collected, alerts,
                                          ioc_relations=ioc_relations,
                                          action_items=action_items)

    try:
        pdf = render_pdf_individual(report_data)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))

    safe_name = inv.target_value[:30].replace("/", "_").replace(":", "_")
    date_str  = datetime.utcnow().strftime("%Y%m%d")
    return Response(
        content=pdf,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="rapport_{inv.target_type}_{safe_name}_{date_str}.pdf"'},
    )


