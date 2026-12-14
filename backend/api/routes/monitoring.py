"""
backend/api/routes/monitoring.py

Endpoints pour le monitoring automatique multi-cibles.
"""
from __future__ import annotations

import re
import uuid
from datetime import datetime
from typing import List, Optional

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy.orm import Session

from backend.models.database import get_db
from backend.models.models import MonitoredTarget, MonitoringAlert, Investigation
from backend.services.target_normalizer import normalize_target

router = APIRouter(prefix="/monitoring", tags=["monitoring"])

# ---------------------------------------------------------------------------
# Validation des formats de cibles
# ---------------------------------------------------------------------------
_IP_RE = re.compile(r"^\d{1,3}(\.\d{1,3}){3}$")
_URL_RE = re.compile(r"^https?://", re.IGNORECASE)
_DOMAIN_RE = re.compile(
    r"^(?!https?://)([a-zA-Z0-9]([a-zA-Z0-9\-]{0,61}[a-zA-Z0-9])?\.)+[a-zA-Z]{2,}$"
)


def _detect_type(value: str) -> Optional[str]:
    v = value.strip()
    if _URL_RE.match(v):
        return "url"
    if _IP_RE.match(v):
        return "ip"
    if _DOMAIN_RE.match(v):
        return "domain"
    return None


def _validate_target_value(value: str) -> Optional[str]:
    """
    Retourne le type si valide pour le monitoring, None si invalide.
    Seuls IP, Domain et URL sont autorisés dans le monitoring.
    Hash, email, username, phone sont refusés explicitement.
    """
    return _detect_type(value.strip())


# Types autorisés dans le monitoring — hash/email/username/phone exclus
MONITORING_ALLOWED_TYPES = {"ip", "domain", "url"}

# Message d'erreur pour les types non compatibles avec le monitoring périodique
_TYPE_REJECTION_MSG = {
    "hash":     "Les hashes ne peuvent pas être surveillés en monitoring périodique. Utilisez une investigation manuelle.",
    "email":    "Les emails ne peuvent pas être surveillés en monitoring périodique. Utilisez une investigation manuelle.",
    "username": "Les usernames ne peuvent pas être surveillés en monitoring périodique. Utilisez une investigation manuelle.",
    "phone":    "Les numéros de téléphone ne peuvent pas être surveillés en monitoring périodique. Utilisez une investigation manuelle.",
}


# ---------------------------------------------------------------------------
# Schémas Pydantic
# ---------------------------------------------------------------------------

class MonitoringTargetInput(BaseModel):
    target_value: str
    check_interval_hours: int = 24


class AddMonitoringRequest(BaseModel):
    targets: List[str]  # une cible par entrée
    check_interval_hours: int = 24


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _risk_level_from_score(score: Optional[float]) -> Optional[str]:
    if score is None:
        return None
    if score >= 75:
        return "CRITICAL"
    if score >= 50:
        return "HIGH"
    if score >= 25:
        return "MEDIUM"
    return "LOW"


def _serialize_target(t: MonitoredTarget, prev_score: Optional[float] = None) -> dict:
    variation = None
    if t.last_score is not None and prev_score is not None:
        variation = round(t.last_score - prev_score, 2)

    return {
        "id": str(t.id),
        "target_value": t.target_value,
        "target_type": t.target_type,
        "target_normalized": t.target_normalized,
        "status": t.status,
        "check_interval_hours": t.check_interval_hours,
        "last_score": t.last_score,
        "last_level": _risk_level_from_score(t.last_score),
        "baseline_score": t.baseline_score,
        "last_checked_at": t.last_checked_at.isoformat() if t.last_checked_at else None,
        "next_check_at": t.next_check_at.isoformat() if t.next_check_at else None,
        "activated_at": t.activated_at.isoformat() if t.activated_at else None,
        "last_investigation_id": str(t.last_investigation_id) if t.last_investigation_id else None,
        "variation": variation,
    }


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@router.post("")
def add_monitored_targets(
    request: AddMonitoringRequest,
    db: Session = Depends(get_db),
):
    """
    Ajoute une liste de cibles au monitoring.
    Valide chaque entrée — rejette les invalides et les doublons.
    """
    if not request.targets:
        raise HTTPException(status_code=400, detail="La liste de cibles est vide.")

    errors = []
    added = []

    for raw_value in request.targets:
        value = raw_value.strip()
        if not value:
            continue

        # Validation du format
        target_type = _validate_target_value(value)
        if not target_type:
            errors.append({
                "target": value,
                "error": "Format invalide — doit être une IP, un domaine ou une URL valide.",
            })
            continue

        # Vérification explicite du type — hash/email/username/phone refusés
        if target_type not in MONITORING_ALLOWED_TYPES:
            errors.append({
                "target": value,
                "error": _TYPE_REJECTION_MSG.get(
                    target_type,
                    f"Type '{target_type}' non compatible avec le monitoring périodique.",
                ),
            })
            continue

        # Normalisation pour détection des doublons
        target_norm = normalize_target(value, target_type)

        # Vérifier si déjà surveillé
        existing = (
            db.query(MonitoredTarget)
            .filter(MonitoredTarget.target_normalized == target_norm)
            .first()
        )
        if existing:
            errors.append({
                "target": value,
                "error": f"Cible déjà surveillée (statut : {existing.status}).",
            })
            continue

        # Récupérer le dernier score disponible
        last_inv = (
            db.query(Investigation)
            .filter(
                Investigation.target_normalized == target_norm,
                Investigation.status == "completed",
                Investigation.risk_score.isnot(None),
            )
            .order_by(Investigation.created_at.desc())
            .first()
        )
        baseline = last_inv.risk_score if last_inv else None

        # Créer la cible surveillée
        mt = MonitoredTarget(
            target_normalized=target_norm,
            target_type=target_type,
            target_value=value,
            status="active",
            check_interval_hours=request.check_interval_hours,
            baseline_score=baseline,
            last_score=baseline,
        )
        db.add(mt)
        db.commit()
        db.refresh(mt)

        # Enregistrer le job APScheduler
        try:
            from backend.services.monitoring_scheduler import get_scheduler
            get_scheduler().add_target(str(mt.id), mt.check_interval_hours)
        except Exception as exc:
            import logging
            logging.getLogger(__name__).warning("[Monitor] Scheduler add_target échoué : %s", exc)

        added.append(_serialize_target(mt))

    return {
        "added": added,
        "errors": errors,
        "total_added": len(added),
        "total_errors": len(errors),
    }


@router.get("")
def list_monitored_targets(db: Session = Depends(get_db)):
    """Liste toutes les cibles surveillées avec leurs métadonnées."""
    targets = db.query(MonitoredTarget).order_by(MonitoredTarget.activated_at.desc()).all()
    total_alerts = db.query(MonitoringAlert).filter(MonitoringAlert.is_read == False).count()

    return {
        "total_monitored": len(targets),
        "total_unread_alerts": total_alerts,
        "targets": [_serialize_target(t) for t in targets],
    }


@router.patch("/{target_id}/pause")
def pause_monitoring(target_id: str, db: Session = Depends(get_db)):
    """Suspend le monitoring d'une cible."""
    mt = _get_target_or_404(db, target_id)
    mt.status = "suspended"
    db.commit()

    try:
        from backend.services.monitoring_scheduler import get_scheduler
        get_scheduler().remove_target(target_id)
    except Exception:
        pass

    return {"id": target_id, "status": "suspended"}


@router.patch("/{target_id}/resume")
def resume_monitoring(target_id: str, db: Session = Depends(get_db)):
    """Réactive le monitoring d'une cible suspendue."""
    mt = _get_target_or_404(db, target_id)
    mt.status = "active"
    db.commit()

    try:
        from backend.services.monitoring_scheduler import get_scheduler
        get_scheduler().add_target(target_id, mt.check_interval_hours)
    except Exception:
        pass

    return {"id": target_id, "status": "active"}


@router.delete("/{target_id}")
def delete_monitored_target(target_id: str, db: Session = Depends(get_db)):
    """Supprime une cible surveillée et ses alertes associées."""
    mt = _get_target_or_404(db, target_id)

    try:
        from backend.services.monitoring_scheduler import get_scheduler
        get_scheduler().remove_target(target_id)
    except Exception:
        pass

    # Les monitoring_alerts sont supprimées en cascade (ON DELETE CASCADE)
    db.delete(mt)
    db.commit()

    return {"id": target_id, "deleted": True}


@router.post("/{target_id}/check-now")
def check_now(
    target_id: str,
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db),
):
    """Déclenche une vérification immédiate pour une cible."""
    mt = _get_target_or_404(db, target_id)

    def _run():
        import asyncio
        asyncio.run(_check_target_async(target_id))

    background_tasks.add_task(_run)
    return {"id": target_id, "message": "Vérification lancée en arrière-plan."}


async def _check_target_async(target_id: str) -> None:
    from backend.services.monitoring_scheduler import check_target
    await check_target(target_id)


@router.get("/alerts")
def get_monitoring_alerts(
    unread_only: bool = False,
    limit: int = 50,
    db: Session = Depends(get_db),
):
    """Retourne les alertes de monitoring triées par date décroissante."""
    query = db.query(MonitoringAlert)
    if unread_only:
        query = query.filter(MonitoringAlert.is_read == False)
    alerts = query.order_by(MonitoringAlert.created_at.desc()).limit(limit).all()

    # Récupérer les target_values pour enrichir la réponse
    target_ids = list({str(a.monitored_target_id) for a in alerts})
    targets_map = {}
    if target_ids:
        targets = db.query(MonitoredTarget).filter(
            MonitoredTarget.id.in_([uuid.UUID(i) for i in target_ids])
        ).all()
        targets_map = {str(t.id): t.target_value for t in targets}

    return [
        {
            "id": str(a.id),
            "monitored_target_id": str(a.monitored_target_id),
            "target_value": targets_map.get(str(a.monitored_target_id)),
            "investigation_id": str(a.investigation_id) if a.investigation_id else None,
            "severity": a.severity,
            "event_type": a.event_type,
            "title": a.title,
            "description": a.description,
            "previous_score": a.previous_score,
            "current_score": a.current_score,
            "previous_level": a.previous_level,
            "current_level": a.current_level,
            "is_read": a.is_read,
            "notified_channels": a.notified_channels,
            "created_at": a.created_at.isoformat() if a.created_at else None,
        }
        for a in alerts
    ]


@router.patch("/alerts/{alert_id}/read")
def mark_alert_read(alert_id: str, db: Session = Depends(get_db)):
    """Marque une alerte comme lue."""
    alert = db.query(MonitoringAlert).filter(
        MonitoringAlert.id == uuid.UUID(alert_id)
    ).first()
    if not alert:
        raise HTTPException(status_code=404, detail="Alerte introuvable.")

    alert.is_read = True
    db.commit()
    return {"id": alert_id, "is_read": True}


# ---------------------------------------------------------------------------
# Helper interne
# ---------------------------------------------------------------------------

def _get_target_or_404(db: Session, target_id: str) -> MonitoredTarget:
    try:
        uid = uuid.UUID(target_id)
    except ValueError:
        raise HTTPException(status_code=400, detail="Format UUID invalide.")

    mt = db.query(MonitoredTarget).filter(MonitoredTarget.id == uid).first()
    if not mt:
        raise HTTPException(status_code=404, detail="Cible surveillée introuvable.")
    return mt
