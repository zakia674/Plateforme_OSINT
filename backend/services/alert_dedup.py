"""
backend/services/alert_dedup.py

Logique de déduplication des alertes de monitoring.
Empêche l'émission répétée d'une alerte identique dans une fenêtre de cooldown.

Règle : fail open — si la requête DB échoue, on émet l'alerte plutôt que de la manquer.
"""
from __future__ import annotations

import logging
from datetime import datetime, timedelta

from sqlalchemy.orm import Session

logger = logging.getLogger(__name__)


def should_emit(
    db: Session,
    monitored_target_id: str,
    event_type: str,
    cooldown_hours: int = 24,
) -> bool:
    """
    Retourne True si l'événement doit être émis (pas de doublon dans la fenêtre cooldown).

    Args:
        db:                  session SQLAlchemy
        monitored_target_id: UUID de la MonitoredTarget concernée
        event_type:          type d'événement ('score_increase', 'level_transition', 'new_ioc')
        cooldown_hours:      fenêtre de déduplication en heures (défaut 24h)

    Returns:
        True  → émettre l'alerte
        False → doublon détecté, ignorer
    """
    try:
        from backend.models.models import MonitoringAlert
        import uuid

        cutoff = datetime.utcnow() - timedelta(hours=cooldown_hours)

        existing = (
            db.query(MonitoringAlert)
            .filter(
                MonitoringAlert.monitored_target_id == uuid.UUID(str(monitored_target_id)),
                MonitoringAlert.event_type == event_type,
                MonitoringAlert.created_at >= cutoff,
            )
            .first()
        )

        if existing:
            logger.debug(
                "[AlertDedup] Suppression doublon : target=%s event=%s (dernière=%s)",
                monitored_target_id,
                event_type,
                existing.created_at.isoformat(),
            )
            return False

        return True

    except Exception as exc:
        # Fail open : mieux vaut une alerte dupliquée qu'une alerte manquée
        logger.error(
            "[AlertDedup] Erreur lors de la vérification de doublon (fail open) : %s", exc
        )
        return True
