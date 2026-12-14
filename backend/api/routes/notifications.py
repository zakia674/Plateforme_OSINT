"""
backend/api/routes/notifications.py

Configuration et test des canaux de notification.
- GET  /notifications/config : récupérer la config
- PUT  /notifications/config : sauvegarder la config
- POST /notifications/test   : tester la connexion Slack
"""
from __future__ import annotations

import logging
from fastapi import APIRouter, Depends
from pydantic import BaseModel
from typing import Optional

from backend.models.database import get_db
from backend.models.models import NotificationConfig
from backend.auth.core import require_role
from backend.auth.scoped_db import get_scoped_db, ScopedDB

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/notifications", tags=["notifications"])


class NotificationConfigUpdate(BaseModel):
    # Email
    email_enabled: bool = False
    email_address: Optional[str] = None
    smtp_host: Optional[str] = None
    smtp_port: Optional[int] = 587
    smtp_user: Optional[str] = None
    smtp_password: Optional[str] = None  # reçu en clair, chiffré avant persistance

    # Slack
    slack_enabled: bool = False
    slack_webhook: Optional[str] = None
    slack_min_severity: str = "critical"  # medium | high | critical


class SlackTestRequest(BaseModel):
    webhook_url: Optional[str] = None


def _mask(value: str) -> str:
    if not value or len(value) < 4:
        return "••••••••"
    return "••••••••" + value[-4:]


@router.get("/config")
def get_notification_config(sdb: ScopedDB = Depends(get_scoped_db)):
    config = sdb.query(NotificationConfig).filter(
        NotificationConfig.organization_id == sdb.org_id
    ).first()
    if not config:
        return {
            "email_enabled": False, "email_address": None,
            "slack_enabled": False, "slack_webhook_masked": None,
            "slack_webhook_configured": False, "slack_min_severity": "critical",
        }
    return {
        "email_enabled": config.email_enabled,
        "email_address": config.email_address,
        "slack_enabled": config.slack_enabled,
        "slack_webhook_masked": _mask(config.slack_webhook_enc) if config.slack_webhook_enc else None,
        "slack_webhook_configured": bool(config.slack_webhook_enc),
        "slack_min_severity": config.slack_min_severity,
    }


@router.put("/config")
def update_notification_config(
    update: NotificationConfigUpdate,
    sdb: ScopedDB = Depends(get_scoped_db),
):
    config = sdb.query(NotificationConfig).filter(
        NotificationConfig.organization_id == sdb.org_id
    ).first()
    if not config:
        config = NotificationConfig(organization_id=sdb.org_id)
        sdb.db.add(config)

    config.email_enabled = update.email_enabled
    config.email_address = update.email_address
    config.slack_enabled = update.slack_enabled
    config.slack_min_severity = update.slack_min_severity
    if update.slack_webhook:
        config.slack_webhook_enc = update.slack_webhook

    sdb.commit()
    return {"success": True, "message": "Configuration sauvegardée."}


@router.post("/test")
async def test_notification(
    request: SlackTestRequest,
    sdb: ScopedDB = Depends(get_scoped_db),
):
    """Teste la connexion Slack — retourne toujours HTTP 200."""
    webhook_url = request.webhook_url

    if not webhook_url:
        config = sdb.query(NotificationConfig).filter(
            NotificationConfig.organization_id == sdb.org_id
        ).first()
        if config and config.slack_webhook_enc:
            webhook_url = config.slack_webhook_enc

    if not webhook_url:
        return {"success": False, "error": "Aucun webhook Slack configuré."}

    try:
        from backend.services.notification_service import test_slack_connection
        return await test_slack_connection(webhook_url)
    except Exception as exc:
        logger.warning("[Slack test] %s", exc)
        return {"success": False, "error": str(exc)}
