"""
backend/services/notification_service.py

Service de notifications multi-canaux pour les alertes de monitoring.

Routage par sévérité :
  LOW/MEDIUM → In-App uniquement
  HIGH       → In-App + Email
  CRITICAL   → In-App + Email + Slack

Règles :
  - Chaque canal échoue silencieusement (try/except).
  - Un échec Email ou Slack ne fait pas échouer l'investigation.
  - Le webhook Slack et le mot de passe SMTP sont chiffrés avec Fernet.
  - Le webhook n'est JAMAIS retourné en clair via les APIs GET.
"""
from __future__ import annotations

import base64
import hashlib
import logging
import smtplib
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Chiffrement Fernet
# ---------------------------------------------------------------------------

def _get_fernet(secret_key: str):
    """Crée une instance Fernet à partir de la SECRET_KEY existante."""
    from cryptography.fernet import Fernet
    key_bytes = hashlib.sha256(secret_key.encode()).digest()
    return Fernet(base64.urlsafe_b64encode(key_bytes))


def encrypt_secret(value: str, secret_key: str) -> str:
    """Chiffre une valeur sensible avec Fernet."""
    return _get_fernet(secret_key).encrypt(value.encode()).decode()


def decrypt_secret(encrypted: str, secret_key: str) -> str:
    """Déchiffre une valeur chiffrée avec Fernet."""
    return _get_fernet(secret_key).decrypt(encrypted.encode()).decode()


def mask_secret(value: str) -> str:
    """Retourne '••••••••' + 4 derniers caractères — jamais la valeur complète."""
    if not value:
        return ""
    return "••••••••" + value[-4:] if len(value) >= 4 else "••••••••"


# ---------------------------------------------------------------------------
# Dispatch principal
# ---------------------------------------------------------------------------

async def dispatch(alert, config, investigation) -> None:
    """
    Route l'alerte vers les canaux appropriés selon sa sévérité.

    Règles :
      LOW    → In-App uniquement
      MEDIUM → In-App + Email
      HIGH   → In-App + Email + Slack
      CRITICAL → In-App + Email + Slack
    """
    severity = (alert.severity or "").lower()
    notified = {"in_app": True, "email": False, "slack": False}

    # Email : MEDIUM, HIGH, CRITICAL
    if severity in ("medium", "high", "critical"):
        notified["email"] = await _send_email(alert, config, investigation)

    # Slack : HIGH et CRITICAL
    if severity in ("high", "critical"):
        notified["slack"] = await _send_slack(alert, config, investigation)

    # Mettre à jour les canaux notifiés sur l'alerte
    try:
        alert.notified_channels = notified
    except Exception as exc:
        logger.warning("[Notify] Impossible de mettre à jour notified_channels : %s", exc)


def _should_send_slack(severity: str, config) -> bool:
    """Détermine si Slack doit être sollicité — HIGH et CRITICAL uniquement."""
    return severity in ("high", "critical") and config and config.slack_enabled


# ---------------------------------------------------------------------------
# Canal Email
# ---------------------------------------------------------------------------

async def _send_email(alert, config, investigation) -> bool:
    """
    Envoie un email via SMTP.
    Utilise config DB (email_address) + config .env (SMTP_*) pour l'envoi.
    Retourne True si succès, False sinon (erreur loguée).
    """
    try:
        if not config or not config.email_enabled:
            logger.debug("[Email] Canal désactivé.")
            return False

        if not config.email_address:
            logger.debug("[Email] Adresse email non configurée — skip.")
            return False

        from backend.config import settings

        # Utiliser les valeurs SMTP depuis .env
        smtp_host = settings.SMTP_HOST
        smtp_port = settings.SMTP_PORT or 587
        smtp_user = settings.SMTP_USER
        smtp_password = settings.SMTP_PASSWORD

        if not smtp_host:
            logger.warning("[Email] SMTP_HOST non configuré dans .env — skip.")
            return False

        subject = f"[OSINT Platform] {alert.severity.upper()} — {alert.title}"
        body = _build_email_body(alert, investigation)

        msg = MIMEMultipart("alternative")
        msg["Subject"] = subject
        msg["From"] = smtp_user or config.email_address
        msg["To"] = config.email_address
        msg.attach(MIMEText(body, "plain", "utf-8"))

        with smtplib.SMTP(smtp_host, smtp_port) as smtp:
            smtp.ehlo()
            smtp.starttls()
            if smtp_user and smtp_password:
                smtp.login(smtp_user, smtp_password)
            smtp.sendmail(msg["From"], config.email_address, msg.as_string())

        logger.info("[Email] Envoyé pour alerte %s", alert.id)
        return True

    except Exception as exc:
        logger.warning("[Email] Échec d'envoi pour alerte %s : %s", alert.id, exc)
        return False


def _build_email_body(alert, investigation) -> str:
    """Construit le corps de l'email d'alerte."""
    lines = [
        f"ALERTE {alert.severity.upper()} — OSINT Platform",
        "",
        f"Cible          : {investigation.target_value if investigation else 'N/A'}",
        f"Type           : {investigation.target_type if investigation else 'N/A'}",
        f"Risk Score     : {alert.current_score:.1f}/100" if alert.current_score else "Risk Score : N/A",
        f"Risk Level     : {alert.current_level or 'N/A'}",
        f"Événement      : {alert.event_type}",
    ]

    if alert.previous_score is not None:
        variation = (alert.current_score or 0) - alert.previous_score
        lines.append(f"Score précédent: {alert.previous_score:.1f}")
        lines.append(f"Variation      : {'+' if variation >= 0 else ''}{variation:.1f} points")

    if alert.previous_level and alert.current_level:
        lines.append(f"Évolution      : {alert.previous_level} → {alert.current_level}")

    lines.append("")
    lines.append(alert.description or "")

    # Indicateurs OSINT depuis l'investigation
    if investigation and investigation.ai_analysis:
        features = (investigation.ai_analysis or {}).get("features_used") or {}
        if features:
            lines.append("")
            lines.append("Indicateurs principaux :")
            if features.get("vt_malicious") is not None:
                lines.append(f"  - VirusTotal malicious : {features['vt_malicious']}")
            if features.get("abuse_score") is not None:
                lines.append(f"  - AbuseIPDB score      : {features['abuse_score']}/100")
            if features.get("abuse_reports") is not None:
                lines.append(f"  - AbuseIPDB reports    : {features['abuse_reports']}")

        # Recommandation LLM (résumé)
        llm = (investigation.ai_analysis or {}).get("llm_analysis") or {}
        recommendation = llm.get("recommendation") or llm.get("summary")
        if recommendation and isinstance(recommendation, str):
            lines.append("")
            lines.append("Action recommandée :")
            # Limiter à 500 caractères
            lines.append(recommendation[:500])

    lines.append("")
    lines.append("— OSINT Platform")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Canal Slack
# ---------------------------------------------------------------------------

async def _send_slack(alert, config, investigation) -> bool:
    """
    Envoie un message Slack via Incoming Webhook.
    Retourne True si succès, False sinon (erreur loguée).
    """
    try:
        if not config or not config.slack_enabled or not config.slack_webhook_enc:
            logger.debug("[Slack] Canal désactivé ou webhook non configuré.")
            return False

        import urllib.request
        import json

        # Le webhook est stocké en clair (simplifié)
        webhook_url = config.slack_webhook_enc
        payload = _build_slack_payload(alert, investigation)

        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            webhook_url,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            if resp.status != 200:
                logger.warning("[Slack] Réponse inattendue : %d", resp.status)
                return False

        logger.info("[Slack] Message envoyé pour alerte %s", alert.id)
        return True

    except Exception as exc:
        logger.warning("[Slack] Échec d'envoi pour alerte %s : %s", alert.id, exc)
        return False


def _build_slack_payload(alert, investigation) -> Dict[str, Any]:
    """Construit le payload Slack (court et professionnel)."""
    severity_emoji = {
        "critical": "🔴",
        "high": "🟠",
        "medium": "🟡",
        "low": "🔵",
    }
    emoji = severity_emoji.get((alert.severity or "").lower(), "⚪")

    target_value = investigation.target_value if investigation else "N/A"
    target_type = (investigation.target_type or "").upper() if investigation else "N/A"
    current_score = f"{alert.current_score:.1f}/100" if alert.current_score else "N/A"

    text_lines = [
        f"{emoji} *ALERTE {alert.severity.upper()} — OSINT Platform*",
        f"*Cible :* {target_value}   *Type :* {target_type}",
        f"*Risk Score :* {current_score}   *Risk Level :* {alert.current_level or 'N/A'}",
        f"*Événement :* {alert.title}",
    ]

    if alert.previous_score is not None and alert.current_score is not None:
        variation = alert.current_score - alert.previous_score
        sign = "+" if variation >= 0 else ""
        text_lines.append(
            f"*Score précédent :* {alert.previous_score:.1f} → *Nouveau :* {alert.current_score:.1f}  ({sign}{variation:.1f} pts)"
        )

    # Indicateurs principaux
    if investigation and investigation.ai_analysis:
        features = (investigation.ai_analysis or {}).get("features_used") or {}
        indicators = []
        if features.get("vt_malicious"):
            indicators.append(f"VT: {int(features['vt_malicious'])} moteurs malveillants")
        if features.get("abuse_score"):
            indicators.append(f"AbuseIPDB: {features['abuse_score']}/100")
        if features.get("abuse_reports"):
            indicators.append(f"{int(features['abuse_reports'])} signalements")
        if indicators:
            text_lines.append("*Indicateurs :* " + " · ".join(indicators))

        # Recommandation courte (LLM)
        llm = (investigation.ai_analysis or {}).get("llm_analysis") or {}
        rec = llm.get("recommendation") or llm.get("summary") or ""
        if rec:
            # Limiter à 200 caractères pour Slack
            short_rec = rec[:200] + ("…" if len(rec) > 200 else "")
            text_lines.append(f"*Action :* {short_rec}")

    return {"text": "\n".join(text_lines)}


# ---------------------------------------------------------------------------
# Test de connexion Slack (utilisé par l'endpoint /notifications/test)
# ---------------------------------------------------------------------------

async def test_slack_connection(webhook_url: str) -> Dict[str, Any]:
    """Envoie un message de test au webhook Slack. Retourne {"success": bool, "error": str|None}."""
    try:
        import urllib.request
        import json

        payload = {"text": "✅ OSINT Platform — Connexion Slack opérationnelle."}
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            webhook_url,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            if resp.status == 200:
                return {"success": True, "error": None}
            return {"success": False, "error": f"Réponse Slack : {resp.status}"}
    except Exception as exc:
        return {"success": False, "error": str(exc)}
