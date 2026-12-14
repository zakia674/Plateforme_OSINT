"""
backend/services/invitation_service.py

Generation de tokens d'invitation + envoi email.
"""
from __future__ import annotations

import logging
import os
import secrets
import smtplib
from datetime import datetime, timedelta
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText

from sqlalchemy.orm import Session

from backend.models.models import InvitationToken, User, Organization

logger = logging.getLogger(__name__)

PLATFORM_NAME   = "OSINT Platform"
TOKEN_TTL_HOURS = 48

_APP_ENV = os.environ.get("ENV", "development").lower()
IS_DEVELOPMENT = _APP_ENV == "development"


def _get_smtp_config() -> dict:
    user = os.environ.get("SMTP_USER", "")
    return {
        "host":     os.environ.get("SMTP_HOST", "smtp.gmail.com"),
        "port":     int(os.environ.get("SMTP_PORT", "587")),
        "user":     user,
        "password": os.environ.get("SMTP_PASSWORD", ""),
        "from":     os.environ.get("SMTP_FROM", "") or user,
        "url":      os.environ.get("PLATFORM_URL", "http://localhost:5173"),
    }


def _smtp_configured(cfg: dict) -> bool:
    return bool(
        cfg["user"]
        and cfg["user"] not in ("votre.email@gmail.com", "")
        and cfg["password"]
    )


def generate_invitation(db: Session, user: User, org: Organization) -> InvitationToken:
    """Cree un token d'invitation, invalide les anciens non utilises."""
    old = db.query(InvitationToken).filter(
        InvitationToken.user_id == user.id,
        InvitationToken.used_at == None,  # noqa: E711
    ).all()
    for t in old:
        db.delete(t)

    inv = InvitationToken(
        token=secrets.token_urlsafe(48),
        user_id=user.id,
        org_id=org.id,
        expires_at=datetime.utcnow() + timedelta(hours=TOKEN_TTL_HOURS),
    )
    db.add(inv)
    db.flush()
    logger.info("[Invitation] Token cree pour %s (org: %s)", user.email, org.name)
    return inv


def send_invitation_email(
    user: User,
    org: Organization,
    token: str,
    from_demo: bool = False,
) -> bool:
    """
    Envoie l'email d'invitation avec lien d'activation.
    from_demo=True : le message mentionne la demande de demo et confirme la creation.
    """
    cfg = _get_smtp_config()
    activation_link = f"{cfg['url']}/activate?token={token}"

    if not _smtp_configured(cfg):
        if IS_DEVELOPMENT:
            logger.warning("[Invitation][DEV] SMTP non configure - lien:\n%s", activation_link)
        else:
            logger.error("[Invitation][PROD] SMTP non configure pour %s", user.email)
        return False

    subject = f"[{PLATFORM_NAME}] Votre acces a {org.name} est pret"

    if from_demo:
        intro_html = (
            f"Suite a votre demande d'acces, nous avons le plaisir de vous confirmer que "
            f"votre organisation <strong style=\"color:#1d4ed8;\">{org.name}</strong> "
            f"a ete creee sur la plateforme."
        )
        intro_txt = (
            f"Suite a votre demande d'acces, votre organisation {org.name} "
            f"a ete creee sur la plateforme."
        )
    else:
        intro_html = (
            f"Vous avez ete invite(e) a rejoindre l'organisation "
            f"<strong style=\"color:#1d4ed8;\">{org.name}</strong> "
            f"en tant qu'administrateur (ORG_ADMIN)."
        )
        intro_txt = f"Vous avez ete invite(e) a rejoindre {org.name}."

    html = (
        "<!DOCTYPE html><html lang='fr'><head><meta charset='UTF-8'></head>"
        "<body style='margin:0;padding:0;background:#f0f4ff;font-family:system-ui,sans-serif;'>"
        "<table width='100%' cellpadding='0' cellspacing='0' style='background:#f0f4ff;padding:40px 0;'>"
        "<tr><td align='center'>"
        "<table width='520' cellpadding='0' cellspacing='0' "
        "style='background:#fff;border-radius:16px;overflow:hidden;border:1px solid #e2e8f0;'>"
        # Header
        "<tr><td style='background:linear-gradient(135deg,#1d4ed8,#7c3aed);padding:32px;text-align:center;'>"
        "<div style='width:48px;height:48px;background:rgba(255,255,255,0.2);border-radius:12px;"
        "display:inline-flex;align-items:center;justify-content:center;margin-bottom:12px;'>"
        "<span style='font-size:24px;'>&#x1F6E1;</span></div>"
        f"<h1 style='margin:0;color:#fff;font-size:20px;font-weight:700;'>{PLATFORM_NAME}</h1>"
        "<p style='margin:4px 0 0;color:rgba(255,255,255,0.8);font-size:13px;'>Cyber Threat Intelligence</p>"
        "</td></tr>"
        # Body
        "<tr><td style='padding:32px;'>"
        f"<h2 style='margin:0 0 12px;color:#1e293b;font-size:17px;'>Bienvenue sur {PLATFORM_NAME} !</h2>"
        f"<p style='margin:0 0 16px;color:#475569;font-size:14px;line-height:1.6;'>{intro_html}</p>"
        "<p style='margin:0 0 20px;color:#475569;font-size:14px;line-height:1.6;'>"
        "Cliquez sur le bouton ci-dessous pour <strong>definir votre mot de passe</strong> "
        "et acceder a votre espace.</p>"
        "<div style='text-align:center;margin:24px 0;'>"
        f"<a href='{activation_link}' style='display:inline-block;background:#1d4ed8;color:#fff;"
        "text-decoration:none;padding:13px 36px;border-radius:8px;font-size:14px;font-weight:600;'>"
        "Activer mon compte &#x2192;</a>"
        f"<p style='margin:10px 0 0;color:#94a3b8;font-size:11px;'>{activation_link}</p>"
        "</div>"
        f"<p style='margin:0;color:#94a3b8;font-size:12px;text-align:center;'>"
        f"Ce lien expire dans <strong>{TOKEN_TTL_HOURS}h</strong>. "
        "Apres activation, vous pourrez modifier votre mot de passe depuis vos parametres.</p>"
        "</td></tr>"
        # Footer
        "<tr><td style='background:#f8fafc;padding:16px 32px;border-top:1px solid #e2e8f0;'>"
        f"<p style='margin:0;color:#94a3b8;font-size:11px;text-align:center;'>"
        f"{PLATFORM_NAME} &middot; Acces restreint &mdash; ne transferez pas cet email.</p>"
        "</td></tr>"
        "</table></td></tr></table></body></html>"
    )

    text_plain = (
        f"{intro_txt}\n\n"
        f"Activez votre compte : {activation_link}\n\n"
        f"Ce lien expire dans {TOKEN_TTL_HOURS}h.\n"
        f"Apres activation, vous pourrez modifier votre mot de passe depuis vos parametres.\n\n"
        f"-- {PLATFORM_NAME}"
    )

    msg = MIMEMultipart("alternative")
    msg["Subject"] = subject
    msg["From"]    = f"{PLATFORM_NAME} <{cfg['from']}>"
    msg["To"]      = user.email
    msg["Reply-To"] = cfg["from"]
    msg.attach(MIMEText(text_plain, "plain", "utf-8"))
    msg.attach(MIMEText(html, "html", "utf-8"))

    try:
        with smtplib.SMTP(cfg["host"], cfg["port"], timeout=10) as smtp:
            smtp.ehlo()
            smtp.starttls()
            smtp.login(cfg["user"], cfg["password"])
            smtp.sendmail(cfg["from"], [user.email], msg.as_string())
        logger.info("[Invitation] Email envoye a %s", user.email)
        return True
    except Exception as exc:
        logger.error("[Invitation] Echec envoi a %s : %s", user.email, exc)
        if IS_DEVELOPMENT:
            logger.warning("[Invitation][DEV] Lien fallback:\n%s", activation_link)
        return False
