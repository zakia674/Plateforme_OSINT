"""
backend/services/email_service.py

Service d'envoi d'emails transactionnels.
Utilise Gmail SMTP ou tout SMTP TLS configure dans .env.
"""
from __future__ import annotations

import logging
import os
import smtplib
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText

logger = logging.getLogger(__name__)

PLATFORM_NAME = "OSINT Platform"


def _get_smtp_config() -> dict:
    """Lit la config SMTP depuis os.environ à chaque appel (compatible uvicorn + dotenv)."""
    return {
        "host":     os.environ.get("SMTP_HOST", "smtp.gmail.com"),
        "port":     int(os.environ.get("SMTP_PORT", "587")),
        "user":     os.environ.get("SMTP_USER", ""),
        "password": os.environ.get("SMTP_PASSWORD", ""),
        "from":     os.environ.get("SMTP_FROM", "") or os.environ.get("SMTP_USER", ""),
    }


def _smtp_configured() -> bool:
    cfg = _get_smtp_config()
    return bool(
        cfg["user"]
        and cfg["user"] not in ("votre.email@gmail.com", "")
        and cfg["password"]
    )


def _send(to: str, subject: str, html: str, text_plain: str) -> bool:
    """Envoie un email via SMTP TLS. Retourne True si succes, False sinon."""
    if not _smtp_configured():
        logger.warning(
            "[Email] SMTP non configure — email non envoye a %s. "
            "Verifiez SMTP_USER et SMTP_PASSWORD dans .env.",
            to,
        )
        return False

    cfg = _get_smtp_config()

    msg = MIMEMultipart("alternative")
    msg["Subject"] = subject
    msg["From"]    = f"{PLATFORM_NAME} <{cfg['from']}>"
    msg["To"]      = to
    msg["Reply-To"] = cfg['from']
    msg["X-Mailer"] = "OSINT-Platform/1.0"
    msg.attach(MIMEText(text_plain, "plain", "utf-8"))
    msg.attach(MIMEText(html, "html", "utf-8"))

    try:
        with smtplib.SMTP(cfg["host"], cfg["port"], timeout=15) as smtp:
            smtp.ehlo()
            smtp.starttls()
            smtp.login(cfg["user"], cfg["password"])
            smtp.sendmail(cfg["from"], [to], msg.as_string())
        logger.info("[Email] Envoye a %s — sujet : %s", to, subject)
        return True
    except smtplib.SMTPAuthenticationError:
        logger.error(
            "[Email] Authentification SMTP echouee pour %s. "
            "Verifiez SMTP_USER et SMTP_PASSWORD (mot de passe application Gmail requis).",
            cfg["user"],
        )
    except smtplib.SMTPException as exc:
        logger.error("[Email] Erreur SMTP lors de l'envoi a %s : %s", to, exc)
    except Exception as exc:
        logger.error("[Email] Erreur inattendue lors de l'envoi a %s : %s", to, exc)
    return False


def send_demo_confirmation(name: str, company: str, to_email: str) -> bool:
    """Email de confirmation apres soumission d'une demande de demo."""
    subject = f"Confirmation de votre demande — {PLATFORM_NAME}"

    url = os.environ.get("PLATFORM_URL", "http://localhost:5173")

    html_body = (
        "<!DOCTYPE html>"
        '<html lang="fr"><head><meta charset="UTF-8"></head>'
        '<body style="margin:0;padding:0;background:#f0f4ff;font-family:system-ui,sans-serif;">'
        '<table width="100%" cellpadding="0" cellspacing="0" style="background:#f0f4ff;padding:40px 0;">'
        "<tr><td align=\"center\">"
        '<table width="520" cellpadding="0" cellspacing="0"'
        ' style="background:#fff;border-radius:16px;overflow:hidden;border:1px solid #e2e8f0;">'

        # Header gradient
        "<tr><td style=\"background:linear-gradient(135deg,#1d4ed8,#7c3aed);padding:32px;text-align:center;\">"
        "<div style=\"width:48px;height:48px;background:rgba(255,255,255,0.2);border-radius:12px;"
        "display:inline-flex;align-items:center;justify-content:center;margin-bottom:12px;\">"
        "<span style=\"font-size:24px;\">&#x1F6E1;&#xFE0F;</span></div>"
        f"<h1 style=\"margin:0;color:#fff;font-size:20px;font-weight:700;\">{PLATFORM_NAME}</h1>"
        "<p style=\"margin:4px 0 0;color:rgba(255,255,255,0.8);font-size:13px;\">Cyber Threat Intelligence</p>"
        "</td></tr>"

        # Body
        "<tr><td style=\"padding:32px 36px;\">"
        f"<h2 style=\"margin:0 0 12px;color:#1e293b;font-size:17px;\">Bonjour {name},</h2>"
        "<p style=\"margin:0 0 16px;color:#475569;font-size:14px;line-height:1.7;\">"
        "Nous avons bien recu votre demande de demonstration pour "
        f"<strong style=\"color:#1d4ed8;\">{company}</strong>.</p>"

        # Bloc 48h mis en avant
        "<div style=\"background:#eff6ff;border-left:4px solid #1d4ed8;border-radius:0 8px 8px 0;"
        "padding:14px 18px;margin-bottom:24px;\">"
        "<p style=\"margin:0;color:#1e40af;font-size:14px;font-weight:600;\">"
        "&#x23F1; Vous recevrez une reponse dans les <u>48 heures</u>.</p>"
        "</div>"

        "<p style=\"margin:0 0 20px;color:#475569;font-size:14px;line-height:1.7;\">"
        "En attendant, vous pouvez decouvrir la plateforme :</p>"

        # CTA bouton + URL visible
        "<div style=\"text-align:center;margin-bottom:28px;\">"
        f"<a href=\"{url}\" style=\"display:inline-block;background:#1d4ed8;color:#fff;"
        "text-decoration:none;padding:13px 36px;border-radius:8px;font-size:14px;font-weight:600;\">"
        "Visiter OSINT Platform &#x2192;</a>"
        f"<p style=\"margin:10px 0 0;color:#94a3b8;font-size:11px;\">{url}</p>"
        "</div>"

        "<p style=\"margin:0;color:#94a3b8;font-size:12px;line-height:1.6;\">"
        "Des questions urgentes ? Repondez directement a cet email.<br>"
        "Si vous n'etes pas a l'origine de cette demande, ignorez simplement ce message.</p>"
        "</td></tr>"

        # Footer
        "<tr><td style=\"background:#f8fafc;padding:16px 32px;border-top:1px solid #e2e8f0;text-align:center;\">"
        f"<p style=\"margin:0;color:#94a3b8;font-size:11px;\">{PLATFORM_NAME} &middot; Cyber Risk Intelligence</p>"
        "</td></tr>"

        "</table></td></tr></table></body></html>"
    )

    text_plain = (
        f"Bonjour {name},\n\n"
        f"Nous avons bien recu votre demande de demonstration pour {company}.\n\n"
        f"Vous recevrez une reponse dans les 48 heures.\n\n"
        f"En attendant, visitez la plateforme : {url}\n\n"
        f"— {PLATFORM_NAME}"
    )

    return _send(to_email, subject, html_body, text_plain)
