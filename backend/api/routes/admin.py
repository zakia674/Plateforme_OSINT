"""
backend/api/routes/admin.py

Endpoints réservés au SUPERADMIN.
  GET  /admin/organizations                        — liste toutes les orgs
  POST /admin/organizations                        — crée une org + invite l'ORG_ADMIN par email
  POST /admin/organizations/{id}/resend-invite     — renvoie l'invitation
  GET  /admin/organizations/{id}/users             — liste les utilisateurs d'une org
  POST /admin/organizations/{id}/users             — crée un utilisateur dans une org
  PATCH /admin/organizations/{id}                  — suspend/réactive une org
  PATCH /admin/users/{user_id}                     — suspend/réactive un utilisateur
"""
from __future__ import annotations

import logging
from datetime import datetime, timedelta
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy.orm import Session

from backend.auth.core import hash_password, require_role
from backend.models.database import get_db
from backend.models.models import Organization, User, NotificationConfig, InvitationToken
from backend.services.invitation_service import (
    generate_invitation, send_invitation_email, IS_DEVELOPMENT,
)

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/admin", tags=["admin"])

# ── Throttle resend-invite : 1 renvoi par minute par org (en mémoire) ────────
_resend_last: dict[str, datetime] = {}
_RESEND_COOLDOWN = timedelta(seconds=60)

# ── Schémas ──────────────────────────────────────────────────────────────────

class CreateOrgRequest(BaseModel):
    org_name: str
    admin_email: str
    admin_full_name: Optional[str] = None   # plus de mot de passe ici


class CreateUserRequest(BaseModel):
    email: str
    password: str
    full_name: Optional[str] = None
    role: str = "VIEWER"


class UpdateOrgRequest(BaseModel):
    is_active: bool


class UpdateUserRequest(BaseModel):
    is_active: bool


# ── Helpers ───────────────────────────────────────────────────────────────────

def _admin_status(admin: User | None, db: Session) -> str:
    """Retourne le statut d'activation de l'ORG_ADMIN."""
    if admin is None:
        return "aucun"
    if admin.is_active:
        return "actif"
    # Vérifier s'il a un token en attente
    pending = db.query(InvitationToken).filter(
        InvitationToken.user_id == admin.id,
        InvitationToken.used_at == None,  # noqa: E711
        InvitationToken.expires_at > datetime.utcnow(),
    ).first()
    return "en_attente" if pending else "invitation_expirée"


# ── Routes ───────────────────────────────────────────────────────────────────

@router.get("/organizations")
def list_organizations(
    _: User = Depends(require_role("SUPERADMIN")),
    db: Session = Depends(get_db),
):
    orgs = db.query(Organization).order_by(Organization.created_at.desc()).all()
    result = []
    for org in orgs:
        users = db.query(User).filter(User.organization_id == org.id).all()
        admin = next((u for u in users if u.role == "ORG_ADMIN"), None)
        result.append({
            "id":           str(org.id),
            "name":         org.name,
            "slug":         org.slug,
            "is_active":    org.is_active,
            "created_at":   org.created_at.isoformat(),
            "user_count":   len(users),
            "admin_email":  admin.email if admin else None,
            "admin_id":     str(admin.id) if admin else None,
            "admin_status": _admin_status(admin, db),
        })
    return result


@router.post("/organizations", status_code=201)
def create_organization(
    req: CreateOrgRequest,
    _: User = Depends(require_role("SUPERADMIN")),
    db: Session = Depends(get_db),
):
    """
    Crée une org + un ORG_ADMIN pending, puis envoie l'invitation par email.
    Pas de mot de passe saisi par le SUPERADMIN — l'admin le définit lui-même via le lien.
    """
    if db.query(Organization).filter(Organization.name == req.org_name).first():
        raise HTTPException(status_code=400, detail="Une organisation avec ce nom existe déjà.")

    email = req.admin_email.lower().strip()

    # Cas : email déjà utilisé par un compte pending → proposer resend
    existing = db.query(User).filter(User.email == email).first()
    if existing:
        if not existing.is_active:
            raise HTTPException(
                status_code=409,
                detail={
                    "code": "PENDING_USER",
                    "message": (
                        f"Un compte en attente d'activation existe déjà pour {email}. "
                        "Voulez-vous renvoyer l'invitation ?"
                    ),
                    "user_id": str(existing.id),
                },
            )
        raise HTTPException(status_code=400, detail="Cet email est déjà utilisé par un compte actif.")

    # Créer l'organisation
    slug = req.org_name.lower().replace(" ", "-").replace("_", "-")[:50]
    org = Organization(name=req.org_name, slug=slug)
    db.add(org)
    db.flush()

    # Créer l'ORG_ADMIN en statut pending (is_active=False, pas de mot de passe)
    admin = User(
        email=email,
        hashed_password="",        # sera défini à l'activation
        full_name=req.admin_full_name,
        role="ORG_ADMIN",
        organization_id=org.id,
        is_active=False,           # pending jusqu'à activation
    )
    db.add(admin)
    db.flush()

    # Config notification vide
    notif = NotificationConfig(organization_id=org.id)
    db.add(notif)

    # Générer le token d'invitation
    inv = generate_invitation(db, admin, org)
    db.commit()

    # Envoyer l'email (non bloquant si SMTP non configuré)
    email_sent = send_invitation_email(admin, org, inv.token, from_demo=True)

    logger.info(
        "[Admin] Org créée : %s | ORG_ADMIN : %s | email_sent=%s",
        org.name, admin.email, email_sent,
    )

    return {
        "organization": {"id": str(org.id), "name": org.name, "slug": org.slug},
        "admin": {"id": str(admin.id), "email": admin.email, "status": "pending"},
        "invitation_sent": email_sent,
        # Token exposé uniquement en mode development (ENV=development dans .env)
        **({"activation_token": inv.token} if IS_DEVELOPMENT else {}),
    }


@router.post("/organizations/{org_id}/resend-invite", status_code=200)
def resend_invitation(
    org_id: str,
    _: User = Depends(require_role("SUPERADMIN")),
    db: Session = Depends(get_db),
):
    """Régénère et renvoie l'invitation. Limité à 1 renvoi par minute par organisation."""
    # ── Throttle check ────────────────────────────────────────────────────────
    now = datetime.utcnow()
    last = _resend_last.get(org_id)
    if last and (now - last) < _RESEND_COOLDOWN:
        remaining = int((_RESEND_COOLDOWN - (now - last)).total_seconds())
        raise HTTPException(
            status_code=429,
            detail=f"Trop de renvois. Réessayez dans {remaining} seconde(s).",
        )

    org = db.query(Organization).filter(Organization.id == org_id).first()
    if not org:
        raise HTTPException(status_code=404, detail="Organisation introuvable.")

    admin = db.query(User).filter(
        User.organization_id == org_id,
        User.role == "ORG_ADMIN",
    ).first()
    if not admin:
        raise HTTPException(status_code=404, detail="Aucun ORG_ADMIN pour cette organisation.")
    if admin.is_active:
        raise HTTPException(status_code=400, detail="Le compte est déjà actif.")

    inv = generate_invitation(db, admin, org)
    db.commit()

    _resend_last[org_id] = now  # enregistrer après succès DB

    email_sent = send_invitation_email(admin, org, inv.token)
    logger.info("[Admin] Invitation renvoyée à %s (email_sent=%s)", admin.email, email_sent)

    response: dict = {"email": admin.email, "invitation_sent": email_sent}
    if IS_DEVELOPMENT:
        response["activation_token"] = inv.token
    return response


@router.get("/organizations/{org_id}/users")
def list_org_users(
    org_id: str,
    _: User = Depends(require_role("SUPERADMIN")),
    db: Session = Depends(get_db),
):
    org = db.query(Organization).filter(Organization.id == org_id).first()
    if not org:
        raise HTTPException(status_code=404, detail="Organisation introuvable.")
    users = db.query(User).filter(User.organization_id == org_id).all()
    return [
        {
            "id":            str(u.id),
            "email":         u.email,
            "full_name":     u.full_name,
            "role":          u.role,
            "is_active":     u.is_active,
            "created_at":    u.created_at.isoformat(),
            "last_login_at": u.last_login_at.isoformat() if u.last_login_at else None,
        }
        for u in users
    ]


@router.post("/organizations/{org_id}/users", status_code=201)
def create_org_user(
    org_id: str,
    req: CreateUserRequest,
    _: User = Depends(require_role("SUPERADMIN")),
    db: Session = Depends(get_db),
):
    org = db.query(Organization).filter(Organization.id == org_id).first()
    if not org:
        raise HTTPException(status_code=404, detail="Organisation introuvable.")
    if req.role not in ("VIEWER", "ANALYST", "ORG_ADMIN"):
        raise HTTPException(status_code=400, detail="Rôle invalide.")
    if db.query(User).filter(User.email == req.email.lower()).first():
        raise HTTPException(status_code=400, detail="Email déjà utilisé.")
    if len(req.password) < 8:
        raise HTTPException(status_code=400, detail="Mot de passe trop court (min 8 chars).")

    user = User(
        email=req.email.lower().strip(),
        hashed_password=hash_password(req.password),
        full_name=req.full_name,
        role=req.role,
        organization_id=org.id,
    )
    db.add(user)
    db.commit()
    return {"id": str(user.id), "email": user.email, "role": user.role}


@router.patch("/organizations/{org_id}")
def update_organization(
    org_id: str,
    req: UpdateOrgRequest,
    _: User = Depends(require_role("SUPERADMIN")),
    db: Session = Depends(get_db),
):
    org = db.query(Organization).filter(Organization.id == org_id).first()
    if not org:
        raise HTTPException(status_code=404, detail="Organisation introuvable.")
    org.is_active = req.is_active
    db.commit()
    return {"id": str(org.id), "is_active": org.is_active}


@router.patch("/users/{user_id}")
def update_user(
    user_id: str,
    req: UpdateUserRequest,
    _: User = Depends(require_role("SUPERADMIN")),
    db: Session = Depends(get_db),
):
    user = db.query(User).filter(User.id == user_id).first()
    if not user:
        raise HTTPException(status_code=404, detail="Utilisateur introuvable.")
    user.is_active = req.is_active
    db.commit()
    return {"id": str(user.id), "is_active": user.is_active}
