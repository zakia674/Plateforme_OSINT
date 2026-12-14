"""
backend/api/routes/org_users.py

Gestion des utilisateurs par un ORG_ADMIN au sein de sa propre organisation.
  GET  /org/users         — liste les utilisateurs de l'org courante
  POST /org/users         — crée un ANALYST ou VIEWER + envoie invitation email
  PATCH /org/users/{id}   — active/désactive un utilisateur de l'org courante
"""
from __future__ import annotations

import logging
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy.orm import Session

from backend.auth.core import get_current_user, require_role
from backend.models.database import get_db
from backend.models.models import User, Organization
from backend.services.invitation_service import generate_invitation, send_invitation_email, IS_DEVELOPMENT

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/org", tags=["org"])


class CreateUserRequest(BaseModel):
    email: str
    full_name: Optional[str] = None
    role: str = "VIEWER"   # VIEWER | ANALYST uniquement


class UpdateUserRequest(BaseModel):
    is_active: bool


@router.get("/users")
def list_users(
    current: User = Depends(require_role("ORG_ADMIN")),
    db: Session = Depends(get_db),
):
    users = db.query(User).filter(User.organization_id == current.organization_id).all()
    return [
        {
            "id":        str(u.id),
            "email":     u.email,
            "full_name": u.full_name,
            "role":      u.role,
            "is_active": u.is_active,
            "created_at": u.created_at.isoformat(),
            "last_login_at": u.last_login_at.isoformat() if u.last_login_at else None,
        }
        for u in users
    ]


@router.post("/users", status_code=201)
def create_user(
    req: CreateUserRequest,
    current: User = Depends(require_role("ORG_ADMIN")),
    db: Session = Depends(get_db),
):
    """
    Crée un ANALYST ou VIEWER dans l'org, en statut pending.
    Envoie un email d'invitation au nouveau membre pour qu'il définisse son mot de passe.
    """
    if req.role not in ("VIEWER", "ANALYST"):
        raise HTTPException(status_code=400, detail="Rôle invalide. Valeurs : VIEWER | ANALYST")

    email = req.email.lower().strip()
    existing = db.query(User).filter(User.email == email).first()
    if existing:
        if not existing.is_active:
            raise HTTPException(status_code=409, detail=f"Un compte en attente existe déjà pour {email}.")
        raise HTTPException(status_code=400, detail="Email déjà utilisé.")

    org = db.query(Organization).filter(Organization.id == current.organization_id).first()
    if not org:
        raise HTTPException(status_code=404, detail="Organisation introuvable.")

    user = User(
        email=email,
        hashed_password="",       # défini à l'activation
        full_name=req.full_name,
        role=req.role,
        organization_id=current.organization_id,
        is_active=False,          # pending jusqu'à activation
    )
    db.add(user)
    db.flush()

    inv = generate_invitation(db, user, org)
    db.commit()

    email_sent = send_invitation_email(user, org, inv.token, from_demo=False)
    logger.info("[OrgUsers] Invitation envoyée à %s (role=%s, sent=%s)", email, req.role, email_sent)

    resp = {"id": str(user.id), "email": user.email, "role": user.role, "invitation_sent": email_sent}
    if IS_DEVELOPMENT:
        resp["activation_token"] = inv.token
    return resp


@router.patch("/users/{user_id}")
def update_user(
    user_id: str,
    req: UpdateUserRequest,
    current: User = Depends(require_role("ORG_ADMIN")),
    db: Session = Depends(get_db),
):
    user = db.query(User).filter(
        User.id == user_id,
        User.organization_id == current.organization_id,
    ).first()
    if not user:
        raise HTTPException(status_code=404, detail="Utilisateur introuvable.")
    if user.id == current.id:
        raise HTTPException(status_code=400, detail="Vous ne pouvez pas vous désactiver vous-même.")
    user.is_active = req.is_active
    db.commit()
    return {"id": str(user.id), "is_active": user.is_active}
