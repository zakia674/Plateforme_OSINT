"""
backend/api/routes/auth.py

Endpoints d'authentification.
  POST /auth/login           — retourne un JWT
  GET  /auth/me              — profil de l'utilisateur courant
  POST /auth/change-password
  GET  /auth/activate        — vérifie un token d'invitation
  POST /auth/activate        — active le compte (définit le mot de passe)
"""
from __future__ import annotations

import logging
import re
from datetime import datetime

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel
from sqlalchemy.orm import Session

from backend.auth.core import (
    create_access_token, hash_password, verify_password,
    get_current_user,
)
from backend.models.database import get_db
from backend.models.models import User, Organization, InvitationToken

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/auth", tags=["auth"])

# ── Password complexity ───────────────────────────────────────────────────────
_PWD_RE = re.compile(r'^(?=.*[A-Za-z])(?=.*\d).{8,}$')

def _check_password(pwd: str):
    if not _PWD_RE.match(pwd):
        raise HTTPException(
            status_code=400,
            detail="Le mot de passe doit comporter au moins 8 caractères, une lettre et un chiffre.",
        )

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/auth", tags=["auth"])


class LoginRequest(BaseModel):
    email: str
    password: str


class ChangePasswordRequest(BaseModel):
    current_password: str
    new_password: str


@router.post("/login")
def login(req: LoginRequest, db: Session = Depends(get_db)):
    """Authentifie un utilisateur et retourne un JWT."""
    user = db.query(User).filter(User.email == req.email.lower().strip()).first()
    if not user or not verify_password(req.password, user.hashed_password):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Email ou mot de passe incorrect.",
        )
    if not user.is_active:
        raise HTTPException(status_code=403, detail="Compte en attente d'activation. Vérifiez votre email.")

    user.last_login_at = datetime.utcnow()
    db.commit()

    token = create_access_token(
        user_id=str(user.id),
        role=user.role,
        organization_id=user.organization_id,
    )

    org_name = None
    if user.organization_id:
        org = db.query(Organization).filter(Organization.id == user.organization_id).first()
        org_name = org.name if org else None

    return {
        "access_token": token,
        "token_type": "bearer",
        "user": {
            "id":              str(user.id),
            "email":           user.email,
            "full_name":       user.full_name,
            "role":            user.role,
            "organization_id": str(user.organization_id) if user.organization_id else None,
            "organization_name": org_name,
        },
    }


@router.get("/me")
def get_me(user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    """Retourne le profil de l'utilisateur authentifié."""
    org_name = None
    if user.organization_id:
        org = db.query(Organization).filter(Organization.id == user.organization_id).first()
        org_name = org.name if org else None

    return {
        "id":              str(user.id),
        "email":           user.email,
        "full_name":       user.full_name,
        "role":            user.role,
        "organization_id": str(user.organization_id) if user.organization_id else None,
        "organization_name": org_name,
        "is_active":       user.is_active,
        "last_login_at":   user.last_login_at.isoformat() if user.last_login_at else None,
    }


@router.post("/change-password")
def change_password(
    req: ChangePasswordRequest,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    if not verify_password(req.current_password, user.hashed_password):
        raise HTTPException(status_code=400, detail="Mot de passe actuel incorrect.")
    _check_password(req.new_password)
    user.hashed_password = hash_password(req.new_password)
    db.commit()
    return {"success": True, "message": "Mot de passe modifié."}


# ── Activation par token d'invitation ────────────────────────────────────────

class ActivateRequest(BaseModel):
    token: str
    password: str
    password_confirm: str


def _get_valid_token(token: str, db: Session) -> InvitationToken:
    """Récupère et valide un token d'invitation — lève HTTPException sinon."""
    inv = db.query(InvitationToken).filter(InvitationToken.token == token).first()
    if not inv:
        raise HTTPException(status_code=404, detail="Lien invalide ou expiré.")
    if inv.used_at is not None:
        raise HTTPException(status_code=400, detail="Ce lien d'activation a déjà été utilisé.")
    if inv.expires_at < datetime.utcnow():
        raise HTTPException(status_code=400, detail="Ce lien d'activation a expiré. Demandez un nouveau lien à votre administrateur.")
    return inv


@router.get("/activate")
def check_activation_token(token: str, db: Session = Depends(get_db)):
    """Vérifie qu'un token d'invitation est valide — appelé par la page /activate au chargement."""
    inv = _get_valid_token(token, db)
    user = db.query(User).filter(User.id == inv.user_id).first()
    org  = db.query(Organization).filter(Organization.id == inv.org_id).first()
    return {
        "valid": True,
        "email": user.email if user else None,
        "org_name": org.name if org else None,
    }


@router.post("/activate")
def activate_account(req: ActivateRequest, db: Session = Depends(get_db)):
    """
    Active le compte ORG_ADMIN :
      1. Vérifie le token
      2. Valide les mots de passe
      3. Hash + sauvegarde le mot de passe
      4. Passe is_active=True
      5. Invalide le token (used_at = now)
    """
    inv = _get_valid_token(req.token, db)

    if req.password != req.password_confirm:
        raise HTTPException(status_code=400, detail="Les mots de passe ne correspondent pas.")
    _check_password(req.password)

    user = db.query(User).filter(User.id == inv.user_id).first()
    if not user:
        raise HTTPException(status_code=404, detail="Compte introuvable.")

    # Activer le compte
    user.hashed_password = hash_password(req.password)
    user.is_active = True
    inv.used_at = datetime.utcnow()
    db.commit()

    logger.info("[Activation] Compte activé : %s", user.email)
    return {"success": True, "message": "Compte activé. Vous pouvez maintenant vous connecter."}

