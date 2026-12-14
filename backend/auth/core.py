"""
backend/auth/core.py

JWT authentication + role-based access control.

Rôles (hiérarchie stricte) :
  SUPERADMIN ⊇ ORG_ADMIN ⊇ ANALYST ⊇ VIEWER

Clés API tierces (VT/Shodan/AbuseIPDB/OTX) et config LLM :
  Partagées au niveau plateforme (dans .env) — pas par organisation.
  Les organisations ne configurent que Slack/Email.
"""
from __future__ import annotations

import os
from datetime import datetime, timedelta
from typing import Optional

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from jose import JWTError, jwt
from passlib.context import CryptContext
from sqlalchemy.orm import Session

from backend.models.database import get_db
from backend.models.models import User

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
SECRET_KEY = os.environ.get("SECRET_KEY", "change-this-in-production")
ALGORITHM  = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = int(os.environ.get("ACCESS_TOKEN_EXPIRE_MINUTES", "480"))

ROLE_HIERARCHY = {
    "SUPERADMIN": 4,
    "ORG_ADMIN":  3,
    "ANALYST":    2,
    "VIEWER":     1,
}

pwd_ctx = CryptContext(schemes=["bcrypt"], deprecated="auto")
bearer  = HTTPBearer(auto_error=False)

# ---------------------------------------------------------------------------
# Password utils
# ---------------------------------------------------------------------------

def hash_password(plain: str) -> str:
    return pwd_ctx.hash(plain)

def verify_password(plain: str, hashed: str) -> bool:
    return pwd_ctx.verify(plain, hashed)

# ---------------------------------------------------------------------------
# Token utils
# ---------------------------------------------------------------------------

def create_access_token(user_id: str, role: str,
                        organization_id: Optional[str] = None,
                        expires_delta: Optional[timedelta] = None) -> str:
    expire = datetime.utcnow() + (expires_delta or timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES))
    payload = {
        "sub":  user_id,
        "role": role,
        "org":  str(organization_id) if organization_id else None,
        "exp":  expire,
    }
    return jwt.encode(payload, SECRET_KEY, algorithm=ALGORITHM)


def _decode_token(token: str) -> dict:
    try:
        return jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
    except JWTError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Token invalide ou expiré.",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc

# ---------------------------------------------------------------------------
# FastAPI dependencies
# ---------------------------------------------------------------------------

def get_current_user(
    credentials: HTTPAuthorizationCredentials = Depends(bearer),
    db: Session = Depends(get_db),
) -> User:
    """Vérifie le JWT et retourne l'utilisateur actif."""
    if credentials is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentification requise.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    payload = _decode_token(credentials.credentials)
    user_id = payload.get("sub")
    if not user_id:
        raise HTTPException(status_code=401, detail="Token invalide.")

    user = db.query(User).filter(User.id == user_id, User.is_active == True).first()
    if not user:
        raise HTTPException(status_code=401, detail="Utilisateur introuvable ou désactivé.")
    return user


def require_role(minimum_role: str):
    """
    Dependency factory : vérifie que l'utilisateur a au moins le rôle demandé.
    Usage : Depends(require_role("ANALYST"))
    """
    min_level = ROLE_HIERARCHY.get(minimum_role, 0)

    def _check(user: User = Depends(get_current_user)) -> User:
        user_level = ROLE_HIERARCHY.get(user.role, 0)
        if user_level < min_level:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Rôle insuffisant. Requis : {minimum_role}, actuel : {user.role}",
            )
        return user

    return _check


def get_org_id(user: User = Depends(get_current_user)) -> str:
    """
    Retourne l'organization_id de l'utilisateur courant.
    Refuse explicitement si SUPERADMIN tente d'accéder à des ressources org-scopées
    sans fournir un org_id explicite.
    """
    if user.role == "SUPERADMIN":
        raise HTTPException(
            status_code=400,
            detail="SUPERADMIN doit spécifier une organisation cible dans la requête.",
        )
    if not user.organization_id:
        raise HTTPException(
            status_code=400,
            detail="Utilisateur sans organisation assignée.",
        )
    return str(user.organization_id)
