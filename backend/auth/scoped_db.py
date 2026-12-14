"""
backend/auth/scoped_db.py

Couche d'accès aux données avec isolation automatique par organisation.

Principe :
  Toutes les requêtes passent par ScopedDB.query() au lieu de db.query().
  ScopedDB injecte automatiquement le filtre organization_id sur les modèles
  qui ont ce champ — protection centralisée contre les fuites IDOR.

Utilisation dans les routes :
    from backend.auth.scoped_db import get_scoped_db, ScopedDB

    @router.get("/investigations")
    def list_investigations(
        sdb: ScopedDB = Depends(get_scoped_db),
    ):
        return sdb.query(Investigation).all()
        # → automatiquement filtrée par org_id de l'utilisateur courant

Protection IDOR :
    inv = sdb.get_or_404(Investigation, inv_id)
    # → retourne 404 si l'objet appartient à une autre organisation
    #   (ne révèle pas l'existence de la ressource à un tiers)
"""
from __future__ import annotations

from typing import Optional, Type, TypeVar
from uuid import UUID

from fastapi import Depends, HTTPException
from sqlalchemy.orm import Session

from backend.auth.core import get_current_user, get_org_id
from backend.models.database import get_db
from backend.models.models import User

T = TypeVar("T")

# Modèles qui ont un champ organization_id et doivent être filtrés
_ORG_SCOPED_MODELS = set()


def _is_org_scoped(model) -> bool:
    """Retourne True si le modèle SQLAlchemy a un champ organization_id."""
    return hasattr(model, "organization_id")


class ScopedDB:
    """
    Wrapper autour d'une session SQLAlchemy qui filtre automatiquement
    par organization_id pour tous les modèles scopés.
    """

    def __init__(self, db: Session, organization_id: Optional[str], user: User):
        self._db   = db
        self._org  = organization_id
        self._user = user

    @property
    def raw(self) -> Session:
        """Accès direct à la session brute — pour SUPERADMIN uniquement."""
        if self._user.role != "SUPERADMIN":
            raise RuntimeError("Accès brut interdit hors SUPERADMIN.")
        return self._db

    @property
    def db(self) -> Session:
        """Session brute pour les opérations d'écriture (add, commit, etc.)."""
        return self._db

    def query(self, model: Type[T], **kwargs):
        """
        Retourne une Query SQLAlchemy filtrée par organization_id
        si le modèle est scopé et l'utilisateur n'est pas SUPERADMIN.
        """
        q = self._db.query(model)
        if self._user.role != "SUPERADMIN" and _is_org_scoped(model) and self._org:
            q = q.filter(model.organization_id == self._org)
        return q

    def get_or_404(self, model: Type[T], resource_id) -> T:
        """
        Récupère un objet par ID avec isolation d'organisation.
        Retourne 404 (pas 403) si l'objet existe dans une autre org
        pour éviter de confirmer l'existence d'une ressource à un tiers.
        """
        obj = self._db.query(model).filter(model.id == resource_id).first()
        if obj is None:
            raise HTTPException(status_code=404, detail="Ressource introuvable.")

        # Vérification IDOR : l'objet appartient-il à cette organisation ?
        if (
            self._user.role != "SUPERADMIN"
            and _is_org_scoped(model)
            and self._org
            and hasattr(obj, "organization_id")
            and str(obj.organization_id) != str(self._org)
        ):
            # 404 intentionnel — ne pas révéler l'existence de la ressource
            raise HTTPException(status_code=404, detail="Ressource introuvable.")

        return obj

    def add(self, obj) -> None:
        """Ajoute un objet en DB en lui assignant l'organization_id courant."""
        if (
            self._user.role != "SUPERADMIN"
            and _is_org_scoped(type(obj))
            and self._org
            and getattr(obj, "organization_id", None) is None
        ):
            obj.organization_id = self._org
        self._db.add(obj)

    def commit(self):
        self._db.commit()

    def rollback(self):
        self._db.rollback()

    def refresh(self, obj):
        self._db.refresh(obj)

    def delete(self, obj):
        self._db.delete(obj)

    @property
    def org_id(self) -> Optional[str]:
        return self._org

    @property
    def user(self) -> User:
        return self._user


# ---------------------------------------------------------------------------
# FastAPI dependency
# ---------------------------------------------------------------------------

def get_scoped_db(
    user: User = Depends(get_current_user),
    db:   Session = Depends(get_db),
) -> ScopedDB:
    """
    Dependency principale pour les routes tenant-aware.
    Injecte un ScopedDB pré-filtré sur l'organisation de l'utilisateur.
    """
    org_id = str(user.organization_id) if user.organization_id else None
    return ScopedDB(db=db, organization_id=org_id, user=user)
