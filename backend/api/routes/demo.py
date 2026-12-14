"""
backend/api/routes/demo.py

Endpoints pour les demandes de démo.
  POST /demo                       — public, soumet une demande de démo
  GET  /admin/demo-requests        — SUPERADMIN, liste les demandes
  PATCH /admin/demo-requests/{id}  — SUPERADMIN, marque comme traité
"""
from __future__ import annotations

import logging
from typing import Optional

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy.orm import Session

from backend.auth.core import require_role
from backend.models.database import get_db
from backend.models.models import DemoRequest
from backend.services.email_service import send_demo_confirmation

logger = logging.getLogger(__name__)

public_router = APIRouter(prefix="/demo", tags=["demo"])
admin_router  = APIRouter(prefix="/admin/demo-requests", tags=["admin"])


class DemoRequestCreate(BaseModel):
    name: str
    company: str
    email: str
    message: Optional[str] = None


class DemoRequestStatusUpdate(BaseModel):
    status: str  # "nouveau" | "traité"


@public_router.post("", status_code=201)
def submit_demo_request(
    req: DemoRequestCreate,
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db),
):
    """
    Soumet une demande de démo — endpoint public.
    L'email de confirmation est envoyé en tâche de fond :
    la réponse 201 est retournée immédiatement, l'envoi SMTP n'est pas bloquant.
    """
    if not req.name.strip() or not req.company.strip() or not req.email.strip():
        raise HTTPException(status_code=400, detail="Nom, entreprise et email sont requis.")
    if "@" not in req.email or "." not in req.email.split("@")[-1]:
        raise HTTPException(status_code=400, detail="Adresse email invalide.")

    demo = DemoRequest(
        name=req.name.strip(),
        company=req.company.strip(),
        email=req.email.lower().strip(),
        message=req.message.strip() if req.message else None,
    )
    db.add(demo)
    db.commit()

    logger.info("[Demo] Nouvelle demande : %s (%s)", demo.email, demo.company)

    # Confirmation email — arrière-plan, n'impacte pas le 201
    background_tasks.add_task(send_demo_confirmation, demo.name, demo.company, demo.email)

    return {
        "success": True,
        "message": "Votre demande a bien été enregistrée. Nous vous contacterons sous 48h.",
    }


@admin_router.get("")
def list_demo_requests(
    _=Depends(require_role("SUPERADMIN")),
    db: Session = Depends(get_db),
):
    """Liste toutes les demandes de démo — SUPERADMIN uniquement."""
    requests = db.query(DemoRequest).order_by(DemoRequest.created_at.desc()).all()
    return [
        {
            "id":         str(r.id),
            "name":       r.name,
            "company":    r.company,
            "email":      r.email,
            "message":    r.message,
            "status":     r.status,
            "created_at": r.created_at.isoformat(),
        }
        for r in requests
    ]


@admin_router.patch("/{request_id}")
def update_demo_request_status(
    request_id: str,
    req: DemoRequestStatusUpdate,
    _=Depends(require_role("SUPERADMIN")),
    db: Session = Depends(get_db),
):
    """Met à jour le statut d'une demande de démo."""
    if req.status not in ("nouveau", "traité"):
        raise HTTPException(status_code=400, detail="Statut invalide. Valeurs : nouveau | traité")
    demo = db.query(DemoRequest).filter(DemoRequest.id == request_id).first()
    if not demo:
        raise HTTPException(status_code=404, detail="Demande introuvable.")
    demo.status = req.status
    db.commit()
    return {"id": str(demo.id), "status": demo.status}
