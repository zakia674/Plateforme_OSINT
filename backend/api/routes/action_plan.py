"""
backend/api/routes/action_plan.py

Suivi persistant du plan d'action opérationnel.
  GET  /investigations/{id}/action-plan         — état de toutes les actions
  PATCH /investigations/{id}/action-plan/{idx}  — met à jour le statut d'une action
"""
from __future__ import annotations
from datetime import datetime
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy.orm import Session

from backend.auth.core import get_current_user, require_role
from backend.models.database import get_db
from backend.models.models import Investigation, ActionPlanItem, User

router = APIRouter(tags=["action-plan"])

VALID_STATUSES = {"todo", "en_cours", "terminé"}


class StatusUpdate(BaseModel):
    status: str


@router.get("/investigations/{inv_id}/action-plan")
def get_action_plan(
    inv_id: str,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    inv = db.query(Investigation).filter(Investigation.id == inv_id).first()
    if not inv:
        raise HTTPException(status_code=404, detail="Investigation introuvable.")
    items = db.query(ActionPlanItem).filter(ActionPlanItem.investigation_id == inv_id).all()
    return {str(i.item_index): i.status for i in items}


@router.patch("/investigations/{inv_id}/action-plan/{item_index}")
def update_action_item(
    inv_id: str,
    item_index: int,
    req: StatusUpdate,
    user: User = Depends(require_role("ANALYST")),
    db: Session = Depends(get_db),
):
    if req.status not in VALID_STATUSES:
        raise HTTPException(status_code=400, detail=f"Statut invalide. Valeurs : {VALID_STATUSES}")

    inv = db.query(Investigation).filter(Investigation.id == inv_id).first()
    if not inv:
        raise HTTPException(status_code=404, detail="Investigation introuvable.")

    item = db.query(ActionPlanItem).filter(
        ActionPlanItem.investigation_id == inv_id,
        ActionPlanItem.item_index == item_index,
    ).first()

    if item:
        item.status = req.status
        item.updated_at = datetime.utcnow()
        item.updated_by = user.id
    else:
        item = ActionPlanItem(
            investigation_id=inv_id,
            organization_id=inv.organization_id,
            item_index=item_index,
            status=req.status,
            updated_by=user.id,
        )
        db.add(item)

    db.commit()
    return {"item_index": item_index, "status": item.status}
