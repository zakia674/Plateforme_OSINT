"""
backend/api/routes/history.py

Endpoints pour l'historique et l'évolution du risque par cible.
"""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from typing import List, Optional

from backend.models.database import get_db
from backend.models.models import Investigation, TargetHistory

router = APIRouter(tags=["history"])


def _risk_level_from_score(score: Optional[float]) -> Optional[str]:
    """Dérive le Risk Level depuis le Risk Score si non stocké directement."""
    if score is None:
        return None
    if score >= 75:
        return "CRITICAL"
    if score >= 50:
        return "HIGH"
    if score >= 25:
        return "MEDIUM"
    return "LOW"


@router.get("/history/{target_normalized:path}")
def get_history(target_normalized: str, db: Session = Depends(get_db)):
    """
    Retourne l'historique complet des investigations pour une cible normalisée.

    - Toutes les investigations sont retournées (y compris invalides) avec leur statut.
    - Le flag `is_valid` indique si l'investigation peut être utilisée dans
      les calculs de tendance (status="completed" ET risk_score non NULL).
    - Les investigations sont triées par date croissante.
    - Les stats de variation sont calculées sur les investigations valides uniquement.
    """
    # Vérifier que la cible existe dans l'historique
    history = (
        db.query(TargetHistory)
        .filter(TargetHistory.target_normalized == target_normalized)
        .first()
    )
    if not history:
        raise HTTPException(status_code=404, detail=f"Cible '{target_normalized}' introuvable dans l'historique.")

    # Récupérer toutes les investigations pour cette cible normalisée
    investigations = (
        db.query(Investigation)
        .filter(Investigation.target_normalized == target_normalized)
        .order_by(Investigation.created_at.asc())
        .all()
    )

    # Construire la liste avec flag is_valid
    items = []
    for inv in investigations:
        is_valid = (
            inv.status == "completed"
            and inv.risk_score is not None
        )
        # risk_level : priorité colonne dédiée, fallback dérivé du score
        risk_level = (
            inv.risk_level
            or (inv.ai_analysis or {}).get("risk_level")
            or _risk_level_from_score(inv.risk_score)
        )
        items.append({
            "id": str(inv.id),
            "created_at": inv.created_at.isoformat() if inv.created_at else None,
            "target_value": inv.target_value,
            "target_type": inv.target_type,
            "risk_score": inv.risk_score,
            "risk_level": risk_level,
            "status": inv.status,
            "is_valid": is_valid,
            "shap_contributions": (inv.ai_analysis or {}).get("shap_contributions"),
            "llm_recommendation": (
                (inv.ai_analysis or {})
                .get("llm_analysis", {})
                or {}
            ).get("recommendation"),
        })

    # Calcul des statistiques de tendance sur investigations valides uniquement
    valid_items = [i for i in items if i["is_valid"]]
    stats = _compute_stats(valid_items)

    return {
        "target_normalized": target_normalized,
        "target_type": history.target_type,
        "first_seen_at": history.first_seen_at.isoformat() if history.first_seen_at else None,
        "last_seen_at": history.last_seen_at.isoformat() if history.last_seen_at else None,
        "total_investigations": len(items),
        "valid_investigations": len(valid_items),
        "stats": stats,
        "investigations": items,
    }


def _compute_stats(valid_items: List[dict]) -> dict:
    """
    Calcule les statistiques de tendance à partir des investigations valides.
    Retourne un dict vide si moins de 2 investigations valides.
    """
    if len(valid_items) < 2:
        return {
            "last_score": valid_items[-1]["risk_score"] if valid_items else None,
            "last_level": valid_items[-1]["risk_level"] if valid_items else None,
            "last_scan": valid_items[-1]["created_at"] if valid_items else None,
            "previous_score": None,
            "variation": None,
            "variation_pct": None,
            "level_transition": None,
        }

    last = valid_items[-1]
    prev = valid_items[-2]

    last_score = last["risk_score"]
    prev_score = prev["risk_score"]

    variation = round(last_score - prev_score, 2)
    variation_pct = (
        round((variation / prev_score) * 100, 1)
        if prev_score and prev_score != 0
        else None
    )

    level_transition = (
        f"{prev['risk_level']} → {last['risk_level']}"
        if prev["risk_level"] != last["risk_level"]
        else None
    )

    return {
        "last_score": last_score,
        "last_level": last["risk_level"],
        "last_scan": last["created_at"],
        "previous_score": prev_score,
        "variation": variation,
        "variation_pct": variation_pct,
        "level_transition": level_transition,
    }
