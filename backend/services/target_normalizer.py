"""
backend/services/target_normalizer.py

Normalise les valeurs de cibles pour le regroupement historique.
Une même IP/domaine/URL doit toujours produire la même clé normalisée,
quelle que soit la casse ou les variations de format.

Règles :
  - IP      : strip + lowercase
  - Domain  : lowercase + strip préfixe 'www.'
  - URL     : lowercase scheme+host uniquement (via urlparse)
  - Autres  : lowercase + strip
"""
from __future__ import annotations

import logging
from urllib.parse import urlparse

from sqlalchemy.orm import Session

logger = logging.getLogger(__name__)


def normalize_target(value: str, target_type: str) -> str:
    """
    Retourne la forme normalisée d'une valeur de cible.

    Args:
        value:       valeur brute (ex: '94.154.43.12', 'www.Example.COM', 'https://Example.COM/path')
        target_type: type détecté ('ip', 'domain', 'url', 'email', 'username', 'phone')

    Returns:
        Chaîne normalisée stable utilisée comme clé de regroupement.
    """
    v = value.strip()

    if target_type == "ip":
        return v.lower()

    if target_type == "domain":
        normalized = v.lower()
        if normalized.startswith("www."):
            normalized = normalized[4:]
        return normalized

    if target_type == "url":
        parsed = urlparse(v.lower())
        # Conserver scheme + host uniquement pour le regroupement
        host = parsed.netloc or parsed.path
        if host.startswith("www."):
            host = host[4:]
        scheme = parsed.scheme or "https"
        return f"{scheme}://{host}"

    # email, username, phone, etc.
    return v.lower()


def upsert_target_history(
    db: Session,
    target_normalized: str,
    target_type: str,
) -> None:
    """
    Crée ou met à jour l'entrée TargetHistory pour cette cible normalisée.
    Incrémente investigation_count et met à jour last_seen_at.

    Ne lève jamais d'exception — les erreurs sont loguées sans bloquer
    le pipeline principal.
    """
    try:
        from datetime import datetime
        from backend.models.models import TargetHistory

        history = (
            db.query(TargetHistory)
            .filter(TargetHistory.target_normalized == target_normalized)
            .first()
        )

        if history is None:
            history = TargetHistory(
                target_normalized=target_normalized,
                target_type=target_type,
                investigation_count=1,
            )
            db.add(history)
            logger.info("[TargetHistory] Nouvelle cible : %s", target_normalized)
        else:
            history.investigation_count += 1
            history.last_seen_at = datetime.utcnow()
            logger.debug(
                "[TargetHistory] Cible existante %s — count=%d",
                target_normalized,
                history.investigation_count,
            )

        db.commit()

    except Exception as exc:
        logger.error("[TargetHistory] upsert échoué pour %s : %s", target_normalized, exc)
        db.rollback()
