#!/usr/bin/env python3
"""
Backfill : remplit la colonne target_normalized sur toutes les investigations
existantes qui ne l'ont pas encore.

Usage : python backend/backfill_target_normalized.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend.models.database import SessionLocal
from backend.models.models import Investigation, TargetHistory
from backend.services.target_normalizer import normalize_target, upsert_target_history


def backfill():
    db = SessionLocal()
    try:
        # Toutes les investigations sans target_normalized
        invs = db.query(Investigation).filter(
            Investigation.target_normalized == None
        ).all()

        print(f"📋 {len(invs)} investigations à traiter…")
        updated = 0

        for inv in invs:
            try:
                norm = normalize_target(inv.target_value, inv.target_type)
                inv.target_normalized = norm
                db.flush()

                # Upsert TargetHistory
                history = db.query(TargetHistory).filter(
                    TargetHistory.target_normalized == norm
                ).first()

                if history is None:
                    history = TargetHistory(
                        target_normalized=norm,
                        target_type=inv.target_type,
                        investigation_count=1,
                        first_seen_at=inv.created_at,
                        last_seen_at=inv.created_at,
                    )
                    db.add(history)
                else:
                    history.investigation_count += 1
                    if inv.created_at and (not history.last_seen_at or inv.created_at > history.last_seen_at):
                        history.last_seen_at = inv.created_at
                    if inv.created_at and (not history.first_seen_at or inv.created_at < history.first_seen_at):
                        history.first_seen_at = inv.created_at

                updated += 1
                print(f"  ✓ {inv.target_value} → {norm}")

            except Exception as e:
                print(f"  ✗ Erreur pour {inv.target_value}: {e}")

        db.commit()
        print(f"\n✅ {updated}/{len(invs)} investigations mises à jour.")

    except Exception as e:
        print(f"❌ Erreur globale : {e}")
        db.rollback()
    finally:
        db.close()


if __name__ == "__main__":
    backfill()
