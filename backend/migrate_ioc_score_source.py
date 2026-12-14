"""
Migration : ajoute la colonne score_source sur ioc_nodes.
Usage : python -m backend.migrate_ioc_score_source
"""
from backend.models.database import engine
from sqlalchemy import text

def run():
    with engine.connect() as conn:
        try:
            conn.execute(text(
                "ALTER TABLE ioc_nodes ADD COLUMN score_source VARCHAR(20) DEFAULT 'seed'"
            ))
            # Rétro-migration : marquer comme propagé les nœuds dont org contient le marqueur
            conn.execute(text(
                "UPDATE ioc_nodes SET score_source = 'propagated' "
                "WHERE org LIKE '%|propagated_from:%'"
            ))
            # Nettoyer l'ancien hack dans org
            conn.execute(text(
                "UPDATE ioc_nodes SET org = split_part(org, '|propagated_from:', 1) "
                "WHERE org LIKE '%|propagated_from:%'"
            ))
            conn.commit()
            print("✓ Colonne score_source ajoutée et données migrées.")
        except Exception as e:
            if "already exists" in str(e).lower() or "duplicate column" in str(e).lower():
                print("✓ Colonne score_source déjà présente.")
            else:
                raise

if __name__ == "__main__":
    run()
