# Guide de lancement — Plateforme OSINT

## Prérequis

- Python 3.10+
- Node.js 18+
- Docker Desktop (pour PostgreSQL)

---

## 1. Lancer PostgreSQL

```bash
docker-compose up -d postgres
```

Vérifie que la base est prête :

```bash
docker ps
# osint_postgres doit être "healthy"
```

---

## 2. Compléter le `.env`

Ajoute ces variables manquantes dans ton `.env` (à la racine) :

```env
# Déjà présentes dans ton .env — à conserver
DATABASE_URL=postgresql://osint:osint123@localhost:5432/osint_db

# Variables requises par config.py — à ajouter
SECRET_KEY=change-this-to-a-long-random-string-in-production
NEO4J_URI=bolt://localhost:7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=osint_neo4j_pass
REDIS_URL=redis://localhost:6379/0
CELERY_BROKER_URL=redis://localhost:6379/0
CELERY_RESULT_BACKEND=redis://localhost:6379/0

# SMTP (optionnel — pour les notifications email HIGH/CRITICAL)
# SMTP_HOST=smtp.gmail.com
# SMTP_PORT=587
# SMTP_USER=ton_email@gmail.com
# SMTP_PASSWORD=ton_mot_de_passe_app
```

> `SECRET_KEY` est utilisé pour chiffrer les webhooks Slack. N'importe quelle chaîne longue fonctionne en dev.

---

## 3. Installer les dépendances Python

```bash
pip install -r requirements.txt
pip install apscheduler cryptography
```

---

## 4. Initialiser la base de données

Première fois uniquement — crée les tables de base :

```bash
python backend/init_db.py
```

Ensuite applique la migration platform-evolution (nouvelles tables) :

```bash
python backend/migrate_platform_evolution.py
```

Si tu relances la migration plus tard, elle est idempotente — aucun risque.

---

## 5. Lancer le backend

```bash
uvicorn backend.api.main:app --reload --port 8000
```

Le backend démarre sur `http://localhost:8000`.

Docs API interactive : `http://localhost:8000/docs`

---

## 6. Lancer le frontend

Dans un autre terminal :

```bash
cd frontend
npm install
npm run dev
```

Le frontend démarre sur `http://localhost:5173`.

---

## Vérifications rapides

```bash
# Santé du backend
curl http://localhost:8000/health

# Intégrité du pipeline ML
curl http://localhost:8000/ml/integrity

# Config notifications (vide par défaut)
curl http://localhost:8000/notifications/config
```

---

## Commandes utiles

| Action | Commande |
|--------|----------|
| Démarrer PostgreSQL | `docker-compose up -d postgres` |
| Arrêter PostgreSQL | `docker-compose stop postgres` |
| Voir les logs API | `uvicorn backend.api.main:app --reload --log-level debug` |
| Relancer la migration | `python backend/migrate_platform_evolution.py` |
| Build frontend | `cd frontend && npm run build` |
| Tests frontend | `cd frontend && npm run test:run` |

---

## Structure des nouvelles fonctionnalités

| Fonctionnalité | URL |
|----------------|-----|
| Historique d'une cible | `GET /history/{target_normalized}` |
| Graphe IOC | `GET /ioc/graph` |
| Monitoring multi-cibles | `GET /monitoring` |
| Alertes de monitoring | `GET /monitoring/alerts` |
| Config notifications | `GET /notifications/config` |
| Test Slack | `POST /notifications/test` |
| Intégrité ML | `GET /ml/integrity` |

---

## Notes

- **APScheduler** démarre automatiquement au lancement de l'API et charge les cibles actives depuis la DB.
- **Les webhooks Slack** sont chiffrés avec la `SECRET_KEY` — si tu changes la clé, reconfigure le webhook dans Paramètres → Notifications.
- **Neo4J et Redis** ne sont pas requis pour les fonctionnalités principales (historique, IOC, monitoring). Ils sont listés dans `config.py` mais non utilisés par le pipeline actuel.
