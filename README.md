# 🛡️ Plateforme intelligente de détection et d’analyse des cybermenaces

\<p align="center">
&#x20; \<strong>Une plateforme de Threat Intelligence combinant OSINT, Machine Learning et Intelligence Artificielle générative.\</strong>
\</p>

\<p align="center">
&#x20; \<img src="[https://img.shields.io/badge/Python-Backend-blue?logo=python](https://img.shields.io/badge/Python-Backend-blue?logo=python)" />
&#x20; \<img src="[https://img.shields.io/badge/FastAPI-API-009688?logo=fastapi](https://img.shields.io/badge/FastAPI-API-009688?logo=fastapi)" />
&#x20; \<img src="[https://img.shields.io/badge/React-Frontend-61DAFB?logo=react](https://img.shields.io/badge/React-Frontend-61DAFB?logo=react)" />
&#x20; \<img src="[https://img.shields.io/badge/Machine%20Learning-XGBoost%20%7C%20ExtraTrees-orange](https://img.shields.io/badge/Machine%20Learning-XGBoost%20%7C%20ExtraTrees-orange)" />
&#x20; \<img src="[https://img.shields.io/badge/Database-PostgreSQL-4169E1?logo=postgresql](https://img.shields.io/badge/Database-PostgreSQL-4169E1?logo=postgresql)" />
\</p>

---

## 📌 Présentation du projet

Ce projet consiste à concevoir et développer une plateforme intelligente de détection et d'analyse des cybermenaces, réalisée dans le cadre d'un stage de deux mois chez **Golden Digital Edition (GDE)**.

La solution vise à renforcer la cyber-résilience des petites et moyennes entreprises marocaines en centralisant les informations issues de plusieurs sources OSINT et en combinant ces données avec des modèles de Machine Learning.

La plateforme permet d'analyser différents indicateurs de compromission (IoC), d'évaluer leur niveau de risque, de générer des recommandations de sécurité et d'assurer le suivi des menaces.

## 🎯 Objectifs

- Centraliser les informations provenant de plusieurs sources OSINT.
- Identifier automatiquement le type d'indicateur soumis.
- Enrichir les indicateurs de compromission.
- Évaluer les risques à l'aide de modèles de Machine Learning.
- Combiner les résultats OSINT et ML pour déterminer un niveau de risque final.
- Générer des synthèses et des recommandations à l'aide d'un LLM.
- Assurer le monitoring périodique des indicateurs.
- Détecter les évolutions de risque et générer des alertes.
- Faciliter l'analyse grâce à des visualisations et des rapports.

## ⚙️ Fonctionnalités principales

| Module                             | Description                                                                                  |
| ---------------------------------- | -------------------------------------------------------------------------------------------- |
| 🔎 Investigation OSINT             | Analyse des IP, domaines, URLs, hashes, e-mails, noms d'utilisateur et numéros de téléphone. |
| 🌐 Enrichissement OSINT            | Collecte et centralisation des informations provenant de plusieurs sources.                  |
| 🤖 Machine Learning                | Classification des IP, domaines et URLs.                                                     |
| 🧠 Analyse par LLM                 | Génération de synthèses, explications et recommandations opérationnelles.                    |
| ⚖️ Évaluation du risque            | Fusion des résultats OSINT et ML à travers une matrice de décision.                          |
| 📊 Dashboard                       | Visualisation des investigations et des niveaux de risque.                                   |
| 🚨 Gestion des alertes             | Détection des changements de score et de niveau de risque.                                   |
| 🔄 Monitoring                      | Réanalyse périodique des indicateurs surveillés.                                             |
| 🕸️ Graphe des IoC                 | Visualisation des relations entre les indicateurs.                                           |
| 🗺️ Threat Intelligence            | Visualisation géographique des informations relatives aux menaces.                           |
| 📄 Reporting                       | Génération de rapports d'investigation.                                                      |
| 👥 Gestion multi-organisationnelle | Gestion des organisations, utilisateurs et rôles.                                            |

## 🔍 Sources OSINT intégrées

La plateforme exploite plusieurs services spécialisés dans le renseignement sur les menaces :

| Source            | Utilisation                                          |
| ----------------- | ---------------------------------------------------- |
| VirusTotal        | Réputation et détection des indicateurs.             |
| Shodan            | Informations sur les services exposés.               |
| AbuseIPDB         | Signalements et réputation des adresses IP.          |
| AlienVault OTX    | Indicateurs et renseignements sur les menaces.       |
| WHOIS             | Informations relatives aux domaines.                 |
| URLhaus           | Informations sur les URLs malveillantes.             |
| Have I Been Pwned | Informations relatives aux compromissions d'e-mails. |
| Sherlock          | Recherche de noms d'utilisateur.                     |
| NumVerify         | Informations relatives aux numéros de téléphone.     |

Un mécanisme de cache avec une durée de vie par défaut de **24 heures** permet de limiter les appels redondants aux services externes.

Les résultats indisponibles sont distingués des résultats indiquant une absence de menace.

## 🧠 Machine Learning

Trois modèles spécialisés sont intégrés à la plateforme pour l'évaluation des indicateurs :

| Type d'indicateur | Modèle      |
| ----------------- | ----------- |
| Adresse IP        | XGBoost     |
| Nom de domaine    | Extra Trees |
| URL               | XGBoost     |

Les autres types d'indicateurs (hash, e-mail, nom d'utilisateur et numéro de téléphone) sont analysés à travers les sources OSINT.

### Performances des modèles

Résultats obtenus sur les jeux de test (Holdout) :

| Modèle                | ROC-AUC | F1-score | Recall malveillant | Balanced Accuracy |
| --------------------- | ------: | -------: | -----------------: | ----------------: |
| IP – XGBoost          |  0.7837 |   0.5573 |             0.8461 |            0.6203 |
| Domaine – Extra Trees |  0.9237 |   0.8569 |             0.8381 |            0.8580 |
| URL – XGBoost         |  0.9868 |   0.9402 |             0.9477 |            0.9397 |

**Interprétation :** le modèle URL présente les meilleures performances sur son jeu de test, suivi du modèle Domaine. Le modèle IP présente certaines limites de généralisation, notamment dans la reconnaissance des adresses bénignes.

### Fusion OSINT et Machine Learning

Les résultats des analyses OSINT et des prédictions ML sont combinés à l'aide d'une matrice de décision comprenant 16 combinaisons possibles.

Cette approche permet de déterminer le niveau de risque final en tenant compte des différentes informations disponibles.

## 🏗️ Architecture technique

La plateforme repose sur une architecture web organisée autour de plusieurs composants :

| Couche                    | Technologies                       |
| ------------------------- | ---------------------------------- |
| Frontend                  | React, Vite                        |
| Backend                   | Python, FastAPI                    |
| API et accès aux données  | API REST, SQLAlchemy               |
| Base de données           | PostgreSQL                         |
| Machine Learning          | XGBoost, Extra Trees, scikit-learn |
| Visualisation des graphes | @xyflow/react                      |
| Automatisation            | APScheduler                        |
| Intelligence artificielle | LLM                                |

### Pipeline fonctionnel

```text
          Utilisateur
               |
               v
     Soumission d'un indicateur
               |
               v
    Identification du type d'IoC
               |
               v
       Collecte et enrichissement
               |
          +----+----+
          |         |
          v         v
        OSINT       ML
          |         |
          +----+----+
               |
               v
       Fusion des résultats
               |
               v
      Évaluation du niveau
            de risque
               |
               v
        Analyse par LLM
               |
               v
     Synthèse et recommandations
               |
               v
     Dashboard, alertes et rapports
               |
               v
            Monitoring
```

## 🔐 Sécurité et gestion des accès

La plateforme intègre une architecture multi-organisationnelle avec quatre rôles :

- **Super-administrateur :** gestion globale des organisations et des accès.
- **Administrateur d'organisation :** gestion des utilisateurs et des paramètres de son organisation.
- **Analyste :** réalisation des investigations et suivi des alertes.
- **Lecteur :** consultation des investigations et des rapports en lecture seule.

Le cloisonnement des données permet de séparer les informations des différentes organisations.

## 🔄 Monitoring et alertes

Le module de monitoring permet de surveiller périodiquement les indicateurs pris en charge :

- Adresses IP.
- Noms de domaine.
- URLs.

La fréquence par défaut est de 24 heures.

Les alertes sont déclenchées notamment en fonction des changements de score et des transitions de niveau de risque. Les notifications peuvent être transmises par e-mail et via Slack.

## 🖥️ Aperçu de la plateforme

Les captures d'écran des principales interfaces sont intégrées automatiquement depuis le dossier `docs/screenshots/`.

<!-- SCREENSHOTS:START -->
<table width="100%">
<tr>
<td width="50%" align="center" valign="top">
<strong>Acceuil</strong><br><br>
<img src="docs/screenshots/Acceuil.png" alt="Acceuil" width="100%">
</td>
<td width="50%" align="center" valign="top">
<strong>Alerts</strong><br><br>
<img src="docs/screenshots/alerts.png" alt="Alerts" width="100%">
</td>
</tr>
<tr>
<td width="50%" align="center" valign="top">
<strong>Analysis Result</strong><br><br>
<img src="docs/screenshots/analysis_result.png" alt="Analysis Result" width="100%">
</td>
<td width="50%" align="center" valign="top">
<strong>Dashboard</strong><br><br>
<img src="docs/screenshots/dashboard.png" alt="Dashboard" width="100%">
</td>
</tr>
<tr>
<td width="50%" align="center" valign="top">
<strong>Example Report</strong><br><br>
<img src="docs/screenshots/example_report.png" alt="Example Report" width="100%">
</td>
<td width="50%" align="center" valign="top">
<strong>In Depth Analysis</strong><br><br>
<img src="docs/screenshots/In-Depth Analysis.png" alt="In Depth Analysis" width="100%">
</td>
</tr>
<tr>
<td width="50%" align="center" valign="top">
<strong>Investigation</strong><br><br>
<img src="docs/screenshots/investigation.png" alt="Investigation" width="100%">
</td>
<td width="50%" align="center" valign="top">
<strong>Ioc Graph</strong><br><br>
<img src="docs/screenshots/ioc_graph.png" alt="Ioc Graph" width="100%">
</td>
</tr>
<tr>
<td width="50%" align="center" valign="top">
<strong>Monitoring</strong><br><br>
<img src="docs/screenshots/Monitoring.png" alt="Monitoring" width="100%">
</td>
<td width="50%" align="center" valign="top">
<strong>Report</strong><br><br>
<img src="docs/screenshots/report.png" alt="Report" width="100%">
</td>
</tr>
<tr>
<td width="50%" align="center" valign="top">
<strong>Slack</strong><br><br>
<img src="docs/screenshots/Slack.png" alt="Slack" width="100%">
</td>
<td width="50%" align="center" valign="top">
<strong>Threat Intelligence</strong><br><br>
<img src="docs/screenshots/threat_intelligence.png" alt="Threat Intelligence" width="100%">
</td>
</tr>
</table>
<!-- SCREENSHOTS:END -->
## 🛠️ Installation et lancement

### Prérequis

- Python 3.10 ou supérieur
- Node.js 18 ou supérieur
- npm
- Docker Desktop
- Git

### 1. Cloner le dépôt

```bash
git clone <URL_DU_DEPOT>
cd Plateforme_OSINT
```

### 2. Démarrer PostgreSQL

```bash
docker-compose up -d postgres
```

Vérifier que le conteneur PostgreSQL est opérationnel :

```bash
docker ps
```

### 3. Configurer les variables d'environnement

Créer le fichier `.env` à partir du modèle :

```powershell
Copy-Item .env.example .env
```

Compléter les variables nécessaires dans `.env`, notamment :

- `DATABASE_URL`
- `SECRET_KEY`
- Les clés API OSINT
- Les paramètres du fournisseur LLM choisi
- Les paramètres SMTP et Slack si les notifications sont utilisées

Ne jamais publier le fichier `.env` ou des clés API réelles.

### 4. Installer les dépendances Python

```bash
pip install -r requirements.txt
pip install apscheduler cryptography
```

### 5. Initialiser la base de données

Première initialisation :

```bash
python backend/init_db.py
```

Appliquer ensuite la migration :

```bash
python backend/migrate_platform_evolution.py
```

### 6. Démarrer le backend

```bash
uvicorn backend.api.main:app --reload --port 8000
```

Documentation interactive de l'API :

http://localhost:8000/docs

### 7. Démarrer le frontend

Dans un deuxième terminal :

```bash
cd frontend
npm install
npm run dev
```

Le frontend est accessible à l'adresse :

http://localhost:5173

Pour les commandes complémentaires et les vérifications, consulter le fichier `LANCEMENT.md`.


## 📁 Organisation du projet

```text
Plateforme_OSINT/
│
├── backend/              # API et logique métier
├── frontend/             # Interface web
├── data/                 # Données et ressources du projet
├── docker/               # Configuration Docker
├── docs/
│   └── screenshots/      # Captures d'écran de la plateforme
│
├── .env.example          # Exemple de configuration
├── .gitignore
├── requirements.txt      # Dépendances Python
├── LANCEMENT.md          # Instructions de démarrage
└── README.md
```

## ⚠️ Limites et précautions

- Les résultats dépendent de la disponibilité et des quotas des sources OSINT externes.
- Une source indisponible ne signifie pas automatiquement qu'un indicateur est bénin.
- Les performances des modèles varient selon le type d'indicateur.
- Le modèle IP présente des limites de généralisation qui doivent être prises en compte.
- La plateforme repose sur une approche OSINT passive et ne réalise pas de scan actif des infrastructures tierces.
- Les résultats constituent une aide à l'investigation et doivent être interprétés avec discernement.

## 🚀 Perspectives d'amélioration

- Améliorer la généralisation du modèle IP.
- Enrichir les jeux de données d'entraînement.
- Intégrer de nouvelles sources OSINT.
- Améliorer les mécanismes de fusion et d'évaluation du risque.
- Étendre les capacités de monitoring et de Threat Intelligence.

## 👩‍💻 Réalisation du projet

**Réalisé par :** Zakia ELWAFIK

**Organisme d'accueil :** Golden Digital Edition (GDE)

**Établissement :** École Nationale Supérieure d'Intelligence Artificielle et Sciences des Données (ENSIASD) – Taroudant

**Filière :** Sécurité IT et Confiance Numérique

**Période de stage :** 01/07/2026 – 31/08/2026

**Année universitaire :** 2026–2027

---

\<p align="center">   \<strong>Plateforme intelligente de Threat Intelligence basée sur l'OSINT et le Machine Learning.\</strong> \</p>
