"""
Figure 5.2 — Organisation du backend
Style académique, paysage, sans logos, basé sur le code réel.

Structure vérifiée dans le code :
  - 12 routers FastAPI réels
  - 12 services réels
  - 3 modèles ML réels (XGBoost IP, ExtraTrees Domain, XGBoost URL)
  - LLM abstraction (OpenAI / Groq / Ollama / Mock)
  - OSINT : 14 scrapers + cache PostgreSQL TTL
  - APScheduler pour le monitoring (pas Celery)
  - FastAPI BackgroundTasks pour les tâches post-investigation
  - Graphe IOC stocké dans PostgreSQL (IocNode / IocEdge)
  - Redis / Neo4j / Celery : configurés MAIS NON UTILISÉS → absents du diagramme
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch
import numpy as np

OUT     = "data/figures/pfe/fig52_backend.png"
OUT_SVG = "data/figures/pfe/fig52_backend.svg"

FIG_W, FIG_H = 22, 14.5

# ── Palette ──────────────────────────────────────────────────────────────────
C_BG       = "#FFFFFF"
C_SECTION  = {
    "routers":   ("#0D47A1", "#E3F2FD"),   # (header, body)
    "security":  ("#1B5E20", "#E8F5E9"),
    "invest":    ("#E65100", "#FFF3E0"),
    "osint":     ("#4A148C", "#F3E5F5"),
    "ml":        ("#006064", "#E0F7FA"),
    "llm":       ("#37474F", "#ECEFF1"),
    "monitor":   ("#BF360C", "#FBE9E7"),
    "ioc":       ("#1A237E", "#E8EAF6"),
    "report":    ("#33691E", "#F9FBE7"),
    "notif":     ("#4E342E", "#EFEBE9"),
    "models":    ("#263238", "#ECEFF1"),
}
C_ARROW    = "#455A64"
C_ARROW_HL = "#E65100"
C_LABEL    = "#1A237E"
C_LABEL_BG = "#E3F2FD"

fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))
fig.patch.set_facecolor(C_BG)
ax.set_facecolor(C_BG)
ax.set_xlim(0, FIG_W)
ax.set_ylim(0, FIG_H)
ax.axis("off")

# ─── Helpers ──────────────────────────────────────────────────────────────────

def box(ax, x, y, w, h, fc, ec, lw=1.4, r=0.22, alpha=1.0, z=3):
    p = FancyBboxPatch((x, y), w, h,
                       boxstyle=f"round,pad=0,rounding_size={r}",
                       facecolor=fc, edgecolor=ec, linewidth=lw,
                       alpha=alpha, zorder=z)
    ax.add_patch(p)

def txt(ax, x, y, s, fs=8, c="#FFFFFF", fw="normal", ha="center", va="center",
        z=6, ls=1.3):
    ax.text(x, y, s, fontsize=fs, color=c, fontweight=fw,
            ha=ha, va=va, zorder=z, multialignment="center", linespacing=ls)

def section(ax, x, y, w, h, key, title, lines, title_h=0.48):
    """Dessine une section avec en-tête coloré et contenu."""
    hdr_c, body_c = C_SECTION[key]
    # Corps
    box(ax, x, y, w, h, body_c, hdr_c, lw=1.8, r=0.25, z=3)
    # En-tête
    box(ax, x, y + h - title_h, w, title_h, hdr_c, hdr_c, lw=0, r=0.22, z=4)
    txt(ax, x + w/2, y + h - title_h/2, title, fs=8.8, fw="bold", z=6)
    # Lignes de contenu
    line_h = (h - title_h - 0.12) / max(len(lines), 1)
    for i, line in enumerate(lines):
        ly = y + h - title_h - 0.14 - (i + 0.5) * line_h
        txt(ax, x + w/2, ly, line, fs=7.2, c=hdr_c, fw="normal", z=5)

def arr(ax, x1, y1, x2, y2, c=C_ARROW, lw=1.5, ms=12, style="-|>",
        cs="arc3,rad=0.0", z=7):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle=style, color=c, lw=lw,
                                mutation_scale=ms,
                                connectionstyle=cs), zorder=z)

def albl(ax, x, y, s, c=C_LABEL, bg=C_LABEL_BG, fs=6.8, ha="center", z=9):
    ax.text(x, y, s, fontsize=fs, color=c, ha=ha, va="center",
            fontweight="bold", zorder=z,
            bbox=dict(boxstyle="round,pad=0.15", fc=bg, ec=c, lw=0.6, alpha=0.93))

# ─────────────────────────────────────────────────────────────────────────────
# TITRE
# ─────────────────────────────────────────────────────────────────────────────
txt(ax, FIG_W/2, 14.15,
    "Organisation du backend — FastAPI",
    fs=14, c="#0D47A1", fw="bold", z=10)
ax.axhline(13.85, xmin=0.02, xmax=0.98, color="#90A4AE", lw=0.8)

# ─────────────────────────────────────────────────────────────────────────────
# COLONNE 1 : SÉCURITÉ + ROUTERS
# ─────────────────────────────────────────────────────────────────────────────
C1_X = 0.3
C1_W = 3.8

# Sécurité
section(ax, C1_X, 10.8, C1_W, 2.85, "security",
        "SÉCURITÉ / AUTH",
        ["auth/core.py",
         "JWT HS256",
         "bcrypt (passlib)",
         "require_role()",
         "4 rôles : SA › OA › AN › VI",
         "auth/scoped_db.py",
         "Multi-tenant org_id"])

# Routers
section(ax, C1_X, 0.3, C1_W, 10.2, "routers",
        "API — 12 ROUTERS",
        ["/auth          → login, activate",
         "/admin         → orgs, users (SA)",
         "/org/users     → team (OA)",
         "/investigations → créer, lire",
         "/history       → historique cibles",
         "/monitoring    → surveillance auto",
         "/alerts        → alertes (in-app)",
         "/ioc-graph     → graphe IOC",
         "/reports       → rapports HTML/PDF",
         "/notifications → config canal",
         "/action-plan   → plan remédiation",
         "/threat-intel  → feeds menaces"])

# ─────────────────────────────────────────────────────────────────────────────
# COLONNE 2 : INVESTIGATION PIPELINE (centre-gauche)
# ─────────────────────────────────────────────────────────────────────────────
C2_X = 4.45
C2_W = 4.1

# Investigation core
section(ax, C2_X, 8.7, C2_W, 4.95, "invest",
        "PIPELINE INVESTIGATION",
        ["main.py — POST /investigations",
         "detect_target_type()",
         "run_scrapers() [asyncio.gather]",
         "CollectedData → DB",
         "run_ml_llm_pipeline()",
         "generate_alerts()",
         "BackgroundTasks :",
         "  normalize_target()",
         "  upsert_target_history()",
         "  extract_and_persist_ioc()"])

# OSINT Scrapers
section(ax, C2_X, 4.4, C2_W, 4.0, "osint",
        "OSINT — 14 SCRAPERS",
        ["base_scraper.py (abstract)",
         "virustotal_scraper.py",
         "shodan_scraper.py",
         "abuseipdb_scraper.py",
         "otx_scraper.py",
         "urlhaus_scraper.py",
         "whois_scraper.py",
         "email/username/phone scrapers",
         "nvd, cisa_kev, threatfox, tranco"])

# OSINT Cache
section(ax, C2_X, 0.3, C2_W, 3.8, "osint",
        "CACHE OSINT — osint_cache.py",
        ["TTL 24h par (target, source)",
         "FRESH → DB, aucun appel API",
         "STALE → tentative refresh",
         "UNAVAILABLE → None (≠ bénin)",
         "Table OsintCache (PostgreSQL)",
         "get_or_fetch() — point d'entrée"])

# ─────────────────────────────────────────────────────────────────────────────
# COLONNE 3 : ML + LLM
# ─────────────────────────────────────────────────────────────────────────────
C3_X = 8.85
C3_W = 4.3

# ML Bridge
section(ax, C3_X, 11.2, C3_W, 2.45, "ml",
        "ML BRIDGE — ml_bridge.py",
        ["Orchestrateur : IP / Domain / URL",
         "Extraction features OSINT",
         "Calcul SHAP contributions",
         "Fusion ML × OSINT (matrice 16 cas)"])

# ML Models
section(ax, C3_X, 7.4, C3_W, 3.5, "ml",
        "MODÈLES ML",
        ["ip_model.py",
         "  XGBoost A0 · 5 features réseau",
         "  Seuil 0.50 · ip_best_model_tuned.joblib",
         "domain_model.py",
         "  ExtraTrees · 65 features lexicales",
         "  Seuil 0.45 · domain_model.joblib",
         "url_model.py",
         "  XGBoost · 19+TLD features",
         "  Seuil 0.525 · url_xgboost_final.joblib"])

# LLM
section(ax, C3_X, 3.8, C3_W, 3.3, "llm",
        "LLM — llm_recommender.py",
        ["OpenAI · Groq · Ollama · Mock",
         "Interface LLMProvider (ABC)",
         "Entrée : score, niveau, SHAP",
         "Sortie : recommandations, plan action",
         "7 phases d'analyse (IIEPRRV)",
         "Lecture seule — ne calcule pas le score"])

# SHAP
section(ax, C3_X, 0.3, C3_W, 3.2, "ml",
        "EXPLAINABILITÉ — SHAP",
        ["shap.TreeExplainer (joblib)",
         "Contributions locales par feature",
         "Top-3 drivers → LLM context",
         "Stocké dans ai_analysis (JSON DB)",
         "domain_shap_standalone.py (offline)"])

# ─────────────────────────────────────────────────────────────────────────────
# COLONNE 4 : MONITORING + IOC + RAPPORTS + NOTIFS
# ─────────────────────────────────────────────────────────────────────────────
C4_X = 13.45
C4_W = 4.0

# Monitoring
section(ax, C4_X, 10.55, C4_W, 3.15, "monitor",
        "MONITORING — APScheduler",
        ["monitoring_scheduler.py",
         "BackgroundScheduler (APScheduler)",
         "Jobs : monitor_{id} (24h+)",
         "check_target() → pipeline complet",
         "alert_dedup.py → cooldown 24h",
         "Transitions niveau → MonitoringAlert"])

# IOC Graph
section(ax, C4_X, 7.3, C4_W, 2.95, "ioc",
        "GRAPHE IOC",
        ["ioc_graph_builder.py",
         "ioc_extractor.py",
         "IocNode : IP / Domain / URL",
         "IocEdge : dns_resolution, same_asn…",
         "IocRelation (alt. storage)",
         "Stocké dans PostgreSQL"])

# Reporting
section(ax, C4_X, 4.35, C4_W, 2.65, "report",
        "RAPPORTS",
        ["report_generator.py → données JSON",
         "report_renderer.py → HTML → PDF",
         "Rapport individuel (par investigation)",
         "Rapport monitoring (périodique + LLM)",
         "Snapshot → MonitoringReportSnapshot"])

# Notifications
section(ax, C4_X, 0.3, C4_W, 3.75, "notif",
        "NOTIFICATIONS",
        ["notification_service.py",
         "LOW       → In-App uniquement",
         "MEDIUM    → In-App + Email",
         "HIGH/CRIT → In-App + Email + Slack",
         "email_service.py (SMTP générique)",
         "invitation_service.py",
         "Slack webhook — Fernet chiffré",
         "report_generator.py → PDF Slack"])

# ─────────────────────────────────────────────────────────────────────────────
# COLONNE 5 : MODÈLES + DB
# ─────────────────────────────────────────────────────────────────────────────
C5_X = 17.75
C5_W = 3.95

# Models
section(ax, C5_X, 7.2, C5_W, 6.5, "models",
        "MODÈLES SQLALCHEMY",
        ["models.py — 18 classes ORM",
         "Organization · User",
         "InvitationToken",
         "Investigation",
         "CollectedData",
         "Alert",
         "MonitoredTarget",
         "MonitoringAlert",
         "IocNode · IocEdge · IocRelation",
         "TargetHistory",
         "ActionPlanItem",
         "MonitoringReportSnapshot",
         "NotificationConfig",
         "OsintCache"])

# Database layer
section(ax, C5_X, 0.3, C5_W, 6.6, "models",
        "POSTGRESQL",
        ["database.py",
         "  SessionLocal (scoped session)",
         "  get_db() → dépendance FastAPI",
         "  Base → déclarative ORM",
         "",
         "Données multi-tenant",
         "Scopées par organization_id",
         "",
         "Pas de Redis",
         "Pas de Neo4j",
         "Pas de Celery"])

# ─────────────────────────────────────────────────────────────────────────────
# FLÈCHES INTER-SECTIONS
# ─────────────────────────────────────────────────────────────────────────────

# Sécurité ↔ Routers (contrôle d'accès)
arr(ax, C1_X + C1_W, 12.2, C2_X, 12.2, C_ARROW, lw=1.3,
    cs="arc3,rad=0.0")
albl(ax, (C1_X + C1_W + C2_X)/2, 12.4, "require_role()")

# Routers → Pipeline Investigation
arr(ax, C1_X + C1_W, 8.0, C2_X, 11.0, C_ARROW_HL, lw=2.0, ms=14)
albl(ax, (C1_X + C1_W + C2_X)/2 - 0.1, 9.5, "POST /investigations",
     c="#E65100", bg="#FFF3E0")

# Pipeline → OSINT Scrapers
arr(ax, C2_X + C2_W/2, 8.7, C2_X + C2_W/2, 8.4, C_ARROW_HL, lw=1.8)
albl(ax, C2_X + C2_W/2 + 1.0, 8.55, "run_scrapers()")

# OSINT → Cache
arr(ax, C2_X + C2_W/2, 4.4, C2_X + C2_W/2, 4.1, "#4A148C", lw=1.5)
albl(ax, C2_X + C2_W/2 + 1.1, 4.25, "get_or_fetch()", c="#4A148C", bg="#F3E5F5")

# Pipeline → ML Bridge
arr(ax, C2_X + C2_W, 11.2, C3_X, 12.0, C_ARROW_HL, lw=1.8,
    cs="arc3,rad=-0.1")
albl(ax, (C2_X + C2_W + C3_X)/2, 12.15, "run_ml_llm_pipeline()",
     c="#E65100", bg="#FFF3E0")

# ML Bridge → Models
arr(ax, C3_X + C3_W/2, 11.2, C3_X + C3_W/2, 10.9, "#006064", lw=1.5)
albl(ax, C3_X + C3_W/2 + 1.5, 11.05, "predict()")

# ML Bridge → LLM
arr(ax, C3_X + C3_W/2, 7.4, C3_X + C3_W/2, 7.1, "#37474F", lw=1.5)
albl(ax, C3_X + C3_W/2 + 1.5, 7.25, "generate()")

# ML Bridge → SHAP
arr(ax, C3_X + C3_W/2, 3.8, C3_X + C3_W/2, 3.5, "#006064", lw=1.5)
albl(ax, C3_X + C3_W/2 + 1.5, 3.65, "TreeExplainer")

# Pipeline → Monitoring
arr(ax, C2_X + C2_W, 10.2, C4_X, 11.5, C_ARROW, lw=1.3,
    cs="arc3,rad=0.15")
albl(ax, (C2_X + C2_W + C4_X)/2 + 0.3, 11.1, "BackgroundTasks")

# Pipeline → IOC
arr(ax, C2_X + C2_W, 9.2, C4_X, 8.8, C_ARROW, lw=1.3)
albl(ax, (C2_X + C2_W + C4_X)/2, 9.2, "extract_and_persist_ioc()")

# Monitoring → OSINT (réanalyse)
arr(ax, C4_X, 11.2, C2_X + C2_W, 6.1, "#BF360C", lw=1.4,
    cs="arc3,rad=-0.3")
albl(ax, 11.3, 9.2, "Réanalyse périodique", c="#BF360C", bg="#FBE9E7")

# Reports ← Monitoring
arr(ax, C4_X + C4_W/2, 7.3, C4_X + C4_W/2, 7.0, "#33691E", lw=1.3)
albl(ax, C4_X + C4_W/2 + 1.5, 7.15, "Génère rapport")

# Notifications ← Monitoring
arr(ax, C4_X + C4_W/2, 4.35, C4_X + C4_W/2, 4.05, "#4E342E", lw=1.3)
albl(ax, C4_X + C4_W/2 + 1.5, 4.2, "dispatch()")

# LLM → Reports (synthèse)
arr(ax, C3_X + C3_W, 5.4, C4_X, 5.4, "#37474F", lw=1.3,
    cs="arc3,rad=0.0")
albl(ax, (C3_X + C3_W + C4_X)/2, 5.6, "Synthèse LLM", c="#37474F", bg="#ECEFF1")

# Tous → PostgreSQL (Models)
arr(ax, C4_X + C4_W, 9.0, C5_X, 10.0, C_ARROW, lw=1.5,
    cs="arc3,rad=-0.15")
albl(ax, (C4_X + C4_W + C5_X)/2 + 0.1, 9.8, "Persistance")

arr(ax, C3_X + C3_W, 9.0, C5_X, 9.5, C_ARROW, lw=1.3,
    cs="arc3,rad=0.0")

arr(ax, C2_X + C2_W, 7.0, C5_X, 8.5, C_ARROW, lw=1.3,
    cs="arc3,rad=0.1")

# PostgreSQL → tous (lecture)
arr(ax, C5_X, 8.5, C2_X + C2_W, 6.5, "#546E7A", lw=1.1,
    cs="arc3,rad=-0.1")
albl(ax, (C5_X + C2_X + C2_W)/2 + 0.3, 7.2, "Lecture", c="#546E7A", bg="#ECEFF1")

# ─────────────────────────────────────────────────────────────────────────────
# LÉGENDE
# ─────────────────────────────────────────────────────────────────────────────
legend = [
    ("#0D47A1", "Routers API"),
    ("#1B5E20", "Sécurité"),
    ("#E65100", "Investigation"),
    ("#4A148C", "OSINT"),
    ("#006064", "ML / SHAP"),
    ("#37474F", "LLM"),
    ("#BF360C", "Monitoring"),
    ("#1A237E", "IOC Graph"),
    ("#33691E", "Reporting"),
    ("#4E342E", "Notifications"),
    ("#263238", "DB / Modèles"),
]
lx0 = 0.3
for i, (c, lbl) in enumerate(legend):
    lx = lx0 + i * 2.0
    p = FancyBboxPatch((lx, -0.22), 0.24, 0.16,
                       boxstyle="round,pad=0,rounding_size=0.04",
                       facecolor=c, edgecolor=c, linewidth=0, zorder=8)
    ax.add_patch(p)
    ax.text(lx + 0.30, -0.14, lbl, fontsize=6.5, color="#37474F",
            va="center", ha="left", zorder=9)

# Note bas de page
ax.text(FIG_W/2, -0.5,
        "Note : Redis, Neo4j et Celery sont déclarés dans la configuration "
        "mais ne sont pas utilisés dans le code de production.",
        fontsize=7, color="#78909C", ha="center", va="center",
        style="italic", zorder=9)

# ─────────────────────────────────────────────────────────────────────────────
plt.tight_layout(pad=0)
fig.subplots_adjust(bottom=0.04)
plt.savefig(OUT,     dpi=180, bbox_inches="tight", facecolor=C_BG)
plt.savefig(OUT_SVG, bbox_inches="tight",          facecolor=C_BG)
plt.close()
print(f"  ✔  {OUT}")
print(f"  ✔  {OUT_SVG}")
