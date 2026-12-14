"""
Section VI — Méthodologie et gestion du stage
Génère 3 visuels :
  fig_vi1_demarche.png/.svg   — Diagramme phases du projet
  fig_vi2_technologies.png/.svg — Tableau des technologies (rendu graphique)
  fig_vi3_gantt.png/.svg      — Planning Gantt S1–S8
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

OUT = "data/figures/pfe"

BG   = "#ffffff"
GRAY = "#f5f5f5"
TXT  = "#1a1a2e"
BLUE_DARK  = "#1565c0"
BLUE_MID   = "#1976d2"
BLUE_LIGHT = "#42a5f5"
TEAL       = "#00796b"
ORANGE     = "#e65100"
GREEN      = "#2e7d32"
PURPLE     = "#6a1b9a"


# ══════════════════════════════════════════════════════════════════════════════
# FIG VI.1 — Diagramme de la démarche du projet
# ══════════════════════════════════════════════════════════════════════════════

phases = [
    ("1", "Étude\net analyse",         "Contexte OSINT\nML, état de l'art",   BLUE_DARK),
    ("2", "Conception",                "Architecture\nmulti-tenant",           BLUE_MID),
    ("3", "Collecte &\npréparation",   "Feodo, Tranco,\nURLhaus, Edgephish",   TEAL),
    ("4", "Machine\nLearning",         "XGBoost, ExtraTrees\nSHAP, validation",GREEN),
    ("5", "Développement\nplateforme", "FastAPI, React\nPostgreSQL, JWT",      ORANGE),
    ("6", "Intégration\nML + LLM",     "ml_bridge, LLM\nOpenAI/Groq/Ollama",  PURPLE),
    ("7", "Tests &\nvalidation",       "Holdout, audit\nprotocole strict",     BLUE_DARK),
]

fig, ax = plt.subplots(figsize=(16, 4.5))
fig.patch.set_facecolor(BG)
ax.set_facecolor(BG)
ax.axis("off")
ax.set_xlim(0, 16)
ax.set_ylim(0, 4.5)

BOX_W = 1.8
BOX_H = 3.0
GAP   = 0.42
Y0    = 0.75

for i, (num, titre, detail, color) in enumerate(phases):
    x0 = 0.3 + i * (BOX_W + GAP)
    xc = x0 + BOX_W / 2

    # Ombre
    shadow = FancyBboxPatch((x0 + 0.05, Y0 - 0.05), BOX_W, BOX_H,
                             boxstyle="round,pad=0,rounding_size=0.12",
                             facecolor="#cccccc", linewidth=0, alpha=0.4, zorder=1)
    ax.add_patch(shadow)

    # Corps
    body = FancyBboxPatch((x0, Y0), BOX_W, BOX_H,
                           boxstyle="round,pad=0,rounding_size=0.12",
                           facecolor="white", edgecolor=color, linewidth=2.0, zorder=2)
    ax.add_patch(body)

    # En-tête colorée
    header = FancyBboxPatch((x0, Y0 + BOX_H * 0.58), BOX_W, BOX_H * 0.42,
                             boxstyle="round,pad=0,rounding_size=0.12",
                             facecolor=color, linewidth=0, alpha=0.92, zorder=3)
    ax.add_patch(header)

    # Numéro
    ax.text(xc, Y0 + BOX_H * 0.87, num,
            ha="center", va="center", fontsize=15, fontweight="bold",
            color="white", zorder=5)

    # Titre
    ax.text(xc, Y0 + BOX_H * 0.70, titre,
            ha="center", va="center", fontsize=8.5, fontweight="bold",
            color="white", zorder=5, multialignment="center")

    # Détail
    ax.text(xc, Y0 + BOX_H * 0.27, detail,
            ha="center", va="center", fontsize=7.5, color="#444444",
            zorder=5, multialignment="center", linespacing=1.5)

    # Flèche
    if i < len(phases) - 1:
        x_next = x0 + BOX_W + GAP
        ax.annotate("", xy=(x_next - 0.04, Y0 + BOX_H / 2),
                    xytext=(x0 + BOX_W + 0.04, Y0 + BOX_H / 2),
                    arrowprops=dict(arrowstyle="-|>", color="#888888",
                                    lw=2.0, mutation_scale=18), zorder=6)

ax.set_title("Démarche du projet — approche itérative en 7 phases",
             fontsize=12, fontweight="bold", color=TXT, pad=14)
fig.text(0.5, 0.01,
         "Fig. VI.1 — Diagramme de la démarche du stage.",
         ha="center", fontsize=8.5, color="#555555", style="italic")

plt.tight_layout(rect=[0, 0.04, 1, 1])
plt.savefig(f"{OUT}/fig_vi1_demarche.png", dpi=150, bbox_inches="tight", facecolor=BG)
plt.savefig(f"{OUT}/fig_vi1_demarche.svg", bbox_inches="tight", facecolor=BG)
plt.close()
print("  ✔  fig_vi1_demarche")


# ══════════════════════════════════════════════════════════════════════════════
# FIG VI.2 — Tableau des technologies (rendu graphique)
# ══════════════════════════════════════════════════════════════════════════════

rows = [
    # Composant, Technologie/outil, Rôle
    ("Backend API",          "Python 3 · FastAPI",                   "Serveur HTTP asynchrone, routes REST, dispatch scrapers"),
    ("Base de données",      "PostgreSQL · SQLAlchemy",              "Persistance investigations, alertes, utilisateurs, cache OSINT"),
    ("Authentification",     "JWT (HS256) · bcrypt",                 "Tokens d'accès, hachage mots de passe, contrôle RBAC"),
    ("Multi-tenant",         "Architecture org-scoped",              "Isolation des données par organisation (scopage org_id)"),
    ("Collecte OSINT",       "VirusTotal · Shodan · AbuseIPDB\n"
                             "AlienVault OTX · URLhaus · WHOIS",    "Interrogation des sources de renseignement sur menaces"),
    ("Cache OSINT",          "Table osint_cache (PostgreSQL)",        "Réduction des appels API, TTL configurable par source"),
    ("Machine Learning",     "XGBoost · ExtraTrees · LightGBM\n"
                             "scikit-learn · SHAP · joblib",        "Classification IP, domaine, URL ; explainabilité SHAP"),
    ("Préparation données",  "pandas · numpy · Feodo · Tranco\n"
                             "URLhaus · Edgephish",                 "Construction et validation des datasets d'entraînement"),
    ("LLM / Génération",     "OpenAI · Groq · Ollama (local)",       "Synthèse narrative, plan d'action, explication utilisateur"),
    ("Graphe IOC",           "Neo4j · ioc_nodes / ioc_edges",        "Représentation des relations entre indicateurs de compromission"),
    ("Monitoring",           "APScheduler",                          "Vérification périodique des cibles surveillées"),
    ("Notifications",        "SMTP · Slack webhooks",                "Alertes email et messagerie instantanée"),
    ("Frontend",             "React · Vite",                         "Interface web — investigations, dashboard, graphe IOC"),
    ("Gestion du code",      "Git",                                  "Versionnement, traçabilité des développements"),
]

n = len(rows)
col_widths = [3.2, 4.8, 7.5]
HEADER_H   = 0.52
ROW_H      = 0.44
fig_h = HEADER_H + n * ROW_H + 0.8

fig, ax = plt.subplots(figsize=(sum(col_widths) + 0.4, fig_h))
fig.patch.set_facecolor(BG)
ax.set_facecolor(BG)
ax.axis("off")

total_w = sum(col_widths)
ax.set_xlim(0, total_w)
ax.set_ylim(0, fig_h)

headers = ["Composant", "Technologie / outil", "Rôle"]
col_colors = ["#1565c0", "#1976d2", "#1976d2"]

# En-tête
y_header = fig_h - HEADER_H - 0.1
x = 0
for j, (hdr, cw, cc) in enumerate(zip(headers, col_widths, col_colors)):
    rect = FancyBboxPatch((x + 0.04, y_header), cw - 0.08, HEADER_H,
                           boxstyle="round,pad=0,rounding_size=0.05",
                           facecolor=cc, edgecolor="white", linewidth=1.0)
    ax.add_patch(rect)
    ax.text(x + cw / 2, y_header + HEADER_H / 2, hdr,
            ha="center", va="center", fontsize=9.5, fontweight="bold", color="white")
    x += cw

# Lignes
for i, (comp, tech, role) in enumerate(rows):
    y_row = y_header - (i + 1) * ROW_H
    bg_color = "#e3f2fd" if i % 2 == 0 else "#fafafa"
    x = 0
    for j, (val, cw) in enumerate(zip([comp, tech, role], col_widths)):
        rect = FancyBboxPatch((x + 0.04, y_row + 0.02), cw - 0.08, ROW_H - 0.04,
                               boxstyle="round,pad=0,rounding_size=0.03",
                               facecolor=bg_color, edgecolor="#cccccc", linewidth=0.5)
        ax.add_patch(rect)
        color_txt = BLUE_DARK if j == 0 else TXT
        fw = "bold" if j == 0 else "normal"
        ax.text(x + 0.18, y_row + ROW_H / 2, val,
                ha="left", va="center", fontsize=7.8,
                color=color_txt, fontweight=fw, linespacing=1.3)
        x += cw

ax.set_title("Technologies utilisées dans la plateforme",
             fontsize=12, fontweight="bold", color=TXT, pad=10, y=1.0)
fig.text(0.5, 0.01,
         "Tab. VI.1 — Tableau des principales technologies et outils utilisés.",
         ha="center", fontsize=8.5, color="#555555", style="italic")

plt.tight_layout(rect=[0, 0.02, 1, 0.98])
plt.savefig(f"{OUT}/fig_vi2_technologies.png", dpi=150, bbox_inches="tight", facecolor=BG)
plt.savefig(f"{OUT}/fig_vi2_technologies.svg", bbox_inches="tight", facecolor=BG)
plt.close()
print("  ✔  fig_vi2_technologies")


# ══════════════════════════════════════════════════════════════════════════════
# FIG VI.3 — Planning Gantt S1–S8
# ══════════════════════════════════════════════════════════════════════════════

tasks = [
    # (tâche, S_début (0-indexé), durée en semaines, couleur)
    ("Étude et analyse",                  0, 1.5, BLUE_DARK),
    ("Conception architecture",           1, 1.5, BLUE_MID),
    ("Collecte / préparation données",    1.5, 2.5, TEAL),
    ("Entraînement et évaluation ML",     2.5, 2.5, GREEN),
    ("Développement backend",             3, 3.0, ORANGE),
    ("Développement frontend",            4, 2.5, "#ef6c00"),
    ("Intégration ML + LLM",              5, 2.0, PURPLE),
    ("Tests et validation",               6, 1.5, "#c62828"),
    ("Documentation / rapport",           6.5, 1.5, "#37474f"),
]

n_tasks  = len(tasks)
n_weeks  = 8
fig_w    = 14
row_h    = 0.52
top_pad  = 0.8
bot_pad  = 0.5
fig_h    = top_pad + n_tasks * row_h + bot_pad

fig, ax = plt.subplots(figsize=(fig_w, fig_h))
fig.patch.set_facecolor(BG)
ax.set_facecolor(BG)

left_margin = 3.4   # largeur réservée aux étiquettes (en unités data)
total_width = n_weeks

ax.set_xlim(-left_margin, total_width)
ax.set_ylim(-0.3, n_tasks * row_h + top_pad)
ax.axis("off")

# Titre
ax.text(-left_margin / 2, n_tasks * row_h + top_pad - 0.1,
        "Planning du stage — 8 semaines",
        ha="center", va="top", fontsize=12, fontweight="bold", color=TXT)

# En-têtes semaines
for s in range(n_weeks):
    xc = s + 0.5
    ax.text(xc, n_tasks * row_h + 0.35, f"S{s+1}",
            ha="center", va="center", fontsize=9.5, fontweight="bold", color=TXT)
    # Bande verticale alternée
    ax.axvspan(s, s + 1, ymin=0, ymax=1,
               facecolor="#f0f4f8" if s % 2 == 0 else BG, alpha=0.5, zorder=0)

# Grille verticale légère
for s in range(n_weeks + 1):
    ax.axvline(s, color="#dddddd", lw=0.7, zorder=1)

# Barres de tâches
for i, (task, start, dur, color) in enumerate(reversed(tasks)):
    y = i * row_h + 0.05
    bar_h = row_h * 0.65

    # Label tâche (à gauche)
    ax.text(-0.15, y + bar_h / 2, task,
            ha="right", va="center", fontsize=8.5, color=TXT)

    # Barre Gantt
    bar = FancyBboxPatch((start, y), dur, bar_h,
                          boxstyle="round,pad=0,rounding_size=0.08",
                          facecolor=color, edgecolor="white", linewidth=1.0,
                          alpha=0.88, zorder=3)
    ax.add_patch(bar)

    # Label durée sur la barre
    label_dur = f"{int(dur*7)} j" if dur < 1 else f"{dur:.1f} sem."
    ax.text(start + dur / 2, y + bar_h / 2, label_dur,
            ha="center", va="center", fontsize=7.5,
            color="white", fontweight="bold", zorder=4)

fig.text(0.5, 0.01,
         "Fig. VI.3 — Planning prévisionnel du stage (S = semaine). "
         "Les durées reflètent l'ordre logique de réalisation ; les tâches se chevauchent partiellement.",
         ha="center", fontsize=8, color="#555555", style="italic")

plt.tight_layout(rect=[0, 0.04, 1, 1])
plt.savefig(f"{OUT}/fig_vi3_gantt.png", dpi=150, bbox_inches="tight", facecolor=BG)
plt.savefig(f"{OUT}/fig_vi3_gantt.svg", bbox_inches="tight", facecolor=BG)
plt.close()
print("  ✔  fig_vi3_gantt")

print(f"\nTerminé — 3 visuels dans {OUT}/")
