"""
Architecture technique globale de la plateforme OSINT
Fig. 5.1 — Paysage A4, style académique, flèches annotées, sans logos
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import matplotlib.patheffects as pe
import numpy as np

OUT = "data/figures/pfe/fig51_architecture.png"
OUT_SVG = "data/figures/pfe/fig51_architecture.svg"

# ── Palette ──────────────────────────────────────────────────────────────────
C_BG          = "#FFFFFF"
C_USER        = "#1A237E"      # bleu très foncé
C_FRONTEND_BG = "#1565C0"      # bleu foncé
C_FRONTEND_FG = "#FFFFFF"
C_BACKEND_BG  = "#0D47A1"      # bleu très foncé — fond section backend
C_BACKEND_HDR = "#1565C0"
C_MODULE_BG   = "#1976D2"      # bleu moyen — modules internes
C_MODULE_BDR  = "#BBDEFB"      # bord bleu clair
C_MODULE_TXT  = "#FFFFFF"
C_DB_BG       = "#263238"      # gris bleu foncé
C_DB_FG       = "#FFFFFF"
C_DB_ITEM_BG  = "#37474F"
C_EXT_BG      = "#ECEFF1"      # gris très clair
C_EXT_BDR     = "#90A4AE"
C_EXT_TXT     = "#1A237E"
C_ARROW       = "#1565C0"
C_ARROW_EXT   = "#546E7A"
C_LABEL_BG    = "#E3F2FD"
C_LABEL_TXT   = "#0D47A1"
C_HIGHLIGHT   = "#FF6F00"      # orange accent — flèche principale
C_GREEN       = "#2E7D32"
C_READONLY    = "#EF9A9A"      # rouge pastel — "Lecture seule"

FIG_W, FIG_H = 20, 13.5

fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))
fig.patch.set_facecolor(C_BG)
ax.set_facecolor(C_BG)
ax.set_xlim(0, FIG_W)
ax.set_ylim(0, FIG_H)
ax.axis("off")


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def rounded_box(ax, x, y, w, h, fc, ec, lw=1.5, radius=0.25, alpha=1.0, zorder=2):
    p = FancyBboxPatch((x, y), w, h,
                       boxstyle=f"round,pad=0,rounding_size={radius}",
                       facecolor=fc, edgecolor=ec, linewidth=lw,
                       alpha=alpha, zorder=zorder)
    ax.add_patch(p)
    return p


def label(ax, x, y, txt, fs=9, color="#FFFFFF", fw="normal",
          ha="center", va="center", zorder=5, wrap=False):
    ax.text(x, y, txt, fontsize=fs, color=color, fontweight=fw,
            ha=ha, va=va, zorder=zorder,
            multialignment="center",
            linespacing=1.35)


def arrow(ax, x1, y1, x2, y2, color=C_ARROW, lw=1.6,
          arrowstyle="-|>", mutation=14, zorder=6,
          connectionstyle="arc3,rad=0.0"):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(
                    arrowstyle=arrowstyle,
                    color=color,
                    lw=lw,
                    mutation_scale=mutation,
                    connectionstyle=connectionstyle,
                ), zorder=zorder)


def arrow_label(ax, x, y, txt, color=C_LABEL_TXT, fs=7.2, bg=C_LABEL_BG,
                ha="center", va="center", zorder=8):
    ax.text(x, y, txt, fontsize=fs, color=color, ha=ha, va=va,
            fontweight="bold", zorder=zorder,
            bbox=dict(boxstyle="round,pad=0.18", fc=bg, ec=color,
                      lw=0.7, alpha=0.92))


# ─────────────────────────────────────────────────────────────────────────────
# TITRE
# ─────────────────────────────────────────────────────────────────────────────
ax.text(FIG_W / 2, 13.15,
        "Architecture technique globale de la plateforme",
        fontsize=14, fontweight="bold", color=C_USER,
        ha="center", va="center", zorder=10)

ax.axhline(12.9, xmin=0.03, xmax=0.97, color="#90A4AE", lw=0.8)


# ─────────────────────────────────────────────────────────────────────────────
# UTILISATEUR  (top center)
# ─────────────────────────────────────────────────────────────────────────────
U_X, U_Y, U_W, U_H = 8.6, 12.0, 2.8, 0.72
rounded_box(ax, U_X, U_Y, U_W, U_H, C_USER, C_USER, lw=0, radius=0.2, zorder=4)
label(ax, U_X + U_W/2, U_Y + U_H/2 + 0.04, "Utilisateur", fs=9.5, fw="bold", zorder=6)
label(ax, U_X + U_W/2, U_Y + U_H/2 - 0.16, "Navigateur Web", fs=7.5,
      color="#BBDEFB", zorder=6)


# ─────────────────────────────────────────────────────────────────────────────
# FRONTEND
# ─────────────────────────────────────────────────────────────────────────────
FE_X, FE_Y, FE_W, FE_H = 7.2, 10.35, 5.6, 1.35
rounded_box(ax, FE_X, FE_Y, FE_W, FE_H, "#1565C0", "#BBDEFB", lw=1.5, radius=0.28, zorder=3)
label(ax, FE_X + FE_W/2, FE_Y + FE_H - 0.28, "FRONTEND WEB",
      fs=9.5, fw="bold", color="#FFFFFF", zorder=6)

# Trois badges internes
for i, (txt, sub) in enumerate([("React + Vite", "SPA"), ("Axios", "HTTP"), ("JWT", "Auth")]):
    bx = FE_X + 0.55 + i * 1.68
    by = FE_Y + 0.12
    rounded_box(ax, bx, by, 1.45, 0.62, "#1976D2", "#BBDEFB", lw=1.0, radius=0.15, zorder=5)
    label(ax, bx + 0.725, by + 0.38, txt, fs=8, fw="bold", color="#FFFFFF", zorder=7)
    label(ax, bx + 0.725, by + 0.16, sub, fs=6.8, color="#BBDEFB", zorder=7)


# ─────────────────────────────────────────────────────────────────────────────
# BACKEND section
# ─────────────────────────────────────────────────────────────────────────────
BE_X, BE_Y, BE_W, BE_H = 0.4, 5.0, 19.2, 5.05
rounded_box(ax, BE_X, BE_Y, BE_W, BE_H, "#E3F2FD", "#1565C0", lw=2.0, radius=0.35,
            alpha=1.0, zorder=2)
# En-tête backend
rounded_box(ax, BE_X, BE_Y + BE_H - 0.62, BE_W, 0.62,
            C_BACKEND_BG, C_BACKEND_BG, lw=0, radius=0.35, zorder=3)
label(ax, BE_X + BE_W/2, BE_Y + BE_H - 0.3,
      "BACKEND — FastAPI",
      fs=11, fw="bold", color="#FFFFFF", zorder=6)

# ── 6 modules internes ───────────────────────────────────────────────────────
# Layout : 6 modules en deux rangées de 3 (rangée haute et basse)
# Rangée haute  : OSINT | Machine Learning | Score de risque
# Rangée basse  : LLM   | Monitoring       | IOC + Reporting

MOD_W  = 2.85
MOD_H  = 1.68
ROW1_Y = BE_Y + 2.92
ROW2_Y = BE_Y + 0.95
COLS   = [BE_X + 0.35, BE_X + 3.58, BE_X + 6.82,
          BE_X + 10.1, BE_X + 13.35, BE_X + 16.0]

# ── Module 1 : OSINT ─────────────────────────────────────────────────────────
M1X = COLS[0]; M1Y = ROW1_Y
rounded_box(ax, M1X, M1Y, MOD_W, MOD_H, "#1565C0", "#BBDEFB", lw=1.2, radius=0.2, zorder=4)
rounded_box(ax, M1X, M1Y + MOD_H - 0.42, MOD_W, 0.42,
            "#0D47A1", "#0D47A1", lw=0, radius=0.2, zorder=5)
label(ax, M1X + MOD_W/2, M1Y + MOD_H - 0.2, "OSINT", fs=9, fw="bold", zorder=7)
for i, t in enumerate(["Collecte", "Cache TTL", "FRESH/STALE"]):
    label(ax, M1X + MOD_W/2, M1Y + 1.08 - i*0.33, t, fs=7.5, color="#BBDEFB", zorder=7)

# ── Module 2 : Machine Learning ──────────────────────────────────────────────
M2X = COLS[1]; M2Y = ROW1_Y
rounded_box(ax, M2X, M2Y, MOD_W, MOD_H, "#1565C0", "#BBDEFB", lw=1.2, radius=0.2, zorder=4)
rounded_box(ax, M2X, M2Y + MOD_H - 0.42, MOD_W, 0.42,
            "#0D47A1", "#0D47A1", lw=0, radius=0.2, zorder=5)
label(ax, M2X + MOD_W/2, M2Y + MOD_H - 0.2, "MACHINE LEARNING", fs=8.5, fw="bold", zorder=7)
for i, t in enumerate(["XGBoost (IP, URL)", "ExtraTrees (Domain)", "SHAP"]):
    label(ax, M2X + MOD_W/2, M2Y + 1.08 - i*0.33, t, fs=7.5, color="#BBDEFB", zorder=7)

# ── Module 3 : Score de risque ────────────────────────────────────────────────
M3X = COLS[2]; M3Y = ROW1_Y
rounded_box(ax, M3X, M3Y, MOD_W, MOD_H, "#1565C0", "#BBDEFB", lw=1.2, radius=0.2, zorder=4)
rounded_box(ax, M3X, M3Y + MOD_H - 0.42, MOD_W, 0.42,
            "#0D47A1", "#0D47A1", lw=0, radius=0.2, zorder=5)
label(ax, M3X + MOD_W/2, M3Y + MOD_H - 0.2, "SCORE DE RISQUE", fs=8.5, fw="bold", zorder=7)
for i, t in enumerate(["Niveau (LOW→CRITICAL)", "Matrice ML × OSINT", "Décision finale"]):
    label(ax, M3X + MOD_W/2, M3Y + 1.08 - i*0.33, t, fs=7.5, color="#BBDEFB", zorder=7)

# ── Module 4 : LLM ────────────────────────────────────────────────────────────
M4X = COLS[3]; M4Y = ROW1_Y
rounded_box(ax, M4X, M4Y, MOD_W, MOD_H, "#1565C0", "#BBDEFB", lw=1.2, radius=0.2, zorder=4)
rounded_box(ax, M4X, M4Y + MOD_H - 0.42, MOD_W, 0.42,
            "#0D47A1", "#0D47A1", lw=0, radius=0.2, zorder=5)
label(ax, M4X + MOD_W/2, M4Y + MOD_H - 0.2, "LLM", fs=9, fw="bold", zorder=7)
for i, t in enumerate(["Recommandations", "Plan d'action", "Explication"]):
    label(ax, M4X + MOD_W/2, M4Y + 1.08 - i*0.33, t, fs=7.5, color="#BBDEFB", zorder=7)
# Badge "Lecture seule"
rounded_box(ax, M4X + 0.18, M4Y + 0.08, 2.48, 0.32,
            "#C62828", "#FFCDD2", lw=0.8, radius=0.1, zorder=6)
label(ax, M4X + MOD_W/2, M4Y + 0.24, "Lecture seule — pas de calcul",
      fs=6.5, fw="bold", color="#FFCDD2", zorder=8)

# ── Module 5 : Monitoring ─────────────────────────────────────────────────────
M5X = COLS[4]; M5Y = ROW1_Y
rounded_box(ax, M5X, M5Y, MOD_W, MOD_H, "#1565C0", "#BBDEFB", lw=1.2, radius=0.2, zorder=4)
rounded_box(ax, M5X, M5Y + MOD_H - 0.42, MOD_W, 0.42,
            "#0D47A1", "#0D47A1", lw=0, radius=0.2, zorder=5)
label(ax, M5X + MOD_W/2, M5Y + MOD_H - 0.2, "MONITORING", fs=9, fw="bold", zorder=7)
for i, t in enumerate(["APScheduler", "Vérif. périodique", "Alertes transitions"]):
    label(ax, M5X + MOD_W/2, M5Y + 1.08 - i*0.33, t, fs=7.5, color="#BBDEFB", zorder=7)

# ── Module 6 : IOC + Reporting (double compact) ───────────────────────────────
M6X = COLS[5]; M6Y = ROW1_Y
SUB_W = 1.35
# IOC
rounded_box(ax, M6X, M6Y, SUB_W, MOD_H, "#1565C0", "#BBDEFB", lw=1.2, radius=0.2, zorder=4)
rounded_box(ax, M6X, M6Y + MOD_H - 0.42, SUB_W, 0.42,
            "#0D47A1", "#0D47A1", lw=0, radius=0.2, zorder=5)
label(ax, M6X + SUB_W/2, M6Y + MOD_H - 0.2, "IOC", fs=8.5, fw="bold", zorder=7)
for i, t in enumerate(["Graphe", "Nœuds", "Arêtes"]):
    label(ax, M6X + SUB_W/2, M6Y + 1.08 - i*0.33, t, fs=7.5, color="#BBDEFB", zorder=7)
# Reporting
rounded_box(ax, M6X + SUB_W + 0.12, M6Y, SUB_W, MOD_H, "#1565C0", "#BBDEFB",
            lw=1.2, radius=0.2, zorder=4)
rounded_box(ax, M6X + SUB_W + 0.12, M6Y + MOD_H - 0.42, SUB_W, 0.42,
            "#0D47A1", "#0D47A1", lw=0, radius=0.2, zorder=5)
label(ax, M6X + SUB_W + 0.12 + SUB_W/2, M6Y + MOD_H - 0.2, "RAPPORTS",
      fs=8, fw="bold", zorder=7)
for i, t in enumerate(["HTML/PDF", "Monitoring", "Synthèse LLM"]):
    label(ax, M6X + SUB_W + 0.12 + SUB_W/2, M6Y + 1.08 - i*0.33,
          t, fs=7.5, color="#BBDEFB", zorder=7)

# ── Rangée basse — Auth + RBAC + Multi-tenant ─────────────────────────────────
AUTH_X = BE_X + 0.35; AUTH_Y = ROW2_Y
AUTH_W = 6.0; AUTH_H = 0.75
rounded_box(ax, AUTH_X, AUTH_Y, AUTH_W, AUTH_H, "#0D47A1", "#BBDEFB",
            lw=1.0, radius=0.18, zorder=4)
label(ax, AUTH_X + AUTH_W/2, AUTH_Y + AUTH_H/2 + 0.06,
      "Auth · RBAC · Multi-tenant",
      fs=8.5, fw="bold", color="#FFFFFF", zorder=7)
label(ax, AUTH_X + AUTH_W/2, AUTH_Y + AUTH_H/2 - 0.15,
      "JWT HS256 · bcrypt · 4 rôles · org_id isolation",
      fs=7, color="#BBDEFB", zorder=7)

# Investigation pipeline
PIPE_X = BE_X + 7.0; PIPE_Y = ROW2_Y
PIPE_W = 12.1; PIPE_H = 0.75
rounded_box(ax, PIPE_X, PIPE_Y, PIPE_W, PIPE_H, "#1976D2", "#BBDEFB",
            lw=1.0, radius=0.18, zorder=4)
label(ax, PIPE_X + PIPE_W/2, PIPE_Y + PIPE_H/2 + 0.06,
      "Pipeline Investigation",
      fs=8.5, fw="bold", color="#FFFFFF", zorder=7)
label(ax, PIPE_X + PIPE_W/2, PIPE_Y + PIPE_H/2 - 0.15,
      "Détection cible → Scrapers → ML Bridge → Alertes → IOC → TargetHistory",
      fs=7, color="#BBDEFB", zorder=7)


# ─────────────────────────────────────────────────────────────────────────────
# DATABASE
# ─────────────────────────────────────────────────────────────────────────────
DB_X, DB_Y, DB_W, DB_H = 0.4, 2.8, 19.2, 1.85
rounded_box(ax, DB_X, DB_Y, DB_W, DB_H, "#263238", "#546E7A", lw=2.0, radius=0.3, zorder=3)
rounded_box(ax, DB_X, DB_Y + DB_H - 0.48, DB_W, 0.48,
            "#37474F", "#37474F", lw=0, radius=0.3, zorder=4)
label(ax, DB_X + DB_W/2, DB_Y + DB_H - 0.22,
      "POSTGRESQL", fs=11, fw="bold", color="#FFFFFF", zorder=6)

db_items = [
    "Investigations", "Alertes", "Monitoring", "IOC",
    "Utilisateurs", "Cache OSINT", "Rapports", "Organisations"
]
item_w = (DB_W - 1.0) / len(db_items)
for i, item in enumerate(db_items):
    ix = DB_X + 0.5 + i * item_w
    iy = DB_Y + 0.22
    rounded_box(ax, ix, iy, item_w - 0.12, 0.88,
                "#37474F", "#546E7A", lw=0.8, radius=0.12, zorder=5)
    label(ax, ix + (item_w - 0.12)/2, iy + 0.44, item,
          fs=7.8, color="#ECEFF1", fw="bold", zorder=7)


# ─────────────────────────────────────────────────────────────────────────────
# EXTERNAL SERVICES (3 groupes)
# ─────────────────────────────────────────────────────────────────────────────
EXT_Y = 0.18
EXT_H = 2.3

# OSINT Sources
OS_X = 0.4; OS_W = 9.0
rounded_box(ax, OS_X, EXT_Y, OS_W, EXT_H, C_EXT_BG, C_EXT_BDR, lw=1.2, radius=0.25, zorder=3)
rounded_box(ax, OS_X, EXT_Y + EXT_H - 0.44, OS_W, 0.44,
            "#546E7A", "#546E7A", lw=0, radius=0.25, zorder=4)
label(ax, OS_X + OS_W/2, EXT_Y + EXT_H - 0.2,
      "SOURCES OSINT", fs=9, fw="bold", color="#FFFFFF", zorder=6)
osint_names = ["VirusTotal", "Shodan", "AbuseIPDB", "OTX", "URLhaus", "WHOIS", "Hunter.io", "Sherlock"]
cols_os = 4
for i, n in enumerate(osint_names):
    col = i % cols_os; row = i // cols_os
    bx = OS_X + 0.22 + col * 2.15
    by = EXT_Y + 0.22 + (1 - row) * 0.74
    rounded_box(ax, bx, by, 1.9, 0.56, "#FFFFFF", "#90A4AE", lw=0.8, radius=0.1, zorder=5)
    label(ax, bx + 0.95, by + 0.28, n, fs=8, color=C_EXT_TXT, fw="bold", zorder=7)

# LLM Services
LLM_X = 9.7; LLM_W = 4.5
rounded_box(ax, LLM_X, EXT_Y, LLM_W, EXT_H, C_EXT_BG, C_EXT_BDR, lw=1.2, radius=0.25, zorder=3)
rounded_box(ax, LLM_X, EXT_Y + EXT_H - 0.44, LLM_W, 0.44,
            "#546E7A", "#546E7A", lw=0, radius=0.25, zorder=4)
label(ax, LLM_X + LLM_W/2, EXT_Y + EXT_H - 0.2,
      "SERVICES LLM", fs=9, fw="bold", color="#FFFFFF", zorder=6)
for i, n in enumerate(["OpenAI", "Groq", "Ollama"]):
    bx = LLM_X + 0.22
    by = EXT_Y + 0.22 + (2 - i) * 0.55
    rounded_box(ax, bx, by, LLM_W - 0.44, 0.46, "#FFFFFF", "#90A4AE", lw=0.8, radius=0.1, zorder=5)
    label(ax, LLM_X + LLM_W/2, by + 0.23, n, fs=8.5, color=C_EXT_TXT, fw="bold", zorder=7)

# Notifications
NOT_X = 14.5; NOT_W = 5.1
rounded_box(ax, NOT_X, EXT_Y, NOT_W, EXT_H, C_EXT_BG, C_EXT_BDR, lw=1.2, radius=0.25, zorder=3)
rounded_box(ax, NOT_X, EXT_Y + EXT_H - 0.44, NOT_W, 0.44,
            "#546E7A", "#546E7A", lw=0, radius=0.25, zorder=4)
label(ax, NOT_X + NOT_W/2, EXT_Y + EXT_H - 0.2,
      "NOTIFICATIONS", fs=9, fw="bold", color="#FFFFFF", zorder=6)
for i, (n, sub) in enumerate([("SMTP", "Email"), ("Slack", "Webhook")]):
    bx = NOT_X + 0.22
    by = EXT_Y + 0.22 + (1 - i) * 0.88
    rounded_box(ax, bx, by, NOT_W - 0.44, 0.72, "#FFFFFF", "#90A4AE", lw=0.8, radius=0.1, zorder=5)
    label(ax, NOT_X + NOT_W/2, by + 0.44, n, fs=9, color=C_EXT_TXT, fw="bold", zorder=7)
    label(ax, NOT_X + NOT_W/2, by + 0.22, sub, fs=7.5, color="#546E7A", zorder=7)


# ─────────────────────────────────────────────────────────────────────────────
# ARROWS
# ─────────────────────────────────────────────────────────────────────────────

# Utilisateur → Frontend
arrow(ax, U_X + U_W/2, U_Y, U_X + U_W/2, FE_Y + FE_H, C_ARROW, lw=2.0, mutation=16)
arrow_label(ax, U_X + U_W/2 + 0.55, (U_Y + FE_Y + FE_H)/2, "Accès", fs=7.5)

# Frontend → Backend
arrow(ax, FE_X + FE_W/2, FE_Y, FE_X + FE_W/2, BE_Y + BE_H,
      C_HIGHLIGHT, lw=2.2, mutation=16)
arrow_label(ax, FE_X + FE_W/2 + 0.85, (FE_Y + BE_Y + BE_H)/2,
            "API REST / JSON", fs=7.5, color="#E65100", bg="#FFF3E0")

# Backend → PostgreSQL
arrow(ax, BE_X + BE_W/2, BE_Y, BE_X + BE_W/2, DB_Y + DB_H,
      C_ARROW, lw=2.0, mutation=14)
arrow_label(ax, BE_X + BE_W/2 + 0.8, (BE_Y + DB_Y + DB_H)/2,
            "Persistance", fs=7.5)

# PostgreSQL → Backend (retour)
arrow(ax, BE_X + BE_W/2 - 1.0, DB_Y + DB_H,
      BE_X + BE_W/2 - 1.0, BE_Y,
      "#546E7A", lw=1.4, mutation=12)
arrow_label(ax, BE_X + BE_W/2 - 2.1, (BE_Y + DB_Y + DB_H)/2,
            "Lecture", fs=7.5, bg="#ECEFF1", color="#546E7A")

# OSINT → External OSINT Sources
arrow(ax, M1X + MOD_W/2, BE_Y, M1X + MOD_W/2, DB_Y + DB_H + (EXT_Y + EXT_H - DB_Y - DB_H)/2,
      "#546E7A", lw=1.6, mutation=13)
# Down to sources
arrow(ax, M1X + MOD_W/2,
      DB_Y + DB_H + (EXT_Y + EXT_H - DB_Y - DB_H)/2,
      OS_X + OS_W/2, EXT_Y + EXT_H,
      "#546E7A", lw=1.6, mutation=13, connectionstyle="arc3,rad=0.2")
arrow_label(ax, 3.8, 2.42, "Requêtes OSINT", fs=7.2, bg="#ECEFF1", color="#546E7A")

# OSINT → ML (interne)
ax.annotate("", xy=(M2X, M2Y + MOD_H/2),
            xytext=(M1X + MOD_W, M1Y + MOD_H/2),
            arrowprops=dict(arrowstyle="-|>", color="#FFFFFF", lw=1.5,
                            mutation_scale=12), zorder=6)
arrow_label(ax, (M1X + MOD_W + M2X)/2, M1Y + MOD_H/2 + 0.22,
            "Données enrichies", fs=6.8, bg="#1976D2", color="#FFFFFF")

# ML → Score (interne)
ax.annotate("", xy=(M3X, M3Y + MOD_H/2),
            xytext=(M2X + MOD_W, M2Y + MOD_H/2),
            arrowprops=dict(arrowstyle="-|>", color="#FFFFFF", lw=1.5,
                            mutation_scale=12), zorder=6)
arrow_label(ax, (M2X + MOD_W + M3X)/2, M2Y + MOD_H/2 + 0.22,
            "Prédiction", fs=6.8, bg="#1976D2", color="#FFFFFF")

# Score → LLM (interne)
ax.annotate("", xy=(M4X, M4Y + MOD_H/2),
            xytext=(M3X + MOD_W, M3Y + MOD_H/2),
            arrowprops=dict(arrowstyle="-|>", color="#FFFFFF", lw=1.5,
                            mutation_scale=12), zorder=6)
arrow_label(ax, (M3X + MOD_W + M4X)/2, M3Y + MOD_H/2 + 0.22,
            "Contexte", fs=6.8, bg="#1976D2", color="#FFFFFF")

# LLM → LLM external services
arrow(ax, M4X + MOD_W/2, BE_Y,
      LLM_X + LLM_W/2, EXT_Y + EXT_H,
      "#546E7A", lw=1.4, mutation=12, connectionstyle="arc3,rad=-0.1")
arrow_label(ax, 12.2, 2.42, "Requête LLM", fs=7.2, bg="#ECEFF1", color="#546E7A")

# Monitoring → OSINT (réanalyse)  — flèche courbe
ax.annotate("", xy=(M1X + MOD_W/2, M1Y),
            xytext=(M5X + MOD_W/2, M5Y),
            arrowprops=dict(arrowstyle="-|>", color="#FFF9C4", lw=1.5,
                            mutation_scale=11,
                            connectionstyle="arc3,rad=0.4"), zorder=6)
arrow_label(ax, (M1X + M5X)/2 + 1.0, M1Y - 0.5,
            "Réanalyse", fs=6.8, bg="#F57F17", color="#FFFFFF")

# Monitoring → Alertes (texte)
ax.annotate("", xy=(M5X + MOD_W, M5Y + MOD_H * 0.35),
            xytext=(M5X + MOD_W, M5Y + MOD_H * 0.35),
            arrowprops=dict(arrowstyle="-|>", color="#FFFFFF", lw=1.0,
                            mutation_scale=10), zorder=6)
arrow_label(ax, M5X + MOD_W + 0.3, M5Y + MOD_H * 0.35 - 0.18,
            "Changement\n→ Alertes", fs=6.5, bg="#1976D2", color="#FFFFFF")

# Score → IOC (extraction)
ax.annotate("", xy=(M6X + SUB_W/2, M6Y + MOD_H),
            xytext=(M3X + MOD_W/2, M3Y),
            arrowprops=dict(arrowstyle="-|>", color="#BBDEFB", lw=1.2,
                            mutation_scale=10,
                            connectionstyle="arc3,rad=-0.3"), zorder=6)
arrow_label(ax, M3X + MOD_W + 0.8, M3Y - 0.4,
            "Extraction IOC", fs=6.5, bg="#1976D2", color="#FFFFFF")

# PostgreSQL → Rapports
arrow(ax, DB_X + DB_W * 0.82, DB_Y,
      M6X + SUB_W + 0.12 + SUB_W/2, BE_Y,
      "#546E7A", lw=1.3, mutation=11, connectionstyle="arc3,rad=-0.2")
arrow_label(ax, 17.8, 4.42, "Génération", fs=6.8, bg="#ECEFF1", color="#546E7A")

# Reporting → Notifications
arrow(ax, M6X + SUB_W + 0.12 + SUB_W/2, BE_Y,
      NOT_X + NOT_W/2, EXT_Y + EXT_H,
      "#546E7A", lw=1.3, mutation=11, connectionstyle="arc3,rad=0.2")
arrow_label(ax, 17.3, 2.42, "Notification", fs=7.2, bg="#ECEFF1", color="#546E7A")

# Réponse LLM → Frontend (recommandations)
ax.annotate("", xy=(FE_X + FE_W - 0.6, FE_Y),
            xytext=(M4X + MOD_W, M4Y + MOD_H * 0.8),
            arrowprops=dict(arrowstyle="-|>", color="#BBDEFB", lw=1.3,
                            mutation_scale=11,
                            connectionstyle="arc3,rad=-0.2"), zorder=6)
arrow_label(ax, 12.6, 8.6, "Recommandations", fs=7, bg="#1976D2", color="#FFFFFF")


# ─────────────────────────────────────────────────────────────────────────────
# LÉGENDE des sections
# ─────────────────────────────────────────────────────────────────────────────
legend_items = [
    ("#1565C0", "Frontend / Backend"),
    ("#263238", "Base de données PostgreSQL"),
    ("#546E7A", "Services externes"),
    ("#C62828", "Contrainte : LLM lecture seule"),
]
for i, (c, lbl) in enumerate(legend_items):
    lx = 0.55 + i * 4.85
    rounded_box(ax, lx, 0.02, 0.28, 0.18, c, c, lw=0, radius=0.04, zorder=8)
    ax.text(lx + 0.34, 0.11, lbl, fontsize=6.8, color="#37474F",
            va="center", ha="left", zorder=9)

# ─────────────────────────────────────────────────────────────────────────────
# SAVE
# ─────────────────────────────────────────────────────────────────────────────
plt.tight_layout(pad=0)
plt.savefig(OUT, dpi=180, bbox_inches="tight", facecolor=C_BG)
plt.savefig(OUT_SVG, bbox_inches="tight", facecolor=C_BG)
plt.close()
print(f"  ✔  {OUT}")
print(f"  ✔  {OUT_SVG}")
