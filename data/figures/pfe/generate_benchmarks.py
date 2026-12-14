"""
Génère les 3 figures benchmark (Domain, URL, IP) dans le style des figures PFE existantes.

Style de référence extrait de fig_benchmark_domain.svg :
  - fond axes  : #f8f9fa
  - fond figure: #ffffff
  - barres horizontales, edgecolor=#ffffff, lw=1.5
  - gridlines verticales, dasharray, alpha~0.35
  - palette par modèle du plus faible au plus fort (clair → foncé)
  - dpi=150, bbox_inches='tight'

Corrections intégrées après vérification des sources :
  1. URL : SAMPLE_SIZE = 20 000 (url_benchmark.py ligne SAMPLE_SIZE = 20_000)
           Le rapport écrit "40 000" est une erreur de transcription.
  2. IP  : 6 configurations testées (Config-A × 3 algos + Config-B × 3 algos)
           La figure ne montre que Config-A (benchmark de sélection).
           Config-B documentée séparément.
           Groupement : ASN (colonne `group`), fallback préfixe /24 si ASN absent (1,1 %).
  3. IP  : déséquilibre train/holdout : train=22,5 % malveillants, holdout=38,6 %
           sur split GroupShuffleSplit(rs=42), 27 338 / 3 791 IPs.

Sources des données :
  Domain : data/models/domain/domain_training_report.md  (CV StratifiedKFold n=5, train=34 038)
  URL    : data/processed/url_benchmark_report.md         (CV StratifiedKFold n=5, 20 000 URLs)
  IP     : data/processed/ip_model_comparison.md          (CV StratifiedGroupKFold n=5, Config-A)
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

OUT = "data/figures/pfe"

# ── Style commun ────────────────────────────────────────────────────────────
BG_AXES  = "#f8f9fa"
BG_FIG   = "#ffffff"
EDGE_BAR = "#ffffff"
GRAY_TXT = "#333333"

def _base_ax(ax):
    ax.set_facecolor(BG_AXES)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", linestyle="--", linewidth=0.8,
            color="#b0b0b0", alpha=0.35)
    ax.set_axisbelow(True)

def _annotate_bars(ax, bars, values, stds=None, offset=0.003):
    for i, (bar, val) in enumerate(zip(bars, values)):
        xval = bar.get_width()
        label = f"{val:.4f}"
        if stds and stds[i] is not None:
            label += f"\n±{stds[i]:.4f}"
        ax.text(xval + offset,
                bar.get_y() + bar.get_height() / 2,
                label, va="center", ha="left",
                fontsize=8.5, fontweight="bold", color=GRAY_TXT)

def _save(fig, name):
    fig.savefig(f"{OUT}/{name}.png", dpi=150, bbox_inches="tight",
                facecolor=BG_FIG)
    fig.savefig(f"{OUT}/{name}.svg", bbox_inches="tight",
                facecolor=BG_FIG)
    plt.close(fig)
    print(f"  ✔  {OUT}/{name}.png/.svg")


# ══════════════════════════════════════════════════════════════════════════════
# FIG BENCHMARK DOMAIN
# Source : domain_training_report.md — CV StratifiedKFold(5), test_size=0.2
# 4 algorithmes, 65 features (13 num + 52 TLD OHE)
# ══════════════════════════════════════════════════════════════════════════════

dom_models = ["Logistic\nRegression", "Random\nForest",
              "HistGradient\nBoosting", "ExtraTrees"]
dom_auc    = [0.9009, 0.9179, 0.9220, 0.9199]
dom_auc_s  = [0.0044, 0.0036, 0.0034, 0.0037]
dom_f1     = [0.8187, 0.8475, 0.8486, 0.8495]
dom_recall = [0.7474, 0.7998, 0.7992, 0.7996]
dom_bacc   = [0.8296, 0.8505, 0.8520, 0.8531]
# Couleurs : du plus faible (clair) au plus fort (foncé)
# ExtraTrees retenu → couleur la plus marquée
DOM_COLORS = ["#ef9a9a", "#7986cb", "#42a5f5", "#1565c0"]

fig, axes = plt.subplots(1, 3, figsize=(13, 4.5))
fig.patch.set_facecolor(BG_FIG)

metrics_dom = [
    (dom_auc,    dom_auc_s,  "AUC-ROC CV ± std"),
    (dom_f1,     None,       "F1 pondéré CV"),
    (dom_recall, None,       "Recall CV"),
]

for ax, (vals, stds_list, xlabel) in zip(axes, metrics_dom):
    _base_ax(ax)
    y_pos = np.arange(len(dom_models))
    std_arr = stds_list if stds_list is not None else [None]*len(vals)

    bars = ax.barh(y_pos, vals, color=DOM_COLORS,
                   edgecolor=EDGE_BAR, linewidth=1.5, height=0.55)

    if stds_list is not None:
        for i, (bar, std) in enumerate(zip(bars, stds_list)):
            ax.errorbar(bar.get_width(),
                        bar.get_y() + bar.get_height() / 2,
                        xerr=std, fmt="none",
                        ecolor=GRAY_TXT, elinewidth=1.4, capsize=4)

    _annotate_bars(ax, bars, vals,
                   stds=stds_list if stds_list else None,
                   offset=0.002)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(dom_models, fontsize=9)
    ax.set_xlabel(xlabel, fontsize=9)
    x_max = max(vals) * 1.25 if stds_list is None else max(v+s for v,s in zip(vals,stds_list)) * 1.18
    ax.set_xlim(0, x_max)

# Annotation "retenu" sur ExtraTrees (rang 3 = index 3, barres non inversées)
axes[0].annotate("← retenu\n(score composite)", xy=(dom_auc[3], 3),
                 xytext=(0.87, 3.42), fontsize=7.5, color="#1565c0",
                 fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color="#1565c0", lw=1.2))

fig.suptitle(
    "Benchmark algorithmes — Modèle Domain\n"
    "CV StratifiedKFold(n=5) · 65 features · 34 038 domaines",
    fontsize=11, fontweight="bold", y=1.02)

fig.text(0.01, -0.04,
    "Source : domain_training_report.md — 4 algorithmes, split 80/20 stratifié, "
    "42 548 domaines (20 000 bénins / 22 548 malveillants). "
    "Sélection par score composite (0.30×AUC + 0.25×F1 + 0.25×Recall + 0.15×BalAcc + 0.05×(1−std)).",
    fontsize=6.5, color="gray", ha="left")

plt.tight_layout(rect=[0, 0.04, 1, 1])
_save(fig, "fig_benchmark_domain")


# ══════════════════════════════════════════════════════════════════════════════
# FIG BENCHMARK URL
# Source : url_benchmark_report.md — CV StratifiedKFold(5), 20 000 URLs
# CORRECTION : 20 000 URLs (SAMPLE_SIZE = 20_000 dans url_benchmark.py)
# ══════════════════════════════════════════════════════════════════════════════

url_models = ["Logistic\nRegression", "ExtraTrees", "Random\nForest", "XGBoost"]
url_auc    = [0.9365, 0.9669, 0.9775, 0.9853]
url_auc_s  = [0.0021, 0.0007, 0.0007, 0.0004]
url_f1     = [0.8567, 0.8870, 0.9226, 0.9367]
url_recall = [0.8599, 0.9493, 0.9514, 0.9489]   # recall phishing
url_bacc   = [0.8563, 0.8792, 0.9203, 0.9359]
URL_COLORS = ["#ef9a9a", "#7986cb", "#42a5f5", "#1565c0"]

fig, axes = plt.subplots(1, 3, figsize=(13, 4.5))
fig.patch.set_facecolor(BG_FIG)

metrics_url = [
    (url_auc,    url_auc_s,  "AUC-ROC CV ± std"),
    (url_f1,     None,       "F1 phishing CV"),
    (url_recall, None,       "Recall phishing CV"),
]

for ax, (vals, stds_list, xlabel) in zip(axes, metrics_url):
    _base_ax(ax)
    y_pos = np.arange(len(url_models))

    bars = ax.barh(y_pos, vals, color=URL_COLORS,
                   edgecolor=EDGE_BAR, linewidth=1.5, height=0.55)

    if stds_list is not None:
        for bar, std in zip(bars, stds_list):
            ax.errorbar(bar.get_width(),
                        bar.get_y() + bar.get_height() / 2,
                        xerr=std, fmt="none",
                        ecolor=GRAY_TXT, elinewidth=1.4, capsize=4)

    _annotate_bars(ax, bars, vals,
                   stds=stds_list if stds_list else None,
                   offset=0.002)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(url_models, fontsize=9)
    ax.set_xlabel(xlabel, fontsize=9)
    x_max = max(vals) * 1.22
    ax.set_xlim(0, x_max)

axes[0].annotate("← retenu\n(F1 max)", xy=(url_auc[3], 3),
                 xytext=(0.95, 3.42), fontsize=7.5, color="#1565c0",
                 fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color="#1565c0", lw=1.2))

fig.suptitle(
    "Benchmark algorithmes — Modèle URL\n"
    "CV StratifiedKFold(n=5) · 19 features lexicales + TLD OHE · 20 000 URLs",
    fontsize=11, fontweight="bold", y=1.02)

fig.text(0.01, -0.04,
    "Source : url_benchmark_report.md — 4 algorithmes, sous-échantillon stratifié 20 000 URLs "
    "(SAMPLE_SIZE=20_000, url_benchmark.py), train complet=271 778, holdout=67 945. "
    "Sélection par F1 phishing (critère principal). OHE fit par fold (handle_unknown='ignore').",
    fontsize=6.5, color="gray", ha="left")

plt.tight_layout(rect=[0, 0.04, 1, 1])
_save(fig, "fig_benchmark_url")


# ══════════════════════════════════════════════════════════════════════════════
# FIG BENCHMARK IP
# Source : ip_model_comparison.md — Config-A, CV StratifiedGroupKFold(n=5)
# CORRECTIONS :
#   - Config-A uniquement (Config-B avec country testée mais écartée — biais géo.)
#   - Groupement : ASN principal, fallback préfixe /24 (1,1 % des IPs sans ASN)
#   - Déséquilibre train/holdout : 22,5 % vs 38,6 % malveillants
# ══════════════════════════════════════════════════════════════════════════════

ip_models = ["XGBoost", "LightGBM", "Random\nForest"]
ip_auc    = [0.8701, 0.8702, 0.8808]
ip_auc_s  = [0.0818, 0.0818, 0.1005]
ip_f1     = [0.5408, 0.7322, 0.7317]   # seuil=0.50 non optimisé → XGB F1 bas
ip_recall = [0.5556, 0.7291, 0.7288]
# Couleurs : XGB (retenu final) → foncé malgré 3e AUC CV
# RF (rejeté holdout) → rouge, malgré meilleur AUC CV
IP_COLORS = ["#42a5f5", "#7986cb", "#ef9a9a"]   # XGB bleu, LGBM indigo, RF rouge/orange

fig, axes = plt.subplots(1, 3, figsize=(13, 4.5))
fig.patch.set_facecolor(BG_FIG)

metrics_ip = [
    (ip_auc,    ip_auc_s, "AUC-ROC CV ± std"),
    (ip_f1,     None,     "F1 pondéré CV"),
    (ip_recall, None,     "Recall CV"),
]

for ax, (vals, stds_list, xlabel) in zip(axes, metrics_ip):
    _base_ax(ax)
    y_pos = np.arange(len(ip_models))

    bars = ax.barh(y_pos, vals, color=IP_COLORS,
                   edgecolor=EDGE_BAR, linewidth=1.5, height=0.55)

    if stds_list is not None:
        for bar, std in zip(bars, stds_list):
            ax.errorbar(bar.get_width(),
                        bar.get_y() + bar.get_height() / 2,
                        xerr=std, fmt="none",
                        ecolor=GRAY_TXT, elinewidth=1.4, capsize=4)

    _annotate_bars(ax, bars, vals,
                   stds=stds_list if stds_list else None,
                   offset=0.002)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(ip_models, fontsize=9)
    ax.set_xlabel(xlabel, fontsize=9)
    ax.set_xlim(0, max(vals) * 1.28)

# Annotation RF : meilleur AUC CV mais rejeté sur holdout
axes[0].annotate("← meilleur AUC CV\nmais rejeté\n(inversion holdout)",
                 xy=(ip_auc[2], 2), xytext=(0.77, 2.42),
                 fontsize=7.5, color="#d62728", fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color="#d62728", lw=1.2))

# Annotation XGB : retenu après tuning
axes[0].annotate("← retenu\n(holdout AUC 0.7837)",
                 xy=(ip_auc[0], 0), xytext=(0.77, 0.0 - 0.55),
                 fontsize=7.5, color="#1565c0", fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color="#1565c0", lw=1.2))

# Note XGB F1 bas
axes[1].annotate("seuil=0.50\nnon optimisé\nà ce stade",
                 xy=(ip_f1[0], 0), xytext=(0.55, 0.55),
                 fontsize=7, color="#888888",
                 arrowprops=dict(arrowstyle="->", color="#aaaaaa", lw=1.0))

fig.suptitle(
    "Benchmark algorithmes — Modèle IP · Config-A (sans country)\n"
    "CV StratifiedGroupKFold(n=5) · 5 features · groupement ASN (fallback /24)",
    fontsize=11, fontweight="bold", y=1.02)

fig.text(0.01, -0.06,
    "Source : ip_model_comparison.md — Config-A, 3 algorithmes, "
    "StratifiedGroupKFold(n=5, rs=42), groupement par ASN (fallback préfixe /24 pour 1,1 % sans ASN).\n"
    "Train=27 338 IPs (22,5 % malveillants) · Holdout=3 791 IPs (38,6 % malveillants) — "
    "GroupShuffleSplit(rs=42). Config-B (+country) testée séparément, écartée (V Cramér=0,655).\n"
    "F1/Recall XGBoost bas en CV : seuil par défaut 0,50 non optimisé à ce stade (scale_pos_weight=ratio_train).",
    fontsize=6.5, color="gray", ha="left")

plt.tight_layout(rect=[0, 0.07, 1, 1])
_save(fig, "fig_benchmark_ip")

print("\nTerminé — 3 figures générées dans", OUT)
