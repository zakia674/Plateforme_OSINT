"""
Fig — Benchmark algorithmes IP
Même style que fig_benchmark_domain.png et fig_benchmark_url.png

Style extrait du SVG fig_benchmark_domain.svg :
  - fond axes : #f8f9fa
  - fond figure : #ffffff
  - barres horizontales, palette de rouge (#ef9a9a → #1565c0) pour domain,
    ici on utilise la même palette mais adaptée IP
  - gridlines vertical alpha=0.35, dasharray
  - edgecolor #ffffff, linewidth 1.5
  - figsize équivalente : ~531x265 pts → (7.4, 3.7) pouces à 72dpi → on fait (10, 4.5) à 150dpi

Source : ip_model_comparison.md — Config-A, StratifiedGroupKFold(n=5, rs=42)
  Random Forest   : AUC=0.8808±0.1005, F1_w=0.7317, Recall=0.7288
  LightGBM        : AUC=0.8702±0.0818, F1_w=0.7322, Recall=0.7291
  XGBoost         : AUC=0.8701±0.0818, F1_w=0.5408, Recall=0.5556
  (XGBoost retenu après tuning ; RF rejeté malgré meilleure AUC CV — inversion holdout)
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

OUT = "data/figures/pfe"

# ── Données (source : ip_model_comparison.md) ──────────────────────────────
models  = ["Random Forest", "LightGBM", "XGBoost"]
auc_cv  = [0.8808, 0.8702, 0.8701]
auc_std = [0.1005, 0.0818, 0.0818]
f1_w    = [0.7317, 0.7322, 0.5408]
recall  = [0.7288, 0.7291, 0.5556]

# Couleurs — même logique que domain/url (gradient du moins bon au meilleur)
# RF = meilleur AUC CV → couleur la plus foncée (mais sera annoté "rejeté holdout")
# Palette cohérente avec benchmark_domain (bleu) et benchmark_url (bleu foncé)
# Pour IP on utilise une palette bleu/indigo
COLORS = ["#1565c0", "#42a5f5", "#ef9a9a"]   # du meilleur AUC au moins bon
EDGE   = "#ffffff"

metrics     = [auc_cv, f1_w, recall]
metric_lbls = ["AUC-ROC (CV)", "F1 pondéré (CV)", "Recall (CV)"]
stds        = [auc_std, [None]*3, [None]*3]

fig, axes = plt.subplots(1, 3, figsize=(12, 4.2))
fig.patch.set_facecolor("#ffffff")

for ax, vals, label, stds_m in zip(axes, metrics, metric_lbls, stds):
    ax.set_facecolor("#f8f9fa")
    y_pos = np.arange(len(models))

    bars = ax.barh(y_pos, vals, color=COLORS[::-1],
                   edgecolor=EDGE, linewidth=1.5, height=0.55)

    # Barres d'erreur uniquement pour AUC
    if stds_m[0] is not None:
        for i, (bar, std) in enumerate(zip(bars, stds_m[::-1])):
            xval = bar.get_width()
            ax.errorbar(xval, bar.get_y() + bar.get_height()/2,
                        xerr=std, fmt="none",
                        ecolor="#333333", elinewidth=1.5, capsize=4)

    # Annotations valeurs
    for bar, val in zip(bars, vals[::-1]):
        xval = bar.get_width()
        ax.text(xval + 0.003, bar.get_y() + bar.get_height()/2,
                f"{val:.4f}", va="center", ha="left",
                fontsize=9, fontweight="bold", color="#333333")

    ax.set_yticks(y_pos)
    ax.set_yticklabels(models[::-1], fontsize=9.5)
    ax.set_xlabel(label, fontsize=9)
    ax.set_xlim(0, max(vals) * 1.22)
    ax.grid(axis="x", alpha=0.35, linestyle="--", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

# Annotation "retenu" et "rejeté" sur la première sous-figure (AUC)
ax0 = axes[0]
# XGBoost retenu → meilleur équilibre holdout
ax0.annotate("← retenu\n(holdout)",
             xy=(auc_cv[2], 0),   # XGBoost est en position 0 (inversé)
             xytext=(0.84, 0.18),
             fontsize=7.5, color="#1565c0", fontweight="bold",
             arrowprops=dict(arrowstyle="->", color="#1565c0", lw=1.2))
# RF rejeté malgré meilleur AUC CV
ax0.annotate("← meilleur CV\nmais rejeté\n(inversion holdout)",
             xy=(auc_cv[0], 2),   # RF est en position 2 (inversé)
             xytext=(0.78, 2.35),
             fontsize=7.5, color="#d62728", fontweight="bold",
             arrowprops=dict(arrowstyle="->", color="#d62728", lw=1.2))

fig.suptitle("Benchmark algorithmes — Modèle IP\n"
             "Config-A · StratifiedGroupKFold(n=5) · 5 features comportementales",
             fontsize=11.5, fontweight="bold", y=1.02)

fig.text(0.01, -0.04,
         "Source : ip_model_comparison.md — Config-A sans country, "
         "StratifiedGroupKFold(n=5, rs=42) sur train (27 338 IPs, ratio mal=22.5%).\n"
         "XGBoost retenu après tuning (AUC holdout=0.7837 > RF holdout=0.7495). "
         "F1_w et Recall XGBoost dégradés en CV car seuil=0.50 non optimisé à cette étape.",
         fontsize=6.5, color="gray", ha="left", va="bottom")

plt.tight_layout(rect=[0, 0.05, 1, 1])
plt.savefig(f"{OUT}/fig_benchmark_ip.png", dpi=150, bbox_inches="tight")
plt.savefig(f"{OUT}/fig_benchmark_ip.svg", bbox_inches="tight")
plt.close()
print("fig_benchmark_ip.png/.svg sauvegardée.")
