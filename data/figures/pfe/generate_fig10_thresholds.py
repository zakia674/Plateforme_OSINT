"""
Fig 10a — Courbe de sensibilité au seuil IP (Balanced Accuracy)
Fig 10b — Courbe de sensibilité au seuil Domain (F1 OOF)

Sources exactes :
  10a : ip_model_tuned_report.md — courbe OOF StratifiedGroupKFold, XGBoost spw=2.0
        17 seuils [0.10 … 0.90], métrique = balanced_accuracy
        Optimum apparent OOF : seuil=0.45, BalAcc=0.8336
        Seuil retenu production : 0.3 (critère recall_1 >= 0.90 : BalAcc=0.6452)
        NB : le rapport final ip_final_report.md fixe le seuil de production à 0.50
             (seuil=0.3 correspond au modèle intermédiaire comparé dans ip_model_tuned_report)

  10b : data/models/domain/domain_threshold_analysis.csv
        domain_threshold_report.md — OOF cross_val_predict StratifiedKFold(5)
        9 seuils [0.20 … 0.60], métrique = F1 OOF
        Optimum / seuil retenu : 0.45, F1_OOF=0.8523
        Seuil par défaut de référence : 0.50, F1_OOF=0.8517
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

OUT = "data/figures/pfe"

# ── Palette cohérente avec les autres figures PFE ──────────────────────────
C_CURVE   = "#1565c0"     # bleu principal
C_OPT     = "#2ca02c"     # vert — optimum apparent / seuil retenu
C_DEFAULT = "#d62728"     # rouge — seuil par défaut 0.50
C_PROD    = "#ff7f0e"     # orange — seuil de production (fig 10a)
C_FILL    = "#e3f2fd"     # remplissage léger sous la courbe
GRAY      = "#555555"

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5))
fig.patch.set_facecolor("white")

# ══════════════════════════════════════════════════════════════════════════════
# FIG 10a — Courbe seuil IP : Balanced Accuracy
# Source : ip_model_tuned_report.md — OOF XGBoost spw=2.0
# ══════════════════════════════════════════════════════════════════════════════
ip_thresholds = [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40,
                 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75,
                 0.80, 0.85, 0.90]
ip_bacc = [0.5896, 0.5878, 0.5907, 0.6329, 0.6452, 0.6263, 0.8247,
           0.8336, 0.7948, 0.7795, 0.7790, 0.7679, 0.7588, 0.7386,
           0.7096, 0.6915, 0.6459]
ip_recall1 = [0.9295, 0.9245, 0.9245, 0.9245, 0.9243, 0.8848, 0.8848,
              0.8602, 0.7538, 0.7222, 0.7212, 0.5855, 0.5647, 0.5237,
              0.4565, 0.4140, 0.3033]

ax1.set_facecolor("#f8f9fa")

# Remplissage sous la courbe
ax1.fill_between(ip_thresholds, ip_bacc, 0.55, alpha=0.12, color=C_CURVE)

# Courbe principale
ax1.plot(ip_thresholds, ip_bacc, color=C_CURVE, linewidth=2.2,
         marker="o", markersize=5, zorder=4, label="Balanced Accuracy (OOF)")

# Seuil optimum apparent OOF (0.45, BalAcc=0.8336)
ax1.axvline(0.45, color=C_OPT, linewidth=1.8, linestyle="--", zorder=3)
ax1.scatter([0.45], [0.8336], color=C_OPT, s=90, zorder=5)
ax1.annotate("Optimum apparent OOF\nseuil=0.45\nBalAcc=0.8336",
             xy=(0.45, 0.8336), xytext=(0.52, 0.84),
             fontsize=8, color=C_OPT, fontweight="bold",
             arrowprops=dict(arrowstyle="->", color=C_OPT, lw=1.4))

# Seuil retenu production (0.3 — critère recall_1 >= 0.90)
ax1.axvline(0.30, color=C_PROD, linewidth=1.8, linestyle="-.", zorder=3)
ax1.scatter([0.30], [0.6452], color=C_PROD, s=90, zorder=5)
ax1.annotate("Seuil retenu\n(recall_mal ≥ 0.90)\nseuil=0.30\nBalAcc=0.6452",
             xy=(0.30, 0.6452), xytext=(0.12, 0.72),
             fontsize=8, color=C_PROD, fontweight="bold",
             arrowprops=dict(arrowstyle="->", color=C_PROD, lw=1.4))

# Seuil 0.50 (référence)
ax1.axvline(0.50, color=C_DEFAULT, linewidth=1.2, linestyle=":", alpha=0.7, zorder=2)
ax1.annotate("seuil=0.50\n(production finale)", xy=(0.50, 0.7948),
             xytext=(0.55, 0.72), fontsize=7.5, color=C_DEFAULT,
             arrowprops=dict(arrowstyle="->", color=C_DEFAULT, lw=1.2))

# Zone recall_1 >= 0.90
recall1_arr = np.array(ip_recall1)
thresh_arr  = np.array(ip_thresholds)
mask_ok = recall1_arr >= 0.90
# Hachures sur la zone où recall_1 < 0.90
for i, (t, ok) in enumerate(zip(ip_thresholds, mask_ok)):
    if not ok and i < len(ip_thresholds) - 1:
        ax1.axvspan(t, ip_thresholds[i+1], alpha=0.07, color=C_DEFAULT)

ax1.set_xlim(0.08, 0.93)
ax1.set_ylim(0.55, 0.88)
ax1.set_xlabel("Seuil de décision", fontsize=10)
ax1.set_ylabel("Balanced Accuracy (OOF)", fontsize=10)
ax1.set_title("(10a) Sensibilité au seuil — Modèle IP\n"
              "XGBoost Config-A · spw=2.0 · OOF StratifiedGroupKFold(5)",
              fontsize=10.5, fontweight="bold", pad=10)
ax1.yaxis.grid(True, linestyle="--", alpha=0.4)
ax1.xaxis.grid(True, linestyle="--", alpha=0.2)
ax1.set_axisbelow(True)
ax1.set_xticks([0.1, 0.2, 0.3, 0.4, 0.45, 0.5, 0.6, 0.7, 0.8, 0.9])
ax1.spines["top"].set_visible(False)
ax1.spines["right"].set_visible(False)

legend_handles = [
    mpatches.Patch(color=C_CURVE,   label="Balanced Accuracy (OOF)"),
    mpatches.Patch(color=C_OPT,     label="Optimum BalAcc · seuil=0.45"),
    mpatches.Patch(color=C_PROD,    label="Seuil retenu · recall_mal≥0.90 · seuil=0.30"),
    mpatches.Patch(color=C_DEFAULT, label="Seuil par défaut · seuil=0.50"),
]
ax1.legend(handles=legend_handles, fontsize=7.5, loc="lower right", framealpha=0.9)

# ══════════════════════════════════════════════════════════════════════════════
# FIG 10b — Courbe seuil Domain : F1 OOF
# Source : data/models/domain/domain_threshold_analysis.csv
#          domain_threshold_report.md
# ══════════════════════════════════════════════════════════════════════════════
dom_thresholds = [0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60]
dom_f1         = [0.7934, 0.8158, 0.8335, 0.8446, 0.8516, 0.8523, 0.8517, 0.8464, 0.8387]
dom_precision  = [0.6846, 0.7341, 0.7820, 0.8200, 0.8507, 0.8757, 0.8970, 0.9132, 0.9308]
dom_recall     = [0.9432, 0.9180, 0.8923, 0.8708, 0.8524, 0.8301, 0.8107, 0.7887, 0.7632]

ax2.set_facecolor("#f8f9fa")

# Remplissage
ax2.fill_between(dom_thresholds, dom_f1, 0.78, alpha=0.12, color=C_CURVE)

# Courbe F1 OOF (principale)
ax2.plot(dom_thresholds, dom_f1, color=C_CURVE, linewidth=2.2,
         marker="o", markersize=6, zorder=4, label="F1 OOF")

# Courbes Precision et Recall (secondaires, tirets fins)
ax2.plot(dom_thresholds, dom_precision, color="#9c27b0", linewidth=1.4,
         linestyle="--", marker="s", markersize=4, alpha=0.7, label="Precision OOF")
ax2.plot(dom_thresholds, dom_recall, color="#ff9800", linewidth=1.4,
         linestyle="--", marker="^", markersize=4, alpha=0.7, label="Recall OOF")

# Point retenu : seuil=0.45, F1=0.8523
ax2.axvline(0.45, color=C_OPT, linewidth=2.0, linestyle="--", zorder=3)
ax2.scatter([0.45], [0.8523], color=C_OPT, s=110, zorder=5,
            marker="*")
ax2.annotate("Seuil retenu\nseuil=0.45\nF1 OOF=0.8523",
             xy=(0.45, 0.8523), xytext=(0.30, 0.862),
             fontsize=8.5, color=C_OPT, fontweight="bold",
             arrowprops=dict(arrowstyle="->", color=C_OPT, lw=1.5))

# Point de référence : seuil=0.50, F1=0.8517
ax2.axvline(0.50, color=C_DEFAULT, linewidth=1.5, linestyle=":", alpha=0.8, zorder=2)
ax2.scatter([0.50], [0.8517], color=C_DEFAULT, s=70, zorder=5)
ax2.annotate("seuil=0.50\nF1=0.8517\n(Δ = −0.0006)",
             xy=(0.50, 0.8517), xytext=(0.53, 0.840),
             fontsize=8, color=C_DEFAULT,
             arrowprops=dict(arrowstyle="->", color=C_DEFAULT, lw=1.2))

# Valeurs F1 annotées sur chaque point
for t, f1 in zip(dom_thresholds, dom_f1):
    offset_y = 0.004 if t != 0.45 else -0.007
    ax2.annotate(f"{f1:.4f}", xy=(t, f1), xytext=(t - 0.005, f1 + offset_y),
                 fontsize=7, color=GRAY, ha="center")

ax2.set_xlim(0.17, 0.63)
ax2.set_ylim(0.77, 0.875)
ax2.set_xlabel("Seuil de décision", fontsize=10)
ax2.set_ylabel("Score OOF", fontsize=10)
ax2.set_title("(10b) Sensibilité au seuil — Modèle Domain\n"
              "ExtraTrees · OOF StratifiedKFold(5) · 34 038 domaines",
              fontsize=10.5, fontweight="bold", pad=10)
ax2.yaxis.grid(True, linestyle="--", alpha=0.4)
ax2.xaxis.grid(True, linestyle="--", alpha=0.2)
ax2.set_axisbelow(True)
ax2.set_xticks(dom_thresholds)
ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_visible(False)
ax2.legend(fontsize=8, loc="lower left", framealpha=0.9)

# ── Titre global et note sources ────────────────────────────────────────────
fig.suptitle("Fig. 10 — Sensibilité au seuil de décision (OOF)",
             fontsize=12, fontweight="bold", y=1.01)

fig.text(0.01, -0.03,
         "Sources 10a : ip_model_tuned_report.md — XGBoost Config-A spw=2.0, "
         "OOF StratifiedGroupKFold(5) sur train (27 338 IPs), 17 seuils.\n"
         "Sources 10b : domain_threshold_analysis.csv + domain_threshold_report.md — "
         "ExtraTrees, OOF StratifiedKFold(5) sur train (34 038 domaines), 9 seuils.",
         fontsize=6.5, color="gray", ha="left", va="bottom")

plt.tight_layout(rect=[0, 0.03, 1, 1])
plt.savefig(f"{OUT}/fig10_threshold_sensitivity.png", dpi=150, bbox_inches="tight")
plt.savefig(f"{OUT}/fig10_threshold_sensitivity.svg", bbox_inches="tight")
plt.close()
print("Fig 10 sauvegardée : fig10_threshold_sensitivity.png/.svg")
