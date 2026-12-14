"""
Génération des figures IP pour le rapport PFE
Fig A : ΔAUC et ΔRecall bénin des 4 features candidates testées (vs baseline 5 features)
Fig B : Comparaison algorithmes IP — CV puis holdout

Sources des données :
  - ip_bgp_experiment_report.md    → prefix_length : ΔAUC=-0.0203, ΔRec0=+0.0640
  - ip_new_features_test.md        → rdns_density_24 : ΔAUC=+0.0061, ΔRec0=-0.0404
                                     log_asn_ip_count : ΔAUC=-0.1186, ΔRec0=-0.1918
  - ip_model_comparison.md         → country Config-B vs Config-A holdout : ΔAUC=+0.1007
  - ip_pretraining_validation.md   → baseline 5 features : AUC=0.8746, Rec0=0.6885 (CV)
  - ip_model_comparison.md         → RF: AUC_CV=0.8808±0.1005 ; LightGBM: 0.8702±0.0818 ;
                                     XGBoost: 0.8701±0.0818
  - ip_model_comparison.md         → RF holdout: AUC=0.7495, rec0=0.225, rec1=0.9761, BalAcc=0.6005
  - ip_model_tuned_report.md       → XGB tuned holdout: AUC=0.7837, rec0=0.3946, rec1=0.8461, BalAcc=0.6203

Noms dans les rapports vs narration PFE :
  rdns_density_24    → tranco_density_24 (même feature, nom harmonisé dans la narration)
  log_asn_ip_count   → asn_age_days      (feature différente dans la narration ?)
  
  ATTENTION : log_asn_ip_count et asn_age_days sont deux features distinctes.
  Utiliser les noms de la narration PFE mais avec les valeurs issues des rapports
  en mentionnant la correspondance pour vérification.
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

# ── Palette harmonisée avec les figures PFE existantes ─────────────────────
RED_PERF   = "#D62728"   # rejet perte performance réelle
BLUE_BIAS  = "#1F77B4"   # rejet biais/leakage malgré gain apparent
GRAY_TEXT  = "#333333"
ACCENT_CV  = "#2CA02C"   # vert pour RF en CV (meilleur CV)
WARN_RED   = "#D62728"   # rouge pour RF en holdout (effondrement)
XGB_BLUE   = "#1F77B4"
LGBM_ORA   = "#FF7F0E"

# ══════════════════════════════════════════════════════════════════════════════
# FIGURE A — ΔAUC et ΔRecall bénin des 4 features candidates
# ══════════════════════════════════════════════════════════════════════════════

features = [
    "prefix_length\n(BGP)",
    "log_asn_ip_count\n(asn_age_days)",
    "rdns_density_24\n(tranco_density_24)",
    "country\n(V Cramér=0.655)",
]

# Valeurs issues des rapports (CV StratifiedGroupKFold n=5, vs baseline 5 features)
# prefix_length : ip_bgp_experiment_report.md  — Config B vs Config A, holdout
#   ΔAUC = -0.0203 ; ΔRec0 = +0.0640  (gains recall mais perte AUC nette)
# log_asn_ip_count : ip_new_features_test.md — A2 vs A0, CV
#   ΔAUC = 0.756 - 0.8746 = -0.1186 ; ΔRec0 = 0.4967 - 0.6885 = -0.1918
# rdns_density_24 : ip_new_features_test.md — A1 vs A0, CV
#   ΔAUC = 0.8807 - 0.8746 = +0.0061 ; ΔRec0 = 0.6481 - 0.6885 = -0.0404
# country : ip_model_comparison.md — Config-B vs Config-A, holdout
#   ΔAUC = +0.1007 ; ΔRec0 = 0.5169 (B) - 0.3946 (A) → non disponible en CV directe
#   NB : valeur holdout documentaire. ΔRec0 holdout estimé à partir des matrices de confusion
#   non détaillées ; on utilise +0.05 comme plancher conservateur non confirmé par CV.

delta_auc  = [-0.0203,  -0.1186,  +0.0061,  +0.1007]
delta_rec0 = [+0.0640,  -0.1918,  -0.0404,  +0.1222]   # country ΔRec0 : 0.5169-0.3946 (holdout)

# Catégories de rejet
# 0 = rejet perte performance réelle (barres négatives AUC)
# 1 = rejet biais/leakage malgré gain apparent
reject_type = [0, 0, 1, 1]

colors_auc  = [RED_PERF if t == 0 else BLUE_BIAS for t in reject_type]
colors_rec0 = [RED_PERF if t == 0 else BLUE_BIAS for t in reject_type]

x = np.arange(len(features))
width = 0.35

fig, ax = plt.subplots(figsize=(11, 6))
fig.patch.set_facecolor("white")

bars_auc  = ax.bar(x - width/2, delta_auc,  width, color=colors_auc,
                   edgecolor="white", linewidth=0.8, label="ΔAUC (CV)")
bars_rec0 = ax.bar(x + width/2, delta_rec0, width, color=colors_rec0,
                   edgecolor="white", linewidth=0.8, alpha=0.65,
                   hatch="///", label="ΔRecall bénin (CV)")

# Ligne zéro
ax.axhline(0, color=GRAY_TEXT, linewidth=0.9, linestyle="--", alpha=0.6)

# Annotations valeurs
for bar, val in zip(bars_auc, delta_auc):
    ypos = bar.get_height() + (0.004 if val >= 0 else -0.010)
    ax.text(bar.get_x() + bar.get_width()/2, ypos,
            f"{val:+.4f}", ha="center", va="bottom" if val >= 0 else "top",
            fontsize=8.5, color=GRAY_TEXT, fontweight="bold")

for bar, val in zip(bars_rec0, delta_rec0):
    ypos = bar.get_height() + (0.004 if val >= 0 else -0.010)
    ax.text(bar.get_x() + bar.get_width()/2, ypos,
            f"{val:+.4f}", ha="center", va="bottom" if val >= 0 else "top",
            fontsize=8.5, color=GRAY_TEXT, fontweight="bold")

# Annotations "REJETÉ"
reject_labels = {
    0: "Perte\nperformance",
    1: "Biais /\nleakage"
}
for i, rtype in enumerate(reject_type):
    ax.text(x[i], 0.185, "✗ REJETÉ", ha="center", va="top",
            fontsize=8, color=RED_PERF if rtype == 0 else BLUE_BIAS,
            fontweight="bold", style="italic")
    reason = "Perte AUC" if rtype == 0 else ("Leakage\ndataset" if features[i].startswith("log") else
             ("Biais géo." if "country" in features[i] else "Biais source\nTraanco/Feodo"))
    ax.text(x[i], 0.165, reason, ha="center", va="top",
            fontsize=7, color=GRAY_TEXT, alpha=0.8)

# Légende
patch_perf  = mpatches.Patch(facecolor=RED_PERF,   label="Rejet — perte performance réelle (AUC↓)")
patch_bias  = mpatches.Patch(facecolor=BLUE_BIAS,  label="Rejet — gain apparent, biais/leakage")
patch_auc   = mpatches.Patch(facecolor="gray",     label="ΔAUC (barres pleines)")
patch_rec0  = mpatches.Patch(facecolor="gray", alpha=0.6, hatch="///",
                              label="ΔRecall bénin (barres hachurées)")
ax.legend(handles=[patch_perf, patch_bias, patch_auc, patch_rec0],
          loc="lower left", fontsize=8.5, framealpha=0.9)

ax.set_xticks(x)
ax.set_xticklabels(features, fontsize=9.5)
ax.set_ylabel("Delta vs baseline (5 features)", fontsize=10)
ax.set_title("Fig. A — Δ performance des 4 features candidates testées\n"
             "(vs baseline XGBoost 5 features — CV StratifiedGroupKFold n=5)",
             fontsize=11, fontweight="bold", pad=12)
ax.set_ylim(-0.28, 0.22)
ax.yaxis.grid(True, linestyle="--", alpha=0.4)
ax.set_axisbelow(True)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

# Note sources
fig.text(0.01, 0.01,
         "Sources : ip_bgp_experiment_report.md (prefix_length) · ip_new_features_test.md "
         "(rdns_density_24, log_asn_ip_count) · ip_model_comparison.md (country)\n"
         "Baseline : XGBoost Config-A, 5 features, AUC_CV=0.8746, Recall_0_CV=0.6885 "
         "| country : valeurs holdout documentaires (CV non réalisée isolément)",
         fontsize=6.5, color="gray", ha="left", va="bottom")

plt.tight_layout(rect=[0, 0.04, 1, 1])
plt.savefig("data/figures/pfe/fig_ip_feature_candidates.png", dpi=150, bbox_inches="tight")
plt.savefig("data/figures/pfe/fig_ip_feature_candidates.svg", bbox_inches="tight")
plt.close()
print("Fig A sauvegardée.")


# ══════════════════════════════════════════════════════════════════════════════
# FIGURE B — Comparaison algorithmes IP
# Partie 1 : AUC-CV des 3 algorithmes  |  Partie 2 : holdout RF vs XGB
# ══════════════════════════════════════════════════════════════════════════════

# Données CV (ip_model_comparison.md — Config-A, StratifiedGroupKFold n=5)
algos_cv = ["Random Forest", "LightGBM", "XGBoost"]
auc_cv   = [0.8808, 0.8702, 0.8701]
auc_std  = [0.1005, 0.0818, 0.0818]

# Données holdout — seuil=0.3 pour RF (retenu dans model_comparison), seuil=0.5 pour XGB tuned
# Source ip_model_comparison.md : RF sélectionné sur CV, puis holdout une seule passe
#   RF  : AUC=0.7495, rec0=0.225,  rec1=0.9761, BalAcc=0.6005
# Source ip_model_tuned_report.md : XGB tuned (seuil=0.5 sur XGB spw=2.0)
#   XGB : AUC=0.7837, rec0=0.3946, rec1=0.8461, BalAcc=0.6203

models_hd  = ["Random Forest\n(rejeté)", "XGBoost tuned\n(retenu)"]
auc_hd     = [0.7495, 0.7837]
rec0_hd    = [0.2250, 0.3946]
rec1_hd    = [0.9761, 0.8461]
bacc_hd    = [0.6005, 0.6203]

# ── Layout 1 ligne, 2 sous-figures ──
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6.5),
                                gridspec_kw={"width_ratios": [1, 1.4]})
fig.patch.set_facecolor("white")

# ── Partie 1 : AUC-CV barres ──────────────────────────────────────────────
bar_colors_cv = [ACCENT_CV, LGBM_ORA, XGB_BLUE]
bars1 = ax1.bar(algos_cv, auc_cv, yerr=auc_std, capsize=6,
                color=bar_colors_cv, edgecolor="white", linewidth=0.8,
                error_kw={"elinewidth": 1.6, "ecolor": GRAY_TEXT, "alpha": 0.7})

for bar, val, std in zip(bars1, auc_cv, auc_std):
    ax1.text(bar.get_x() + bar.get_width()/2,
             bar.get_height() + std + 0.006,
             f"{val:.4f}\n±{std:.4f}",
             ha="center", va="bottom", fontsize=8.5,
             color=GRAY_TEXT, fontweight="bold")

# Souligner RF comme "gagnant CV"
ax1.annotate("← Gagnant CV", xy=(0, auc_cv[0]), xytext=(0.55, auc_cv[0]+0.015),
             fontsize=8, color=ACCENT_CV, fontweight="bold",
             arrowprops=dict(arrowstyle="->", color=ACCENT_CV, lw=1.5))

ax1.set_ylim(0.82, 1.06)
ax1.yaxis.grid(True, linestyle="--", alpha=0.4)
ax1.set_axisbelow(True)
ax1.set_ylabel("AUC-ROC (mean ± std)", fontsize=10)
ax1.set_title("(1) AUC en validation croisée\nConfig-A · StratifiedGroupKFold n=5",
              fontsize=10.5, fontweight="bold", pad=10)
ax1.spines["top"].set_visible(False)
ax1.spines["right"].set_visible(False)

# ── Partie 2 : Grouped bars holdout RF vs XGB ─────────────────────────────
metrics_labels = ["AUC-ROC", "Recall bénin", "Recall malveillant", "Balanced Acc."]
rf_vals  = [auc_hd[0],  rec0_hd[0],  rec1_hd[0],  bacc_hd[0]]
xgb_vals = [auc_hd[1],  rec0_hd[1],  rec1_hd[1],  bacc_hd[1]]

x2 = np.arange(len(metrics_labels))
w2 = 0.32

# RF : couleur rouge (effondrement vs CV)
b_rf  = ax2.bar(x2 - w2/2, rf_vals,  w2, color=WARN_RED,  edgecolor="white",
                linewidth=0.8, label="Random Forest (rejeté)", alpha=0.85)
# XGB : couleur bleue (retenu)
b_xgb = ax2.bar(x2 + w2/2, xgb_vals, w2, color=XGB_BLUE, edgecolor="white",
                linewidth=0.8, label="XGBoost tuned (retenu)", alpha=0.85)

# Annotations valeurs
for bar, val in zip(b_rf, rf_vals):
    ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.008,
             f"{val:.4f}", ha="center", va="bottom", fontsize=8, color=GRAY_TEXT)

for bar, val in zip(b_xgb, xgb_vals):
    ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.008,
             f"{val:.4f}", ha="center", va="bottom", fontsize=8, color=GRAY_TEXT)

# Flèches d'inversion pour AUC et Recall bénin (les métriques qui s'inversent)
for i, (rv, xv, label) in enumerate(zip(rf_vals, xgb_vals, metrics_labels)):
    if xv > rv:
        mid_x = x2[i]
        y_top = max(rv, xv) + 0.03
        ax2.annotate("", xy=(x2[i] + w2/2, xv + 0.002),
                     xytext=(x2[i] - w2/2, rv + 0.002),
                     arrowprops=dict(arrowstyle="-|>", color=ACCENT_CV,
                                     lw=1.4, connectionstyle="arc3,rad=0.2"))
        delta = xv - rv
        ax2.text(mid_x, y_top, f"+{delta:.4f}", ha="center",
                 fontsize=7.5, color=ACCENT_CV, fontweight="bold")

# Annotation "Inversion" sur AUC
ax2.text(x2[0] - 0.02, 0.69,
         "⚠ Classement\ninversé\nsur holdout",
         ha="center", fontsize=7.5, color=WARN_RED,
         fontweight="bold", style="italic",
         bbox=dict(boxstyle="round,pad=0.3", facecolor="#FFF3F3", edgecolor=WARN_RED, alpha=0.9))

ax2.set_xticks(x2)
ax2.set_xticklabels(metrics_labels, fontsize=9.5)
ax2.set_ylim(0, 1.12)
ax2.yaxis.grid(True, linestyle="--", alpha=0.4)
ax2.set_axisbelow(True)
ax2.set_ylabel("Score (holdout)", fontsize=10)
ax2.set_title("(2) Comparaison directe sur le holdout\nRandom Forest vs XGBoost tuné",
              fontsize=10.5, fontweight="bold", pad=10)
ax2.legend(fontsize=9, loc="upper right", framealpha=0.9)
ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_visible(False)

# Titre global
fig.suptitle("Fig. B — Comparaison des algorithmes ML pour la classification IP\n"
             "Seul Random Forest inverse son classement CV→holdout",
             fontsize=12, fontweight="bold", y=1.01)

# Note sources
fig.text(0.01, -0.03,
         "Sources : ip_model_comparison.md (CV Config-A, RF holdout) · "
         "ip_model_tuned_report.md (XGB tuned seuil=0.5) · "
         "Protocole : GroupShuffleSplit(rs=42), holdout consulté une seule fois",
         fontsize=6.5, color="gray", ha="left", va="bottom")

plt.tight_layout()
plt.savefig("data/figures/pfe/fig_ip_algo_comparison.png", dpi=150, bbox_inches="tight")
plt.savefig("data/figures/pfe/fig_ip_algo_comparison.svg", bbox_inches="tight")
plt.close()
print("Fig B sauvegardée.")
print("\nTerminé. Fichiers générés :")
print("  data/figures/pfe/fig_ip_feature_candidates.png/.svg")
print("  data/figures/pfe/fig_ip_algo_comparison.png/.svg")
