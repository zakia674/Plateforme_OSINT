"""
tune_ip_model.py
=================
Amélioration et validation du modèle IP — Config-A / XGBoost.
country non reintroduite. Protocole strict anti-leakage.

PROTOCOLE
---------
1. Holdout GroupShuffleSplit(rs=42) cree une seule fois, jamais consulte pendant
   le tuning.
2. OOF probas via cross_val_predict(method="predict_proba") sur train uniquement.
3. Tuning du seuil sur OOF (critere : balanced_accuracy avec recall_1 >= 0.90).
4. Comparaison scale_pos_weight via CV groupee sur train uniquement.
5. Modele + seuil figes -> une seule evaluation finale sur holdout.
6. SHAP sur le modele fige.
7. Analyse FP : strictement descriptive, ne declenche aucune modification.

Sortie : data/processed/ip_model_tuned_report.md
"""

import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.model_selection import (GroupShuffleSplit, StratifiedGroupKFold,
                                     cross_val_predict, cross_validate)
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (roc_auc_score, f1_score, precision_score,
                              recall_score, confusion_matrix,
                              balanced_accuracy_score, classification_report)
from xgboost import XGBClassifier

ROOT      = Path(__file__).resolve().parent.parent.parent
IN_FEAT   = ROOT / "data/processed/ip_ml_features.csv"
OUT_MD    = ROOT / "data/processed/ip_model_tuned_report.md"
PLOTS_DIR = ROOT / "data/models/plots"
MODELS_DIR= ROOT / "data/models"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

FEATURES_A = ["ip_version","has_reverse_dns","reverse_dns_pattern",
              "asn_type","is_cloud_provider"]
CAT_A = ["reverse_dns_pattern","asn_type"]
NUM_A = ["ip_version","has_reverse_dns","is_cloud_provider"]

# ── Chargement ─────────────────────────────────────────────────────────────
df = pd.read_csv(IN_FEAT)
df["country"] = df["country"].fillna("UNKNOWN")
N  = len(df)
y  = df["label"].values
groups = df["group"].fillna(
    df["target"].apply(lambda ip: ".".join(ip.split(".")[:3]) + ".0/24")
).values

# ── Holdout fixe rs=42 ─────────────────────────────────────────────────────
gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
train_idx, test_idx = next(gss.split(df[FEATURES_A], y, groups))
y_train = y[train_idx];  y_test = y[test_idx]
g_train = groups[train_idx]
X_train = df[FEATURES_A].iloc[train_idx].copy()
X_test  = df[FEATURES_A].iloc[test_idx].copy()
assert len(set(g_train) & set(groups[test_idx])) == 0

print(f"Dataset {N} | train={len(train_idx)} test={len(test_idx)}")
print(f"Train pct_l1={y_train.mean()*100:.1f}%  Test pct_l1={y_test.mean()*100:.1f}%")
print(f"Overlap=0 ✓")

# ── Preprocesseur (fit sur train uniquement) ───────────────────────────────
def make_prep():
    return ColumnTransformer([
        ("num", "passthrough", NUM_A),
        ("cat", Pipeline([
            ("imp", SimpleImputer(strategy="constant", fill_value="UNKNOWN")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), CAT_A),
    ], remainder="drop")

sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)

ratio_train = (y_train == 0).sum() / (y_train == 1).sum()

# ── Helper CV ──────────────────────────────────────────────────────────────
def cv_scores(spw, label=""):
    """CV groupee avec scale_pos_weight=spw. Retourne dict de scores moyens."""
    clf = XGBClassifier(
        n_estimators=200, max_depth=6, learning_rate=0.1,
        scale_pos_weight=spw, eval_metric="logloss",
        n_jobs=-1, random_state=42, verbosity=0,
    )
    pipe = Pipeline([("prep", make_prep()), ("clf", clf)])
    cv = cross_validate(
        pipe, X_train, y_train,
        cv=sgkf.split(X_train, y_train, g_train),
        scoring=["roc_auc","f1_weighted","recall_weighted","balanced_accuracy"],
        n_jobs=1,
    )
    return {
        "spw"   : spw,
        "label" : label,
        "auc"   : cv["test_roc_auc"].mean(),
        "auc_std": cv["test_roc_auc"].std(),
        "f1"    : cv["test_f1_weighted"].mean(),
        "rec"   : cv["test_recall_weighted"].mean(),
        "bacc"  : cv["test_balanced_accuracy"].mean(),
    }

# ══════════════════════════════════════════════════════════════════════════
# ETAPE 1 : Comparaison scale_pos_weight via CV
# ══════════════════════════════════════════════════════════════════════════
print("\n=== STEP 1 : Comparaison scale_pos_weight via CV ===")
spw_candidates = [
    (1.0,          "neutre (1.0)"),
    (ratio_train,  f"ratio_train ({ratio_train:.2f})"),
    (0.5,          "0.5"),
    (2.0,          "2.0"),
]
spw_results = []
for spw, lbl in spw_candidates:
    r = cv_scores(spw, lbl)
    spw_results.append(r)
    print(f"  spw={lbl:<22} AUC={r['auc']:.4f}±{r['auc_std']:.4f}  "
          f"F1={r['f1']:.4f}  Bacc={r['bacc']:.4f}")

# Choisir le meilleur spw selon balanced_accuracy (compromis classes)
best_spw_row = max(spw_results, key=lambda x: x["bacc"])
best_spw = best_spw_row["spw"]
print(f"\n  Meilleur spw (balanced_accuracy) : {best_spw_row['label']}")

# ══════════════════════════════════════════════════════════════════════════
# ETAPE 2 : OOF probas pour tuning de seuil
# ══════════════════════════════════════════════════════════════════════════
print("\n=== STEP 2 : OOF probas (cross_val_predict) ===")
clf_final = XGBClassifier(
    n_estimators=200, max_depth=6, learning_rate=0.1,
    scale_pos_weight=best_spw, eval_metric="logloss",
    n_jobs=-1, random_state=42, verbosity=0,
)
pipe_oof = Pipeline([("prep", make_prep()), ("clf", clf_final)])

oof_proba = cross_val_predict(
    pipe_oof, X_train, y_train,
    cv=sgkf.split(X_train, y_train, g_train),
    method="predict_proba",
    n_jobs=1,
)[:, 1]

print(f"  OOF probas calculees sur {len(oof_proba)} exemples train")
print(f"  OOF AUC = {roc_auc_score(y_train, oof_proba):.4f}")

# ── Courbe seuil sur OOF ──────────────────────────────────────────────────
thresholds = np.arange(0.1, 0.91, 0.05)
thresh_rows = []
for t in thresholds:
    preds = (oof_proba >= t).astype(int)
    r0  = recall_score(y_train, preds, pos_label=0, zero_division=0)
    r1  = recall_score(y_train, preds, pos_label=1, zero_division=0)
    p1  = precision_score(y_train, preds, pos_label=1, zero_division=0)
    f1w = f1_score(y_train, preds, average="weighted", zero_division=0)
    bacc= balanced_accuracy_score(y_train, preds)
    thresh_rows.append({"threshold": round(t, 2), "recall_0": round(r0,4),
                        "recall_1": round(r1,4), "precision_1": round(p1,4),
                        "f1_w": round(f1w,4), "balanced_acc": round(bacc,4)})

thresh_df = pd.DataFrame(thresh_rows)
print("\n  Courbe seuil OOF :")
print(thresh_df.to_string(index=False))

# Choisir le seuil : balanced_accuracy maximale sous contrainte recall_1 >= 0.90
eligible = thresh_df[thresh_df["recall_1"] >= 0.90]
if len(eligible) > 0:
    best_thresh_row = eligible.loc[eligible["balanced_acc"].idxmax()]
else:
    # Relacher a 0.85 si aucun seuil ne satisfait
    eligible = thresh_df[thresh_df["recall_1"] >= 0.85]
    best_thresh_row = eligible.loc[eligible["balanced_acc"].idxmax()] \
        if len(eligible) > 0 else thresh_df.loc[thresh_df["balanced_acc"].idxmax()]

best_threshold = best_thresh_row["threshold"]
print(f"\n  Seuil retenu (OOF, recall_1>=0.90, max balanced_acc) : {best_threshold}")
print(f"  -> recall_0={best_thresh_row['recall_0']}  recall_1={best_thresh_row['recall_1']}"
      f"  bacc={best_thresh_row['balanced_acc']}")

# ── Graphique courbe seuil ────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(9, 4))
ax.plot(thresh_df["threshold"], thresh_df["recall_1"],  "r-o", markersize=4, label="Recall malveillant (1)")
ax.plot(thresh_df["threshold"], thresh_df["recall_0"],  "g-s", markersize=4, label="Recall bénin (0)")
ax.plot(thresh_df["threshold"], thresh_df["balanced_acc"], "b--^", markersize=4, label="Balanced Accuracy")
ax.plot(thresh_df["threshold"], thresh_df["f1_w"],      "m-.", markersize=3, label="F1 weighted")
ax.axvline(best_threshold, color="orange", linestyle="--", linewidth=1.5,
           label=f"Seuil retenu={best_threshold}")
ax.set_xlabel("Seuil de décision")
ax.set_ylabel("Score")
ax.set_title("Courbe seuil — OOF (train uniquement)")
ax.legend(fontsize=8); ax.grid(alpha=0.3)
plt.tight_layout()
p_thresh = PLOTS_DIR / "ip_threshold_curve.png"
plt.savefig(p_thresh, dpi=120); plt.close()

# ══════════════════════════════════════════════════════════════════════════
# ETAPE 3 : Modele fige — entrainement sur tout le train
# ══════════════════════════════════════════════════════════════════════════
print("\n=== STEP 3 : Entrainement final sur train complet ===")
print(f"  Parametres figes : scale_pos_weight={best_spw:.3f}  seuil={best_threshold}")

clf_tuned = XGBClassifier(
    n_estimators=200, max_depth=6, learning_rate=0.1,
    scale_pos_weight=best_spw, eval_metric="logloss",
    n_jobs=-1, random_state=42, verbosity=0,
)
final_pipe = Pipeline([("prep", make_prep()), ("clf", clf_tuned)])
final_pipe.fit(X_train, y_train)

# ══════════════════════════════════════════════════════════════════════════
# ETAPE 4 : Evaluation finale sur holdout (une seule passe)
# ══════════════════════════════════════════════════════════════════════════
print("\n=== STEP 4 : Evaluation finale holdout (une seule passe) ===")
y_proba_test = final_pipe.predict_proba(X_test)[:, 1]
y_pred_test  = (y_proba_test >= best_threshold).astype(int)
y_pred_def   = (y_proba_test >= 0.5).astype(int)  # pour comparaison baseline

def metrics_dict(y_true, y_pred, y_proba, label=""):
    return {
        "config": label,
        "AUC-ROC"   : round(roc_auc_score(y_true, y_proba), 4),
        "F1 (w)"    : round(f1_score(y_true, y_pred, average="weighted"), 4),
        "Recall_0"  : round(recall_score(y_true, y_pred, pos_label=0), 4),
        "Recall_1"  : round(recall_score(y_true, y_pred, pos_label=1), 4),
        "Precision_1": round(precision_score(y_true, y_pred, pos_label=1), 4),
        "Bacc"      : round(balanced_accuracy_score(y_true, y_pred), 4),
    }

m_tuned   = metrics_dict(y_test, y_pred_test, y_proba_test, f"XGB tuned (seuil={best_threshold})")
m_default = metrics_dict(y_test, y_pred_def,  y_proba_test, "XGB default (seuil=0.5)")

print(f"\n  Seuil=0.5 (baseline)  : AUC={m_default['AUC-ROC']}  "
      f"Rec_0={m_default['Recall_0']}  Rec_1={m_default['Recall_1']}  Bacc={m_default['Bacc']}")
print(f"  Seuil={best_threshold} (tune) : AUC={m_tuned['AUC-ROC']}  "
      f"Rec_0={m_tuned['Recall_0']}  Rec_1={m_tuned['Recall_1']}  Bacc={m_tuned['Bacc']}")

cm_tuned = confusion_matrix(y_test, y_pred_test)
print(f"\n  Confusion matrix (seuil={best_threshold}) :\n{cm_tuned}")
print(f"\n{classification_report(y_test, y_pred_test, target_names=['benin','malveillant'])}")

# Graphique comparaison seuils
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax_i, (m, lbl) in enumerate([
    ({"0.5": m_default, f"{best_threshold}": m_tuned}, "Recall_0"),
    ({"0.5": m_default, f"{best_threshold}": m_tuned}, "Recall_1"),
]):
    ax = axes[ax_i]
    ax.bar(["seuil=0.5", f"seuil={best_threshold}"],
           [m_default[lbl], m_tuned[lbl]],
           color=["#e74c3c","#2ecc71"], alpha=0.85)
    ax.set_title(lbl); ax.set_ylim(0, 1.1); ax.grid(axis="y", alpha=0.3)
    for i, v in enumerate([m_default[lbl], m_tuned[lbl]]):
        ax.text(i, v + 0.02, f"{v:.3f}", ha="center", fontsize=11)
plt.suptitle("Comparaison seuils — holdout")
plt.tight_layout()
p_cmp = PLOTS_DIR / "ip_threshold_comparison.png"
plt.savefig(p_cmp, dpi=120); plt.close()

# ══════════════════════════════════════════════════════════════════════════
# ETAPE 5 : Analyse des faux positifs (descriptive, holdout)
# ══════════════════════════════════════════════════════════════════════════
print("\n=== STEP 5 : Analyse des faux positifs (descriptive) ===")
test_df = df.iloc[test_idx].copy()
test_df["y_true"]   = y_test
test_df["y_proba"]  = y_proba_test
test_df["y_pred"]   = y_pred_test

fp_df = test_df[(test_df["y_true"] == 0) & (test_df["y_pred"] == 1)]
tn_df = test_df[(test_df["y_true"] == 0) & (test_df["y_pred"] == 0)]

print(f"  FP (bénins prédits malveillants) : {len(fp_df)}/{(y_test==0).sum()}")
print(f"  TN (bénins corrects)             : {len(tn_df)}/{(y_test==0).sum()}")

for col in ["reverse_dns_pattern","asn_type","is_cloud_provider","has_reverse_dns"]:
    fp_dist = fp_df[col].value_counts(normalize=True).round(3)
    tn_dist = tn_df[col].value_counts(normalize=True).round(3)
    cmp     = pd.DataFrame({"FP_%": fp_dist, "TN_%": tn_dist}).fillna(0)
    print(f"\n  {col}:\n{cmp.to_string()}")

# ══════════════════════════════════════════════════════════════════════════
# ETAPE 6 : SHAP
# ══════════════════════════════════════════════════════════════════════════
print("\n=== STEP 6 : SHAP ===")
import shap

# Transformer X_train pour SHAP (prep deja fitte)
prep_fitted = final_pipe.named_steps["prep"]
X_train_t   = prep_fitted.transform(X_train)
X_test_t    = prep_fitted.transform(X_test)

# Noms des features apres OHE
num_names = NUM_A
cat_names = []
ohe = prep_fitted.named_transformers_["cat"].named_steps["ohe"]
for feat, cats in zip(CAT_A, ohe.categories_):
    cat_names.extend([f"{feat}={c}" for c in cats])
feat_names = num_names + cat_names

xgb_model = final_pipe.named_steps["clf"]
explainer  = shap.TreeExplainer(xgb_model)
shap_vals  = explainer.shap_values(X_train_t)

# Summary plot
plt.figure(figsize=(9, 5))
shap.summary_plot(shap_vals, X_train_t, feature_names=feat_names,
                  show=False, max_display=15)
plt.title("SHAP — feature importance (train)")
plt.tight_layout()
p_shap = PLOTS_DIR / "ip_shap_summary.png"
plt.savefig(p_shap, dpi=120); plt.close()
print(f"  SHAP summary plot : {p_shap}")

# Top features par importance SHAP
mean_shap = np.abs(shap_vals).mean(axis=0)
shap_df   = pd.DataFrame({"feature": feat_names, "mean_|shap|": mean_shap.round(4)})
shap_df   = shap_df.sort_values("mean_|shap|", ascending=False).head(15).reset_index(drop=True)
print(f"\n  Top 15 features SHAP :")
print(shap_df.to_string(index=False))

# Sauvegarde modele fige
model_path = MODELS_DIR / "ip_best_model_tuned.joblib"
joblib.dump({"pipeline": final_pipe, "threshold": best_threshold}, model_path)
print(f"\n  Modele + seuil sauvegardes : {model_path}")

# ══════════════════════════════════════════════════════════════════════════
# RAPPORT MARKDOWN
# ══════════════════════════════════════════════════════════════════════════
lines = []
def h(lv, t): lines.append(f"\n{'#'*lv} {t}\n")
def para(t): lines.append(t + "\n")
def tbl(d): lines.append(d.to_markdown(index=False) + "\n")

h(1, "Rapport — Tuning et validation finale modèle IP")
para(f"Config-A / XGBoost | country non reintroduite | random_state=42 fixe")
para(f"Dataset : {N} IPs | train={len(train_idx)} | test={len(test_idx)}")

h(2, "1. Comparaison scale_pos_weight (CV groupée sur train)")
spw_df = pd.DataFrame(spw_results)[["label","auc","auc_std","f1","bacc"]].rename(
    columns={"label":"scale_pos_weight","auc":"AUC","auc_std":"AUC_std",
             "f1":"F1_w","bacc":"Balanced_Acc"})
tbl(spw_df)
para(f"→ **Retenu : spw={best_spw_row['label']}** "
     f"(meilleure balanced_accuracy sur CV)")

h(2, "2. Courbe seuil OOF (train uniquement, jamais vue en test)")
tbl(thresh_df)
para(f"![Threshold curve]({p_thresh.name})")
para(f"→ **Seuil retenu : {best_threshold}** "
     f"(recall_1≥0.90 + max balanced_accuracy)")

h(2, "3. Evaluation finale holdout — seuil=0.5 vs seuil tuné")
cmp_df = pd.DataFrame([m_default, m_tuned])
tbl(cmp_df)
para(f"![Threshold comparison]({p_cmp.name})")
para(f"""
**Matrice de confusion (seuil={best_threshold}) :**

| | Prédit bénin | Prédit malveillant |
|---|---|---|
| Vrai bénin | {cm_tuned[0,0]} | {cm_tuned[0,1]} |
| Vrai malveillant | {cm_tuned[1,0]} | {cm_tuned[1,1]} |
""")

h(2, "4. Analyse des faux positifs (descriptive, holdout)")
para(f"FP : **{len(fp_df)}** IP bénignes prédites malveillantes / {(y_test==0).sum()} bénignes totales")
para(f"TN : **{len(tn_df)}** IP bénignes correctes")

for col in ["reverse_dns_pattern","asn_type","is_cloud_provider","has_reverse_dns"]:
    fp_dist = fp_df[col].value_counts(normalize=True).round(3).reset_index()
    fp_dist.columns = [col, "FP_%"]
    tn_dist = tn_df[col].value_counts(normalize=True).round(3).reset_index()
    tn_dist.columns = [col, "TN_%"]
    merged  = fp_dist.merge(tn_dist, on=col, how="outer").fillna(0)
    para(f"**`{col}`** :")
    tbl(merged)

para("""
> Analyse strictement descriptive. Toute modification de modèle suite à cette
> analyse devra être validée par StratifiedGroupKFold sur le train avant tout
> contact avec le holdout.
""")

h(2, "5. SHAP — importance des features")
para(f"![SHAP summary]({p_shap.name})")
tbl(shap_df)

# Detecter domination anormale
top1_pct = mean_shap.max() / mean_shap.sum() * 100
para(f"Feature dominante : **{feat_names[mean_shap.argmax()]}**  "
     f"({top1_pct:.1f}% de l'importance SHAP totale)")
if top1_pct > 50:
    para("⚠️ Une seule feature domine > 50% de l'importance SHAP. "
         "Risque de dépendance excessive. Tester l'ablation de cette feature.")
else:
    para("✅ Importance SHAP distribuée sur plusieurs features — pas de domination anormale.")

h(2, "6. Conclusion")
para(f"""
| Paramètre | Valeur finale |
|---|---|
| Algorithme | XGBoost |
| Config | A (sans country) |
| scale_pos_weight | {best_spw:.3f} ({best_spw_row['label']}) |
| Seuil de décision | **{best_threshold}** (choisi sur OOF) |
| random_state | 42 |

**Métriques holdout finales (une seule passe) :**

| Métrique | Seuil=0.5 | Seuil={best_threshold} | Delta |
|---|---|---|---|
| AUC-ROC | {m_default['AUC-ROC']} | {m_tuned['AUC-ROC']} | — |
| Recall bénin (0) | {m_default['Recall_0']} | {m_tuned['Recall_0']} | {m_tuned['Recall_0']-m_default['Recall_0']:+.4f} |
| Recall malveillant (1) | {m_default['Recall_1']} | {m_tuned['Recall_1']} | {m_tuned['Recall_1']-m_default['Recall_1']:+.4f} |
| Balanced Accuracy | {m_default['Bacc']} | {m_tuned['Bacc']} | {m_tuned['Bacc']-m_default['Bacc']:+.4f} |

Fichier modèle : `data/models/ip_best_model_tuned.joblib`
(contient pipeline + seuil)
""")

with open(OUT_MD, "w", encoding="utf-8") as f:
    f.write("\n".join(lines))

print(f"\nRapport : {OUT_MD}")
print("ip_ml_features.csv : non modifie.")
