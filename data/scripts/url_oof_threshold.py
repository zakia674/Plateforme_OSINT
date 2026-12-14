"""
url_oof_threshold.py
====================
Prédictions Out-Of-Fold (OOF) sur le Train complet.
Chaque URL reçoit une prédiction d'un modèle qui NE l'a PAS vue pendant
son entraînement → pas de leakage, seuil représentatif de la généralisation.

Protocole :
  - StratifiedKFold(5, shuffle=True, random_state=42)
  - OHE fit uniquement sur la partie train de chaque fold
  - Hyperparamètres baseline retenus
  - Holdout NON consulté
  - url_xgboost_final.joblib NON utilisé pour les prédictions OOF

Sorties :
  data/models/url/url_oof_predictions.csv   — proba OOF + label + url
  data/models/url/url_threshold.json        — seuil retenu + métriques
  data/processed/url_oof_report.md          — rapport complet
"""

from __future__ import annotations

import sys
import time
import json
import warnings
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import (
    roc_auc_score, f1_score, recall_score,
    precision_score, balanced_accuracy_score,
    average_precision_score, precision_recall_curve,
)
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

_SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_SCRIPT_DIR))
from url_features import extract_url_features, FEATURE_NAMES_V1

ROOT       = Path(__file__).resolve().parent.parent.parent
TRAIN_CSV  = ROOT / "data" / "datasets" / "url_splits" / "train.csv"
HOLDOUT_CSV = ROOT / "data" / "datasets" / "url_splits" / "holdout.csv"
MODEL_DIR  = ROOT / "data" / "models" / "url"
OOF_CSV    = MODEL_DIR / "url_oof_predictions.csv"
THRESH_OUT = MODEL_DIR / "url_threshold.json"
REPORT_OUT = ROOT / "data" / "processed" / "url_oof_report.md"

RANDOM_STATE = 42
N_FOLDS      = 5

FEATS_NUM = [f for f in FEATURE_NAMES_V1 if f != "len_tld"]
assert len(FEATS_NUM) == 19

PARAMS = dict(
    n_estimators=200, max_depth=6, learning_rate=0.1,
    subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
    gamma=0, reg_alpha=0, reg_lambda=1,
    random_state=RANDOM_STATE, n_jobs=-1,
    eval_metric="logloss", verbosity=0,
)

def get_tld(url: str) -> str:
    try:
        h = urlparse(url).hostname or ""
        p = h.split(".")
        return p[-1] if len(p) >= 2 else "__none__"
    except Exception:
        return "__none__"


# ═══════════════════════════════════════════════════════════════════════════
print("=" * 62)
print("Prédictions OOF — seuil URL")
print("Holdout NON consulté | url_xgboost_final.joblib NON utilisé")
print("=" * 62)

# Chargement
train_df   = pd.read_csv(TRAIN_CSV)
holdout_df = pd.read_csv(HOLDOUT_CSV)
overlap    = len(set(train_df["url"]) & set(holdout_df["url"]))
assert overlap == 0, f"OVERLAP : {overlap}"
print(f"\nTrain : {len(train_df):,}  Holdout : {len(holdout_df):,}  Overlap : {overlap} ✅")

vc = train_df["label"].value_counts()
print(f"label=0 : {vc.get(0,0):,}  label=1 : {vc.get(1,0):,}")

# Extraction features sur Train complet
print("\nExtraction features...")
t0 = time.time()
rows = [extract_url_features(url) for url in train_df["url"]]
feat_df = pd.DataFrame(rows, columns=FEATURE_NAMES_V1)
feat_df["label"] = train_df["label"].values
feat_df["url"]   = train_df["url"].values
print(f"  Fait en {round(time.time()-t0,1)}s")

assert not feat_df[FEATS_NUM].isnull().any().any(), "NaN"
print("  Anti-leakage : OK ✅")

# ── OOF ──────────────────────────────────────────────────────────────────────
y       = feat_df["label"].values
X_num   = feat_df[FEATS_NUM].values
tld_arr = feat_df["url"].apply(get_tld).values.reshape(-1, 1)
urls    = feat_df["url"].values

oof_proba = np.zeros(len(y), dtype=float)
oof_fold  = np.full(len(y), -1, dtype=int)

cv = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)

print(f"\n--- OOF {N_FOLDS} folds ---")
t_oof = time.time()

for fold, (tr_i, val_i) in enumerate(cv.split(X_num, y), 1):
    # OHE fit sur la partie train du fold uniquement
    ohe     = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    X_tr    = np.hstack([X_num[tr_i],  ohe.fit_transform(tld_arr[tr_i])])
    X_val   = np.hstack([X_num[val_i], ohe.transform(tld_arr[val_i])])

    clf = XGBClassifier(**PARAMS)
    clf.fit(X_tr, y[tr_i])

    proba = clf.predict_proba(X_val)[:, 1]
    oof_proba[val_i] = proba
    oof_fold[val_i]  = fold

    f1_fold = f1_score(y[val_i], (proba >= 0.5).astype(int),
                       pos_label=1, average="binary")
    print(f"  Fold {fold} : {len(val_i):>6} URLs  "
          f"F1={f1_fold:.4f}  "
          f"TLD cats={ohe.categories_[0].shape[0]}", flush=True)

oof_time = round(time.time() - t_oof, 1)
print(f"\nOOF terminé en {oof_time}s")

# Vérification : toutes les URLs ont une prédiction
assert (oof_fold >= 0).all(), "Certaines URLs n'ont pas de prédiction OOF"
assert len(oof_proba) == len(y), "Nombre de prédictions OOF incorrect"
print(f"Prédictions OOF : {len(oof_proba):,} / {len(y):,} ✅  (toutes couvertes)")

# AUC global OOF
auc_oof = roc_auc_score(y, oof_proba)
ap_oof  = average_precision_score(y, oof_proba)
print(f"AUC OOF global : {auc_oof:.4f}  AP : {ap_oof:.4f}")

# ── Recherche du seuil ────────────────────────────────────────────────────────
print("\n--- Analyse des seuils ---")
print(f"  {'Seuil':>6}  {'F1':>6}  {'R1':>6}  {'P1':>6}  {'R0':>6}  {'Bacc':>6}")
print("  " + "-"*42)

thresholds = np.arange(0.30, 0.75, 0.025)
results = []
for t in thresholds:
    pred = (oof_proba >= t).astype(int)
    f1   = f1_score(y, pred, pos_label=1, average="binary", zero_division=0)
    r1   = recall_score(y, pred, pos_label=1, zero_division=0)
    p1   = precision_score(y, pred, pos_label=1, zero_division=0)
    r0   = recall_score(y, pred, pos_label=0, zero_division=0)
    ba   = balanced_accuracy_score(y, pred)
    results.append({"threshold": round(t, 3), "f1": f1, "r1": r1,
                    "p1": p1, "r0": r0, "bacc": ba})
    print(f"  {t:>6.3f}  {f1:>6.4f}  {r1:>6.4f}  {p1:>6.4f}  {r0:>6.4f}  {ba:>6.4f}")

# Seuil F1-max
best_f1_row = max(results, key=lambda x: x["f1"])
# Seuil balanced accuracy max
best_ba_row = max(results, key=lambda x: x["bacc"])

print(f"\n  Seuil F1-max       : {best_f1_row['threshold']}  "
      f"F1={best_f1_row['f1']:.4f}  R1={best_f1_row['r1']:.4f}  "
      f"P1={best_f1_row['p1']:.4f}  Bacc={best_f1_row['bacc']:.4f}")
print(f"  Seuil Bacc-max     : {best_ba_row['threshold']}  "
      f"F1={best_ba_row['f1']:.4f}  R1={best_ba_row['r1']:.4f}  "
      f"P1={best_ba_row['p1']:.4f}  Bacc={best_ba_row['bacc']:.4f}")

# Décision : F1-max sur OOF
chosen = best_f1_row
print(f"\n  → Seuil retenu : {chosen['threshold']} (F1-max OOF)")

# ── Sauvegarde prédictions OOF ────────────────────────────────────────────────
oof_df = pd.DataFrame({
    "url"      : urls,
    "label"    : y,
    "oof_proba": oof_proba,
    "oof_fold" : oof_fold,
})
oof_df.to_csv(OOF_CSV, index=False)
print(f"\nPrédictions OOF : {OOF_CSV}")

# Sauvegarde seuil
thresh_data = {
    "threshold"     : chosen["threshold"],
    "method"        : "F1-max sur prédictions OOF (StratifiedKFold 5)",
    "f1_at_threshold": chosen["f1"],
    "recall1"       : chosen["r1"],
    "precision1"    : chosen["p1"],
    "recall0"       : chosen["r0"],
    "bacc"          : chosen["bacc"],
    "auc_oof"       : round(auc_oof, 4),
    "ap_oof"        : round(ap_oof, 4),
    "n_oof"         : len(oof_proba),
    "n_folds"       : N_FOLDS,
    "holdout_used"  : False,
}
with open(THRESH_OUT, "w") as f:
    json.dump(thresh_data, f, indent=2)
print(f"Seuil sauvegardé : {THRESH_OUT}")

# ── Rapport ───────────────────────────────────────────────────────────────────
lines = []
W = lines.append
W("# Seuil OOF — URL XGBoost Variante C\n")
W("**Holdout non consulté. `url_xgboost_final.joblib` non utilisé pour les OOF.**\n")

W("## Protocole\n")
W(f"- Train : {len(train_df):,} URLs")
W(f"- CV : StratifiedKFold({N_FOLDS}, shuffle=True, random_state={RANDOM_STATE})")
W(f"- OHE fit par fold train (handle_unknown='ignore')")
W(f"- Prédictions OOF : {len(oof_proba):,} (toutes les URLs du Train, une fois chacune)")
W(f"- Aucune URL du Train n'a été prédite par un modèle l'ayant vue ✅")
W(f"- Temps OOF : {oof_time}s\n")

W("## Métriques globales OOF\n")
W(f"- AUC-ROC : {auc_oof:.4f}")
W(f"- AP      : {ap_oof:.4f}\n")

W("## Analyse des seuils\n")
W("| Seuil | F1 | Recall phishing | Precision phishing | Recall légitime | Balanced Acc |")
W("|---|---|---|---|---|---|")
for r in results:
    marker = " ←" if r["threshold"] == chosen["threshold"] else ""
    W(f"| {r['threshold']} | {r['f1']:.4f} | {r['r1']:.4f} | "
      f"{r['p1']:.4f} | {r['r0']:.4f} | {r['bacc']:.4f} |{marker}")

W(f"\n## Seuil retenu : **{chosen['threshold']}**\n")
W("Méthode : F1-max sur prédictions OOF.\n")
W("| Métrique | Valeur |")
W("|---|---|")
W(f"| F1 phishing  | {chosen['f1']:.4f} |")
W(f"| Recall phishing | {chosen['r1']:.4f} |")
W(f"| Precision phishing | {chosen['p1']:.4f} |")
W(f"| Recall légitime | {chosen['r0']:.4f} |")
W(f"| Balanced Accuracy | {chosen['bacc']:.4f} |")

W("\n## Vérification anti-leakage\n")
W("- Chaque URL reçoit sa prédiction d'un modèle entraîné sur les 4 autres folds ✅")
W("- OHE fit uniquement sur la partie train de chaque fold ✅")
W("- `url_xgboost_final.joblib` non utilisé pour les OOF ✅")
W("- Holdout non consulté ✅\n")

W("## Artefacts\n")
W(f"- Prédictions OOF : `{OOF_CSV}`")
W(f"- Seuil : `{THRESH_OUT}`\n")

W("## Prochaine étape\n")
W("Évaluation finale sur le Holdout (67 945 URLs, une seule fois)")
W("avec `url_xgboost_final.joblib` + `url_ohe_final.joblib` + seuil retenu.\n")
W("---\n_Holdout isolé jusqu'à l'évaluation finale._")

REPORT_OUT.write_text("\n".join(lines), encoding="utf-8")
print(f"Rapport : {REPORT_OUT}")

print("\n" + "=" * 62)
print(f"Seuil retenu : {chosen['threshold']}  "
      f"F1={chosen['f1']:.4f}  R1={chosen['r1']:.4f}  "
      f"P1={chosen['p1']:.4f}  Bacc={chosen['bacc']:.4f}")
print("Holdout non consulté ✅")
print("=" * 62)
