"""
ip_test2_ptr_features.py
=========================
TEST 2 — Expérience CV sur nouvelles features PTR.

Règles :
  - StratifiedGroupKFold(n_splits=5) sur TRAIN uniquement (rs=42)
  - Holdout NON TOUCHÉ (rs=42, test_size=0.2)
  - Aucune modification du dataset ni du modèle de production
  - XGBoost même config que modèle actuel (scale_pos_weight=2.0)

Configs testées :
  A — features actuelles SANS ip_version
  B — A + ptr_digit_ratio
  C — A + ptr_length
  D — A + ptr_digit_ratio + ptr_length

ptr_digit_ratio : ratio chiffres/len(PTR) → 0 si no PTR
ptr_length      : len(PTR) → 0 si no PTR
Les deux sont des features comportementales locales (rDNS cache existant).
"""

import warnings
warnings.filterwarnings("ignore")
import sys, json
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import roc_auc_score, f1_score, balanced_accuracy_score
import xgboost as xgb

FEAT_CSV   = ROOT / "data/processed/ip_ml_features.csv"
RDNS_CACHE = ROOT / "data/processed/rdns_cache.json"

CAT_FEATS  = ["reverse_dns_pattern", "asn_type"]
NUM_FEATS_BASE = ["has_reverse_dns", "is_cloud_provider"]  # ip_version retiré

# ── Chargement dataset + rDNS cache ─────────────────────────────────────────
df = pd.read_csv(FEAT_CSV)

print("=" * 65)
print("TEST 2 — Features PTR | CV groupée | train uniquement")
print("=" * 65)
print(f"Dataset : {len(df)} IPs | label=0={int((df['label']==0).sum())} | "
      f"label=1={int((df['label']==1).sum())}")

# Charger rDNS cache et calculer les features PTR
print(f"\nChargement rDNS cache...")
with open(RDNS_CACHE, encoding="utf-8") as f:
    rdns_cache = json.load(f)

def ptr_digit_ratio(ip: str) -> float:
    ptr = rdns_cache.get(ip)
    if not ptr:
        return 0.0
    return sum(c.isdigit() for c in ptr) / max(len(ptr), 1)

def ptr_length(ip: str) -> float:
    ptr = rdns_cache.get(ip)
    return float(len(ptr)) if ptr else 0.0

df["ptr_digit_ratio"] = df["target"].apply(ptr_digit_ratio)
df["ptr_length"]      = df["target"].apply(ptr_length)

# Vérification couverture
n_with_ptr = (df["ptr_digit_ratio"] > 0).sum()
print(f"IPs avec PTR (ptr_digit_ratio > 0) : {n_with_ptr} ({n_with_ptr/len(df)*100:.1f}%)")
print(f"ptr_digit_ratio — mean label=0 : {df[df['label']==0]['ptr_digit_ratio'].mean():.4f} | "
      f"label=1 : {df[df['label']==1]['ptr_digit_ratio'].mean():.4f}")
print(f"ptr_length      — mean label=0 : {df[df['label']==0]['ptr_length'].mean():.2f} | "
      f"label=1 : {df[df['label']==1]['ptr_length'].mean():.2f}")

# ── Split train/holdout ──────────────────────────────────────────────────────
BASE_FEATURES = NUM_FEATS_BASE + CAT_FEATS
groups = df["group"].fillna(
    df["target"].apply(lambda ip: ".".join(ip.split(".")[:3]) + ".0/24")
).values

gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
train_idx, _ = next(gss.split(df[BASE_FEATURES], df["label"].values, groups))

train_df     = df.iloc[train_idx].copy().reset_index(drop=True)
y_train      = train_df["label"].values
groups_train = groups[train_idx]

print(f"\nTrain : {len(train_df)} | label=0={int((y_train==0).sum())} | "
      f"label=1={int((y_train==1).sum())}")
print("Holdout non consulté ✅")

# ── Configs ──────────────────────────────────────────────────────────────────
CONFIGS = {
    "A (sans ip_version)" : NUM_FEATS_BASE,
    "B (A + digit_ratio)" : NUM_FEATS_BASE + ["ptr_digit_ratio"],
    "C (A + ptr_length)"  : NUM_FEATS_BASE + ["ptr_length"],
    "D (A + both)"        : NUM_FEATS_BASE + ["ptr_digit_ratio", "ptr_length"],
}

XGB_PARAMS = dict(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=6,
    subsample=0.8,
    colsample_bytree=0.8,
    scale_pos_weight=2.0,
    eval_metric="logloss",
    random_state=42,
    n_jobs=-1,
)

def make_pipeline(num_feats: list) -> Pipeline:
    """Reproduit exactement le pipeline du modèle actuel."""
    preprocessor = ColumnTransformer([
        ("num", "passthrough", num_feats),
        ("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="constant", fill_value="UNKNOWN")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), CAT_FEATS),
    ])
    return Pipeline([
        ("preprocessor", preprocessor),
        ("clf", xgb.XGBClassifier(**XGB_PARAMS)),
    ])

# ── CV ───────────────────────────────────────────────────────────────────────
sgkf = StratifiedGroupKFold(n_splits=5)

print()
print("=" * 65)
print("RÉSULTATS CV — StratifiedGroupKFold(n=5) sur TRAIN")
print("=" * 65)
print()

all_results = {}

for config_name, num_feats in CONFIGS.items():
    feats_all = num_feats + CAT_FEATS
    X_tr = train_df[feats_all]

    aucs, rec1s, rec0s, f1_1s, baccs = [], [], [], [], []

    for fold_i, (tr_i, val_i) in enumerate(
            sgkf.split(X_tr, y_train, groups_train)):
        X_fold_tr = X_tr.iloc[tr_i]
        y_fold_tr = y_train[tr_i]
        X_fold_val = X_tr.iloc[val_i]
        y_fold_val = y_train[val_i]

        pipe = make_pipeline(num_feats)
        pipe.fit(X_fold_tr, y_fold_tr)

        y_proba_val = pipe.predict_proba(X_fold_val)[:, 1]
        y_pred_val  = (y_proba_val >= 0.5).astype(int)

        auc  = roc_auc_score(y_fold_val, y_proba_val)
        rec1 = (y_pred_val[y_fold_val == 1] == 1).mean() if (y_fold_val == 1).sum() > 0 else 0
        rec0 = (y_pred_val[y_fold_val == 0] == 0).mean() if (y_fold_val == 0).sum() > 0 else 0
        f1_1_val = f1_score(y_fold_val, y_pred_val, pos_label=1, zero_division=0)
        bacc = balanced_accuracy_score(y_fold_val, y_pred_val)

        aucs.append(auc)
        rec1s.append(rec1)
        rec0s.append(rec0)
        f1_1s.append(f1_1_val)
        baccs.append(bacc)

    all_results[config_name] = {
        "auc_mean"  : np.mean(aucs),
        "auc_std"   : np.std(aucs),
        "rec1_mean" : np.mean(rec1s),
        "rec1_std"  : np.std(rec1s),
        "rec0_mean" : np.mean(rec0s),
        "rec0_std"  : np.std(rec0s),
        "f1_1_mean" : np.mean(f1_1s),
        "f1_1_std"  : np.std(f1_1s),
        "bacc_mean" : np.mean(baccs),
        "bacc_std"  : np.std(baccs),
        "n_features": len(feats_all),
        "aucs"      : aucs,
        "rec0s"     : rec0s,
        "rec1s"     : rec1s,
    }

    print(f"Config {config_name}")
    print(f"  Features ({len(feats_all)}) : {feats_all}")
    print(f"  AUC-ROC     : {np.mean(aucs):.4f} ± {np.std(aucs):.4f}")
    print(f"  Recall mal  : {np.mean(rec1s):.4f} ± {np.std(rec1s):.4f}")
    print(f"  Recall ben  : {np.mean(rec0s):.4f} ± {np.std(rec0s):.4f}")
    print(f"  F1 malv     : {np.mean(f1_1s):.4f} ± {np.std(f1_1s):.4f}")
    print(f"  Bacc        : {np.mean(baccs):.4f} ± {np.std(baccs):.4f}")
    print()

# ── Tableau comparatif ───────────────────────────────────────────────────────
print("=" * 65)
print("TABLEAU COMPARATIF")
print("=" * 65)
hdr = (f"{'Config':<26}  {'AUC':>7}  {'±':>5}  {'Rec1':>6}  "
       f"{'Rec0':>6}  {'F1_1':>6}  {'Bacc':>6}")
print(hdr)
print("-" * len(hdr))

ref = all_results["A (sans ip_version)"]
for cname, r in all_results.items():
    print(f"{cname:<26}  {r['auc_mean']:>7.4f}  {r['auc_std']:>5.4f}  "
          f"{r['rec1_mean']:>6.4f}  {r['rec0_mean']:>6.4f}  "
          f"{r['f1_1_mean']:>6.4f}  {r['bacc_mean']:>6.4f}")

print()
print("Deltas vs Config A (baseline sans ip_version) :")
hdr2 = (f"{'Config':<26}  {'ΔAUC':>7}  {'ΔRec1':>7}  "
        f"{'ΔRec0':>7}  {'ΔF1_1':>7}  {'ΔBacc':>7}")
print(hdr2)
print("-" * len(hdr2))
for cname, r in all_results.items():
    dauc = r["auc_mean"]  - ref["auc_mean"]
    dr1  = r["rec1_mean"] - ref["rec1_mean"]
    dr0  = r["rec0_mean"] - ref["rec0_mean"]
    df1  = r["f1_1_mean"] - ref["f1_1_mean"]
    dba  = r["bacc_mean"] - ref["bacc_mean"]
    print(f"{cname:<26}  {dauc:>+7.4f}  {dr1:>+7.4f}  "
          f"{dr0:>+7.4f}  {df1:>+7.4f}  {dba:>+7.4f}")

# ── Folds détaillés pour la meilleure config ─────────────────────────────────
best_name = max(all_results, key=lambda k: all_results[k]["bacc_mean"])
print()
print(f"Meilleure config par Bacc : {best_name}")
r = all_results[best_name]
print("Folds AUC  :", [f"{v:.4f}" for v in r["aucs"]])
print("Folds Rec0 :", [f"{v:.4f}" for v in r["rec0s"]])
print("Folds Rec1 :", [f"{v:.4f}" for v in r["rec1s"]])

# ── Conclusion ────────────────────────────────────────────────────────────────
print()
print("=" * 65)
print("CONCLUSION TEST 2")
print("=" * 65)

SEUIL_AMELIO_AUC  = 0.005
SEUIL_AMELIO_REC0 = 0.05

best_vs_A = all_results[best_name]
delta_auc  = best_vs_A["auc_mean"]  - ref["auc_mean"]
delta_rec0 = best_vs_A["rec0_mean"] - ref["rec0_mean"]
delta_rec1 = best_vs_A["rec1_mean"] - ref["rec1_mean"]

print(f"\n  Config retenue candidat : {best_name}")
print(f"  ΔAUC   : {delta_auc:+.4f}  {'✅ signal' if abs(delta_auc) >= SEUIL_AMELIO_AUC else '⚠️ marginal'}")
print(f"  ΔRec0  : {delta_rec0:+.4f}  {'✅ amélioration recall bénin' if delta_rec0 >= SEUIL_AMELIO_REC0 else '⚠️ marginal'}")
print(f"  ΔRec1  : {delta_rec1:+.4f}  {'⚠️ régression recall malv' if delta_rec1 < -0.02 else '✅ stable'}")

if delta_auc >= SEUIL_AMELIO_AUC or delta_rec0 >= SEUIL_AMELIO_REC0:
    print("\n  → Amélioration mesurable. Soumettre à validation holdout.")
else:
    print("\n  → Amélioration marginale. Pas de réentraînement justifié.")

print("\n  Holdout non consulté ✅  |  Dataset non modifié ✅  |  Modèle prod intact ✅")
