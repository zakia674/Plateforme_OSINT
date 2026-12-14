"""
url_ablation_https.py
=====================
Ablation has_https — Variante D.
Utilise un sous-échantillon stratifié de 60 000 URLs (représentatif, équilibré)
pour que les 5 folds CV terminent en temps raisonnable.
Même random_state=42 partout.
Holdout non consulté.
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import (
    roc_auc_score, f1_score, recall_score,
    precision_score, balanced_accuracy_score,
    average_precision_score,
)
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

_SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_SCRIPT_DIR))
from url_features import extract_url_features, FEATURE_NAMES_V1

ROOT       = Path(__file__).resolve().parent.parent.parent
TRAIN_CSV  = ROOT / "data" / "datasets" / "url_splits" / "train.csv"
REPORT_OUT = ROOT / "data" / "processed" / "url_ablation_https_report.md"

RANDOM_STATE = 42
N_CV_FOLDS   = 5
SAMPLE_SIZE  = 60_000   # sous-échantillon stratifié — représentatif 50/50

XGB_PARAMS = dict(
    n_estimators=300,
    max_depth=6,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    min_child_weight=5,
    eval_metric="logloss",
    random_state=RANDOM_STATE,
    n_jobs=-1,
    verbosity=0,
)


def get_tld(url: str) -> str:
    try:
        h = urlparse(url).hostname or ""
        parts = h.split(".")
        return parts[-1] if len(parts) >= 2 else "__none__"
    except Exception:
        return "__none__"


def run_cv_numeric(X: np.ndarray, y: np.ndarray, label: str) -> dict:
    cv = StratifiedKFold(n_splits=N_CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    m = {k: [] for k in ["auc","ap","f1","r1","p1","r0","bacc"]}
    for tr_i, val_i in cv.split(X, y):
        clf = XGBClassifier(**XGB_PARAMS)
        clf.fit(X[tr_i], y[tr_i])
        proba = clf.predict_proba(X[val_i])[:, 1]
        pred  = (proba >= 0.5).astype(int)
        m["auc"].append(roc_auc_score(y[val_i], proba))
        m["ap"].append(average_precision_score(y[val_i], proba))
        m["f1"].append(f1_score(y[val_i], pred, average="weighted"))
        m["r1"].append(recall_score(y[val_i], pred, pos_label=1, zero_division=0))
        m["p1"].append(precision_score(y[val_i], pred, pos_label=1, zero_division=0))
        m["r0"].append(recall_score(y[val_i], pred, pos_label=0, zero_division=0))
        m["bacc"].append(balanced_accuracy_score(y[val_i], pred))
    return {k: round(float(np.mean(v)), 4) for k, v in m.items()} | {"label": label}


def run_cv_with_tld(feat_df: pd.DataFrame, num_features: list, label: str) -> dict:
    """CV avec TLD one-hot — OHE fit uniquement sur fold train."""
    y       = feat_df["label"].values
    X_num   = feat_df[num_features].values
    tld_arr = feat_df["url"].apply(get_tld).values.reshape(-1, 1)
    cv      = StratifiedKFold(n_splits=N_CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    m = {k: [] for k in ["auc","ap","f1","r1","p1","r0","bacc"]}
    for tr_i, val_i in cv.split(X_num, y):
        ohe     = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        X_tr    = np.hstack([X_num[tr_i],  ohe.fit_transform(tld_arr[tr_i])])
        X_val   = np.hstack([X_num[val_i], ohe.transform(tld_arr[val_i])])
        clf = XGBClassifier(**XGB_PARAMS)
        clf.fit(X_tr, y[tr_i])
        proba = clf.predict_proba(X_val)[:, 1]
        pred  = (proba >= 0.5).astype(int)
        m["auc"].append(roc_auc_score(y[val_i], proba))
        m["ap"].append(average_precision_score(y[val_i], proba))
        m["f1"].append(f1_score(y[val_i], pred, average="weighted"))
        m["r1"].append(recall_score(y[val_i], pred, pos_label=1, zero_division=0))
        m["p1"].append(precision_score(y[val_i], pred, pos_label=1, zero_division=0))
        m["r0"].append(recall_score(y[val_i], pred, pos_label=0, zero_division=0))
        m["bacc"].append(balanced_accuracy_score(y[val_i], pred))
    return {k: round(float(np.mean(v)), 4) for k, v in m.items()} | {"label": label}


def top_importances_with_tld(feat_df: pd.DataFrame, num_features: list) -> pd.DataFrame:
    y       = feat_df["label"].values
    X_num   = feat_df[num_features].values
    tld_arr = feat_df["url"].apply(get_tld).values.reshape(-1, 1)
    ohe     = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    tld_enc = ohe.fit_transform(tld_arr)
    tld_cols = [f"tld_{c}" for c in ohe.categories_[0]]
    X_full  = np.hstack([X_num, tld_enc])
    clf = XGBClassifier(**XGB_PARAMS)
    clf.fit(X_full, y)
    imp = pd.DataFrame({
        "feature"   : num_features + tld_cols,
        "importance": clf.feature_importances_,
    }).sort_values("importance", ascending=False).reset_index(drop=True)
    return imp


def print_row(r: dict):
    print(f"  {r['label']:<45}  "
          f"AUC={r['auc']:.4f}  AP={r['ap']:.4f}  F1={r['f1']:.4f}  "
          f"R1={r['r1']:.4f}  P1={r['p1']:.4f}  R0={r['r0']:.4f}  Bacc={r['bacc']:.4f}")


# ── Main ──────────────────────────────────────────────────────────────────────

print("="*65)
print("Ablation has_https — Variante D")
print(f"Sous-échantillon stratifié : {SAMPLE_SIZE:,} URLs (50/50)")
print("Holdout non consulté")
print("="*65)

train_df = pd.read_csv(TRAIN_CSV)
print(f"Train complet : {len(train_df)} lignes")

# Sous-échantillon stratifié 60k — représentatif, équilibré
sss = StratifiedShuffleSplit(n_splits=1, train_size=SAMPLE_SIZE, random_state=RANDOM_STATE)
idx, _ = next(sss.split(train_df, train_df["label"]))
sample_df = train_df.iloc[idx].reset_index(drop=True)
vc = sample_df["label"].value_counts()
print(f"Sous-échantillon : {len(sample_df)} lignes  "
      f"(label=0={vc.get(0,0)}  label=1={vc.get(1,0)})\n")

print("Extraction features...")
rows = [extract_url_features(url) for url in sample_df["url"]]
feat_df = pd.DataFrame(rows, columns=FEATURE_NAMES_V1)
feat_df["label"] = sample_df["label"].values
feat_df["url"]   = sample_df["url"].values

y = feat_df["label"].values

print(f"\n{'Variante':<45}  {'AUC':>6}  {'AP':>6}  {'F1':>6}  "
      f"{'R1':>6}  {'P1':>6}  {'R0':>6}  {'Bacc':>6}")
print("-"*95)

# Variante A — 20 features numériques
feats_A = FEATURE_NAMES_V1
res_A = run_cv_numeric(feat_df[feats_A].values, y, "A — 20 features (baseline)")
print_row(res_A)

# Variante C — 19 + TLD one-hot
feats_C = [f for f in FEATURE_NAMES_V1 if f != "len_tld"]
res_C = run_cv_with_tld(feat_df, feats_C, "C — 19 features + TLD one-hot")
print_row(res_C)

# Variante D — 18 + TLD one-hot, sans has_https
feats_D = [f for f in feats_C if f != "has_https"]
res_D = run_cv_with_tld(feat_df, feats_D, "D — 18 features + TLD one-hot, sans has_https")
print_row(res_D)

# ── Importances ───────────────────────────────────────────────────────────────
print("\n--- Importance dans Variante C (top 5 numériques) ---")
imp_C = top_importances_with_tld(feat_df, feats_C)
num_C = imp_C[~imp_C["feature"].str.startswith("tld_")].head(5)
for _, row in num_C.iterrows():
    marker = " ← has_https" if row["feature"] == "has_https" else ""
    print(f"  {row['feature']:<30}  {row['importance']:.4f}{marker}")

https_imp = imp_C[imp_C["feature"] == "has_https"]["importance"].values
https_val = https_imp[0] if len(https_imp) else 0.0

print("\n--- Top 5 features numériques dans Variante D (sans has_https) ---")
imp_D = top_importances_with_tld(feat_df, feats_D)
num_D = imp_D[~imp_D["feature"].str.startswith("tld_")].head(5)
for _, row in num_D.iterrows():
    print(f"  {row['feature']:<30}  {row['importance']:.4f}")
top1_D_name = num_D.iloc[0]["feature"]
top1_D_val  = num_D.iloc[0]["importance"]

# ── Deltas ────────────────────────────────────────────────────────────────────
print("\n--- Deltas ---")
print(f"  C vs A : ΔAUC={res_C['auc']-res_A['auc']:+.4f}  ΔF1={res_C['f1']-res_A['f1']:+.4f}  ΔBacc={res_C['bacc']-res_A['bacc']:+.4f}")
print(f"  D vs C : ΔAUC={res_D['auc']-res_C['auc']:+.4f}  ΔF1={res_D['f1']-res_C['f1']:+.4f}  ΔBacc={res_D['bacc']-res_C['bacc']:+.4f}")
print(f"  D vs A : ΔAUC={res_D['auc']-res_A['auc']:+.4f}  ΔF1={res_D['f1']-res_A['f1']:+.4f}  ΔBacc={res_D['bacc']-res_A['bacc']:+.4f}")

# ── Interprétation ────────────────────────────────────────────────────────────
delta = res_C["auc"] - res_D["auc"]
print("\n--- Interprétation ---")
if delta <= 0.005:
    cas = "CAS 1 — Faible dépendance"
    conclusion = (
        f"Retirer has_https dégrade l'AUC de seulement {delta:.4f}. "
        "Le modèle ne dépend pas excessivement de cette feature. "
        f"La feature la plus importante sans has_https devient `{top1_D_name}` ({top1_D_val:.4f}). "
        "Variante D est robuste — argument justifiable pour réduire le biais HTTPS/HTTP."
    )
else:
    cas = "CAS 2 — Forte dépendance"
    conclusion = (
        f"Retirer has_https dégrade l'AUC de {delta:.4f}. "
        "has_https est fortement discriminante dans Edgephish. "
        "Conserver Variante C mais documenter explicitement la limite de généralisation : "
        "l'importance dominante de has_https reflète une propriété du dataset, "
        "pas nécessairement du comportement réel du phishing en 2026."
    )
print(f"  {cas}")
print(f"  {conclusion}")

# ── Rapport ───────────────────────────────────────────────────────────────────
lines = []
W = lines.append
W("# Ablation has_https — Variante D\n")
W(f"**Holdout non consulté. Sous-échantillon stratifié : {SAMPLE_SIZE:,} URLs.**\n")
W(f"CV : StratifiedKFold(5, random_state={RANDOM_STATE})\n")

W("## Tableau comparatif A / C / D\n")
W("| Variante | AUC-ROC | AP | F1 | Recall phishing | Precision phishing | Recall légitime | Balanced Acc |")
W("|---|---|---|---|---|---|---|---|")
for r in [res_A, res_C, res_D]:
    W(f"| {r['label']} | {r['auc']} | {r['ap']} | {r['f1']} | {r['r1']} | {r['p1']} | {r['r0']} | {r['bacc']} |")

W("\n## Deltas\n")
W("| | ΔAUC | ΔF1 | ΔBacc |")
W("|---|---|---|---|")
W(f"| C vs A | {res_C['auc']-res_A['auc']:+.4f} | {res_C['f1']-res_A['f1']:+.4f} | {res_C['bacc']-res_A['bacc']:+.4f} |")
W(f"| D vs C | {res_D['auc']-res_C['auc']:+.4f} | {res_D['f1']-res_C['f1']:+.4f} | {res_D['bacc']-res_C['bacc']:+.4f} |")
W(f"| D vs A | {res_D['auc']-res_A['auc']:+.4f} | {res_D['f1']-res_A['f1']:+.4f} | {res_D['bacc']-res_A['bacc']:+.4f} |")

W("\n## Importance has_https dans Variante C\n")
W(f"| Feature | Importance |")
W("|---|---|")
for _, row in num_C.iterrows():
    W(f"| `{row['feature']}` | {row['importance']:.4f} |")

W("\n## Top feature dans Variante D (sans has_https)\n")
W(f"| Feature | Importance |")
W("|---|---|")
for _, row in num_D.iterrows():
    W(f"| `{row['feature']}` | {row['importance']:.4f} |")

W(f"\n## Conclusion\n")
W(f"**{cas}**\n")
W(conclusion)
W(f"\n\n---\n_Holdout isolé jusqu'à l'évaluation finale._")

REPORT_OUT.write_text("\n".join(lines), encoding="utf-8")
print(f"\nRapport : {REPORT_OUT}")
print("\n" + "="*65)
print("Holdout non consulté.")
print("="*65)
