"""
ip_test1_threshold.py
=====================
TEST 1 — Analyse du seuil sur le modèle actuel.

Règles :
  - Modèle actuel : data/models/ip_best_model_tuned.joblib
  - Holdout exact : GroupShuffleSplit(rs=42), test_size=0.2 → 3 791 lignes
  - Aucune modification du modèle, du dataset, ni du holdout
  - Seuils testés : 0.50, 0.55, 0.56, 0.57, 0.58, 0.59, 0.60
  - Focus spécifique : FP unknown+no_rdns vs TP unknown+no_rdns à chaque seuil
"""

import warnings
warnings.filterwarnings("ignore")
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import (confusion_matrix, precision_score, recall_score,
                              f1_score, balanced_accuracy_score)

FEAT_CSV   = ROOT / "data/processed/ip_ml_features.csv"
MODEL_PATH = ROOT / "data/models/ip_best_model_tuned.joblib"
FEATURES_A = ["ip_version", "has_reverse_dns", "reverse_dns_pattern",
              "asn_type", "is_cloud_provider"]
THRESHOLDS = [0.50, 0.55, 0.56, 0.57, 0.58, 0.59, 0.60]

# ── Chargement ──────────────────────────────────────────────────────────────
df  = pd.read_csv(FEAT_CSV)
obj = joblib.load(MODEL_PATH)
pipeline = obj["pipeline"]

groups = df["group"].fillna(
    df["target"].apply(lambda ip: ".".join(ip.split(".")[:3]) + ".0/24")
).values

gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
_, test_idx = next(gss.split(df[FEATURES_A], df["label"].values, groups))

test_df = df.iloc[test_idx].copy().reset_index(drop=True)
y_true  = test_df["label"].values
X_test  = test_df[FEATURES_A]
y_proba = pipeline.predict_proba(X_test)[:, 1]

print("=" * 70)
print("TEST 1 — Analyse du seuil | modèle actuel | holdout 3 791 lignes")
print("=" * 70)
print(f"Holdout : {len(test_df)} IPs  "
      f"(label=0={int((y_true==0).sum())}  label=1={int((y_true==1).sum())})")
print(f"AUC-ROC (inchangée pour tout seuil) : cf. ip_model_tuned_report.md → 0.7837")
print()

# ── Tableau principal ───────────────────────────────────────────────────────
hdr = (f"{'Seuil':>6}  {'TP':>5}  {'TN':>5}  {'FP':>5}  {'FN':>5}  "
       f"{'Prec1':>6}  {'Rec1':>6}  {'F1_1':>6}  "
       f"{'Prec0':>6}  {'Rec0':>6}  {'F1_0':>6}  {'BAccy':>6}")
print(hdr)
print("-" * len(hdr))

results = []
for t in THRESHOLDS:
    y_pred = (y_proba >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

    prec1  = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec1   = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1_1   = 2 * prec1 * rec1 / (prec1 + rec1) if (prec1 + rec1) > 0 else 0.0
    prec0  = tn / (tn + fn) if (tn + fn) > 0 else 0.0
    rec0   = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    f1_0   = 2 * prec0 * rec0 / (prec0 + rec0) if (prec0 + rec0) > 0 else 0.0
    bacc   = balanced_accuracy_score(y_true, y_pred)

    results.append(dict(t=t, tp=tp, tn=tn, fp=fp, fn=fn,
                        prec1=prec1, rec1=rec1, f1_1=f1_1,
                        prec0=prec0, rec0=rec0, f1_0=f1_0, bacc=bacc))

    print(f"{t:>6.2f}  {tp:>5}  {tn:>5}  {fp:>5}  {fn:>5}  "
          f"{prec1:>6.3f}  {rec1:>6.3f}  {f1_1:>6.3f}  "
          f"{prec0:>6.3f}  {rec0:>6.3f}  {f1_0:>6.3f}  {bacc:>6.3f}")

# ── Focus : zone unknown + no_rdns ──────────────────────────────────────────
print()
print("=" * 70)
print("FOCUS — Zone critique : unknown + no_rdns")
print("=" * 70)

mask_zone = (test_df["asn_type"] == "unknown") & (test_df["has_reverse_dns"] == 0)
zone_df   = test_df[mask_zone].copy()
zone_true = y_true[mask_zone.values]
zone_proba = y_proba[mask_zone.values]

n_zone_ben = int((zone_true == 0).sum())
n_zone_mal = int((zone_true == 1).sum())
print(f"\nDans le holdout, zone unknown+no_rdns : {len(zone_df)} IPs")
print(f"  Bénignes (label=0) = {n_zone_ben}  →  FP potentiels")
print(f"  Malveillantes (label=1) = {n_zone_mal}  →  TP potentiels")
print()

# Distribution des probas dans la zone
print("Distribution des probas (zone unknown+no_rdns) :")
for label, name in [(0, "BENIN (FP si >= seuil)"), (1, "MALV (TP si >= seuil)")]:
    mask_lbl = zone_true == label
    p = zone_proba[mask_lbl]
    if len(p) == 0:
        continue
    print(f"  {name} : N={len(p)}  min={p.min():.4f}  max={p.max():.4f}  "
          f"mean={p.mean():.4f}  unique_vals={len(np.unique(p.round(4)))}")

print()
hdr2 = (f"{'Seuil':>6}  {'FP_zone':>8}  {'FP_zone%':>9}  "
        f"{'TP_zone':>8}  {'TP_zone%':>9}  "
        f"{'FP_elim':>8}  {'TP_perdu':>9}")
print(hdr2)
print("-" * len(hdr2))

baseline_fp_zone = int((zone_true[zone_true == 0] >= 0).sum())  # tous sont FP à seuil 0
for r in results:
    t = r["t"]
    y_pred_zone = (zone_proba >= t).astype(int)

    fp_zone = int(((zone_true == 0) & (y_pred_zone == 1)).sum())
    tp_zone = int(((zone_true == 1) & (y_pred_zone == 1)).sum())
    fp_zone_pct = fp_zone / n_zone_ben * 100 if n_zone_ben > 0 else 0
    tp_zone_pct = tp_zone / n_zone_mal * 100 if n_zone_mal > 0 else 0

    fp_elim  = n_zone_ben - fp_zone   # FP éliminés vs si seuil=0
    tp_perdu = n_zone_mal - tp_zone   # TP perdus vs si seuil=0

    print(f"{t:>6.2f}  {fp_zone:>8}  {fp_zone_pct:>8.1f}%  "
          f"{tp_zone:>8}  {tp_zone_pct:>8.1f}%  "
          f"{fp_elim:>8}  {tp_perdu:>9}")

# ── Analyse probabilité brute dans la zone ──────────────────────────────────
print()
print("Valeurs de probabilité uniques dans la zone unknown+no_rdns :")
unique_probas_ben = np.sort(np.unique(zone_proba[zone_true == 0].round(4)))
unique_probas_mal = np.sort(np.unique(zone_proba[zone_true == 1].round(4)))
print(f"  Bénignes (FP) — valeurs uniques : {unique_probas_ben}")
print(f"  Malveillantes (TP) — valeurs uniques : {unique_probas_mal}")

# ── Synthèse delta recall ────────────────────────────────────────────────────
print()
print("=" * 70)
print("SYNTHÈSE — Delta vs baseline (seuil=0.50)")
print("=" * 70)
base = results[0]
hdr3 = (f"{'Seuil':>6}  {'ΔRecall1':>9}  {'ΔRecall0':>9}  "
        f"{'ΔF1_1':>7}  {'ΔBAccy':>7}  {'ΔFP':>7}  {'ΔFN':>7}")
print(hdr3)
print("-" * len(hdr3))
for r in results:
    dr1  = r["rec1"]  - base["rec1"]
    dr0  = r["rec0"]  - base["rec0"]
    df1  = r["f1_1"]  - base["f1_1"]
    dba  = r["bacc"]  - base["bacc"]
    dfp  = r["fp"]    - base["fp"]
    dfn  = r["fn"]    - base["fn"]
    print(f"{r['t']:>6.2f}  {dr1:>+9.3f}  {dr0:>+9.3f}  "
          f"{df1:>+7.3f}  {dba:>+7.3f}  {dfp:>+7}  {dfn:>+7}")
