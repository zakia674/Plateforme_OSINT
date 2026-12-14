"""
url_final_evaluation.py
=======================
Évaluation finale du modèle URL sur le Holdout (67 945 URLs).
Exécution UNIQUE — le Holdout ne sert qu'à cette évaluation.

Règles strictes :
  - Holdout utilisé UNE SEULE FOIS, ici uniquement
  - Seuil 0.525 fixé par OOF sur le Train, NON recalculé ici
  - Modèle NON réentraîné
  - Features NON modifiées
  - Labels du Holdout utilisés uniquement pour mesurer les métriques,
    jamais pour ajuster le modèle, le seuil ou les features
"""

from __future__ import annotations

import sys
import json
import time
import warnings
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import pandas as pd
import joblib
from sklearn.metrics import (
    roc_auc_score, f1_score, recall_score,
    precision_score, balanced_accuracy_score,
    average_precision_score, confusion_matrix,
)

warnings.filterwarnings("ignore")

_SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_SCRIPT_DIR))
from url_features import extract_url_features, FEATURE_NAMES_V1

ROOT         = Path(__file__).resolve().parent.parent.parent
TRAIN_CSV    = ROOT / "data" / "datasets" / "url_splits" / "train.csv"
HOLDOUT_CSV  = ROOT / "data" / "datasets" / "url_splits" / "holdout.csv"
MODEL_PATH   = ROOT / "data" / "models" / "url" / "url_xgboost_final.joblib"
OHE_PATH     = ROOT / "data" / "models" / "url" / "url_ohe_final.joblib"
THRESH_PATH  = ROOT / "data" / "models" / "url" / "url_threshold.json"
REPORT_OUT   = ROOT / "data" / "processed" / "url_final_evaluation_report.md"

FEATS_NUM = [f for f in FEATURE_NAMES_V1 if f != "len_tld"]
assert len(FEATS_NUM) == 19

def get_tld(url: str) -> str:
    try:
        h = urlparse(url).hostname or ""
        p = h.split(".")
        return p[-1] if len(p) >= 2 else "__none__"
    except Exception:
        return "__none__"


print("=" * 62)
print("Évaluation finale Holdout — URL XGBoost Variante C")
print("Seuil OOF 0.525 — UNE SEULE EXÉCUTION")
print("=" * 62)

# ── Chargement artefacts ──────────────────────────────────────────────────────
clf = joblib.load(MODEL_PATH)
ohe = joblib.load(OHE_PATH)
with open(THRESH_PATH) as f:
    thresh_meta = json.load(f)

threshold       = thresh_meta["threshold"]
ohe_cats        = ohe.categories_[0]
n_ohe_train     = len(ohe_cats)
n_features_train = 19 + n_ohe_train   # attendu : 834

print(f"\nModèle        : {MODEL_PATH.name}")
print(f"OHE           : {OHE_PATH.name}  ({n_ohe_train} TLD catégories)")
print(f"Seuil OOF     : {threshold}  (non recalculé)")
print(f"Features train: {n_features_train}  (19 num + {n_ohe_train} TLD)")

# ── Vérification overlap ──────────────────────────────────────────────────────
train_df   = pd.read_csv(TRAIN_CSV)
holdout_df = pd.read_csv(HOLDOUT_CSV)
overlap    = len(set(train_df["url"]) & set(holdout_df["url"]))
assert overlap == 0, f"OVERLAP TRAIN/HOLDOUT : {overlap}"
print(f"\nTrain : {len(train_df):,}  Holdout : {len(holdout_df):,}  Overlap : {overlap} ✅")

vc = holdout_df["label"].value_counts()
print(f"Holdout  label=0 : {vc.get(0,0):,}  label=1 : {vc.get(1,0):,}")

# ── Extraction features Holdout ───────────────────────────────────────────────
print("\nExtraction features Holdout...")
t0 = time.time()
rows = [extract_url_features(url) for url in holdout_df["url"]]
feat_h = pd.DataFrame(rows, columns=FEATURE_NAMES_V1)
feat_h["label"] = holdout_df["label"].values
feat_h["url"]   = holdout_df["url"].values
print(f"  Fait en {round(time.time()-t0,1)}s")

assert not feat_h[FEATS_NUM].isnull().any().any(), "NaN"

# ── Analyse TLD Holdout ───────────────────────────────────────────────────────
tld_holdout = feat_h["url"].apply(get_tld)
tld_h_set   = set(tld_holdout)
tld_train_set = set(ohe_cats)
tld_unknown = tld_h_set - tld_train_set
n_tld_h     = len(tld_h_set)
n_tld_unk   = len(tld_unknown)
n_rows_unk  = (tld_holdout.isin(tld_unknown)).sum()

print(f"\nTLD distincts Holdout        : {n_tld_h}")
print(f"TLD inconnus (absent du Train): {n_tld_unk}")
print(f"Lignes Holdout avec TLD inconnu : {n_rows_unk}  "
      f"({n_rows_unk/len(holdout_df)*100:.2f}%)")
print(f"→ handle_unknown='ignore' : vecteur OHE nul pour ces TLD ✅")

# ── Construction X_holdout ────────────────────────────────────────────────────
X_num_h  = feat_h[FEATS_NUM].values
tld_arr_h = tld_holdout.values.reshape(-1, 1)
tld_enc_h = ohe.transform(tld_arr_h)          # OHE déjà fit sur Train
X_h       = np.hstack([X_num_h, tld_enc_h])

assert X_h.shape[1] == n_features_train, \
    f"Dimensions incorrectes : {X_h.shape[1]} vs attendu {n_features_train}"
print(f"\nX_holdout shape : {X_h.shape}  ✅  ({n_features_train} features)")

# ── Prédictions ───────────────────────────────────────────────────────────────
y_true = feat_h["label"].values
proba  = clf.predict_proba(X_h)[:, 1]
pred   = (proba >= threshold).astype(int)

# ── Métriques ─────────────────────────────────────────────────────────────────
auc  = roc_auc_score(y_true, proba)
ap   = average_precision_score(y_true, proba)
f1   = f1_score(y_true, pred, pos_label=1, average="binary")
r1   = recall_score(y_true, pred, pos_label=1, zero_division=0)
p1   = precision_score(y_true, pred, pos_label=1, zero_division=0)
r0   = recall_score(y_true, pred, pos_label=0, zero_division=0)
bacc = balanced_accuracy_score(y_true, pred)
cm   = confusion_matrix(y_true, pred)
tn, fp, fn, tp = cm.ravel()

print(f"\n{'='*62}")
print("MÉTRIQUES HOLDOUT (seuil={})".format(threshold))
print(f"{'='*62}")
print(f"  AUC-ROC             : {auc:.4f}")
print(f"  Average Precision   : {ap:.4f}")
print(f"  F1 phishing         : {f1:.4f}")
print(f"  Recall phishing     : {r1:.4f}")
print(f"  Precision phishing  : {p1:.4f}")
print(f"  Recall légitime     : {r0:.4f}")
print(f"  Balanced Accuracy   : {bacc:.4f}")
print(f"\n  Matrice de confusion :")
print(f"                  Prédit 0   Prédit 1")
print(f"  Réel 0 (légit)  {tn:>8}   {fp:>8}   (FP={fp})")
print(f"  Réel 1 (phish)  {fn:>8}   {tp:>8}   (FN={fn})")

# ── Comparaison OOF vs Holdout ────────────────────────────────────────────────
OOF_METRICS = {
    "auc" : thresh_meta["auc_oof"],
    "ap"  : thresh_meta["ap_oof"],
    "f1"  : thresh_meta["f1_at_threshold"],
    "r1"  : thresh_meta["recall1"],
    "p1"  : thresh_meta["precision1"],
    "r0"  : thresh_meta["recall0"],
    "bacc": thresh_meta["bacc"],
}
HOLD_METRICS = {
    "auc": auc, "ap": ap, "f1": f1,
    "r1": r1, "p1": p1, "r0": r0, "bacc": bacc,
}

print(f"\n{'='*62}")
print("COMPARAISON OOF vs HOLDOUT")
print(f"{'='*62}")
print(f"  {'Métrique':<22}  {'OOF':>8}  {'Holdout':>8}  {'Delta':>8}")
print("  " + "-"*50)
for k, lbl in [("auc","AUC-ROC"),("ap","AP"),("f1","F1 phishing"),
               ("r1","Recall phishing"),("p1","Precision phishing"),
               ("r0","Recall légitime"),("bacc","Balanced Acc")]:
    d = HOLD_METRICS[k] - OOF_METRICS[k]
    flag = "  ⚠" if abs(d) > 0.01 else ""
    print(f"  {lbl:<22}  {OOF_METRICS[k]:>8.4f}  "
          f"{HOLD_METRICS[k]:>8.4f}  {d:>+8.4f}{flag}")

# Interprétation
max_delta = max(abs(HOLD_METRICS[k] - OOF_METRICS[k])
                for k in ["auc","f1","r1","p1","bacc"])
if max_delta <= 0.005:
    generalisation = "EXCELLENTE — écart max < 0.005 sur toutes les métriques."
elif max_delta <= 0.01:
    generalisation = "BONNE — écart max < 0.010, légère variance attendue."
else:
    generalisation = (f"ÉCART SIGNIFICATIF (max={max_delta:.4f}) — "
                      "vérifier le pipeline ou la distribution du Holdout.")
print(f"\n  Généralisation : {generalisation}")

# ── Rapport ───────────────────────────────────────────────────────────────────
lines = []
W = lines.append
W("# Évaluation finale Holdout — URL XGBoost Variante C\n")
W("**Exécution unique du Holdout. Seuil non recalculé.**\n")

W("## Configuration\n")
W(f"- Modèle : `url_xgboost_final.joblib` (entraîné sur {len(train_df):,} URLs)")
W(f"- OHE    : `url_ohe_final.joblib` ({n_ohe_train} TLD catégories)")
W(f"- Seuil  : **{threshold}** (déterminé par OOF sur le Train, non modifié)")
W(f"- Holdout: {len(holdout_df):,} URLs | label=0={vc.get(0,0):,} | label=1={vc.get(1,0):,}")
W(f"- Overlap train/holdout : {overlap} ✅\n")

W("## TLD — analyse Holdout\n")
W(f"| | Valeur |")
W(f"|---|---|")
W(f"| TLD distincts dans le Holdout | {n_tld_h} |")
W(f"| TLD inconnus (absents du Train) | {n_tld_unk} |")
W(f"| Lignes avec TLD inconnu | {n_rows_unk} ({n_rows_unk/len(holdout_df)*100:.2f}%) |")
W(f"| Traitement | `handle_unknown='ignore'` → vecteur OHE nul ✅ |\n")

W("## Métriques finales Holdout\n")
W(f"Seuil appliqué : **{threshold}**\n")
W("| Métrique | Valeur |")
W("|---|---|")
for k, lbl in [("auc","AUC-ROC"),("ap","Average Precision"),
               ("f1","F1 phishing"),("r1","Recall phishing"),
               ("p1","Precision phishing"),("r0","Recall légitime"),
               ("bacc","Balanced Accuracy")]:
    W(f"| {lbl} | **{HOLD_METRICS[k]:.4f}** |")

W(f"\n## Matrice de confusion\n")
W("| | Prédit Légitime | Prédit Phishing |")
W("|---|---|---|")
W(f"| Réel Légitime | {tn} (TN) | {fp} (FP) |")
W(f"| Réel Phishing | {fn} (FN) | {tp} (TP) |\n")

W("## Comparaison OOF vs Holdout\n")
W("| Métrique | OOF (Train) | Holdout | Delta |")
W("|---|---|---|---|")
for k, lbl in [("auc","AUC-ROC"),("ap","AP"),("f1","F1 phishing"),
               ("r1","Recall phishing"),("p1","Precision phishing"),
               ("r0","Recall légitime"),("bacc","Balanced Acc")]:
    d = HOLD_METRICS[k] - OOF_METRICS[k]
    flag = " ⚠" if abs(d) > 0.01 else ""
    W(f"| {lbl} | {OOF_METRICS[k]:.4f} | {HOLD_METRICS[k]:.4f} | {d:+.4f}{flag} |")

W(f"\n## Interprétation de la généralisation\n")
W(f"**{generalisation}**\n")
W("Les écarts OOF → Holdout reflètent la variance naturelle entre deux")
W("sous-ensembles distincts du même dataset (EdgePhish).")
W("Les métriques OOF ont été calculées sur des prédictions de modèles")
W("n'ayant jamais vu les URLs correspondantes.")
W(f"\nNote : `has_https` reste la feature la plus importante (≈60%).")
W("Sur EdgePhish, HTTPS est fortement corrélé à la classe légitime.")
W("Cette caractéristique est une limite de généralisation documentée :")
W("en production, les URLs de phishing utilisent de plus en plus HTTPS.\n")

W("## Vérifications\n")
W(f"- Chevauchement Train/Holdout : {overlap} ✅")
W("- Labels du Holdout utilisés uniquement pour mesurer les métriques ✅")
W("- Seuil non recalculé sur le Holdout ✅")
W("- Modèle non réentraîné ✅")
W("- Features non modifiées ✅\n")
W("---\n_Évaluation finale complète._")

REPORT_OUT.write_text("\n".join(lines), encoding="utf-8")
print(f"\nRapport : {REPORT_OUT}")
print("\n" + "=" * 62)
print(f"Généralisation : {generalisation}")
print("=" * 62)
