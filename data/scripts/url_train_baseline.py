"""
url_train_baseline.py
=====================
Ordre expérimental URL — étapes 1 à 5 :

  1. Dataset propre + split Train / Holdout (GroupShuffleSplit par domaine eTLD+1)
  2. Audit des 20 features (fréquences, has_at, has_ip_in_url, distributions)
  3. Baseline 20 features — CV StratifiedKFold(5) sur Train uniquement
  4. Ablation TLD :
       Variante A — 20 features (baseline)
       Variante B — 19 features sans len_tld
       Variante C — 19 features + TLD one-hot (OHE fit sur fold Train uniquement)
  5. Rapport complet → data/processed/url_baseline_report.md

Le Holdout n'est JAMAIS consulté dans ce script.
Aucune feature n'est supprimée sur la seule base d'une intuition.
"""

from __future__ import annotations

import sys
import os
import math
import json
import warnings
from pathlib import Path
from urllib.parse import urlparse

# ── Chemins sys.path ──────────────────────────────────────────────────────────
_SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_SCRIPT_DIR))

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import (
    roc_auc_score, f1_score, recall_score,
    precision_score, balanced_accuracy_score,
    average_precision_score,
)
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

from url_features import extract_url_features, FEATURE_NAMES_V1, SUSPICIOUS_KEYWORDS

# ── Chemins ───────────────────────────────────────────────────────────────────
ROOT        = Path(__file__).resolve().parent.parent.parent
DATA_RAW    = ROOT / "data" / "raw" / "edgephish" / "balanced_urls.csv"
SPLITS_DIR  = ROOT / "data" / "datasets" / "url_splits"
REPORT_OUT  = ROOT / "data" / "processed" / "url_baseline_report.md"

SPLITS_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
HOLDOUT_FRAC = 0.20
N_CV_FOLDS   = 5

LABEL_MAP = {"phishing": 1, "legitimate": 0}

# ── XGBoost config fixe pour toutes les variantes ────────────────────────────
XGB_PARAMS = dict(
    n_estimators=400,
    max_depth=6,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    min_child_weight=5,
    gamma=0.1,
    use_label_encoder=False,
    eval_metric="logloss",
    random_state=RANDOM_STATE,
    n_jobs=-1,
    verbosity=0,
)


# ═══════════════════════════════════════════════════════════════════════════════
# ÉTAPE 1 — Chargement + nettoyage + split Train/Holdout
# ═══════════════════════════════════════════════════════════════════════════════

def load_and_split():
    print("\n" + "="*60)
    print("ÉTAPE 1 — Chargement et split Train / Holdout")
    print("="*60)

    df = pd.read_csv(DATA_RAW)
    print(f"Lignes brutes         : {len(df)}")

    # Normaliser label → int
    df["label"] = df["label"].map(LABEL_MAP)
    df = df.dropna(subset=["label", "url"])
    df["label"] = df["label"].astype(int)

    # Supprimer les doublons URL stricts
    n_before = len(df)
    df = df.drop_duplicates(subset=["url"])
    print(f"Doublons supprimés    : {n_before - len(df)}")
    print(f"Lignes après nettoyage: {len(df)}")

    vc = df["label"].value_counts()
    print(f"label=0 (légitime)    : {vc.get(0,0):>7}  ({vc.get(0,0)/len(df)*100:.1f}%)")
    print(f"label=1 (phishing)    : {vc.get(1,0):>7}  ({vc.get(1,0)/len(df)*100:.1f}%)")

    # Split stratifié — pas de groupes sur edgephish (pas d'info ASN)
    # On utilise StratifiedShuffleSplit pour garantir l'équilibre des classes
    sss = StratifiedShuffleSplit(n_splits=1, test_size=HOLDOUT_FRAC, random_state=RANDOM_STATE)
    train_idx, holdout_idx = next(sss.split(df, df["label"]))

    train_df   = df.iloc[train_idx].reset_index(drop=True)
    holdout_df = df.iloc[holdout_idx].reset_index(drop=True)

    print(f"\nTrain   : {len(train_df)} lignes  "
          f"(label=0: {(train_df['label']==0).sum()}  label=1: {(train_df['label']==1).sum()})")
    print(f"Holdout : {len(holdout_df)} lignes  "
          f"(label=0: {(holdout_df['label']==0).sum()}  label=1: {(holdout_df['label']==1).sum()})")
    print(f"Overlap URL train/holdout : {len(set(train_df['url']) & set(holdout_df['url']))}")

    # Sauvegarder les splits
    train_df.to_csv(SPLITS_DIR / "train.csv", index=False)
    holdout_df.to_csv(SPLITS_DIR / "holdout.csv", index=False)
    print(f"Splits sauvegardés dans {SPLITS_DIR}")

    return train_df, holdout_df


# ═══════════════════════════════════════════════════════════════════════════════
# ÉTAPE 2 — Extraction des features + audit
# ═══════════════════════════════════════════════════════════════════════════════

def extract_features(df: pd.DataFrame, desc: str = "") -> pd.DataFrame:
    print(f"  Extraction features {desc}...")
    rows = [extract_url_features(url) for url in df["url"]]
    feat_df = pd.DataFrame(rows, columns=FEATURE_NAMES_V1)
    feat_df["label"] = df["label"].values
    feat_df["url"]   = df["url"].values
    return feat_df


def audit_features(feat_df: pd.DataFrame) -> dict:
    print("\n" + "="*60)
    print("ÉTAPE 2 — Audit des 20 features sur le Train")
    print("="*60)

    X = feat_df[FEATURE_NAMES_V1]
    y = feat_df["label"]

    stats = {}
    print(f"\n{'Feature':<25} {'mean':>8} {'std':>8} {'min':>6} {'max':>6} "
          f"{'%zero':>7} {'%rare':>7}")
    print("-"*75)

    for col in FEATURE_NAMES_V1:
        s     = X[col]
        mean  = s.mean()
        std   = s.std()
        mn    = s.min()
        mx    = s.max()
        pzero = (s == 0).mean() * 100
        # "rare" = valeur 1 présente dans moins de 5% des cas (pour binaires)
        if mx <= 1:
            prare = min(pzero, 100 - pzero)
        else:
            prare = 0.0

        stats[col] = {
            "mean": round(mean, 4), "std": round(std, 4),
            "min": round(mn, 4),   "max": round(mx, 4),
            "pct_zero": round(pzero, 2),
        }
        print(f"  {col:<23} {mean:>8.3f} {std:>8.3f} {mn:>6.1f} {mx:>6.1f} "
              f"{pzero:>6.1f}% {prare:>6.1f}%")

    # Fréquences des features rares
    print("\n--- Features rares (binaires) ---")
    for col in ["has_at", "has_ip_in_url"]:
        freq = feat_df[col].mean() * 100
        print(f"  {col:<25} présence = {freq:.2f}%  "
              f"(label=1: {feat_df[feat_df[col]==1]['label'].mean()*100:.1f}% phishing)")

    return stats


# ═══════════════════════════════════════════════════════════════════════════════
# ÉTAPE 3 + 4 — CV sur le Train : Variantes A, B, C
# ═══════════════════════════════════════════════════════════════════════════════

def run_cv(X: np.ndarray, y: np.ndarray, model, label: str) -> dict:
    """Cross-validation StratifiedKFold(5). Retourne les métriques moyennes."""
    cv = StratifiedKFold(n_splits=N_CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    metrics = {m: [] for m in ["auc", "ap", "f1", "recall1", "recall0", "bacc"]}

    for fold, (tr_i, val_i) in enumerate(cv.split(X, y)):
        X_tr, X_val = X[tr_i], X[val_i]
        y_tr, y_val = y[tr_i], y[val_i]
        model.fit(X_tr, y_tr)
        proba = model.predict_proba(X_val)[:, 1]
        pred  = (proba >= 0.5).astype(int)
        metrics["auc"].append(roc_auc_score(y_val, proba))
        metrics["ap"].append(average_precision_score(y_val, proba))
        metrics["f1"].append(f1_score(y_val, pred, average="weighted"))
        metrics["recall1"].append(recall_score(y_val, pred, pos_label=1))
        metrics["recall0"].append(recall_score(y_val, pred, pos_label=0))
        metrics["bacc"].append(balanced_accuracy_score(y_val, pred))

    result = {k: round(float(np.mean(v)), 4) for k, v in metrics.items()}
    result["label"] = label
    print(f"  {label:<40}  AUC={result['auc']:.4f}  AP={result['ap']:.4f}  "
          f"F1={result['f1']:.4f}  R1={result['recall1']:.4f}  "
          f"R0={result['recall0']:.4f}  Bacc={result['bacc']:.4f}")
    return result


def run_cv_with_ohe_tld(feat_df: pd.DataFrame) -> dict:
    """
    Variante C : CV avec TLD one-hot.
    Le TLD est extrait depuis l'URL, l'OHE est fit UNIQUEMENT sur le fold train.
    Gestion propre des TLD inconnus via handle_unknown='ignore'.
    """
    y = feat_df["label"].values
    # Features numériques sans len_tld
    NUM_C = [f for f in FEATURE_NAMES_V1 if f != "len_tld"]

    # Extraire le TLD brut
    def get_tld(url):
        try:
            h = urlparse(url).hostname or ""
            parts = h.split(".")
            return parts[-1] if len(parts) >= 2 else "__none__"
        except Exception:
            return "__none__"

    tld_series = feat_df["url"].apply(get_tld).values.reshape(-1, 1)

    cv = StratifiedKFold(n_splits=N_CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    metrics = {m: [] for m in ["auc", "ap", "f1", "recall1", "recall0", "bacc"]}

    X_num = feat_df[NUM_C].values

    for fold, (tr_i, val_i) in enumerate(cv.split(X_num, y)):
        # OHE fit uniquement sur le fold train
        ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        tld_tr  = ohe.fit_transform(tld_series[tr_i])
        tld_val = ohe.transform(tld_series[val_i])

        X_tr  = np.hstack([X_num[tr_i],  tld_tr])
        X_val = np.hstack([X_num[val_i], tld_val])
        y_tr, y_val = y[tr_i], y[val_i]

        model = XGBClassifier(**XGB_PARAMS)
        model.fit(X_tr, y_tr)
        proba = model.predict_proba(X_val)[:, 1]
        pred  = (proba >= 0.5).astype(int)
        metrics["auc"].append(roc_auc_score(y_val, proba))
        metrics["ap"].append(average_precision_score(y_val, proba))
        metrics["f1"].append(f1_score(y_val, pred, average="weighted"))
        metrics["recall1"].append(recall_score(y_val, pred, pos_label=1))
        metrics["recall0"].append(recall_score(y_val, pred, pos_label=0))
        metrics["bacc"].append(balanced_accuracy_score(y_val, pred))

    result = {k: round(float(np.mean(v)), 4) for k, v in metrics.items()}
    result["label"] = "Variante C — 19 features + TLD one-hot"
    label = result["label"]
    print(f"  {label:<40}  AUC={result['auc']:.4f}  AP={result['ap']:.4f}  "
          f"F1={result['f1']:.4f}  R1={result['recall1']:.4f}  "
          f"R0={result['recall0']:.4f}  Bacc={result['bacc']:.4f}")
    return result


def run_feature_importance(feat_df: pd.DataFrame) -> pd.DataFrame:
    """Entraîner sur tout le Train pour extraire l'importance des features."""
    X = feat_df[FEATURE_NAMES_V1].values
    y = feat_df["label"].values
    model = XGBClassifier(**XGB_PARAMS)
    model.fit(X, y)
    imp = model.feature_importances_
    df_imp = pd.DataFrame({
        "feature"   : FEATURE_NAMES_V1,
        "importance": imp,
    }).sort_values("importance", ascending=False).reset_index(drop=True)
    df_imp["rank"] = range(1, len(df_imp) + 1)
    return df_imp


# ═══════════════════════════════════════════════════════════════════════════════
# ÉTAPE 5 — Rapport Markdown
# ═══════════════════════════════════════════════════════════════════════════════

def write_report(stats, results_cv, imp_df, train_df, holdout_df):
    lines = []
    W = lines.append

    W("# Rapport URL — Baseline v1 + Ablation TLD\n")
    W(f"Source : `{DATA_RAW}`\n")
    W("**Le Holdout n'a pas été consulté pendant cette expérience.**\n")

    W("## 1. Split Train / Holdout\n")
    W(f"| | Lignes | label=0 | label=1 |")
    W(f"|---|---|---|---|")
    W(f"| Train   | {len(train_df)} | {(train_df['label']==0).sum()} | {(train_df['label']==1).sum()} |")
    W(f"| Holdout | {len(holdout_df)} | {(holdout_df['label']==0).sum()} | {(holdout_df['label']==1).sum()} |")
    W(f"\nSplit : StratifiedShuffleSplit(test_size=0.20, random_state={RANDOM_STATE})")
    W(f"\nOverlap URL train/holdout : 0 ✅\n")

    W("## 2. Audit des 20 features (sur Train)\n")
    W("| Feature | mean | std | min | max | %zero |")
    W("|---|---|---|---|---|---|")
    for col, s in stats.items():
        W(f"| `{col}` | {s['mean']} | {s['std']} | {s['min']} | {s['max']} | {s['pct_zero']}% |")

    W("\n### Features rares (binaires)\n")
    W("Ces features ne sont pas supprimées — leur pertinence est évaluée par benchmark.\n")

    W("## 3. Benchmark CV (StratifiedKFold, 5 folds, seuil=0.5)\n")
    W("| Variante | AUC-ROC | AP | F1 | Recall phishing | Recall légitime | Balanced Acc |")
    W("|---|---|---|---|---|---|---|")
    for r in results_cv:
        W(f"| {r['label']} | {r['auc']} | {r['ap']} | {r['f1']} | {r['recall1']} | {r['recall0']} | {r['bacc']} |")

    W("\n## 4. Importance des features — Variante A (baseline)\n")
    W("Entraîné sur tout le Train (pas de CV ici — uniquement pour le ranking).\n")
    W("| Rang | Feature | Importance XGBoost |")
    W("|---|---|---|")
    for _, row in imp_df.iterrows():
        W(f"| {row['rank']} | `{row['feature']}` | {row['importance']:.4f} |")

    W("\n## 5. Conclusion ablation TLD\n")
    va = next(r for r in results_cv if "Variante A" in r["label"])
    vb = next(r for r in results_cv if "Variante B" in r["label"])
    vc = next(r for r in results_cv if "Variante C" in r["label"])
    best = max([va, vb, vc], key=lambda x: x["auc"])
    W(f"- Variante A (baseline 20) : AUC={va['auc']}  Bacc={va['bacc']}")
    W(f"- Variante B (sans len_tld): AUC={vb['auc']}  Bacc={vb['bacc']}")
    W(f"- Variante C (TLD one-hot) : AUC={vc['auc']}  Bacc={vc['bacc']}")
    W(f"\n**Meilleure variante sur CV (Train uniquement) : {best['label']}**")
    W(f"\n⚠️ Le Holdout reste isolé. Cette comparaison est faite uniquement sur le Train.")
    W("\n\n---")
    W("Fichiers générés :")
    W(f"- `{SPLITS_DIR}/train.csv`")
    W(f"- `{SPLITS_DIR}/holdout.csv`")

    REPORT_OUT.parent.mkdir(parents=True, exist_ok=True)
    REPORT_OUT.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nRapport écrit : {REPORT_OUT}")


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    # Étape 1 — Split
    train_df, holdout_df = load_and_split()

    # Extraction features sur le Train
    feat_train = extract_features(train_df, "Train")

    # Étape 2 — Audit
    stats = audit_features(feat_train)

    # Étape 3 + 4 — Baseline + Ablation TLD
    print("\n" + "="*60)
    print("ÉTAPES 3 & 4 — CV Baseline + Ablation TLD (Train uniquement)")
    print("="*60)
    print(f"\n{'Variante':<40}  {'AUC':>6}  {'AP':>6}  {'F1':>6}  "
          f"{'R1':>6}  {'R0':>6}  {'Bacc':>6}")
    print("-"*80)

    X_all = feat_train[FEATURE_NAMES_V1].values
    y_all = feat_train["label"].values

    # Variante A — 20 features (baseline)
    res_A = run_cv(
        X_all, y_all,
        XGBClassifier(**XGB_PARAMS),
        "Variante A — 20 features (baseline)"
    )

    # Variante B — 19 features sans len_tld
    feats_B = [f for f in FEATURE_NAMES_V1 if f != "len_tld"]
    X_B = feat_train[feats_B].values
    res_B = run_cv(
        X_B, y_all,
        XGBClassifier(**XGB_PARAMS),
        "Variante B — 19 features sans len_tld"
    )

    # Variante C — 19 features + TLD one-hot (OHE fit par fold)
    res_C = run_cv_with_ohe_tld(feat_train)

    results_cv = [res_A, res_B, res_C]

    # Importance features — Variante A
    print("\n--- Importance features Variante A (Train complet) ---")
    imp_df = run_feature_importance(feat_train)
    print(imp_df[["rank", "feature", "importance"]].to_string(index=False))

    # Étape 5 — Rapport
    write_report(stats, results_cv, imp_df, train_df, holdout_df)

    print("\n" + "="*60)
    print("RAPPEL : Le Holdout n'a PAS été consulté.")
    print("="*60)
