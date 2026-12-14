"""
url_benchmark.py
================
Benchmark algorithmes URL — Variante C.

Principe méthodologique :
  Tous les modèles reçoivent EXACTEMENT les mêmes features :
  19 features lexicales + TLD one-hot (OHE fit par fold train)
  → comparaison d'algorithmes à espace de features égal.

Dataset  : data/datasets/url_splits/train.csv
Sous-éch : 20 000 URLs stratifiées (random_state=42) — identiques pour tous
CV       : StratifiedKFold(5, shuffle=True, random_state=42)
Seuil    : 0.50 fixe — optimisation OOF après sélection
Holdout  : NON CONSULTÉ

Note sur la dimensionnalité :
  Le TLD OHE appris sur 20k URLs aura moins de catégories distinctes
  que celui appris sur le Train complet (271k). Les métriques CV
  sont comparables ENTRE les modèles mais pas directement à l'évaluation
  finale sur le holdout (dimensionnalité OHE différente).
"""

from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.preprocessing import OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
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

ROOT        = Path(__file__).resolve().parent.parent.parent
TRAIN_CSV   = ROOT / "data" / "datasets" / "url_splits" / "train.csv"
HOLDOUT_CSV = ROOT / "data" / "datasets" / "url_splits" / "holdout.csv"
REPORT_OUT  = ROOT / "data" / "processed" / "url_benchmark_report.md"

RANDOM_STATE = 42
N_CV_FOLDS   = 5
SAMPLE_SIZE  = 20_000   # identique pour tous les modèles

# ── Variante C : 19 features lexicales (len_tld exclu) ───────────────────────
FEATS_NUM = [f for f in FEATURE_NAMES_V1 if f != "len_tld"]
assert len(FEATS_NUM) == 19,         f"Attendu 19, obtenu {len(FEATS_NUM)}"
assert "len_tld"   not in FEATS_NUM, "len_tld doit être absent"
assert "has_https" in FEATS_NUM,     "has_https doit être présent"

# ── Modèles — benchmark uniquement (tuning après sélection) ──────────────────
MODELS = [
    ("Logistic Regression",
     LogisticRegression(
         C=1.0, max_iter=1000, solver="liblinear",
         random_state=RANDOM_STATE,
     )),
    ("Random Forest",
     RandomForestClassifier(
         n_estimators=150, max_depth=None, min_samples_leaf=5,
         random_state=RANDOM_STATE, n_jobs=-1,
     )),
    ("ExtraTrees",
     ExtraTreesClassifier(
         n_estimators=150, max_depth=None, min_samples_leaf=5,
         random_state=RANDOM_STATE, n_jobs=-1,
     )),
    ("XGBoost",
     XGBClassifier(
         n_estimators=200, max_depth=6, learning_rate=0.1,
         subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
         eval_metric="logloss", random_state=RANDOM_STATE,
         n_jobs=-1, verbosity=0,
     )),
]


def get_tld(url: str) -> str:
    try:
        h = urlparse(url).hostname or ""
        parts = h.split(".")
        return parts[-1] if len(parts) >= 2 else "__none__"
    except Exception:
        return "__none__"


def cv_model(feat_df: pd.DataFrame, clf, name: str) -> dict:
    """
    CV avec exactement 19 features num + TLD OHE pour tous les modèles.
    OHE fit uniquement sur le fold train à chaque fold.
    """
    y       = feat_df["label"].values
    X_num   = feat_df[FEATS_NUM].values
    tld_arr = feat_df["url"].apply(get_tld).values.reshape(-1, 1)
    cv      = StratifiedKFold(n_splits=N_CV_FOLDS, shuffle=True,
                               random_state=RANDOM_STATE)
    m = {k: [] for k in ["auc", "ap", "f1", "r1", "p1", "r0", "bacc"]}
    t0 = time.time()

    for tr_i, val_i in cv.split(X_num, y):
        # OHE fit sur fold train uniquement — TLD inconnu → vecteur zéro
        ohe   = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        X_tr  = np.hstack([X_num[tr_i],  ohe.fit_transform(tld_arr[tr_i])])
        X_val = np.hstack([X_num[val_i], ohe.transform(tld_arr[val_i])])

        clf.fit(X_tr, y[tr_i])

        proba = clf.predict_proba(X_val)[:, 1]
        pred  = (proba >= 0.50).astype(int)

        m["auc"].append(roc_auc_score(y[val_i], proba))
        m["ap"].append(average_precision_score(y[val_i], proba))
        m["f1"].append(f1_score(y[val_i], pred, pos_label=1, average="binary"))
        m["r1"].append(recall_score(y[val_i], pred, pos_label=1, zero_division=0))
        m["p1"].append(precision_score(y[val_i], pred, pos_label=1, zero_division=0))
        m["r0"].append(recall_score(y[val_i], pred, pos_label=0, zero_division=0))
        m["bacc"].append(balanced_accuracy_score(y[val_i], pred))

    elapsed = round(time.time() - t0, 1)
    r = {k: round(float(np.mean(v)), 4) for k, v in m.items()}
    r["auc_std"] = round(float(np.std(m["auc"])), 4)
    r["f1_std"]  = round(float(np.std(m["f1"])),  4)
    r["time_s"]  = elapsed
    r["label"]   = name
    return r


def get_importances(feat_df: pd.DataFrame, clf, name: str) -> pd.DataFrame:
    """Entraîne sur tout l'échantillon — retourne les importances."""
    y       = feat_df["label"].values
    X_num   = feat_df[FEATS_NUM].values
    tld_arr = feat_df["url"].apply(get_tld).values.reshape(-1, 1)
    ohe     = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    tld_enc = ohe.fit_transform(tld_arr)
    tld_cols = [f"tld_{c}" for c in ohe.categories_[0]]
    X_full  = np.hstack([X_num, tld_enc])
    all_cols = FEATS_NUM + tld_cols

    clf.fit(X_full, y)

    if hasattr(clf, "feature_importances_"):
        imp = clf.feature_importances_
    else:
        imp = np.abs(clf.coef_[0])

    df = pd.DataFrame({"feature": all_cols, "importance": imp})
    df = df.sort_values("importance", ascending=False).reset_index(drop=True)
    df["rank"]   = range(1, len(df) + 1)
    df["is_tld"] = df["feature"].str.startswith("tld_")
    return df


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

print("=" * 68)
print("Benchmark URL — Variante C")
print("19 features lexicales + TLD one-hot — tous les modèles identiques")
print(f"Sous-échantillon : {SAMPLE_SIZE:,} | CV : KFold(5) | Seuil : 0.50")
print("Holdout NON consulté")
print("=" * 68)

# ── Vérification overlap train / holdout ──────────────────────────────────────
train_df   = pd.read_csv(TRAIN_CSV)
holdout_df = pd.read_csv(HOLDOUT_CSV)
overlap    = len(set(train_df["url"]) & set(holdout_df["url"]))
assert overlap == 0, f"OVERLAP TRAIN/HOLDOUT : {overlap} URLs"

vc = train_df["label"].value_counts()
print(f"\nTrain : {len(train_df):,}  Holdout : {len(holdout_df):,}  Overlap : {overlap} ✅")
print(f"label=0 : {vc.get(0,0):,}  label=1 : {vc.get(1,0):,}")

# ── Sous-échantillon stratifié — IDENTIQUE pour tous les modèles ──────────────
sss = StratifiedShuffleSplit(n_splits=1, train_size=SAMPLE_SIZE,
                              random_state=RANDOM_STATE)
idx, _ = next(sss.split(train_df, train_df["label"]))
sample_df = train_df.iloc[idx].reset_index(drop=True)
vc2 = sample_df["label"].value_counts()
print(f"\nSous-échantillon CV : {len(sample_df):,}  "
      f"(label=0={vc2.get(0,0):,}  label=1={vc2.get(1,0):,})")

# ── Extraction features ───────────────────────────────────────────────────────
print("Extraction features...")
rows = [extract_url_features(url) for url in sample_df["url"]]
feat_df = pd.DataFrame(rows, columns=FEATURE_NAMES_V1)
feat_df["label"] = sample_df["label"].values
feat_df["url"]   = sample_df["url"].values

# Vérifications
assert set(FEATS_NUM).issubset(set(feat_df.columns))
assert not feat_df[FEATS_NUM].isnull().any().any(), "NaN dans features"
assert not np.isinf(feat_df[FEATS_NUM].values).any(), "Inf dans features"

n_tld = feat_df["url"].apply(get_tld).nunique()
print(f"TLD distincts dans le sous-échantillon : {n_tld}  "
      f"(sera plus élevé sur le Train complet 271k)")
print("Anti-leakage : OK ✅")

# ── Benchmark ─────────────────────────────────────────────────────────────────
print("\n" + "=" * 68)
print("RÉSULTATS CV (Train uniquement)")
print("=" * 68)
fmt_hdr = (f"  {'Modèle':<22}  {'AUC (±std)':>14}  {'AP':>6}  "
           f"{'F1 (±std)':>12}  {'R1':>6}  {'P1':>6}  {'R0':>6}  "
           f"{'Bacc':>6}  {'t(s)':>6}")
print(fmt_hdr)
print("-" * len(fmt_hdr))

results = []
for name, clf in MODELS:
    print(f"  [{name}] ...", end=" ", flush=True)
    r = cv_model(feat_df, clf, name)
    results.append(r)
    print(f"AUC={r['auc']:.4f}(±{r['auc_std']:.4f})  "
          f"AP={r['ap']:.4f}  F1={r['f1']:.4f}(±{r['f1_std']:.4f})  "
          f"R1={r['r1']:.4f}  P1={r['p1']:.4f}  "
          f"R0={r['r0']:.4f}  Bacc={r['bacc']:.4f}  "
          f"t={r['time_s']}s")

# ── Classement ────────────────────────────────────────────────────────────────
print("\n--- Classement par F1 phishing ---")
ranked = sorted(results, key=lambda x: x["f1"], reverse=True)
for i, r in enumerate(ranked, 1):
    print(f"  {i}. {r['label']:<22}  F1={r['f1']:.4f}  "
          f"AUC={r['auc']:.4f}  Bacc={r['bacc']:.4f}")

best = ranked[0]
print(f"\n  Modèle retenu : {best['label']}")

# ── Feature importance du meilleur + XGBoost (si différent) ──────────────────
print(f"\n--- Feature importance — {best['label']} (top 15) ---")
best_clf = dict(MODELS)[best["label"]]
imp_best = get_importances(feat_df, best_clf, best["label"])
top15    = imp_best.head(15)
for _, row in top15.iterrows():
    tag = "[TLD] " if row["is_tld"] else "      "
    print(f"  {row['rank']:>2}. {tag}{row['feature']:<30}  {row['importance']:.4f}")

tld_total = imp_best[imp_best["is_tld"]]["importance"].sum()
lex_total = imp_best[~imp_best["is_tld"]]["importance"].sum()
print(f"\n  Lexical cumulé : {lex_total*100:.1f}%  |  TLD cumulé : {tld_total*100:.1f}%")
ht = imp_best[imp_best["feature"] == "has_https"]
if not ht.empty:
    print(f"  has_https : rang {int(ht.iloc[0]['rank'])}  "
          f"importance={ht.iloc[0]['importance']:.4f}")

if best["label"] != "XGBoost":
    print(f"\n--- Feature importance — XGBoost (top 15) ---")
    xgb_clf = dict(MODELS)["XGBoost"]
    imp_xgb = get_importances(feat_df, xgb_clf, "XGBoost")
    for _, row in imp_xgb.head(15).iterrows():
        tag = "[TLD] " if row["is_tld"] else "      "
        print(f"  {row['rank']:>2}. {tag}{row['feature']:<30}  {row['importance']:.4f}")

# ── Rapport Markdown ──────────────────────────────────────────────────────────
lines = []
W = lines.append
W("# Benchmark URL — Variante C\n")
W("**Holdout non consulté.**\n")
W("## Configuration\n")
W(f"- Dataset : `data/raw/edgephish/balanced_urls.csv`")
W(f"- Train : {len(train_df):,} lignes | Holdout : {len(holdout_df):,} lignes (isolé)")
W(f"- Sous-échantillon CV : {SAMPLE_SIZE:,} URLs stratifiées (random_state={RANDOM_STATE})")
W(f"- Overlap train/holdout : {overlap} ✅")
W(f"- CV : StratifiedKFold({N_CV_FOLDS}, shuffle=True, random_state={RANDOM_STATE})")
W(f"- Seuil : 0.50 (optimisation OOF après sélection du modèle)\n")

W("## Features — Variante C\n")
W("Tous les modèles reçoivent exactement :\n```")
for f in FEATS_NUM:
    W(f)
W("+ TLD one-hot (OHE fit par fold train, handle_unknown='ignore')")
W("```\n")
W("- `len_tld` : exclu (ablation B vs C)\n")
W("- `has_https` : conservé (ablation D → dégradation AUC −0.0142, CAS 2)\n")
W("- Aucune feature OSINT\n")

W("## Note dimensionnalité\n")
W(f"Le TLD OHE appris sur {SAMPLE_SIZE:,} URLs produit {n_tld} catégories TLD.")
W(f"Sur le Train complet (271k), le nombre de catégories sera plus élevé.")
W("Les métriques CV sont **comparables entre les modèles** mais pas directement")
W("comparables à l'évaluation finale holdout (dimensionnalité OHE différente).\n")

W("## Résultats benchmark CV\n")
W("| Modèle | AUC-ROC | ±std | AP | F1 | ±std | Recall phishing | Precision phishing | Recall légitime | Balanced Acc | Temps (s) |")
W("|---|---|---|---|---|---|---|---|---|---|---|")
for r in results:
    W(f"| {r['label']} | {r['auc']} | ±{r['auc_std']} | {r['ap']} | "
      f"{r['f1']} | ±{r['f1_std']} | {r['r1']} | {r['p1']} | "
      f"{r['r0']} | {r['bacc']} | {r['time_s']} |")

W("\n## Classement par F1 (phishing)\n")
W("| Rang | Modèle | F1 | AUC | Balanced Acc |")
W("|---|---|---|---|---|")
for i, r in enumerate(ranked, 1):
    star = " ← **sélectionné**" if i == 1 else ""
    W(f"| {i} | {r['label']} | {r['f1']} | {r['auc']} | {r['bacc']} |{star}")

W(f"\n## Modèle sélectionné : **{best['label']}**\n")
W(f"AUC={best['auc']}±{best['auc_std']}  AP={best['ap']}  "
  f"F1={best['f1']}±{best['f1_std']}  R1={best['r1']}  P1={best['p1']}  "
  f"Bacc={best['bacc']}\n")

W(f"## Feature importance — {best['label']} (top 15)\n")
W("| Rang | Feature | Importance | Type |")
W("|---|---|---|---|")
for _, row in imp_best.head(15).iterrows():
    typ = "TLD" if row["is_tld"] else "Lexical"
    W(f"| {row['rank']} | `{row['feature']}` | {row['importance']:.4f} | {typ} |")
W(f"\n- Lexical cumulé : {lex_total*100:.1f}%  |  TLD cumulé : {tld_total*100:.1f}%\n")

W("## has_https — limite de généralisation\n")
W("Importance dominante de `has_https` documentée :")
W("le dataset Edgephish corrèle fortement HTTPS avec la classe légitime.")
W("En 2026, les URLs de phishing utilisent de plus en plus HTTPS.")
W("`has_https` est conservée (ablation D CAS 2), mais cette limite")
W("doit être mentionnée lors de l'évaluation sur le holdout.\n")

W("## Prochaines étapes\n")
W("1. Optimisation hyperparamètres du modèle sélectionné (sur Train complet)")
W("2. Choix seuil par OOF sur Train")
W("3. Évaluation finale holdout (une seule fois)")
W("4. Intégration plateforme\n")
W("---\n_Holdout isolé jusqu'à l'évaluation finale._")

REPORT_OUT.write_text("\n".join(lines), encoding="utf-8")
print(f"\nRapport : {REPORT_OUT}")
print("\n" + "=" * 68)
print(f"Modèle retenu : {best['label']}")
print("Holdout non consulté.")
print("=" * 68)
