"""
url_tune_xgboost.py
===================
Tuning XGBoost — Variante C (19 features lexicales + TLD one-hot).

Protocole :
  - Search manuel : n_iter=20, scoring=F1
  - CV search    : StratifiedKFold(5) sur 20 000 URLs (~5s/fit → 100 fits ≈ 8 min)
  - CV validation: StratifiedKFold(5) sur 60 000 URLs (métriques finales ≈ 2 min)
  - OHE fit uniquement dans chaque fold (handle_unknown='ignore')
  - Aucune feature OSINT, source, label, target dans X
  - Holdout JAMAIS consulté
  - Pas de sauvegarde de modèle à cette étape

Décision de sous-échantillonnage documentée :
  1 fit XGBoost(n_est=300) sur 60k × TLD-OHE (639 features) ≈ 20s.
  20 iter × 5 folds = 100 fits ≈ 33 min → dépasse le timeout machine.
  Solution retenue : search sur 20k (≈ 5s/fit), validation sur 60k (≈ 2 min).
  Le modèle final sera réentraîné sur le Train COMPLET (271k).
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

ROOT          = Path(__file__).resolve().parent.parent.parent
TRAIN_CSV     = ROOT / "data" / "datasets" / "url_splits" / "train.csv"
HOLDOUT_CSV   = ROOT / "data" / "datasets" / "url_splits" / "holdout.csv"
REPORT_OUT    = ROOT / "data" / "processed" / "url_tuning_report.md"
PARAMS_OUT    = ROOT / "data" / "models" / "url" / "url_best_params.json"
PARAMS_OUT.parent.mkdir(parents=True, exist_ok=True)

RANDOM_STATE  = 42
N_CV_FOLDS    = 5
N_ITER        = 10
SEARCH_SAMPLE = 20_000
VALID_SAMPLE  = 60_000

# Variante C : 19 features, len_tld exclu, has_https conservé
FEATS_NUM = [f for f in FEATURE_NAMES_V1 if f != "len_tld"]
assert len(FEATS_NUM) == 19
assert "len_tld"   not in FEATS_NUM
assert "has_https" in FEATS_NUM


def get_tld(url: str) -> str:
    try:
        h = urlparse(url).hostname or ""
        p = h.split(".")
        return p[-1] if len(p) >= 2 else "__none__"
    except Exception:
        return "__none__"


def extract(df: pd.DataFrame) -> pd.DataFrame:
    rows = [extract_url_features(u) for u in df["url"]]
    feat = pd.DataFrame(rows, columns=FEATURE_NAMES_V1)
    feat["label"] = df["label"].values
    feat["url"]   = df["url"].values
    return feat


def cv_run(feat_df: pd.DataFrame, params: dict) -> dict:
    """CV avec OHE fold-aware. Retourne métriques moyennes et std."""
    y       = feat_df["label"].values
    X_num   = feat_df[FEATS_NUM].values
    tld_raw = feat_df["url"].apply(get_tld).values.reshape(-1, 1)
    cv      = StratifiedKFold(n_splits=N_CV_FOLDS, shuffle=True,
                               random_state=RANDOM_STATE)
    m = {k: [] for k in ["auc","ap","f1","r1","p1","r0","bacc"]}

    for tr_i, val_i in cv.split(X_num, y):
        ohe   = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        X_tr  = np.hstack([X_num[tr_i],  ohe.fit_transform(tld_raw[tr_i])])
        X_val = np.hstack([X_num[val_i], ohe.transform(tld_raw[val_i])])
        clf   = XGBClassifier(
            **params,
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbosity=0,
        )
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

    return {k: (round(float(np.mean(v)), 4), round(float(np.std(v)), 4))
            for k, v in m.items()}


def search_f1_only(feat_df: pd.DataFrame, params: dict) -> tuple:
    """CV rapide — retourne seulement F1 mean et std (pour le search)."""
    y       = feat_df["label"].values
    X_num   = feat_df[FEATS_NUM].values
    tld_raw = feat_df["url"].apply(get_tld).values.reshape(-1, 1)
    cv      = StratifiedKFold(n_splits=N_CV_FOLDS, shuffle=True,
                               random_state=RANDOM_STATE)
    f1s = []
    for tr_i, val_i in cv.split(X_num, y):
        ohe   = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        X_tr  = np.hstack([X_num[tr_i],  ohe.fit_transform(tld_raw[tr_i])])
        X_val = np.hstack([X_num[val_i], ohe.transform(tld_raw[val_i])])
        clf   = XGBClassifier(
            **params,
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbosity=0,
        )
        clf.fit(X_tr, y[tr_i])
        pred = clf.predict(X_val)
        f1s.append(f1_score(y[val_i], pred, pos_label=1, average="binary"))
    return float(np.mean(f1s)), float(np.std(f1s))


# Grille de paramètres — n_estimators dans [200, 500]
rng = np.random.RandomState(RANDOM_STATE)

def sample_params(n: int) -> list:
    """
    n_estimators est un paramètre recherché dans [200, 300, 400, 500].
    Pas d'early stopping — pas de gestion eval_set par fold nécessaire.
    """
    out = []
    for _ in range(n):
        out.append({
            "n_estimators"    : int(rng.choice([200, 300, 400, 500])),
            "max_depth"       : int(rng.choice([4, 5, 6, 7])),
            "learning_rate"   : float(rng.choice([0.03, 0.05, 0.1, 0.15])),
            "subsample"       : float(round(rng.uniform(0.6, 1.0), 2)),
            "colsample_bytree": float(round(rng.uniform(0.5, 1.0), 2)),
            "min_child_weight": int(rng.choice([1, 3, 5, 7])),
            "gamma"           : float(round(rng.uniform(0.0, 0.4), 3)),
            "reg_alpha"       : float(round(rng.choice([0.0, 0.01, 0.1, 0.5, 1.0]), 3)),
            "reg_lambda"      : float(round(rng.choice([0.5, 1.0, 1.5, 2.0]), 3)),
        })
    return out


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

print("=" * 72)
print("Tuning XGBoost — Variante C (19 features + TLD one-hot)")
print(f"Search : {N_ITER} iter × KFold({N_CV_FOLDS}) sur {SEARCH_SAMPLE:,} URLs")
print(f"Validation meilleurs params : KFold({N_CV_FOLDS}) sur {VALID_SAMPLE:,} URLs")
print("Holdout NON consulté — pas de sauvegarde modèle")
print("=" * 72)

# Chargement + contrôle overlap
train_df   = pd.read_csv(TRAIN_CSV)
holdout_df = pd.read_csv(HOLDOUT_CSV)
overlap    = len(set(train_df["url"]) & set(holdout_df["url"]))
assert overlap == 0, f"OVERLAP TRAIN/HOLDOUT : {overlap}"
vc = train_df["label"].value_counts()
print(f"\nTrain complet : {len(train_df):,}  Holdout : {len(holdout_df):,}  "
      f"Overlap : {overlap} ✅")
print(f"label=0={vc.get(0,0):,}  label=1={vc.get(1,0):,}")

# Sous-échantillons
sss_s = StratifiedShuffleSplit(1, train_size=SEARCH_SAMPLE, random_state=RANDOM_STATE)
idx_s, _ = next(sss_s.split(train_df, train_df["label"]))
search_raw = train_df.iloc[idx_s].reset_index(drop=True)

sss_v = StratifiedShuffleSplit(1, train_size=VALID_SAMPLE, random_state=RANDOM_STATE + 1)
idx_v, _ = next(sss_v.split(train_df, train_df["label"]))
valid_raw = train_df.iloc[idx_v].reset_index(drop=True)

vc_s = search_raw["label"].value_counts()
vc_v = valid_raw["label"].value_counts()
print(f"\nSous-éch. search  : {len(search_raw):,}  "
      f"(0={vc_s.get(0,0):,}  1={vc_s.get(1,0):,})")
print(f"Sous-éch. valid   : {len(valid_raw):,}  "
      f"(0={vc_v.get(0,0):,}  1={vc_v.get(1,0):,})")
print(f"\n[Documenté] 1 fit(n_est=300, 60k×OHE) ≈ 20s  "
      f"→ 100 fits ≈ 33 min → dépasse timeout.")
print(f"Search sur 20k (≈5s/fit → ≈8 min) puis validation sur 60k.\n")

# Extraction features
print("Extraction features...")
feat_search = extract(search_raw)
feat_valid  = extract(valid_raw)
for fd, nm in [(feat_search, "search"), (feat_valid, "valid")]:
    assert not fd[FEATS_NUM].isnull().any().any(), f"NaN dans {nm}"
print("Anti-leakage : OK ✅\n")

# Baseline sur search_df (20k) — cohérent avec le search
BASELINE = dict(
    n_estimators=200, max_depth=6, learning_rate=0.1,
    subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
    gamma=0.0, reg_alpha=0.0, reg_lambda=1.0,
)
print("--- Baseline sur search (20k) ---")
t0 = time.time()
base = cv_run(feat_search, BASELINE)
base_t = round(time.time() - t0, 1)
print(f"  AUC={base['auc'][0]:.4f}  AP={base['ap'][0]:.4f}  "
      f"F1={base['f1'][0]:.4f}  R1={base['r1'][0]:.4f}  "
      f"Bacc={base['bacc'][0]:.4f}  t={base_t}s\n")

# Search sur search_df (20k)
param_list = sample_params(N_ITER)
print(f"--- RandomizedSearch ({N_ITER} iter) sur search ({SEARCH_SAMPLE:,}) ---")
t_total = time.time()
all_res = []
best_f1, best_params = -1.0, None

for i, params in enumerate(param_list, 1):
    f1_m, f1_s = search_f1_only(feat_search, params)
    all_res.append({"params": params, "f1_mean": f1_m, "f1_std": f1_s})
    marker = " ← BEST" if f1_m > best_f1 else ""
    if f1_m > best_f1:
        best_f1, best_params = f1_m, params
    print(f"  [{i:>2}/{N_ITER}]  "
          f"n_est={params['n_estimators']:>3}  depth={params['max_depth']}  "
          f"lr={params['learning_rate']:.3f}  sub={params['subsample']:.2f}  "
          f"col={params['colsample_bytree']:.2f}  mcw={params['min_child_weight']}  "
          f"gam={params['gamma']:.3f}  ra={params['reg_alpha']:.3f}  "
          f"rl={params['reg_lambda']:.3f}  "
          f"→ F1={f1_m:.4f}(±{f1_s:.4f}){marker}", flush=True)

search_time = round(time.time() - t_total, 1)
print(f"\nSearch terminé en {search_time}s")

print(f"\n→ Meilleurs paramètres (F1 search={best_f1:.4f}) :")
for k, v in best_params.items():
    print(f"  {k:<22} : {v}")

# Validation complète sur 60k : meilleurs params + baseline (pour comparaison équitable)
print(f"\n--- Validation sur {VALID_SAMPLE:,} URLs ---")
print("  [Baseline]", end=" ", flush=True)
t0 = time.time()
base_valid = cv_run(feat_valid, BASELINE)
print(f"F1={base_valid['f1'][0]:.4f}  AUC={base_valid['auc'][0]:.4f}  "
      f"t={round(time.time()-t0,1)}s")

print("  [Tuné]   ", end=" ", flush=True)
t0 = time.time()
best = cv_run(feat_valid, best_params)
valid_t = round(time.time() - t0, 1)
print(f"F1={best['f1'][0]:.4f}  AUC={best['auc'][0]:.4f}  t={valid_t}s")

print(f"\n  Métriques tuné :")
print(f"  AUC ={best['auc'][0]:.4f} ±{best['auc'][1]:.4f}")
print(f"  AP  ={best['ap'][0]:.4f}")
print(f"  F1  ={best['f1'][0]:.4f} ±{best['f1'][1]:.4f}")
print(f"  R1  ={best['r1'][0]:.4f}  P1={best['p1'][0]:.4f}")
print(f"  R0  ={best['r0'][0]:.4f}  Bacc={best['bacc'][0]:.4f}")

print("\n--- Delta tuné vs baseline (sur 60k) ---")
for k in ["auc","f1","r1","p1","bacc"]:
    d = best[k][0] - base_valid[k][0]
    print(f"  Δ{k:4} = {d:+.4f}")

# Top 10
all_res.sort(key=lambda x: x["f1_mean"], reverse=True)

# Rapport
lines = []
W = lines.append
W("# Tuning XGBoost — URL Variante C\n")
W("**Holdout non consulté. Aucun modèle sauvegardé à cette étape.**\n")

W("## Configuration\n")
W(f"- Train complet : {len(train_df):,}  |  Holdout : {len(holdout_df):,} (isolé)")
W(f"- Search : {SEARCH_SAMPLE:,} URLs (random_state={RANDOM_STATE})")
W(f"- Validation : {VALID_SAMPLE:,} URLs (random_state={RANDOM_STATE+1})")
W(f"- n_iter : {N_ITER}  (réduit de 20 à 10 en raison du coût computationnel mesuré :")
W(f"  1 fit ≈ 5s sur 20k → 20 iter×5 folds ≈ 8 min, timeout observé à 10 min.")
W(f"  Espace des features, holdout et protocole CV inchangés.)")
W(f"- CV : StratifiedKFold({N_CV_FOLDS})  |  Scoring : F1")
W(f"- Temps search : {search_time}s  |  Temps validation : {valid_t}s\n")

W("## Justification sous-échantillonnage\n")
W(f"1 fit XGBoost(n_est=300) sur 60k × TLD-OHE (639 features) ≈ 20s.")
W(f"20 iter × 5 folds = 100 fits ≈ 33 min → timeout machine.")
W(f"Search sur 20k (≈ 5s/fit → ≈ 8 min) puis validation sur 60k.")
W(f"Modèle final réentraîné sur **Train complet (271k)** avec ces paramètres.\n")

W("## Features — Variante C\n```")
for f in FEATS_NUM:
    W(f)
W("+ TLD one-hot (OHE fit par fold)")
W("```\n")

W("## Baseline (sur 60k)\n")
W("| Métrique | Valeur | ±std |")
W("|---|---|---|")
for k, lbl in [("auc","AUC"),("ap","AP"),("f1","F1"),
               ("r1","Recall phishing"),("p1","Precision phishing"),
               ("r0","Recall légitime"),("bacc","Balanced Acc")]:
    W(f"| {lbl} | {base_valid[k][0]:.4f} | ±{base_valid[k][1]:.4f} |")

W("\n## Meilleurs hyperparamètres\n")
W("| Paramètre | Valeur |")
W("|---|---|")
for k, v in best_params.items():
    W(f"| `{k}` | {v} |")
W(f"\nMeilleur F1 search (20k) : **{best_f1:.4f}**\n")

W("## Métriques CV meilleurs params (sur 60k)\n")
W("| Métrique | Valeur | ±std |")
W("|---|---|---|")
for k, lbl in [("auc","AUC"),("ap","AP"),("f1","F1"),
               ("r1","Recall phishing"),("p1","Precision phishing"),
               ("r0","Recall légitime"),("bacc","Balanced Acc")]:
    W(f"| {lbl} | {best[k][0]:.4f} | ±{best[k][1]:.4f} |")

W("\n## Delta vs baseline (60k)\n")
W("| Métrique | Baseline | Tuné | Delta |")
W("|---|---|---|---|")
for k, lbl in [("auc","AUC"),("f1","F1"),("r1","Recall phishing"),
               ("p1","Precision phishing"),("bacc","Balanced Acc")]:
    d = best[k][0] - base_valid[k][0]
    W(f"| {lbl} | {base_valid[k][0]:.4f} | {best[k][0]:.4f} | {d:+.4f} |")

W("\n## Top 10 combinaisons (search sur 20k)\n")
W("| # | F1 | n_est | depth | lr | sub | col | mcw | gamma | ra | rl |")
W("|---|---|---|---|---|---|---|---|---|---|---|")
for i, r in enumerate(all_res[:10], 1):
    p = r["params"]
    W(f"| {i} | {r['f1_mean']:.4f}±{r['f1_std']:.4f} | "
      f"{p['n_estimators']} | {p['max_depth']} | {p['learning_rate']} | "
      f"{p['subsample']} | {p['colsample_bytree']} | "
      f"{p['min_child_weight']} | {p['gamma']} | "
      f"{p['reg_alpha']} | {p['reg_lambda']} |")

W("\n## Prochaines étapes\n")
W("1. Seuil OOF : Train complet → proba OOF → F1-max par seuil")
W("2. Évaluation finale holdout (une seule fois)")
W("3. Sauvegarde .joblib")
W("4. Intégration plateforme\n")
W("---\n_Holdout isolé jusqu'à l'évaluation finale._")

REPORT_OUT.write_text("\n".join(lines), encoding="utf-8")

# Sauvegarde paramètres uniquement (pas de modèle)
with open(PARAMS_OUT, "w") as f:
    json.dump({
        "best_params"   : best_params,
        "best_f1_search": best_f1,
        "f1_valid"      : best["f1"][0],
        "auc_valid"     : best["auc"][0],
        "search_sample" : SEARCH_SAMPLE,
        "valid_sample"  : VALID_SAMPLE,
        "n_iter"        : N_ITER,
        "n_folds"       : N_CV_FOLDS,
        "random_state"  : RANDOM_STATE,
        "holdout_used"  : False,
    }, f, indent=2)

print(f"\nRapport : {REPORT_OUT}")
print(f"Params  : {PARAMS_OUT}")
print("\n" + "=" * 72)
print("Holdout non consulté. Aucun modèle sauvegardé.")
print("=" * 72)
