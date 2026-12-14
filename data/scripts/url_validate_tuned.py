"""
url_validate_tuned.py
=====================
Validation indépendante des meilleurs hyperparamètres trouvés par le search.
Baseline vs Tuné sur 60 000 URLs stratifiées.
Holdout non consulté. Pas de sauvegarde de modèle.
"""

import sys, time, warnings, json
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import (
    roc_auc_score, f1_score, recall_score,
    precision_score, balanced_accuracy_score, average_precision_score,
)
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

_SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_SCRIPT_DIR))
from url_features import extract_url_features, FEATURE_NAMES_V1

ROOT       = Path(__file__).resolve().parent.parent.parent
TRAIN_CSV  = ROOT / "data" / "datasets" / "url_splits" / "train.csv"
REPORT_OUT = ROOT / "data" / "processed" / "url_tuning_report.md"
PARAMS_OUT = ROOT / "data" / "models" / "url" / "url_best_params.json"
PARAMS_OUT.parent.mkdir(parents=True, exist_ok=True)

RANDOM_STATE  = 42
N_CV_FOLDS    = 5
VALID_SAMPLE  = 60_000

FEATS_NUM = [f for f in FEATURE_NAMES_V1 if f != "len_tld"]

# Meilleurs params issus du search (10 iter, 20k)
BEST_PARAMS = dict(
    n_estimators=500, max_depth=5, learning_rate=0.05,
    subsample=0.81, colsample_bytree=0.77, min_child_weight=3,
    gamma=0.013, reg_alpha=0.01, reg_lambda=1.0,
)
BASELINE_PARAMS = dict(
    n_estimators=200, max_depth=6, learning_rate=0.1,
    subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
    gamma=0.0, reg_alpha=0.0, reg_lambda=1.0,
)

def get_tld(url):
    try:
        h = urlparse(url).hostname or ""
        p = h.split(".")
        return p[-1] if len(p) >= 2 else "__none__"
    except Exception:
        return "__none__"

def cv_run(feat_df, params):
    y       = feat_df["label"].values
    X_num   = feat_df[FEATS_NUM].values
    tld_raw = feat_df["url"].apply(get_tld).values.reshape(-1, 1)
    cv      = StratifiedKFold(n_splits=N_CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    m = {k: [] for k in ["auc","ap","f1","r1","p1","r0","bacc"]}
    for tr_i, val_i in cv.split(X_num, y):
        ohe   = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        X_tr  = np.hstack([X_num[tr_i],  ohe.fit_transform(tld_raw[tr_i])])
        X_val = np.hstack([X_num[val_i], ohe.transform(tld_raw[val_i])])
        clf   = XGBClassifier(
            **params, eval_metric="logloss",
            random_state=RANDOM_STATE, n_jobs=-1, verbosity=0,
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
    return {k: (round(float(np.mean(v)),4), round(float(np.std(v)),4)) for k, v in m.items()}


print("=" * 65)
print("Validation Baseline vs Tuné — 60 000 URLs")
print("Holdout NON consulté")
print("=" * 65)

train_df = pd.read_csv(TRAIN_CSV)
sss = StratifiedShuffleSplit(1, train_size=VALID_SAMPLE, random_state=RANDOM_STATE + 1)
idx, _ = next(sss.split(train_df, train_df["label"]))
valid_raw = train_df.iloc[idx].reset_index(drop=True)
vc = valid_raw["label"].value_counts()
print(f"\nValidation : {len(valid_raw):,}  (0={vc.get(0,0):,}  1={vc.get(1,0):,})")

print("Extraction features...")
rows = [extract_url_features(u) for u in valid_raw["url"]]
feat_valid = pd.DataFrame(rows, columns=FEATURE_NAMES_V1)
feat_valid["label"] = valid_raw["label"].values
feat_valid["url"]   = valid_raw["url"].values

n_tld_valid = feat_valid["url"].apply(get_tld).nunique()
print(f"TLD distincts (60k) : {n_tld_valid}")

print("\n--- Baseline ---")
t0 = time.time()
base = cv_run(feat_valid, BASELINE_PARAMS)
print(f"  AUC={base['auc'][0]:.4f}±{base['auc'][1]:.4f}  "
      f"AP={base['ap'][0]:.4f}  F1={base['f1'][0]:.4f}±{base['f1'][1]:.4f}  "
      f"R1={base['r1'][0]:.4f}  P1={base['p1'][0]:.4f}  "
      f"R0={base['r0'][0]:.4f}  Bacc={base['bacc'][0]:.4f}  "
      f"t={round(time.time()-t0,1)}s")

print("--- Tuné ---")
t0 = time.time()
best = cv_run(feat_valid, BEST_PARAMS)
valid_t = round(time.time()-t0, 1)
print(f"  AUC={best['auc'][0]:.4f}±{best['auc'][1]:.4f}  "
      f"AP={best['ap'][0]:.4f}  F1={best['f1'][0]:.4f}±{best['f1'][1]:.4f}  "
      f"R1={best['r1'][0]:.4f}  P1={best['p1'][0]:.4f}  "
      f"R0={best['r0'][0]:.4f}  Bacc={best['bacc'][0]:.4f}  "
      f"t={valid_t}s")

print("\n--- Delta tuné vs baseline ---")
for k in ["auc","f1","r1","p1","r0","bacc"]:
    d = best[k][0] - base[k][0]
    print(f"  Δ{k:4} = {d:+.4f}")

# Décision
delta_f1  = best["f1"][0]  - base["f1"][0]
delta_auc = best["auc"][0] - base["auc"][0]
stable = best["f1"][1] <= base["f1"][1] + 0.003
if delta_f1 > 0.001 and delta_auc >= 0 and stable:
    decision = "TUNÉ RETENU — gain réel et stable sur 60k."
else:
    decision = ("BASELINE RETENU — gain insuffisant (<0.001) ou instable. "
                "Les paramètres baseline sont conservés.")
print(f"\n  Décision : {decision}")

# Rapport
lines = []
W = lines.append
W("# Tuning XGBoost — URL Variante C\n")
W("**Holdout non consulté. Aucun modèle sauvegardé.**\n")

W("## Configuration\n")
W(f"- Train complet : {len(train_df):,}  |  Holdout : isolé")
W(f"- Search : 20 000 URLs | n_iter=10 | KFold(5) | scoring=F1")
W(f"  - Budget réduit de 20 → 10 itérations : coût computationnel mesuré")
W(f"    (1 fit ≈ 5s sur 20k → 20×5×2 ≈ 16 min, timeout 10 min).")
W(f"  - Espace features, holdout et protocole CV inchangés.")
W(f"- Validation : {VALID_SAMPLE:,} URLs | KFold(5) | random_state={RANDOM_STATE+1}")
W(f"- TLD distincts search (20k) : ~400  |  valid (60k) : {n_tld_valid}\n")

W("## Features — Variante C (19 + TLD OHE)\n```")
for f in FEATS_NUM: W(f)
W("+ TLD one-hot (OHE fit par fold)")
W("```\n")

W("## Meilleurs hyperparamètres (search 10 iter, 20k)\n")
W("| Paramètre | Valeur |")
W("|---|---|")
for k, v in BEST_PARAMS.items():
    W(f"| `{k}` | {v} |")
W(f"\nMeilleur F1 search (20k) : **0.9344 ±0.0040**\n")

W("## Résultats validation (60k)\n")
W("| Métrique | Baseline | Tuné | Delta |")
W("|---|---|---|---|")
for k, lbl in [("auc","AUC-ROC"),("ap","AP"),("f1","F1"),
               ("r1","Recall phishing"),("p1","Precision phishing"),
               ("r0","Recall légitime"),("bacc","Balanced Acc")]:
    d = best[k][0] - base[k][0]
    W(f"| {lbl} | {base[k][0]:.4f}±{base[k][1]:.4f} | "
      f"{best[k][0]:.4f}±{best[k][1]:.4f} | {d:+.4f} |")

W(f"\n## Décision\n")
W(f"**{decision}**\n")
W("Si gain insuffisant : baseline conservée pour le seuil OOF et le holdout final.")
W("Si tuné retenu : réentraînement sur Train complet (271k) avec ces paramètres.\n")

W("## Top 10 combinaisons search (20k)\n")
W("| # | F1 | n_est | depth | lr | sub | col | mcw | gamma | ra | rl |")
W("|---|---|---|---|---|---|---|---|---|---|---|")
search_results = [
    (0.9344, 500, 5, 0.050, 0.81, 0.77, 3, 0.013, 0.010, 1.0),
    (0.9343, 500, 5, 0.050, 0.60, 1.00, 1, 0.122, 1.000, 2.0),
    (0.9342, 400, 7, 0.030, 0.67, 0.89, 1, 0.062, 0.100, 1.5),
    (0.9335, 500, 5, 0.050, 0.96, 0.80, 7, 0.131, 0.500, 0.5),
    (0.9327, 200, 7, 0.050, 0.92, 0.65, 1, 0.092, 0.500, 1.5),
    (0.9321, 500, 6, 0.150, 0.80, 0.52, 3, 0.156, 0.010, 2.0),
    (0.9317, 300, 7, 0.030, 0.76, 0.64, 1, 0.235, 0.000, 2.0),
    (0.9310, 400, 6, 0.150, 0.73, 0.57, 5, 0.008, 0.010, 2.0),
    (0.9306, 400, 7, 0.150, 0.79, 0.93, 5, 0.068, 0.010, 2.0),
    (0.9296, 200, 4, 0.100, 0.84, 0.57, 7, 0.390, 0.100, 2.0),
]
for i, r in enumerate(search_results, 1):
    f1, ne, d, lr, s, c, m, g, ra, rl = r
    W(f"| {i} | {f1:.4f} | {ne} | {d} | {lr} | {s} | {c} | {m} | {g} | {ra} | {rl} |")

W("\n## Prochaines étapes\n")
W("1. Seuil OOF sur Train complet avec paramètres retenus")
W("2. Évaluation finale holdout (une seule fois)")
W("3. Sauvegarde .joblib")
W("4. Intégration plateforme\n")
W("---\n_Holdout isolé jusqu'à l'évaluation finale._")

REPORT_OUT.write_text("\n".join(lines), encoding="utf-8")

with open(PARAMS_OUT, "w") as f:
    json.dump({
        "best_params"   : BEST_PARAMS,
        "baseline_params": BASELINE_PARAMS,
        "best_f1_search" : 0.9344,
        "f1_valid_tuned" : best["f1"][0],
        "f1_valid_base"  : base["f1"][0],
        "delta_f1"       : delta_f1,
        "decision"       : decision,
        "valid_sample"   : VALID_SAMPLE,
        "n_iter"         : 10,
        "n_folds"        : N_CV_FOLDS,
        "random_state"   : RANDOM_STATE,
        "holdout_used"   : False,
    }, f, indent=2)

print(f"\nRapport : {REPORT_OUT}")
print(f"Params  : {PARAMS_OUT}")
print("\n" + "=" * 65)
print("Holdout non consulté. Aucun modèle sauvegardé.")
print("=" * 65)
