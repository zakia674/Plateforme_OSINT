"""
url_train_final.py
==================
Entraînement final du modèle URL sur le Train complet (271 778 URLs).
Holdout non consulté. Pas d'évaluation à cette étape.

Sauvegarde :
  data/models/url/url_xgboost_final.joblib
  data/models/url/url_ohe_final.joblib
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
import joblib
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

_SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_SCRIPT_DIR))
from url_features import extract_url_features, FEATURE_NAMES_V1

ROOT        = Path(__file__).resolve().parent.parent.parent
TRAIN_CSV   = ROOT / "data" / "datasets" / "url_splits" / "train.csv"
HOLDOUT_CSV = ROOT / "data" / "datasets" / "url_splits" / "holdout.csv"
MODEL_DIR   = ROOT / "data" / "models" / "url"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH  = MODEL_DIR / "url_xgboost_final.joblib"
OHE_PATH    = MODEL_DIR / "url_ohe_final.joblib"
META_PATH   = MODEL_DIR / "url_model_meta.json"

RANDOM_STATE = 42

# Variante C : 19 features, len_tld exclu
FEATS_NUM = [f for f in FEATURE_NAMES_V1 if f != "len_tld"]
assert len(FEATS_NUM) == 19
assert "has_https" in FEATS_NUM
assert "len_tld"   not in FEATS_NUM

PARAMS = dict(
    n_estimators=200,
    max_depth=6,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    min_child_weight=5,
    gamma=0,
    reg_alpha=0,
    reg_lambda=1,
    random_state=RANDOM_STATE,
    n_jobs=-1,
    eval_metric="logloss",
    verbosity=0,
)

def get_tld(url: str) -> str:
    try:
        h = urlparse(url).hostname or ""
        p = h.split(".")
        return p[-1] if len(p) >= 2 else "__none__"
    except Exception:
        return "__none__"


print("=" * 60)
print("Entraînement final — XGBoost URL Variante C")
print("Holdout NON consulté")
print("=" * 60)

# Chargement
train_df   = pd.read_csv(TRAIN_CSV)
holdout_df = pd.read_csv(HOLDOUT_CSV)
overlap    = len(set(train_df["url"]) & set(holdout_df["url"]))
assert overlap == 0, f"OVERLAP train/holdout : {overlap}"

vc = train_df["label"].value_counts()
print(f"\nTrain : {len(train_df):,}  Holdout : {len(holdout_df):,}  Overlap : {overlap} ✅")
print(f"label=0 : {vc.get(0,0):,}  label=1 : {vc.get(1,0):,}")

# Extraction features
print("\nExtraction features sur Train complet...")
t0 = time.time()
rows = [extract_url_features(url) for url in train_df["url"]]
feat_df = pd.DataFrame(rows, columns=FEATURE_NAMES_V1)
feat_df["label"] = train_df["label"].values
feat_df["url"]   = train_df["url"].values
t_feat = round(time.time() - t0, 1)
print(f"  Fait en {t_feat}s")

assert not feat_df[FEATS_NUM].isnull().any().any(), "NaN dans features"
assert not np.isinf(feat_df[FEATS_NUM].values).any(), "Inf dans features"
print("  Anti-leakage : OK ✅")

# Préparation X
X_num   = feat_df[FEATS_NUM].values
y       = feat_df["label"].values
tld_arr = feat_df["url"].apply(get_tld).values.reshape(-1, 1)

# OHE fit sur le Train complet
print("\nFit OneHotEncoder sur Train complet...")
ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
tld_enc = ohe.fit_transform(tld_arr)
n_tld_cats = len(ohe.categories_[0])
print(f"  TLD distincts appris : {n_tld_cats}")

X_full = np.hstack([X_num, tld_enc])
n_features_total = X_full.shape[1]
print(f"  Shape X_train : {X_full.shape}  "
      f"(19 num + {n_tld_cats} TLD = {n_features_total} features)")

# Entraînement
print(f"\nEntraînement XGBoost...")
print(f"  {PARAMS}")
t0 = time.time()
clf = XGBClassifier(**PARAMS)
clf.fit(X_full, y)
t_train = round(time.time() - t0, 1)
print(f"  Terminé en {t_train}s")

# Sauvegarde
print("\nSauvegarde des artefacts...")
joblib.dump(clf, MODEL_PATH, compress=3)
joblib.dump(ohe, OHE_PATH,   compress=3)
print(f"  Modèle  : {MODEL_PATH}")
print(f"  OHE     : {OHE_PATH}")

meta = {
    "model_type"        : "XGBoost",
    "pipeline"          : "url_xgboost_v1",
    "features_lexical"  : FEATS_NUM,
    "n_features_lexical": len(FEATS_NUM),
    "n_tld_categories"  : n_tld_cats,
    "n_features_total"  : n_features_total,
    "hyperparams"       : PARAMS,
    "train_size"        : len(train_df),
    "train_label0"      : int(vc.get(0, 0)),
    "train_label1"      : int(vc.get(1, 0)),
    "holdout_size"      : len(holdout_df),
    "holdout_used"      : False,
    "threshold"         : 0.50,
    "t_feature_s"       : t_feat,
    "t_train_s"         : t_train,
    "model_path"        : str(MODEL_PATH),
    "ohe_path"          : str(OHE_PATH),
    "random_state"      : RANDOM_STATE,
}
with open(META_PATH, "w") as f:
    json.dump(meta, f, indent=2)
print(f"  Métadonnées : {META_PATH}")

# Vérification de chargement
print("\nVérification rechargement...")
clf2 = joblib.load(MODEL_PATH)
ohe2 = joblib.load(OHE_PATH)
sample_url  = train_df["url"].iloc[0]
sample_feat = extract_url_features(sample_url)
x_num_s  = np.array([[sample_feat[f] for f in FEATS_NUM]])
x_tld_s  = ohe2.transform([[get_tld(sample_url)]])
x_s      = np.hstack([x_num_s, x_tld_s])
proba_s  = float(clf2.predict_proba(x_s)[0, 1])
print(f"  URL test : {sample_url[:60]}")
print(f"  Proba phishing : {proba_s:.4f}  ✅")

print("\n" + "=" * 60)
print("BILAN")
print("=" * 60)
print(f"  Train               : {len(train_df):,} URLs")
print(f"  Features num        : {len(FEATS_NUM)} (sans len_tld)")
print(f"  TLD catégories OHE  : {n_tld_cats}")
print(f"  Features totales    : {n_features_total}")
print(f"  Temps extraction    : {t_feat}s")
print(f"  Temps entraînement  : {t_train}s")
print(f"  Modèle sauvegardé   : {MODEL_PATH}")
print(f"  OHE sauvegardé      : {OHE_PATH}")
print(f"  Holdout non consulté ✅")
print("=" * 60)
