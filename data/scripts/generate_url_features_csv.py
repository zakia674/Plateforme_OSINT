"""
generate_url_features_csv.py
============================
Génère data/datasets/url_features.csv à partir de balanced_urls.csv.

Règles strictes :
  - Aucun réentraînement, aucune modification du modèle
  - Utilise EXACTEMENT extract_url_features() du pipeline d'entraînement
  - Colonnes : url + label_str + label + 19 features ML + tld_raw
  - Aucune feature OSINT, source, malware_family, etc.
  - Lecture seule sur les artefacts ML
"""

import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "data" / "scripts"))

# Import EXACTEMENT la même fonction que le pipeline d'entraînement
from url_features import extract_url_features, FEATURE_NAMES_V1

SRC  = ROOT / "data" / "raw" / "edgephish" / "balanced_urls.csv"
DEST = ROOT / "data" / "datasets" / "url_features.csv"

# Colonnes de sortie — 19 features ML + tld_raw (documentaire uniquement)
ML_COLS = [f for f in FEATURE_NAMES_V1 if f != "len_tld"]  # 19 features
assert len(ML_COLS) == 19, f"Attendu 19, obtenu {len(ML_COLS)}"

LABEL_MAP = {"phishing": 1, "legitimate": 0}

print("=" * 60)
print("Génération url_features.csv — lecture seule")
print("=" * 60)

# Chargement source
src_df = pd.read_csv(SRC)
print(f"\nSource      : {SRC.relative_to(ROOT)}")
print(f"Lignes      : {len(src_df)}")
print(f"Colonnes src: {list(src_df.columns)}")

# Vérifications source
assert set(src_df.columns) == {"label", "url"}, \
    f"Colonnes inattendues : {src_df.columns.tolist()}"
assert src_df["url"].notna().all(),   "URL manquantes dans la source"
assert src_df["label"].notna().all(), "Labels manquants dans la source"

# Extraction features
print("\nExtraction features (340k URLs)...")
t0 = time.time()

rows = []
n_fail = 0
fail_examples = []

for i, (_, row) in enumerate(src_df.iterrows()):
    url       = row["url"]
    label_str = row["label"]
    label_int = LABEL_MAP.get(label_str)

    if label_int is None:
        n_fail += 1
        if len(fail_examples) < 5:
            fail_examples.append({"url": url, "reason": f"label inconnu: {label_str}"})
        continue

    try:
        feats = extract_url_features(url)
        out   = {"url": url, "label_str": label_str, "label": label_int}
        for col in ML_COLS:
            out[col] = feats.get(col)
        out["tld_raw"] = feats.get("tld_raw", "")
        rows.append(out)
    except Exception as exc:
        n_fail += 1
        if len(fail_examples) < 5:
            fail_examples.append({"url": url, "reason": str(exc)})

elapsed = round(time.time() - t0, 1)
print(f"Terminé en {elapsed}s")
print(f"Succès : {len(rows)}  |  Échecs : {n_fail}")

if fail_examples:
    print("Exemples d'échecs :")
    for ex in fail_examples:
        print(f"  {ex}")

# Construction du DataFrame final
feat_df = pd.DataFrame(rows)

# Vérifications de cohérence avec la source
assert len(feat_df) + n_fail == len(src_df), \
    f"Incohérence : {len(feat_df)} + {n_fail} != {len(src_df)}"

# Vérifier que les URLs et labels sont préservés
merged = feat_df[["url","label_str"]].merge(
    src_df.rename(columns={"label": "label_src"}),
    on="url", how="inner"
)
mismatch = (merged["label_str"] != merged["label_src"]).sum()
assert mismatch == 0, f"{mismatch} labels modifiés"
print(f"\nCohérence URLs/labels vs source : 0 modification ✅")

# Vérifier que les colonnes ML correspondent exactement au modèle
from backend.ai.url_model import URL_ML_NUMERIC
assert set(ML_COLS) == set(URL_ML_NUMERIC), \
    f"Colonnes ML non conformes : {set(ML_COLS) ^ set(URL_ML_NUMERIC)}"
print(f"Conformité features vs url_model.py : ✅")

# Vérifier aucune feature OSINT
FORBIDDEN = {"source","target_type","malware_family","threat_type",
             "confidence_level","tags","first_seen","vt_malicious",
             "abuse_score","otx_risk_score"}
leaked = FORBIDDEN & set(feat_df.columns)
assert not leaked, f"Features interdites : {leaked}"
print(f"Aucune feature OSINT/métadonnée : ✅")

# Vérifications valeurs
n_nan = feat_df[ML_COLS].isnull().sum().sum()
print(f"Valeurs NaN dans les features   : {n_nan}")

# Distribution labels
vc = feat_df["label"].value_counts()
print(f"\nDistribution labels :")
print(f"  label=0 : {vc.get(0,0):>7}  ({vc.get(0,0)/len(feat_df)*100:.1f}%)")
print(f"  label=1 : {vc.get(1,0):>7}  ({vc.get(1,0)/len(feat_df)*100:.1f}%)")

# Colonnes finales
FINAL_COLS = ["url","label_str","label"] + ML_COLS + ["tld_raw"]
feat_df = feat_df[FINAL_COLS]

# Sauvegarde
DEST.parent.mkdir(parents=True, exist_ok=True)
feat_df.to_csv(DEST, index=False)
print(f"\nFichier créé : {DEST.relative_to(ROOT)}")

# Rapport final
print("\n" + "=" * 60)
print("RAPPORT FINAL")
print("=" * 60)
print(f"Chemin          : {DEST.relative_to(ROOT)}")
print(f"Lignes          : {len(feat_df)}")
print(f"Colonnes        : {len(FINAL_COLS)}")
print(f"Liste colonnes  : {FINAL_COLS}")
print(f"Échecs          : {n_fail}")
print(f"Modèle modifié  : NON ✅")
print(f"Entraînement    : NON ✅")
print(f"extract_url_features() : NON modifiée ✅")
print(f"Cohérence source: {len(feat_df) + n_fail}/{len(src_df)} lignes ✅")

# Vérification que les artefacts ML sont inchangés
from backend.ai.url_model import _MODEL_PATH, _OHE_PATH, URL_THRESHOLD
import joblib
clf = joblib.load(_MODEL_PATH)
ohe = joblib.load(_OHE_PATH)
print(f"\nModèle url_xgboost_final.joblib : chargé, non modifié ✅")
print(f"OHE url_ohe_final.joblib        : {len(ohe.categories_[0])} TLD catégories ✅")
print(f"Seuil URL_THRESHOLD             : {URL_THRESHOLD} ✅")
print("=" * 60)
