"""
Vérification pré-training du modèle Domain.
À exécuter et valider intégralement avant de lancer domain_train.py.
"""

import sys
import pandas as pd
import numpy as np
from domain_feature_config import (
    DOMAIN_ML_FEATURES,
    DOMAIN_ML_NUMERIC,
    DOMAIN_ML_CATEGORICAL,
    DOMAIN_EXCLUDED,
)

DATASET_PATH = "data/datasets/dataset_domain_features.csv"
PASS = "  ✓"
FAIL = "  ✗ ÉCHEC"

errors = []

def check(condition, label, detail=""):
    if condition:
        print(f"{PASS}  {label}")
    else:
        print(f"{FAIL}  {label}" + (f" — {detail}" if detail else ""))
        errors.append(label)

print("=" * 62)
print("VÉRIFICATION PRÉ-TRAINING — MODÈLE DOMAIN")
print("=" * 62)

# ── Chargement ────────────────────────────────────────────────
df = pd.read_csv(DATASET_PATH)
available_cols = set(df.columns)

print(f"\nDataset : {DATASET_PATH}")
print(f"Shape   : {df.shape[0]} lignes × {df.shape[1]} colonnes\n")

# ── 1. Colonnes features présentes ───────────────────────────
print("── 1. Présence des features autorisées ──────────────────")
for feat in DOMAIN_ML_FEATURES:
    check(feat in available_cols, f"Colonne '{feat}' présente")

# ── 2. Aucune feature interdite dans la sélection ML ─────────
print("\n── 2. Absence des features interdites ───────────────────")
for feat in DOMAIN_EXCLUDED:
    check(feat not in DOMAIN_ML_FEATURES,
          f"'{feat}' absent de DOMAIN_ML_FEATURES",
          f"présent dans la liste ML — LEAKAGE")

# ── 3. Construction de X et y ─────────────────────────────────
print("\n── 3. Construction de X et y ────────────────────────────")

# One-hot encoding de tld_encoded
tld_dummies = pd.get_dummies(df["tld_encoded"], prefix="tld")
X_numeric   = df[DOMAIN_ML_NUMERIC].copy()
X           = pd.concat([X_numeric, tld_dummies], axis=1).astype(float)
y           = df["label"].values

print(f"  Numeric features  : {len(DOMAIN_ML_NUMERIC)}")
print(f"  tld_encoded → one-hot : {tld_dummies.shape[1]} colonnes")
print(f"  X shape : {X.shape}")
print(f"  y shape : {y.shape}")
print(f"  y unique values : {np.unique(y)}")

check(X.shape[0] == 42548,  "42 548 lignes dans X",
      f"trouvé {X.shape[0]}")
check(X.shape[1] == len(DOMAIN_ML_NUMERIC) + tld_dummies.shape[1],
      "Nombre de colonnes X cohérent avec config")
check(set(np.unique(y)) == {0, 1},
      "y contient uniquement 0 et 1")

# ── 4. Aucune colonne interdite dans X ───────────────────────
print("\n── 4. Vérification anti-leakage sur X ───────────────────")
x_cols = set(X.columns)
for forbidden in DOMAIN_EXCLUDED:
    # tld_ prefixed one-hot columns are fine; check exact matches only
    check(forbidden not in x_cols,
          f"'{forbidden}' absent de X",
          "présent dans X — LEAKAGE CRITIQUE")

# Vérification générique : aucune colonne de X ne commence par les noms interdits
# (couvre des variantes comme 'source_tranco', 'label_encoded', etc.)
generic_forbidden_prefixes = ["label", "source", "threat_", "malware_",
                               "confidence_", "first_seen", "tranco_slice",
                               "tags", "target"]
for prefix in generic_forbidden_prefixes:
    leaking = [c for c in x_cols if c == prefix or
               (c.startswith(prefix) and not c.startswith("tld_"))]
    check(len(leaking) == 0,
          f"Aucune colonne X avec préfixe '{prefix}'",
          f"colonnes trouvées : {leaking}")

# ── 5. Qualité des données ────────────────────────────────────
print("\n── 5. Qualité des données dans X ────────────────────────")
missing_pct = (X.isnull().sum().sum() / X.size * 100)
check(missing_pct == 0, f"0 % valeurs manquantes dans X",
      f"trouvé {missing_pct:.2f} %")

inf_count = np.isinf(X.values).sum()
check(inf_count == 0, "Aucune valeur infinie dans X",
      f"trouvé {inf_count}")

check((y == 0).sum() == 20000,  "20 000 bénins (label=0)")
check((y == 1).sum() == 22548,  "22 548 malveillants (label=1)")

# ── 6. Unicité des targets ────────────────────────────────────
print("\n── 6. Unicité et intégrité du dataset ───────────────────")
n_unique = df["target"].nunique()
check(n_unique == 42548, "42 548 domaines uniques (zéro doublon)",
      f"trouvé {n_unique}")

collisions = df.groupby("target")["label"].nunique()
check((collisions > 1).sum() == 0, "Zéro collision de label")

# ── Résumé final ──────────────────────────────────────────────
print()
print("=" * 62)
if not errors:
    print("✓  TOUTES LES VÉRIFICATIONS PASSÉES — PRÊT POUR LE TRAINING")
else:
    print(f"✗  {len(errors)} VÉRIFICATION(S) ÉCHOUÉE(S) :")
    for e in errors:
        print(f"     - {e}")
    sys.exit(1)

print("=" * 62)

# ── Affichage de la liste finale ─────────────────────────────
print()
print("── FEATURES UTILISÉES PAR LE MODÈLE ────────────────────")
print(f"\nNumériques ({len(DOMAIN_ML_NUMERIC)}) :")
for f in DOMAIN_ML_NUMERIC:
    print(f"  • {f}")
print(f"\nCatégorielle encodée en one-hot :")
print(f"  • tld_encoded → {tld_dummies.shape[1]} colonnes (tld_com, tld_net, …, tld_other)")
print(f"\nTotal features dans X : {X.shape[1]}")

print()
print("── FEATURES EXCLUES ─────────────────────────────────────")
for feat, reason in DOMAIN_EXCLUDED.items():
    print(f"  ✗  {feat:<30s}  {reason}")

print()
print(f"Shape finale  X : {X.shape}")
print(f"Shape finale  y : {y.shape}")
print(f"Ratio bénin/malveillant : {(y==0).sum()/(y==1).sum():.4f}")
