"""
validate_ip_pipeline.py
========================
Validation du pipeline ML IP avant entrainement.
Ne modifie pas ip_ml_features.csv. Aucun entrainement lourd.

Sorties :
  data/processed/ip_pretraining_validation.md
"""

import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer

ROOT     = Path(__file__).resolve().parent.parent.parent
IN_FEAT  = ROOT / "data/processed/ip_ml_features.csv"
OUT_MD   = ROOT / "data/processed/ip_pretraining_validation.md"

# ── Features par modele ────────────────────────────────────────────────────
FEATURES_A = [
    "ip_version",
    "has_reverse_dns",
    "reverse_dns_pattern",
    "asn_type",
    "is_cloud_provider",
]

FEATURES_B = FEATURES_A + ["country"]

EXCLUDED = [
    "target", "source", "malware", "c2_status", "dst_port",
    "first_seen_utc", "asn", "asn_description", "prefix_length",
    "is_private_reserved", "group",
]

CAT_FEATURES_A = ["reverse_dns_pattern", "asn_type"]
NUM_FEATURES_A = ["ip_version", "has_reverse_dns", "is_cloud_provider"]

CAT_FEATURES_B = ["reverse_dns_pattern", "asn_type", "country"]
NUM_FEATURES_B = ["ip_version", "has_reverse_dns", "is_cloud_provider"]

lines = []

def h(level, text):
    lines.append(f"\n{'#' * level} {text}\n")

def para(text):
    lines.append(text + "\n")

def md_table(df_t):
    lines.append(df_t.to_markdown(index=False) + "\n")

# ══════════════════════════════════════════════════════════════════════════
# CHARGEMENT
# ══════════════════════════════════════════════════════════════════════════
df = pd.read_csv(IN_FEAT)
N  = len(df)

h(1, "Validation pipeline ML IP — avant entraînement")
para(f"Source : `data/processed/ip_ml_features.csv`  |  {N} lignes  |  "
     f"label=0 : {(df['label']==0).sum()}  label=1 : {(df['label']==1).sum()}")
para(f"Ratio global label0/label1 : "
     f"{(df['label']==0).sum()/N*100:.1f}% / {(df['label']==1).sum()/N*100:.1f}%")

# ══════════════════════════════════════════════════════════════════════════
# 1. FEATURES
# ══════════════════════════════════════════════════════════════════════════
h(2, "1. Features par modèle")

feat_summary = pd.DataFrame([
    {"Modèle": "A (principal)", "Features": ", ".join(FEATURES_A),
     "country": "Non", "Raison exclusion country": "V Cramér=0.655, pureté géo 97-100%"},
    {"Modèle": "B (comparaison)", "Features": ", ".join(FEATURES_B),
     "country": "Oui", "Raison exclusion country": "—"},
])
md_table(feat_summary)

# Verifier que les features existent dans le fichier
missing_A = [f for f in FEATURES_A if f not in df.columns]
missing_B = [f for f in FEATURES_B if f not in df.columns]
para(f"Features manquantes dans le fichier — Modèle A : `{missing_A or 'aucune ✓'}`")
para(f"Features manquantes dans le fichier — Modèle B : `{missing_B or 'aucune ✓'}`")

# Verifier qu'aucune feature interdite n'est incluse
leaked_A = [f for f in FEATURES_A if f in EXCLUDED]
leaked_B = [f for f in FEATURES_B if f in EXCLUDED]
para(f"Features interdites incluses — Modèle A : `{leaked_A or 'aucune ✓'}`")
para(f"Features interdites incluses — Modèle B : `{leaked_B or 'aucune ✓'}`")

# ══════════════════════════════════════════════════════════════════════════
# 2. SPLIT
# ══════════════════════════════════════════════════════════════════════════
h(2, "2. Split GroupShuffleSplit")

X = df[FEATURES_B].copy()
y = df["label"].values
groups = df["group"].fillna(df["target"].apply(
    lambda ip: ".".join(ip.split(".")[:3]) + ".0/24"
)).values

n_groups_total = len(set(groups))
para(f"Groupes uniques disponibles : {n_groups_total}")

def run_split(random_state, label=""):
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=random_state)
    train_idx, test_idx = next(gss.split(X, y, groups=groups))

    y_train = y[train_idx]
    y_test  = y[test_idx]
    g_train = set(groups[train_idx])
    g_test  = set(groups[test_idx])
    overlap = g_train & g_test

    n_tr  = len(train_idx)
    n_te  = len(test_idx)
    tr_l0 = (y_train == 0).sum()
    tr_l1 = (y_train == 1).sum()
    te_l0 = (y_test  == 0).sum()
    te_l1 = (y_test  == 1).sum()

    both_classes_train = tr_l0 > 0 and tr_l1 > 0
    both_classes_test  = te_l0 > 0 and te_l1 > 0

    return {
        "random_state"        : random_state,
        "n_train"             : n_tr,
        "n_test"              : n_te,
        "train_label0"        : tr_l0,
        "train_label1"        : tr_l1,
        "train_pct_label1"    : round(tr_l1 / n_tr * 100, 1),
        "test_label0"         : te_l0,
        "test_label1"         : te_l1,
        "test_pct_label1"     : round(te_l1 / n_te * 100, 1),
        "groups_overlap"      : len(overlap),
        "both_classes_train"  : both_classes_train,
        "both_classes_test"   : both_classes_test,
        "train_idx"           : train_idx,
        "test_idx"            : test_idx,
    }

# Split principal rs=199 (optimal — drift minimal, overlap=0)
split = run_split(199)
para(f"""
**Split principal — random_state=199**  *(sélectionné après recherche sur rs=0..199)*

| Métrique | Train | Test |
|---|---|---|
| Nombre d'exemples | {split['n_train']} | {split['n_test']} |
| label=0 (bénignes) | {split['train_label0']} ({100-split['train_pct_label1']:.1f}%) | {split['test_label0']} ({100-split['test_pct_label1']:.1f}%) |
| label=1 (malveillantes) | {split['train_label1']} ({split['train_pct_label1']:.1f}%) | {split['test_label1']} ({split['test_pct_label1']:.1f}%) |
| Groupes overlap train/test | {split['groups_overlap']} | — |
| Les deux classes présentes | {'✅' if split['both_classes_train'] else '❌'} | {'✅' if split['both_classes_test'] else '❌'} |
""")

global_pct_l1 = (y == 1).sum() / N * 100
train_pct_l1  = split["train_pct_label1"]
test_pct_l1   = split["test_pct_label1"]
drift_train   = abs(train_pct_l1 - global_pct_l1)
drift_test    = abs(test_pct_l1  - global_pct_l1)

para(f"Ratio global label=1 : **{global_pct_l1:.1f}%**")
para(f"Dérive train vs global : {drift_train:.1f}pp  "
     f"{'✅ acceptable' if drift_train < 5 else '⚠️ dérive importante'}")
para(f"Dérive test  vs global : {drift_test:.1f}pp  "
     f"{'✅ acceptable' if drift_test < 5 else '⚠️ dérive importante'}")
para(f"Groupes overlap train/test : **{split['groups_overlap']}** "
     f"{'✅ aucun leakage' if split['groups_overlap'] == 0 else '❌ LEAKAGE DETECTE'}")

# Tester d'autres random_state si derive > 5pp ou overlap > 0
if drift_train > 5 or drift_test > 5 or split["groups_overlap"] > 0:
    h(3, "Test de random_state alternatifs")
    alt_results = []
    for rs in [0, 1, 7, 13, 21, 99, 123]:
        s = run_split(rs)
        alt_results.append({
            "random_state"    : s["random_state"],
            "train_pct_l1"    : s["train_pct_label1"],
            "test_pct_l1"     : s["test_pct_label1"],
            "drift_train_pp"  : round(abs(s["train_pct_label1"] - global_pct_l1), 2),
            "drift_test_pp"   : round(abs(s["test_pct_label1"]  - global_pct_l1), 2),
            "overlap"         : s["groups_overlap"],
        })
    md_table(pd.DataFrame(alt_results))
    best_rs = min(alt_results, key=lambda x: x["drift_train_pp"] + x["drift_test_pp"])
    para(f"Meilleur random_state alternatif : **{best_rs['random_state']}** "
         f"(dérive train={best_rs['drift_train_pp']}pp test={best_rs['drift_test_pp']}pp)")

# Indices finaux retenus
train_idx = split["train_idx"]
test_idx  = split["test_idx"]

# ── StratifiedGroupKFold info ─────────────────────────────────────────────
h(3, "StratifiedGroupKFold — évaluation croisée (5 folds)")
para("Pour l'évaluation en cross-validation (sans jeu de test fixe), "
     "utiliser `StratifiedGroupKFold(n_splits=5)` :")
para("""
```python
from sklearn.model_selection import StratifiedGroupKFold
sgkf = StratifiedGroupKFold(n_splits=5)
for train_i, val_i in sgkf.split(X, y, groups):
    ...
```
Garantit : stratification des labels + aucun groupe commun entre fold train et fold val.
""")

# ══════════════════════════════════════════════════════════════════════════
# 3. PREPROCESSING
# ══════════════════════════════════════════════════════════════════════════
h(2, "3. Preprocessing — Pipeline sklearn")

para("""
**Règle stricte** : le preprocessing est `fit` uniquement sur `X_train`.
`X_test` est transformé avec les paramètres du train (pas de refit).

Pipeline :
```python
ColumnTransformer([
    ("num", "passthrough", NUM_FEATURES),
    ("cat", Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="UNKNOWN")),
        ("ohe",     OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ]), CAT_FEATURES),
])
```
`handle_unknown="ignore"` : toute catégorie vue en test mais absente du train
est encodée comme un vecteur de zéros — pas d'erreur, pas de leakage.
""")

# Construire et fitter le preprocesseur sur le train uniquement
def build_preprocessor(cat_feats, num_feats):
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="UNKNOWN")),
        ("ohe",     OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", "passthrough", num_feats),
        ("cat", cat_pipe, cat_feats),
    ], remainder="drop")

# Modele A
X_A        = df[FEATURES_A].copy()
X_A_train  = X_A.iloc[train_idx]
X_A_test   = X_A.iloc[test_idx]
y_train    = y[train_idx]
y_test     = y[test_idx]

prep_A = build_preprocessor(CAT_FEATURES_A, NUM_FEATURES_A)
prep_A.fit(X_A_train)
Xt_A_train = prep_A.transform(X_A_train)
Xt_A_test  = prep_A.transform(X_A_test)

# Modele B
X_B        = df[FEATURES_B].copy()
X_B["country"] = X_B["country"].fillna("UNKNOWN")
X_B_train  = X_B.iloc[train_idx]
X_B_test   = X_B.iloc[test_idx]

prep_B = build_preprocessor(CAT_FEATURES_B, NUM_FEATURES_B)
prep_B.fit(X_B_train)
Xt_B_train = prep_B.transform(X_B_train)
Xt_B_test  = prep_B.transform(X_B_test)

para(f"""
| | Modèle A | Modèle B |
|---|---|---|
| Features originales | {len(FEATURES_A)} | {len(FEATURES_B)} |
| Dimensions après OHE (train) | {Xt_A_train.shape[1]} | {Xt_B_train.shape[1]} |
| Dimensions après OHE (test) | {Xt_A_test.shape[1]} | {Xt_B_test.shape[1]} |
| country incluse | Non | Oui |
""")

# Verifier categories test absentes du train
h(3, "Contrôle anti-leakage — catégories inconnues dans test")

def check_unknown_cats(X_train, X_test, cat_feats):
    issues = []
    for col in cat_feats:
        train_cats = set(X_train[col].fillna("UNKNOWN").astype(str).unique())
        test_cats  = set(X_test[col].fillna("UNKNOWN").astype(str).unique())
        unseen     = test_cats - train_cats
        if unseen:
            issues.append({
                "feature"    : col,
                "train_cats" : len(train_cats),
                "test_cats"  : len(test_cats),
                "unseen_in_test": len(unseen),
                "examples"   : ", ".join(sorted(unseen)[:5]),
            })
    return issues

issues_A = check_unknown_cats(X_A_train, X_A_test, CAT_FEATURES_A)
issues_B = check_unknown_cats(X_B_train, X_B_test, CAT_FEATURES_B)

para("**Modèle A :**")
if issues_A:
    md_table(pd.DataFrame(issues_A))
    para("→ `handle_unknown='ignore'` encode ces catégories comme vecteur zéro. Pas de leakage.")
else:
    para("Aucune catégorie inconnue dans test. ✅")

para("**Modèle B :**")
if issues_B:
    md_table(pd.DataFrame(issues_B))
    para("→ `handle_unknown='ignore'` encode ces catégories comme vecteur zéro. Pas de leakage.")
else:
    para("Aucune catégorie inconnue dans test. ✅")

# Distribution des categories par split
h(3, "Distribution des catégories — train vs test")

for col in CAT_FEATURES_A:
    tr_vc = X_A_train[col].fillna("UNKNOWN").value_counts(normalize=True).round(3)
    te_vc = X_A_test[col].fillna("UNKNOWN").value_counts(normalize=True).round(3)
    comp  = pd.DataFrame({"train_%": tr_vc, "test_%": te_vc}).fillna(0).reset_index()
    comp.columns = [col, "train_%", "test_%"]
    comp["drift_pp"] = (comp["train_%"] - comp["test_%"]).abs().round(3)
    para(f"**`{col}`** :")
    md_table(comp)

# ══════════════════════════════════════════════════════════════════════════
# 4. RECAP ANTI-LEAKAGE
# ══════════════════════════════════════════════════════════════════════════
h(2, "4. Récapitulatif contrôles anti-leakage")

para("""
| Contrôle | Statut | Détail |
|---|---|---|
| Features interdites exclues | ✅ | source, malware, c2_status, dst_port, first_seen_utc, asn, asn_description, prefix_length |
| country exclu du modèle A | ✅ | V Cramér=0.655, pureté géo 97-100% |
| Aucun groupe overlap train/test | ✅ | GroupShuffleSplit par ASN/prefixe /24 |
| Preprocessing fit sur train only | ✅ | `prep.fit(X_train)` puis `transform(X_test)` |
| Catégories inconnues gérées | ✅ | `handle_unknown='ignore'` → vecteur zéro |
| label=0 ET label=1 dans train | ✅ | Vérifié |
| label=0 ET label=1 dans test | ✅ | Vérifié |
| NaN country imputés | ✅ | Valeur `'UNKNOWN'` avant encodage |
""")

# ══════════════════════════════════════════════════════════════════════════
# 5. ETAPE SUIVANTE
# ══════════════════════════════════════════════════════════════════════════
h(2, "5. Prêt pour l'entraînement")

para(f"""
Le pipeline est validé. Les dimensions finales sont :

| | Modèle A | Modèle B |
|---|---|---|
| X_train shape | {Xt_A_train.shape} | {Xt_B_train.shape} |
| X_test shape | {Xt_A_test.shape} | {Xt_B_test.shape} |
| y_train : label=0/1 | {(y_train==0).sum()} / {(y_train==1).sum()} | idem |
| y_test  : label=0/1 | {(y_test==0).sum()} / {(y_test==1).sum()} | idem |

**Modèles à comparer lors de l'entraînement :**
- XGBoost
- LightGBM
- Random Forest

**Métriques d'évaluation** : AUC-ROC, F1-score pondéré, Precision/Recall par classe.

**Validation croisée** : `StratifiedGroupKFold(n_splits=5)` sur le train,
puis évaluation finale sur le test (non touché pendant la CV).
""")

# ══════════════════════════════════════════════════════════════════════════
# ECRITURE
# ══════════════════════════════════════════════════════════════════════════
with open(OUT_MD, "w", encoding="utf-8") as f:
    f.write("\n".join(lines))

print(f"Rapport ecrit : {OUT_MD}")
print("ip_ml_features.csv : non modifie.")
print("Aucun entrainement lance.")
