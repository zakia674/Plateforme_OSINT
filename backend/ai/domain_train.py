"""
Domain ML Training Pipeline — Phase 1 : Benchmark
- Vérifie la whitelist des features (65 exactement)
- Split stratifié 80/20
- Benchmark : LogisticRegression, RandomForest, ExtraTrees, HistGradientBoosting
- 5-fold CV sur le train
- Rapport complet
"""

import sys
import json
import warnings
import numpy as np
import pandas as pd
from datetime import datetime
from pathlib import Path

warnings.filterwarnings("ignore")

# ── Imports sklearn ────────────────────────────────────────────
from sklearn.model_selection import (
    train_test_split, StratifiedKFold, cross_validate
)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (
    RandomForestClassifier, ExtraTreesClassifier,
    HistGradientBoostingClassifier
)
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, balanced_accuracy_score,
    confusion_matrix, classification_report, roc_curve,
    precision_recall_curve, average_precision_score
)
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ── Paths ──────────────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).parent))
from domain_feature_config import (
    DOMAIN_ML_NUMERIC, DOMAIN_ML_CATEGORICAL, DOMAIN_ML_FEATURES, DOMAIN_EXCLUDED
)

DATASET_PATH  = "data/datasets/dataset_domain_features.csv"
OUT_DIR       = Path("data/models/domain")
OUT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_SEED   = 42
TEST_SIZE     = 0.20
CV_FOLDS      = 5
DATE_STR      = datetime.now().strftime("%Y-%m-%d")

# ═══════════════════════════════════════════════════════════════
# 1. CHARGEMENT & PIPELINE GUARD
# ═══════════════════════════════════════════════════════════════
print("=" * 64)
print("DOMAIN TRAINING PIPELINE — PHASE 1 BENCHMARK")
print("=" * 64)

df = pd.read_csv(DATASET_PATH, low_memory=False)
print(f"\nDataset chargé : {df.shape[0]} lignes × {df.shape[1]} colonnes")

# ── Vérification whitelist ─────────────────────────────────────
print("\n── Guard : vérification whitelist features ──────────────")

for feat in DOMAIN_ML_FEATURES:
    assert feat in df.columns, f"ERREUR : feature '{feat}' absente du dataset"

for forbidden in DOMAIN_EXCLUDED:
    if forbidden in DOMAIN_ML_FEATURES:
        print(f"STOP : feature interdite '{forbidden}' dans DOMAIN_ML_FEATURES")
        sys.exit(1)

# ── Construction X ─────────────────────────────────────────────
tld_dummies = pd.get_dummies(df["tld_encoded"], prefix="tld")
X_num = df[DOMAIN_ML_NUMERIC].astype(float)
X = pd.concat([X_num.reset_index(drop=True),
               tld_dummies.reset_index(drop=True)], axis=1)
y = df["label"].values

N_NUMERIC  = len(DOMAIN_ML_NUMERIC)
N_TLD      = tld_dummies.shape[1]
N_FEATURES = X.shape[1]
EXPECTED   = 65

if N_FEATURES != EXPECTED:
    print(f"STOP : {N_FEATURES} features dans X — attendu exactement {EXPECTED}")
    sys.exit(1)

# ── Vérification anti-leakage dans X ──────────────────────────
x_cols = set(X.columns)
bad = [c for c in x_cols if c in DOMAIN_EXCLUDED]
if bad:
    print(f"STOP : colonnes interdites dans X : {bad}")
    sys.exit(1)

# ── Rapport de contrôle ────────────────────────────────────────
print(f"  Features numériques       : {N_NUMERIC}")
print(f"  TLD one-hot               : {N_TLD}")
print(f"  Total features dans X     : {N_FEATURES}  ✓ (attendu {EXPECTED})")
print(f"  Lignes                    : {X.shape[0]}")
print(f"  Valeurs manquantes dans X : {X.isnull().sum().sum()}")
print(f"  Valeurs infinies dans X   : {np.isinf(X.values.astype(float)).sum()}")
print(f"  Label=0 (bénins)          : {(y==0).sum()}")
print(f"  Label=1 (malveillants)    : {(y==1).sum()}")
print(f"  Doublons target           : {df['target'].duplicated().sum()}")
print(f"  Colonnes interdites dans X: {len(bad)}  ✓")

# ═══════════════════════════════════════════════════════════════
# 2. SPLIT STRATIFIÉ 80/20
# ═══════════════════════════════════════════════════════════════
print("\n── Split stratifié 80/20 ────────────────────────────────")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, random_state=RANDOM_SEED, stratify=y
)

print(f"  Train : {len(y_train)} lignes  (label=0: {(y_train==0).sum()}  label=1: {(y_train==1).sum()})")
print(f"  Test  : {len(y_test)}  lignes  (label=0: {(y_test==0).sum()}  label=1: {(y_test==1).sum()})")

split_info = {
    "train_total": int(len(y_train)),
    "train_label0": int((y_train==0).sum()),
    "train_label1": int((y_train==1).sum()),
    "test_total": int(len(y_test)),
    "test_label0": int((y_test==0).sum()),
    "test_label1": int((y_test==1).sum()),
}

# ═══════════════════════════════════════════════════════════════
# 3. DÉFINITION DES MODÈLES
# ═══════════════════════════════════════════════════════════════

# LogisticRegression → nécessite normalisation (Pipeline avec StandardScaler)
lr_model = Pipeline([
    ("scaler", StandardScaler()),
    ("clf", LogisticRegression(
        C=1.0, max_iter=1000, solver="lbfgs",
        class_weight="balanced", random_state=RANDOM_SEED
    ))
])

rf_model = RandomForestClassifier(
    n_estimators=300, max_depth=None, min_samples_split=5,
    min_samples_leaf=2, max_features="sqrt",
    class_weight="balanced", random_state=RANDOM_SEED, n_jobs=-1
)

et_model = ExtraTreesClassifier(
    n_estimators=300, max_depth=None, min_samples_split=5,
    min_samples_leaf=2, max_features="sqrt",
    class_weight="balanced", random_state=RANDOM_SEED, n_jobs=-1
)

hgb_model = HistGradientBoostingClassifier(
    max_iter=300, max_depth=6, learning_rate=0.05,
    min_samples_leaf=20, l2_regularization=0.1,
    random_state=RANDOM_SEED
)

MODELS = {
    "LogisticRegression":      lr_model,
    "RandomForest":            rf_model,
    "ExtraTrees":              et_model,
    "HistGradientBoosting":    hgb_model,
}

# ═══════════════════════════════════════════════════════════════
# 4. BENCHMARK SUR TEST (entraîné sur train)
# ═══════════════════════════════════════════════════════════════
print("\n" + "=" * 64)
print("PHASE 1 : BENCHMARK")
print("=" * 64)

def eval_metrics(y_true, y_pred, y_proba):
    return {
        "accuracy":          round(accuracy_score(y_true, y_pred), 4),
        "precision":         round(precision_score(y_true, y_pred), 4),
        "recall":            round(recall_score(y_true, y_pred), 4),
        "f1":                round(f1_score(y_true, y_pred), 4),
        "roc_auc":           round(roc_auc_score(y_true, y_proba), 4),
        "balanced_accuracy": round(balanced_accuracy_score(y_true, y_pred), 4),
    }

bench_results = {}
trained_models = {}

for name, model in MODELS.items():
    print(f"\n  Entraînement : {name} ...")
    model.fit(X_train, y_train)
    y_pred  = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    metrics = eval_metrics(y_test, y_pred, y_proba)
    bench_results[name] = metrics
    trained_models[name] = model
    print(f"    AUC={metrics['roc_auc']}  F1={metrics['f1']}  "
          f"Recall={metrics['recall']}  BalAcc={metrics['balanced_accuracy']}")

# Tableau benchmark
bench_df = pd.DataFrame(bench_results).T.reset_index().rename(columns={"index": "model"})
bench_df.to_csv(OUT_DIR / "domain_benchmark_results.csv", index=False)

print("\n── Tableau comparatif ───────────────────────────────────")
print(bench_df.to_string(index=False))

# ═══════════════════════════════════════════════════════════════
# 5. CROSS-VALIDATION 5-FOLD SUR TRAIN
# ═══════════════════════════════════════════════════════════════
print("\n" + "=" * 64)
print("PHASE 2 : CROSS-VALIDATION 5-FOLD (train uniquement)")
print("=" * 64)

skf = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_SEED)
cv_scoring = {
    "f1":               "f1",
    "roc_auc":          "roc_auc",
    "balanced_accuracy":"balanced_accuracy",
    "recall":           "recall",
}

cv_results = {}

for name, model in MODELS.items():
    print(f"\n  CV : {name} ...")
    # Réinstancier pour éviter l'état du fit précédent
    import copy
    fresh_model = copy.deepcopy(list(MODELS.values())[list(MODELS.keys()).index(name)])
    cv = cross_validate(fresh_model, X_train, y_train,
                        cv=skf, scoring=cv_scoring, n_jobs=-1)
    cv_results[name] = {
        "f1_mean":               round(cv["test_f1"].mean(), 4),
        "f1_std":                round(cv["test_f1"].std(), 4),
        "roc_auc_mean":          round(cv["test_roc_auc"].mean(), 4),
        "roc_auc_std":           round(cv["test_roc_auc"].std(), 4),
        "balanced_accuracy_mean":round(cv["test_balanced_accuracy"].mean(), 4),
        "balanced_accuracy_std": round(cv["test_balanced_accuracy"].std(), 4),
        "recall_mean":           round(cv["test_recall"].mean(), 4),
        "recall_std":            round(cv["test_recall"].std(), 4),
    }
    r = cv_results[name]
    print(f"    AUC={r['roc_auc_mean']}±{r['roc_auc_std']}  "
          f"F1={r['f1_mean']}±{r['f1_std']}  "
          f"BalAcc={r['balanced_accuracy_mean']}±{r['balanced_accuracy_std']}  "
          f"Recall={r['recall_mean']}±{r['recall_std']}")

cv_df = pd.DataFrame(cv_results).T.reset_index().rename(columns={"index": "model"})
cv_df.to_csv(OUT_DIR / "domain_cv_results.csv", index=False)

print("\n── Tableau CV ───────────────────────────────────────────")
print(cv_df.to_string(index=False))

# ═══════════════════════════════════════════════════════════════
# 6. SÉLECTION DU MEILLEUR MODÈLE
# ═══════════════════════════════════════════════════════════════
print("\n" + "=" * 64)
print("SÉLECTION DU MEILLEUR MODÈLE")
print("=" * 64)

# Score composite : priorité recall + roc_auc + f1 + stabilité CV
scores = {}
for name in MODELS:
    b = bench_results[name]
    c = cv_results[name]
    composite = (
        0.30 * b["roc_auc"] +
        0.25 * b["f1"] +
        0.25 * b["recall"] +
        0.15 * b["balanced_accuracy"] +
        0.05 * (1 - c["roc_auc_std"])   # pénaliser l'instabilité
    )
    scores[name] = round(composite, 5)
    print(f"  {name}: score composite = {composite:.5f}")

best_model_name = max(scores, key=scores.get)
print(f"\n  ➜ Modèle retenu : {best_model_name}")

# ═══════════════════════════════════════════════════════════════
# 7. SAUVEGARDE RÉSULTATS PHASE 1
# ═══════════════════════════════════════════════════════════════
phase1 = {
    "date": DATE_STR,
    "dataset": DATASET_PATH,
    "n_samples": int(len(y)),
    "n_features": N_FEATURES,
    "n_numeric": N_NUMERIC,
    "n_tld_onehot": N_TLD,
    "features_used": list(X.columns),
    "features_excluded": list(DOMAIN_EXCLUDED.keys()),
    "split": split_info,
    "random_seed": RANDOM_SEED,
    "benchmark": bench_results,
    "cv_results": cv_results,
    "composite_scores": scores,
    "recommended_model": best_model_name,
}

with open(OUT_DIR / "domain_phase1_results.json", "w") as f:
    json.dump(phase1, f, indent=2)

print(f"\nRésultats sauvegardés → {OUT_DIR / 'domain_phase1_results.json'}")

# ═══════════════════════════════════════════════════════════════
# 8. RAPPORT MARKDOWN PHASE 1
# ═══════════════════════════════════════════════════════════════
with open(OUT_DIR / "domain_training_report.md", "w", encoding="utf-8") as f:
    f.write("# Domain ML — Rapport Training Phase 1 : Benchmark\n\n")
    f.write(f"**Date** : {DATE_STR}  \n")
    f.write(f"**Dataset** : `{DATASET_PATH}`  \n")
    f.write(f"**Random seed** : {RANDOM_SEED}  \n\n---\n\n")

    f.write("## 1. Configuration\n\n")
    f.write(f"| Paramètre | Valeur |\n|---|---|\n")
    f.write(f"| Lignes totales | {len(y)} |\n")
    f.write(f"| Label=0 (bénins) | {(y==0).sum()} |\n")
    f.write(f"| Label=1 (malveillants) | {(y==1).sum()} |\n")
    f.write(f"| Features numériques | {N_NUMERIC} |\n")
    f.write(f"| TLD one-hot | {N_TLD} |\n")
    f.write(f"| Total features X | {N_FEATURES} |\n")
    f.write(f"| Split test size | {TEST_SIZE} |\n")
    f.write(f"| CV folds | {CV_FOLDS} |\n\n")

    f.write("### Features numériques utilisées\n\n")
    for feat in DOMAIN_ML_NUMERIC:
        f.write(f"- `{feat}`\n")
    f.write(f"\n### Feature catégorielle\n\n- `tld_encoded` → {N_TLD} colonnes one-hot\n\n")

    f.write("### Features exclues\n\n")
    f.write("| Feature | Raison |\n|---|---|\n")
    for feat, reason in DOMAIN_EXCLUDED.items():
        f.write(f"| `{feat}` | {reason} |\n")

    f.write("\n## 2. Split\n\n")
    f.write(f"| | Total | Label=0 | Label=1 |\n|---|---|---|---|\n")
    f.write(f"| Train | {split_info['train_total']} | {split_info['train_label0']} "
            f"| {split_info['train_label1']} |\n")
    f.write(f"| Test  | {split_info['test_total']}  | {split_info['test_label0']} "
            f"| {split_info['test_label1']} |\n\n")

    f.write("## 3. Benchmark (test set)\n\n")
    f.write("| Modèle | Accuracy | Precision | Recall | F1 | ROC-AUC | Bal. Acc |\n")
    f.write("|---|---|---|---|---|---|---|\n")
    for name, m in bench_results.items():
        f.write(f"| {name} | {m['accuracy']} | {m['precision']} | {m['recall']} "
                f"| {m['f1']} | {m['roc_auc']} | {m['balanced_accuracy']} |\n")

    f.write("\n## 4. Cross-Validation 5-fold (train)\n\n")
    f.write("| Modèle | AUC ± std | F1 ± std | Bal. Acc ± std | Recall ± std |\n")
    f.write("|---|---|---|---|---|\n")
    for name, c in cv_results.items():
        f.write(f"| {name} | {c['roc_auc_mean']}±{c['roc_auc_std']} "
                f"| {c['f1_mean']}±{c['f1_std']} "
                f"| {c['balanced_accuracy_mean']}±{c['balanced_accuracy_std']} "
                f"| {c['recall_mean']}±{c['recall_std']} |\n")

    f.write("\n## 5. Scores composites\n\n")
    f.write("Formule : 0.30×AUC + 0.25×F1 + 0.25×Recall + 0.15×BalAcc + 0.05×(1−AUC_std)\n\n")
    f.write("| Modèle | Score composite |\n|---|---|\n")
    for name, sc in sorted(scores.items(), key=lambda x: -x[1]):
        marker = " ← **RETENU**" if name == best_model_name else ""
        f.write(f"| {name} | {sc}{marker} |\n")

    f.write(f"\n## 6. Modèle recommandé\n\n**{best_model_name}**\n\n")
    f.write("Critères de sélection :\n")
    f.write("- Score composite le plus élevé (priorité recall + AUC + F1)\n")
    f.write("- Stabilité cross-validation (faible std)\n")
    f.write("- Adapté au serving (predict_proba disponible)\n")
    f.write("- Robuste aux features catégorielles one-hot\n\n")
    f.write("*Phase 2 (optimisation hyperparamètres + évaluation finale) "
            "à lancer après validation.*\n")

print(f"Rapport Phase 1 → {OUT_DIR / 'domain_training_report.md'}")

# ═══════════════════════════════════════════════════════════════
# RÉSUMÉ CONSOLE
# ═══════════════════════════════════════════════════════════════
print()
print("=" * 64)
print("RÉSUMÉ PHASE 1")
print("=" * 64)
print(f"  Features utilisées      : {N_FEATURES} (13 num + {N_TLD} TLD)")
print(f"  Features interdites     : 0 dans X  ✓")
print(f"  Train / Test            : {split_info['train_total']} / {split_info['test_total']}")
print()
print("  BENCHMARK :")
print(f"  {'Modèle':<28} {'AUC':>7} {'F1':>7} {'Recall':>8} {'BalAcc':>8}")
print(f"  {'-'*60}")
for name, m in bench_results.items():
    print(f"  {name:<28} {m['roc_auc']:>7} {m['f1']:>7} {m['recall']:>8} {m['balanced_accuracy']:>8}")
print()
print("  CROSS-VALIDATION (5-fold) :")
print(f"  {'Modèle':<28} {'AUC':>14} {'F1':>14} {'Recall':>14}")
print(f"  {'-'*72}")
for name, c in cv_results.items():
    print(f"  {name:<28} {c['roc_auc_mean']}±{c['roc_auc_std']:>6}  "
          f"{c['f1_mean']}±{c['f1_std']:>6}  "
          f"{c['recall_mean']}±{c['recall_std']:>6}")
print()
print(f"  ➜ MODÈLE RECOMMANDÉ : {best_model_name}")
print()
print("  Confirmation finale :")
print(f"  - 65 features exactement utilisées : ✓")
print(f"  - Aucune feature interdite dans X  : ✓")
print(f"  - dataset_domain_features.csv non modifié")
print(f"  - ip_best_model_tuned.joblib non touché")
print("=" * 64)
print("Phase 1 terminée. Validation requise avant Phase 2.")
