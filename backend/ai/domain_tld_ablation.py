"""
Test d'ablation tld_encoded — ExtraTrees Domain
Config A : 13 features num + 52 TLD one-hot = 65 features
Config B : 13 features num uniquement
Même split, mêmes hyperparamètres, même holdout.
"""

import sys
import json
import warnings
import numpy as np
import pandas as pd
from pathlib import Path

warnings.filterwarnings("ignore")

sys.path.insert(0, str(Path(__file__).parent))
from domain_feature_config import DOMAIN_ML_NUMERIC

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, balanced_accuracy_score,
)

DATASET_PATH = "data/datasets/dataset_domain_features.csv"
OUT_DIR      = Path("data/models/domain")
OUT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_SEED  = 42
TEST_SIZE    = 0.20
CV_FOLDS     = 5

ET_PARAMS = dict(
    n_estimators=300,
    max_depth=None,
    min_samples_split=5,
    min_samples_leaf=2,
    max_features="sqrt",
    class_weight="balanced",
    random_state=RANDOM_SEED,
    n_jobs=-1,
)

# ── Chargement ─────────────────────────────────────────────────
print("=" * 62)
print("TEST D'ABLATION TLD_ENCODED — ExtraTrees")
print("=" * 62)

df = pd.read_csv(DATASET_PATH, low_memory=False)

tld_dummies = pd.get_dummies(df["tld_encoded"], prefix="tld")
X_num       = df[DOMAIN_ML_NUMERIC].astype(float)
X_full      = pd.concat([X_num.reset_index(drop=True),
                         tld_dummies.reset_index(drop=True)], axis=1)
X_num_only  = X_num.copy()
y           = df["label"].values

assert X_full.shape[1] == 65, f"Attendu 65 features, trouvé {X_full.shape[1]}"
assert X_num_only.shape[1] == 13

print(f"\nConfig A (avec TLD) : {X_full.shape[1]} features")
print(f"Config B (sans TLD) : {X_num_only.shape[1]} features")

# ── Split identique pour les deux configs ──────────────────────
idx = np.arange(len(y))
idx_train, idx_test = train_test_split(
    idx, test_size=TEST_SIZE, random_state=RANDOM_SEED, stratify=y
)

X_A_train, X_A_test = X_full.iloc[idx_train], X_full.iloc[idx_test]
X_B_train, X_B_test = X_num_only.iloc[idx_train], X_num_only.iloc[idx_test]
y_train, y_test     = y[idx_train], y[idx_test]

print(f"\nSplit — Train : {len(y_train)}  Test : {len(y_test)}")
print(f"  Test L0 : {(y_test==0).sum()}  Test L1 : {(y_test==1).sum()}")

# ── Entraînement et évaluation ─────────────────────────────────
def fit_eval(X_tr, X_te, y_tr, y_te, label):
    model = ExtraTreesClassifier(**ET_PARAMS)
    model.fit(X_tr, y_tr)
    y_pred  = model.predict(X_te)
    y_proba = model.predict_proba(X_te)[:, 1]
    metrics = {
        "n_features":        X_tr.shape[1],
        "accuracy":          round(accuracy_score(y_te, y_pred), 4),
        "precision":         round(precision_score(y_te, y_pred), 4),
        "recall":            round(recall_score(y_te, y_pred), 4),
        "f1":                round(f1_score(y_te, y_pred), 4),
        "roc_auc":           round(roc_auc_score(y_te, y_proba), 4),
        "balanced_accuracy": round(balanced_accuracy_score(y_te, y_pred), 4),
    }
    print(f"\n  {label} → AUC={metrics['roc_auc']}  F1={metrics['f1']}  "
          f"Recall={metrics['recall']}  BalAcc={metrics['balanced_accuracy']}")
    return model, metrics

print("\n── Entraînement ─────────────────────────────────────────")
model_A, m_A = fit_eval(X_A_train, X_A_test, y_train, y_test, "Config A (avec TLD)")
model_B, m_B = fit_eval(X_B_train, X_B_test, y_train, y_test, "Config B (sans TLD)")

# ── Tableau comparatif ─────────────────────────────────────────
print("\n── Tableau comparatif ───────────────────────────────────")
keys = ["n_features", "roc_auc", "f1", "recall", "balanced_accuracy", "precision", "accuracy"]
header = f"{'Configuration':<28} {'Feats':>5} {'AUC':>7} {'F1':>7} {'Recall':>8} {'BalAcc':>8} {'Prec':>7} {'Acc':>7}"
print(header)
print("-" * len(header))
print(f"  A — ExtraTrees + TLD      {m_A['n_features']:>5} {m_A['roc_auc']:>7} {m_A['f1']:>7} "
      f"{m_A['recall']:>8} {m_A['balanced_accuracy']:>8} {m_A['precision']:>7} {m_A['accuracy']:>7}")
print(f"  B — ExtraTrees sans TLD   {m_B['n_features']:>5} {m_B['roc_auc']:>7} {m_B['f1']:>7} "
      f"{m_B['recall']:>8} {m_B['balanced_accuracy']:>8} {m_B['precision']:>7} {m_B['accuracy']:>7}")

delta = {k: round(m_B[k] - m_A[k], 4) for k in ["roc_auc","f1","recall","balanced_accuracy","precision","accuracy"]}
print(f"\n  Δ (B − A)                       "
      f"{delta['roc_auc']:>7} {delta['f1']:>7} {delta['recall']:>8} "
      f"{delta['balanced_accuracy']:>8} {delta['precision']:>7} {delta['accuracy']:>7}")

# ── CV 5-fold sur train ────────────────────────────────────────
print("\n── Cross-validation 5-fold (train) ──────────────────────")
skf = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_SEED)
cv_scoring = {"f1": "f1", "roc_auc": "roc_auc", "balanced_accuracy": "balanced_accuracy"}

cv_A = cross_validate(ExtraTreesClassifier(**ET_PARAMS), X_A_train, y_train,
                      cv=skf, scoring=cv_scoring, n_jobs=-1)
cv_B = cross_validate(ExtraTreesClassifier(**ET_PARAMS), X_B_train, y_train,
                      cv=skf, scoring=cv_scoring, n_jobs=-1)

cv_results = {}
for tag, cv in [("A_avec_TLD", cv_A), ("B_sans_TLD", cv_B)]:
    cv_results[tag] = {
        "auc_mean":  round(cv["test_roc_auc"].mean(), 4),
        "auc_std":   round(cv["test_roc_auc"].std(), 4),
        "f1_mean":   round(cv["test_f1"].mean(), 4),
        "f1_std":    round(cv["test_f1"].std(), 4),
        "ba_mean":   round(cv["test_balanced_accuracy"].mean(), 4),
        "ba_std":    round(cv["test_balanced_accuracy"].std(), 4),
    }
    r = cv_results[tag]
    print(f"  {tag}: AUC={r['auc_mean']}±{r['auc_std']}  "
          f"F1={r['f1_mean']}±{r['f1_std']}  BalAcc={r['ba_mean']}±{r['ba_std']}")

# ── Feature importance Config A ────────────────────────────────
print("\n── Feature importance — Config A (avec TLD) ─────────────")

imp = pd.Series(model_A.feature_importances_, index=X_full.columns)
imp_sorted = imp.sort_values(ascending=False)

tld_cols  = [c for c in X_full.columns if c.startswith("tld_")]
num_cols  = DOMAIN_ML_NUMERIC

imp_tld_total = imp[tld_cols].sum()
imp_num_total = imp[num_cols].sum()
imp_tld_pct   = round(imp_tld_total / imp.sum() * 100, 2)
imp_num_pct   = round(imp_num_total / imp.sum() * 100, 2)

print(f"\n  Importance cumulée TLD ({len(tld_cols)} colonnes) : "
      f"{imp_tld_total:.4f}  ({imp_tld_pct} %)")
print(f"  Importance cumulée NUM ({len(num_cols)} features)  : "
      f"{imp_num_total:.4f}  ({imp_num_pct} %)")

print(f"\n  Top 15 features globales :")
print(f"  {'Feature':<32} {'Importance':>11} {'% total':>8}")
print(f"  {'-'*55}")
for feat, val in imp_sorted.head(15).items():
    pct = round(val / imp.sum() * 100, 2)
    tag = " [TLD]" if feat.startswith("tld_") else " [NUM]"
    print(f"  {feat:<32} {val:>11.4f} {pct:>7.2f}%{tag}")

print(f"\n  Top 10 TLD individuels :")
print(f"  {'TLD':<20} {'Importance':>11}")
for feat, val in imp[tld_cols].sort_values(ascending=False).head(10).items():
    print(f"  {feat:<20} {val:>11.4f}")

# ── Décision ──────────────────────────────────────────────────
print("\n" + "=" * 62)
print("RECOMMANDATION")
print("=" * 62)

AUC_THRESHOLD = 0.005   # seuil de baisse significative
F1_THRESHOLD  = 0.005

auc_drop = m_A["roc_auc"] - m_B["roc_auc"]
f1_drop  = m_A["f1"]      - m_B["f1"]

if auc_drop <= AUC_THRESHOLD and f1_drop <= F1_THRESHOLD:
    decision = "TLD REMOVE"
    justification = (
        f"La baisse de performance sans TLD est marginale "
        f"(ΔAUC={-auc_drop:+.4f}, ΔF1={-f1_drop:+.4f}), "
        f"inférieure aux seuils de significativité (AUC:{AUC_THRESHOLD}, F1:{F1_THRESHOLD}). "
        f"Le modèle à 13 features est plus compact, plus rapide et plus interprétable."
    )
else:
    decision = "TLD KEEP"
    justification = (
        f"La suppression du TLD entraîne une baisse significative : "
        f"ΔAUC={-auc_drop:+.4f}, ΔF1={-f1_drop:+.4f}. "
        f"Le TLD apporte {imp_tld_pct}% de l'importance totale. "
        f"Il doit être conservé dans la configuration finale."
    )

print(f"\n  Décision   : {decision}")
print(f"  ΔAUC (A-B) : {auc_drop:+.4f}")
print(f"  ΔF1  (A-B) : {f1_drop:+.4f}")
print(f"  Importance TLD cumulée : {imp_tld_pct}% de l'importance totale")
print(f"\n  Justification : {justification}")

# ── Sauvegarde JSON ────────────────────────────────────────────
results = {
    "config_A": m_A, "config_B": m_B, "delta": delta,
    "cv_A": cv_results.get("A_avec_TLD"),
    "cv_B": cv_results.get("B_sans_TLD"),
    "imp_tld_total": round(float(imp_tld_total), 4),
    "imp_tld_pct": imp_tld_pct,
    "imp_num_total": round(float(imp_num_total), 4),
    "imp_num_pct": imp_num_pct,
    "top15": imp_sorted.head(15).round(4).to_dict(),
    "decision": decision,
    "justification": justification,
}
with open(OUT_DIR / "domain_tld_ablation.json", "w") as f:
    json.dump(results, f, indent=2)

# ── Rapport markdown ───────────────────────────────────────────
with open(OUT_DIR / "domain_tld_ablation_report.md", "w", encoding="utf-8") as f:
    f.write("# Test d'Ablation tld_encoded — ExtraTrees Domain\n\n")
    f.write("**Objectif** : mesurer si tld_encoded apporte un signal utile "
            "ou ajoute surtout de la complexité.\n\n---\n\n")

    f.write("## 1. Comparaison des performances\n\n")
    f.write("| Configuration | Feats | AUC | F1 | Recall | Bal. Acc | Precision | Accuracy |\n")
    f.write("|---|---|---|---|---|---|---|---|\n")
    f.write(f"| A — ExtraTrees + TLD | 65 | {m_A['roc_auc']} | {m_A['f1']} | "
            f"{m_A['recall']} | {m_A['balanced_accuracy']} | {m_A['precision']} | {m_A['accuracy']} |\n")
    f.write(f"| B — ExtraTrees sans TLD | 13 | {m_B['roc_auc']} | {m_B['f1']} | "
            f"{m_B['recall']} | {m_B['balanced_accuracy']} | {m_B['precision']} | {m_B['accuracy']} |\n")
    f.write(f"| **Δ (B − A)** | — | {delta['roc_auc']:+} | {delta['f1']:+} | "
            f"{delta['recall']:+} | {delta['balanced_accuracy']:+} | {delta['precision']:+} | {delta['accuracy']:+} |\n\n")

    f.write("## 2. Cross-Validation 5-fold (train)\n\n")
    f.write("| Config | AUC ± std | F1 ± std | BalAcc ± std |\n|---|---|---|---|\n")
    for tag, r in cv_results.items():
        f.write(f"| {tag} | {r['auc_mean']}±{r['auc_std']} | "
                f"{r['f1_mean']}±{r['f1_std']} | {r['ba_mean']}±{r['ba_std']} |\n")

    f.write("\n## 3. Feature Importance — Config A\n\n")
    f.write(f"| Groupe | Importance cumulée | % total |\n|---|---|---|\n")
    f.write(f"| 13 features numériques | {imp_num_total:.4f} | {imp_num_pct}% |\n")
    f.write(f"| 52 colonnes TLD | {imp_tld_total:.4f} | {imp_tld_pct}% |\n\n")

    f.write("### Top 15 features\n\n")
    f.write("| Rang | Feature | Type | Importance | % total |\n|---|---|---|---|---|\n")
    for i, (feat, val) in enumerate(imp_sorted.head(15).items(), 1):
        ftype = "TLD" if feat.startswith("tld_") else "NUM"
        pct   = round(val / imp.sum() * 100, 2)
        f.write(f"| {i} | `{feat}` | {ftype} | {val:.4f} | {pct}% |\n")

    f.write("\n### Top 10 TLD individuels\n\n")
    f.write("| TLD | Importance |\n|---|---|\n")
    for feat, val in imp[tld_cols].sort_values(ascending=False).head(10).items():
        f.write(f"| `{feat}` | {val:.4f} |\n")

    f.write(f"\n## 4. Décision\n\n**{decision}**\n\n{justification}\n")

print(f"\nRapport → {OUT_DIR / 'domain_tld_ablation_report.md'}")
print("\n✓ Ablation terminée — validation requise avant Phase 2")
