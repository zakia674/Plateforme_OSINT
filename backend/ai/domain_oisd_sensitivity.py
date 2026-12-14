"""
Test de sensibilité à la source OISD — Pipeline Domain
Configuration A : dataset complet
Configuration B : sans OISD
"""

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.metrics import (roc_auc_score, balanced_accuracy_score,
                              recall_score, f1_score, make_scorer)
from scipy import stats as scipy_stats

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
INPUT_PATH  = "data/datasets/dataset_domain_features.csv"
REPORT_PATH = "data/processed/domain_oisd_sensitivity_report.md"

ML_FEATURES = [
    "len_total", "len_hostname", "num_dots", "num_subdomains",
    "num_hyphens", "num_digits", "ratio_digits_hostname",
    "entropy_total", "entropy_hostname",
    "ratio_vowels_hostname", "ratio_consonants_hostname",
    "max_digit_sequence", "max_alpha_sequence",
    "max_subdomain_length", "has_ip_pattern",
    "suspicious_keyword_count", "has_suspicious_keyword",
    "longest_random_like_seq",
]

FOCUS_FEATURES = ["num_digits", "max_digit_sequence", "len_total"]

CV_FOLDS    = 5
RANDOM_SEED = 42

# Modèle léger, pas d'hyperparameter tuning entre A et B
MODEL_PARAMS = dict(
    n_estimators=200,
    max_depth=4,
    learning_rate=0.1,
    subsample=0.8,
    random_state=RANDOM_SEED,
)

# ─────────────────────────────────────────────
# CHARGEMENT
# ─────────────────────────────────────────────
print("=" * 60)
print("CHARGEMENT")
print("=" * 60)

df = pd.read_csv(INPUT_PATH)
print(f"Dataset complet : {df.shape}")

# Vérifier que les features sont bien présentes
missing_feats = [f for f in ML_FEATURES if f not in df.columns]
if missing_feats:
    raise ValueError(f"Features manquantes : {missing_feats}")

# tld_encoded — one-hot encoding
tld_dummies = pd.get_dummies(df['tld_encoded'], prefix='tld')
print(f"tld_encoded → {tld_dummies.shape[1]} colonnes one-hot")

ALL_FEATURES = ML_FEATURES + list(tld_dummies.columns)

df_full = pd.concat([df, tld_dummies], axis=1)

# ─────────────────────────────────────────────
# CONFIGURATIONS
# ─────────────────────────────────────────────
df_A = df_full.copy()
df_B = df_full[df_full['source'] != 'oisd'].copy().reset_index(drop=True)

print(f"\nConfiguration A (complet) : {len(df_A)} lignes")
print(f"  label=0 : {(df_A['label']==0).sum()}  label=1 : {(df_A['label']==1).sum()}")
print(f"\nConfiguration B (sans OISD) : {len(df_B)} lignes")
print(f"  label=0 : {(df_B['label']==0).sum()}  label=1 : {(df_B['label']==1).sum()}")

# ─────────────────────────────────────────────
# SECTION 1 : STATISTIQUES DESCRIPTIVES
# ─────────────────────────────────────────────
print()
print("=" * 60)
print("STATISTIQUES DESCRIPTIVES PAR FEATURE")
print("=" * 60)

def feature_stats(dataset, features):
    rows = []
    for feat in features:
        if feat not in dataset.columns:
            continue
        l0 = dataset[dataset['label'] == 0][feat]
        l1 = dataset[dataset['label'] == 1][feat]
        # Cohen's d
        pooled_std = np.sqrt((l0.std()**2 + l1.std()**2) / 2)
        cohen_d = (l1.mean() - l0.mean()) / pooled_std if pooled_std > 0 else 0
        rows.append({
            'feature':    feat,
            'mean_L0':    round(l0.mean(), 4),
            'mean_L1':    round(l1.mean(), 4),
            'delta':      round(l1.mean() - l0.mean(), 4),
            'std_L0':     round(l0.std(), 4),
            'std_L1':     round(l1.std(), 4),
            'cohen_d':    round(cohen_d, 4),
        })
    return pd.DataFrame(rows)

stats_A = feature_stats(df_A, ML_FEATURES)
stats_B = feature_stats(df_B, ML_FEATURES)

print("\n--- Config A ---")
print(stats_A.to_string(index=False))
print("\n--- Config B ---")
print(stats_B.to_string(index=False))

# ─────────────────────────────────────────────
# SECTION 2 : FEATURES FOCUS PAR SOURCE
# ─────────────────────────────────────────────
print()
print("=" * 60)
print("FEATURES FOCUS PAR SOURCE")
print("=" * 60)

source_stats = {}
for feat in FOCUS_FEATURES:
    s = df_A.groupby('source')[feat].agg(['mean', 'std']).round(3)
    source_stats[feat] = s
    print(f"\n{feat} par source :")
    print(s.to_string())

# ─────────────────────────────────────────────
# SECTION 3 : DELTA AVEC / SANS OISD
# ─────────────────────────────────────────────
print()
print("=" * 60)
print("COMPARAISON DELTA AVEC / SANS OISD — FEATURES FOCUS")
print("=" * 60)

focus_comp = []
for feat in FOCUS_FEATURES:
    dA = stats_A[stats_A['feature'] == feat].iloc[0]
    dB = stats_B[stats_B['feature'] == feat].iloc[0]
    focus_comp.append({
        'feature':        feat,
        'delta_avec_OISD':   dA['delta'],
        'cohen_d_A':         dA['cohen_d'],
        'delta_sans_OISD':   dB['delta'],
        'cohen_d_B':         dB['cohen_d'],
        'variation_delta':   round(dB['delta'] - dA['delta'], 4),
        'variation_pct':     round((dB['delta'] - dA['delta']) / abs(dA['delta']) * 100, 1)
                             if dA['delta'] != 0 else 0,
    })
focus_df = pd.DataFrame(focus_comp)
print(focus_df.to_string(index=False))

# ─────────────────────────────────────────────
# SECTION 4 : CROSS-VALIDATION
# ─────────────────────────────────────────────
print()
print("=" * 60)
print("CROSS-VALIDATION (5-FOLD STRATIFIÉ)")
print("=" * 60)

def run_cv(dataset, config_name):
    X = dataset[ALL_FEATURES].fillna(0).astype(float)
    y = dataset['label'].values

    skf = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_SEED)
    model = GradientBoostingClassifier(**MODEL_PARAMS)

    auc_scores, bal_acc_scores, rec0_scores, rec1_scores, f1_scores = [], [], [], [], []

    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
        X_tr, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_tr, y_val = y[train_idx], y[val_idx]

        model.fit(X_tr, y_tr)
        proba = model.predict_proba(X_val)[:, 1]
        pred  = (proba >= 0.5).astype(int)

        auc_scores.append(roc_auc_score(y_val, proba))
        bal_acc_scores.append(balanced_accuracy_score(y_val, pred))
        rec0_scores.append(recall_score(y_val, pred, pos_label=0))
        rec1_scores.append(recall_score(y_val, pred, pos_label=1))
        f1_scores.append(f1_score(y_val, pred))

        print(f"  {config_name} Fold {fold+1}: AUC={auc_scores[-1]:.4f} "
              f"BalAcc={bal_acc_scores[-1]:.4f} Rec0={rec0_scores[-1]:.4f} "
              f"Rec1={rec1_scores[-1]:.4f} F1={f1_scores[-1]:.4f}")

    results = {
        'config':        config_name,
        'n_samples':     len(dataset),
        'auc_mean':      round(np.mean(auc_scores), 4),
        'auc_std':       round(np.std(auc_scores), 4),
        'bal_acc_mean':  round(np.mean(bal_acc_scores), 4),
        'bal_acc_std':   round(np.std(bal_acc_scores), 4),
        'rec0_mean':     round(np.mean(rec0_scores), 4),
        'rec0_std':      round(np.std(rec0_scores), 4),
        'rec1_mean':     round(np.mean(rec1_scores), 4),
        'rec1_std':      round(np.std(rec1_scores), 4),
        'f1_mean':       round(np.mean(f1_scores), 4),
        'f1_std':        round(np.std(f1_scores), 4),
        'model':         model,  # dernier fold — pour SHAP
        'X_sample':      X.iloc[:500],  # échantillon SHAP
    }
    return results

print("\n--- Configuration A ---")
res_A = run_cv(df_A, "A")
print("\n--- Configuration B ---")
res_B = run_cv(df_B, "B")

print()
print("=== RÉSUMÉ CV ===")
for r in [res_A, res_B]:
    print(f"Config {r['config']} (n={r['n_samples']}):")
    print(f"  AUC       : {r['auc_mean']} ± {r['auc_std']}")
    print(f"  Bal Acc   : {r['bal_acc_mean']} ± {r['bal_acc_std']}")
    print(f"  Recall L0 : {r['rec0_mean']} ± {r['rec0_std']}")
    print(f"  Recall L1 : {r['rec1_mean']} ± {r['rec1_std']}")
    print(f"  F1        : {r['f1_mean']} ± {r['f1_std']}")

# ─────────────────────────────────────────────
# SECTION 5 : SHAP
# ─────────────────────────────────────────────
print()
print("=" * 60)
print("SHAP ANALYSIS")
print("=" * 60)

shap_available = False
shap_results = {}

try:
    import shap

    for config_name, dataset, res in [("A", df_A, res_A), ("B", df_B, res_B)]:
        X_s = dataset[ALL_FEATURES].fillna(0).astype(float).iloc[:1000]
        explainer = shap.TreeExplainer(res['model'])
        shap_vals = explainer.shap_values(X_s)
        mean_abs  = np.abs(shap_vals).mean(axis=0)
        feat_imp  = pd.Series(mean_abs, index=ALL_FEATURES).sort_values(ascending=False)
        shap_results[config_name] = feat_imp
        print(f"\nTop 15 SHAP — Config {config_name}:")
        print(feat_imp.head(15).round(4).to_string())

    shap_available = True

except ImportError:
    print("shap non installé — section SHAP ignorée")
except Exception as e:
    print(f"Erreur SHAP : {e}")

# ─────────────────────────────────────────────
# SECTION 6 : CLASSIFICATION DES FEATURES
# ─────────────────────────────────────────────
print()
print("=" * 60)
print("CLASSIFICATION DES FEATURES")
print("=" * 60)

def classify_feature(feat, stats_a, stats_b, shap_res):
    row_a = stats_a[stats_a['feature'] == feat]
    row_b = stats_b[stats_b['feature'] == feat]
    if row_a.empty or row_b.empty:
        return "INDÉTERMINÉ"

    cd_a = abs(row_a.iloc[0]['cohen_d'])
    cd_b = abs(row_b.iloc[0]['cohen_d'])

    if cd_a == 0:
        return "SIGNAL NUL"

    variation = (cd_b - cd_a) / cd_a  # négatif = réduction après retrait OISD

    if cd_b >= 0.2 and abs(variation) < 0.30:
        return "RÉELLEMENT GÉNÉRALISABLE"
    elif cd_b >= 0.1 and abs(variation) < 0.60:
        return "PARTIELLEMENT SOURCE-DÉPENDANTE"
    else:
        return "FORTEMENT SOURCE-DÉPENDANTE"

print()
classification_rows = []
for feat in ML_FEATURES:
    cls = classify_feature(feat, stats_A, stats_B,
                           shap_results if shap_available else {})
    row_a = stats_A[stats_A['feature'] == feat]
    row_b = stats_B[stats_B['feature'] == feat]
    if not row_a.empty and not row_b.empty:
        cd_a = abs(row_a.iloc[0]['cohen_d'])
        cd_b = abs(row_b.iloc[0]['cohen_d'])
        variation_pct = round((cd_b - cd_a) / cd_a * 100, 1) if cd_a > 0 else 0
        classification_rows.append({
            'feature': feat,
            'cohen_d_A': cd_a,
            'cohen_d_B': cd_b,
            'var_pct': variation_pct,
            'classification': cls,
        })
        print(f"  {feat}: d_A={cd_a:.3f} d_B={cd_b:.3f} var={variation_pct:+.1f}% → {cls}")

classif_df = pd.DataFrame(classification_rows)

# ─────────────────────────────────────────────
# RAPPORT MARKDOWN
# ─────────────────────────────────────────────
print()
print("=" * 60)
print("GÉNÉRATION DU RAPPORT")
print("=" * 60)

with open(REPORT_PATH, 'w', encoding='utf-8') as f:
    f.write("# Test de Sensibilité OISD — Rapport\n\n")
    f.write("**Date** : 2026-08-26  \n")
    f.write("**Objectif** : vérifier si les features lexicales représentent un signal "
            "généralisable ou un artefact de la source OISD.\n\n---\n\n")

    # Configs
    f.write("## 1. Configurations\n\n")
    f.write("| Config | Description | N total | Label 0 | Label 1 |\n|---|---|---|---|---|\n")
    f.write(f"| A | Dataset complet | {len(df_A)} | {(df_A['label']==0).sum()} "
            f"| {(df_A['label']==1).sum()} |\n")
    f.write(f"| B | Sans OISD | {len(df_B)} | {(df_B['label']==0).sum()} "
            f"| {(df_B['label']==1).sum()} |\n\n")

    # Stats descriptives
    f.write("## 2. Statistiques descriptives\n\n")
    f.write("### Configuration A (avec OISD)\n\n")
    f.write("| Feature | Mean L=0 | Mean L=1 | Δ | Std L=0 | Std L=1 | Cohen's d |\n")
    f.write("|---|---|---|---|---|---|---|\n")
    for _, row in stats_A.iterrows():
        f.write(f"| {row['feature']} | {row['mean_L0']} | {row['mean_L1']} "
                f"| {row['delta']:+.4f} | {row['std_L0']} | {row['std_L1']} "
                f"| {row['cohen_d']} |\n")

    f.write("\n### Configuration B (sans OISD)\n\n")
    f.write("| Feature | Mean L=0 | Mean L=1 | Δ | Std L=0 | Std L=1 | Cohen's d |\n")
    f.write("|---|---|---|---|---|---|---|\n")
    for _, row in stats_B.iterrows():
        f.write(f"| {row['feature']} | {row['mean_L0']} | {row['mean_L1']} "
                f"| {row['delta']:+.4f} | {row['std_L0']} | {row['std_L1']} "
                f"| {row['cohen_d']} |\n")

    # Features focus
    f.write("\n## 3. Comparaison features focus\n\n")
    f.write("| Feature | Δ avec OISD | Cohen d A | Δ sans OISD | Cohen d B | "
            "Variation Δ | Variation % |\n")
    f.write("|---|---|---|---|---|---|---|\n")
    for _, row in focus_df.iterrows():
        f.write(f"| {row['feature']} | {row['delta_avec_OISD']:+.4f} | {row['cohen_d_A']} "
                f"| {row['delta_sans_OISD']:+.4f} | {row['cohen_d_B']} "
                f"| {row['variation_delta']:+.4f} | {row['variation_pct']:+.1f}% |\n")

    # Source stats pour features focus
    f.write("\n### Moyenne par source — features focus\n\n")
    for feat, s in source_stats.items():
        f.write(f"**{feat}**\n\n")
        f.write("| Source | Moyenne | Std |\n|---|---|---|\n")
        for src, srow in s.iterrows():
            f.write(f"| {src} | {srow['mean']} | {srow['std']} |\n")
        f.write("\n")

    # CV results
    f.write("## 4. Résultats Cross-Validation (5-fold)\n\n")
    f.write("| Métrique | Config A | Config B | Δ |\n|---|---|---|---|\n")
    metrics = [
        ('AUC-ROC', 'auc_mean', 'auc_std'),
        ('Balanced Accuracy', 'bal_acc_mean', 'bal_acc_std'),
        ('Recall L=0', 'rec0_mean', 'rec0_std'),
        ('Recall L=1', 'rec1_mean', 'rec1_std'),
        ('F1', 'f1_mean', 'f1_std'),
    ]
    for name, mean_k, std_k in metrics:
        va = f"{res_A[mean_k]} ± {res_A[std_k]}"
        vb = f"{res_B[mean_k]} ± {res_B[std_k]}"
        delta = round(res_B[mean_k] - res_A[mean_k], 4)
        f.write(f"| {name} | {va} | {vb} | {delta:+.4f} |\n")

    # SHAP
    f.write("\n## 5. SHAP\n\n")
    if shap_available:
        f.write("### Top 15 features — Config A\n\n")
        f.write("| Rank | Feature | SHAP mean |abs| |\n|---|---|---|\n")
        for i, (feat, val) in enumerate(shap_results["A"].head(15).items(), 1):
            f.write(f"| {i} | {feat} | {val:.4f} |\n")

        f.write("\n### Top 15 features — Config B\n\n")
        f.write("| Rank | Feature | SHAP mean |abs| |\n|---|---|---|\n")
        for i, (feat, val) in enumerate(shap_results["B"].head(15).items(), 1):
            f.write(f"| {i} | {feat} | {val:.4f} |\n")

        # Rang des features focus dans chaque config
        f.write("\n### Rang des features focus dans SHAP\n\n")
        f.write("| Feature | Rang A | SHAP A | Rang B | SHAP B |\n|---|---|---|---|---|\n")
        for feat in FOCUS_FEATURES:
            rank_a = list(shap_results["A"].index).index(feat) + 1 \
                     if feat in shap_results["A"].index else "N/A"
            rank_b = list(shap_results["B"].index).index(feat) + 1 \
                     if feat in shap_results["B"].index else "N/A"
            val_a  = shap_results["A"].get(feat, 0)
            val_b  = shap_results["B"].get(feat, 0)
            f.write(f"| {feat} | {rank_a} | {val_a:.4f} | {rank_b} | {val_b:.4f} |\n")
    else:
        f.write("SHAP non disponible (package non installé).\n")

    # Classification finale
    f.write("\n## 6. Classification des features\n\n")
    f.write("| Feature | Cohen d A | Cohen d B | Var % | Classification |\n")
    f.write("|---|---|---|---|---|\n")
    for _, row in classif_df.iterrows():
        f.write(f"| {row['feature']} | {row['cohen_d_A']} | {row['cohen_d_B']} "
                f"| {row['var_pct']:+.1f}% | {row['classification']} |\n")

    # Recommandation
    f.write("\n## 7. Recommandation finale\n\n")

    auc_delta = res_B['auc_mean'] - res_A['auc_mean']
    balacc_delta = res_B['bal_acc_mean'] - res_A['bal_acc_mean']

    f.write(f"**Delta AUC A→B** : {auc_delta:+.4f}  \n")
    f.write(f"**Delta Balanced Accuracy A→B** : {balacc_delta:+.4f}\n\n")

    if abs(auc_delta) < 0.03:
        f.write("Les performances CV sont **stables** après retrait d'OISD "
                "(ΔAUC < 0.03). Le modèle ne dépend pas structurellement d'OISD.\n\n")
    elif abs(auc_delta) < 0.07:
        f.write("Les performances CV montrent une **variation modérée** après retrait d'OISD. "
                "OISD contribue au signal mais n'en est pas la seule source.\n\n")
    else:
        f.write("Les performances CV montrent une **forte variation** après retrait d'OISD. "
                "Le modèle dépend significativement de la distribution OISD.\n\n")

    f.write("### Features retenues pour le training baseline Domain\n\n")
    retained = classif_df[classif_df['classification'].isin(
        ['RÉELLEMENT GÉNÉRALISABLE', 'PARTIELLEMENT SOURCE-DÉPENDANTE']
    )]['feature'].tolist()
    f.write("Ces features présentent un signal maintenu même sans OISD :\n\n")
    for feat in retained:
        row = classif_df[classif_df['feature'] == feat].iloc[0]
        f.write(f"- `{feat}` — {row['classification']} (Cohen d sans OISD = {row['cohen_d_B']})\n")

    f.write("\n### Features à surveiller\n\n")
    suspect = classif_df[classif_df['classification'] == 'FORTEMENT SOURCE-DÉPENDANTE']['feature'].tolist()
    if suspect:
        for feat in suspect:
            row = classif_df[classif_df['feature'] == feat].iloc[0]
            f.write(f"- `{feat}` — Cohen d chute de {row['cohen_d_A']} → {row['cohen_d_B']} "
                    f"({row['var_pct']:+.1f}%)\n")
    else:
        f.write("Aucune feature n'est classée comme fortement source-dépendante.\n")

    f.write("\n---\n\n")
    f.write("*Aucun training final lancé. Aucune donnée supprimée. "
            "dataset_domain_features.csv non modifié. ip_best_model_tuned.joblib non touché.*\n")

print(f"Rapport sauvegardé → {REPORT_PATH}")
print("\n✓ Test de sensibilité terminé")
