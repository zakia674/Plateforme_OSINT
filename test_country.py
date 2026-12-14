"""
Étape 2 — Test country seule (feature 4).
Vérification anti-biais spécifique sur les pays à haute pureté malveillante.
"""
import sys, warnings
sys.path.insert(0, '.')
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score, recall_score, balanced_accuracy_score, confusion_matrix
from xgboost import XGBClassifier

df = pd.read_csv('data/processed/ip_ml_features.csv')
# Imputer country NaN → 'UNKNOWN'
df['country'] = df['country'].fillna('UNKNOWN')

FEAT_BASE = ['ip_version', 'has_reverse_dns', 'is_cloud_provider',
             'reverse_dns_pattern', 'asn_type']
FEAT_NEW  = FEAT_BASE + ['country']
NUM_BASE  = ['ip_version', 'has_reverse_dns', 'is_cloud_provider']
CAT_BASE  = ['reverse_dns_pattern', 'asn_type']
CAT_NEW   = ['reverse_dns_pattern', 'asn_type', 'country']

y      = df['label'].values
groups = df['group'].values

gss = GroupShuffleSplit(1, test_size=0.2, random_state=42)
tr_idx, te_idx = next(gss.split(df[FEAT_BASE], y, groups))
y_tr = y[tr_idx]; g_tr = groups[tr_idx]
print(f"Split : train={len(tr_idx)}  holdout={len(te_idx)} (ISOLÉ)")

XGB_PARAMS = dict(
    n_estimators=200, max_depth=6, learning_rate=0.1,
    scale_pos_weight=2.0, random_state=42,
    eval_metric='logloss', verbosity=0, n_jobs=-1,
)
CV = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)

def make_pipeline(num_feats, cat_feats):
    prep = ColumnTransformer([
        ('num', FunctionTransformer(), num_feats),
        ('cat', Pipeline([
            ('imp', SimpleImputer(strategy='constant', fill_value='UNKNOWN')),
            ('ohe', OneHotEncoder(handle_unknown='ignore', sparse_output=False)),
        ]), cat_feats),
    ])
    return Pipeline([('prep', prep), ('clf', XGBClassifier(**XGB_PARAMS))])

def cv_metrics_with_oof(X_tr, y_tr, g_tr, num_feats, cat_feats):
    aucs, rec0s, rec1s, baccs = [], [], [], []
    oof_pred = np.zeros(len(y_tr))
    oof_prob = np.zeros(len(y_tr))
    for fold_tr, fold_val in CV.split(X_tr, y_tr, g_tr):
        p = make_pipeline(num_feats, cat_feats)
        p.fit(X_tr.iloc[fold_tr], y_tr[fold_tr])
        prob = p.predict_proba(X_tr.iloc[fold_val])[:, 1]
        pred = (prob >= 0.5).astype(int)
        oof_prob[fold_val] = prob
        oof_pred[fold_val] = pred
        aucs.append(roc_auc_score(y_tr[fold_val], prob))
        rec0s.append(recall_score(y_tr[fold_val], pred, pos_label=0))
        rec1s.append(recall_score(y_tr[fold_val], pred, pos_label=1))
        baccs.append(balanced_accuracy_score(y_tr[fold_val], pred))
    return {
        'AUC':    (np.mean(aucs),  np.std(aucs)),
        'Rec0':   (np.mean(rec0s), np.std(rec0s)),
        'Rec1':   (np.mean(rec1s), np.std(rec1s)),
        'BalAcc': (np.mean(baccs), np.std(baccs)),
    }, oof_pred, oof_prob

# ── Baseline ────────────────────────────────────────────────────────────────
print("=== BASELINE (5 features) — CV ===")
m_base, oof_pred_base, _ = cv_metrics_with_oof(
    df[FEAT_BASE].iloc[tr_idx], y_tr, g_tr, NUM_BASE, CAT_BASE
)
for k, (mean, std) in m_base.items():
    print(f"  {k:<8}: {mean:.4f} ± {std:.4f}")
print()

# ── Baseline + country ──────────────────────────────────────────────────────
print("=== BASELINE + country (6 features) — CV ===")
m_new, oof_pred_new, _ = cv_metrics_with_oof(
    df[FEAT_NEW].iloc[tr_idx], y_tr, g_tr, NUM_BASE, CAT_NEW
)
for k, (mean, std) in m_new.items():
    print(f"  {k:<8}: {mean:.4f} ± {std:.4f}")
print()

# ── Vérification AUC suspecte ────────────────────────────────────────────────
delta_auc = m_new['AUC'][0] - m_base['AUC'][0]
print("=== VÉRIFICATION LEAKAGE GLOBAL ===")
if delta_auc > 0.05:
    print(f"  ALERTE : AUC +{delta_auc:.4f} — analyser avant de continuer")
elif delta_auc > 0.02:
    print(f"  ATTENTION : AUC +{delta_auc:.4f} — gain élevé, analyse biais requise")
else:
    s = '+' if delta_auc >= 0 else ''
    print(f"  OK : gain AUC {s}{delta_auc:.4f} — plausible")
print()

# ── Analyse biais géographique ───────────────────────────────────────────────
print("=== ANALYSE BIAIS GÉOGRAPHIQUE (IP BÉNIGNES TRAIN) ===")
print("Pays à haute pureté malveillante dans le dataset complet : AE, TN, QA, VE, PK, BG")
print()

df_tr = df.iloc[tr_idx].copy()
df_tr['oof_pred_base'] = oof_pred_base
df_tr['oof_pred_new']  = oof_pred_new

# FP avant/après par pays — sur les IP bénignes uniquement
ben_tr = df_tr[df_tr['label'] == 0].copy()

total_fp_base = (ben_tr['oof_pred_base'] == 1).sum()
total_fp_new  = (ben_tr['oof_pred_new']  == 1).sum()
total_ben     = len(ben_tr)

print(f"Faux positifs globaux (bénignes prédites malveillantes) :")
print(f"  Baseline  : {total_fp_base}/{total_ben} ({total_fp_base/total_ben*100:.1f}%)")
print(f"  + country : {total_fp_new}/{total_ben} ({total_fp_new/total_ben*100:.1f}%)")
print(f"  Réduction : {total_fp_base - total_fp_new} FP ({(total_fp_base-total_fp_new)/total_ben*100:.1f} pp)")
print()

WATCHLIST = ['AE', 'TN', 'QA', 'VE', 'PK', 'BG', 'MX', 'AR', 'ZA']
print(f"{'Pays':<8} {'N bénignes':>12} {'FP base':>10} {'FP+ctry':>10} {'Delta':>8} {'% réduction':>14}")
print("-" * 66)

country_fp_reduction = {}
for c in sorted(ben_tr['country'].unique()):
    sub = ben_tr[ben_tr['country'] == c]
    n   = len(sub)
    if n < 5:
        continue
    fp_b = (sub['oof_pred_base'] == 1).sum()
    fp_n = (sub['oof_pred_new']  == 1).sum()
    country_fp_reduction[c] = {'n': n, 'fp_base': fp_b, 'fp_new': fp_n, 'delta': fp_b - fp_n}

# Sort by absolute reduction
for c, d in sorted(country_fp_reduction.items(), key=lambda x: -x[1]['delta']):
    n = d['n']; fpb = d['fp_base']; fpn = d['fp_new']; delta = d['delta']
    marker = " *** WATCHLIST" if c in WATCHLIST else ""
    pct_red = delta/total_fp_base*100 if total_fp_base > 0 else 0
    print(f"{c:<8} {n:>12} {fpb:>10} {fpn:>10} {delta:>8} {pct_red:>13.1f}%{marker}")

# Summary: what fraction of FP reduction comes from watchlist countries?
wl_reduction = sum(d['delta'] for c, d in country_fp_reduction.items() if c in WATCHLIST and d['delta'] > 0)
total_reduction = total_fp_base - total_fp_new
print()
print(f"Réduction FP totale     : {total_reduction}")
print(f"Réduction FP watchlist  : {wl_reduction} ({wl_reduction/max(total_reduction,1)*100:.1f}% de la réduction totale)")
if total_reduction > 0 and wl_reduction / total_reduction > 0.6:
    print("ALERTE BIAIS : > 60% de la réduction de FP provient des pays watchlist")
    print("Le gain vient d'un biais géographique du dataset, pas d'un vrai signal réseau")
else:
    print("OK : la réduction de FP est répartie sur l'ensemble des pays")

# ── Résumé comparatif ────────────────────────────────────────────────────────
print()
print("=== RÉSUMÉ COMPARATIF ===")
print(f"{'Métrique':<12} {'Baseline':>12} {'+ country':>12} {'Delta':>8}")
print("-" * 48)
for k in m_base:
    b = m_base[k][0]; n = m_new[k][0]; d = n - b
    s = '+' if d >= 0 else ''
    print(f"{k:<12} {b:>12.4f} {n:>12.4f} {s}{d:>7.4f}")
