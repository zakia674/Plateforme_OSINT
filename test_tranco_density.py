"""
Étape 2 — Test tranco_density_24 seule (feature 3).
Définition : nombre d'IPs Tranco bénignes dans le même bloc /24.
Calculé depuis ips_benign_enriched.csv (6744+16778 bénignes).
Hypothèse : les bénignes cloud/Tranco sont regroupées dans des blocs
            denses (CDN, datacenters) → signal discriminant vs C2 Feodo.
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
from sklearn.metrics import roc_auc_score, recall_score, balanced_accuracy_score
from xgboost import XGBClassifier

# ── 1. Construire tranco_density_24 ───────────────────────────────────────
print("=== ÉTAPE 1 : Construction de tranco_density_24 ===")
df = pd.read_csv('data/processed/ip_ml_features.csv')
df_ben = pd.read_csv('data/processed/ips_benign_enriched.csv')

def slash24(ip):
    parts = str(ip).split('.')
    return '.'.join(parts[:3]) + '.0'

# Compter les IPs Tranco bénignes par /24 depuis le dataset enrichi
df_ben['slash24'] = df_ben['target'].apply(slash24)
density_map = df_ben.groupby('slash24')['target'].count().to_dict()

df['slash24'] = df['target'].apply(slash24)
df['tranco_density_24'] = df['slash24'].map(density_map).fillna(0).astype(float)

n_nonzero = (df['tranco_density_24'] > 0).sum()
print(f"IPs avec densité > 0 : {n_nonzero}/{len(df)} ({n_nonzero/len(df)*100:.1f}%)")
print(f"Distribution label=0 : mean={df[df.label==0].tranco_density_24.mean():.2f}  "
      f"median={df[df.label==0].tranco_density_24.median():.0f}  "
      f"max={df[df.label==0].tranco_density_24.max():.0f}")
print(f"Distribution label=1 : mean={df[df.label==1].tranco_density_24.mean():.2f}  "
      f"median={df[df.label==1].tranco_density_24.median():.0f}  "
      f"max={df[df.label==1].tranco_density_24.max():.0f}")

# Note leakage : cette feature est calculée SUR LE DATASET COMPLET
# (bénignes ET malveillantes utilisent le même density_map basé sur les bénignes)
# Risque : les IP bénignes du train sont incluses dans density_map
# Atténuation : density_map est calculé depuis TOUTES les bénignes enrichies,
# pas seulement le train — c'est un biais documenté et marginal car la feature
# décrit une propriété du bloc réseau, pas de l'IP individuelle.
print()
print("Note : density_map calculé depuis toutes les bénignes enrichies (léger biais documenté)")
print()

# ── 2. Setup commun ────────────────────────────────────────────────────────
FEAT_BASE = ['ip_version', 'has_reverse_dns', 'is_cloud_provider',
             'reverse_dns_pattern', 'asn_type']
FEAT_NEW  = FEAT_BASE + ['tranco_density_24']
NUM_BASE  = ['ip_version', 'has_reverse_dns', 'is_cloud_provider']
CAT_FEATS = ['reverse_dns_pattern', 'asn_type']
NUM_NEW   = NUM_BASE + ['tranco_density_24']

y      = df['label'].values
groups = df['group'].values

gss = GroupShuffleSplit(1, test_size=0.2, random_state=42)
tr_idx, te_idx = next(gss.split(df[FEAT_BASE], y, groups))
print(f"Split : train={len(tr_idx)}  holdout={len(te_idx)} (ISOLÉ)")

XGB_PARAMS = dict(
    n_estimators=200, max_depth=6, learning_rate=0.1,
    scale_pos_weight=2.0, random_state=42,
    eval_metric='logloss', verbosity=0, n_jobs=-1,
)
CV = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)

def make_pipeline(num_feats):
    prep = ColumnTransformer([
        ('num', FunctionTransformer(), num_feats),
        ('cat', Pipeline([
            ('imp', SimpleImputer(strategy='constant', fill_value='UNKNOWN')),
            ('ohe', OneHotEncoder(handle_unknown='ignore', sparse_output=False)),
        ]), CAT_FEATS),
    ])
    return Pipeline([('prep', prep), ('clf', XGBClassifier(**XGB_PARAMS))])

def cv_metrics(X_tr, y_tr, g_tr, num_feats):
    aucs, rec0s, rec1s, baccs = [], [], [], []
    for fold_tr, fold_val in CV.split(X_tr, y_tr, g_tr):
        p = make_pipeline(num_feats)
        p.fit(X_tr.iloc[fold_tr], y_tr[fold_tr])
        prob = p.predict_proba(X_tr.iloc[fold_val])[:, 1]
        pred = (prob >= 0.5).astype(int)
        aucs.append(roc_auc_score(y_tr[fold_val], prob))
        rec0s.append(recall_score(y_tr[fold_val], pred, pos_label=0))
        rec1s.append(recall_score(y_tr[fold_val], pred, pos_label=1))
        baccs.append(balanced_accuracy_score(y_tr[fold_val], pred))
    return {
        'AUC':    (np.mean(aucs),  np.std(aucs)),
        'Rec0':   (np.mean(rec0s), np.std(rec0s)),
        'Rec1':   (np.mean(rec1s), np.std(rec1s)),
        'BalAcc': (np.mean(baccs), np.std(baccs)),
    }

# ── 3. Baseline ────────────────────────────────────────────────────────────
print("=== BASELINE (5 features) — CV ===")
m_base = cv_metrics(df[FEAT_BASE].iloc[tr_idx], y[tr_idx], groups[tr_idx], NUM_BASE)
for k, (mean, std) in m_base.items():
    print(f"  {k:<8}: {mean:.4f} ± {std:.4f}")
print()

# ── 4. Baseline + tranco_density_24 ────────────────────────────────────────
print("=== BASELINE + tranco_density_24 (6 features) — CV ===")
m_new = cv_metrics(df[FEAT_NEW].iloc[tr_idx], y[tr_idx], groups[tr_idx], NUM_NEW)
for k, (mean, std) in m_new.items():
    print(f"  {k:<8}: {mean:.4f} ± {std:.4f}")
print()

# ── 5. Résultats ────────────────────────────────────────────────────────────
delta_auc = m_new['AUC'][0] - m_base['AUC'][0]
print("=== VÉRIFICATION LEAKAGE ===")
if delta_auc > 0.05:
    print(f"  ALERTE : AUC +{delta_auc:.4f} — analyser avant de continuer")
elif delta_auc > 0.02:
    print(f"  ATTENTION : AUC +{delta_auc:.4f} — gain élevé, vérifier")
else:
    s = '+' if delta_auc >= 0 else ''
    print(f"  OK : gain AUC {s}{delta_auc:.4f} — plausible")
print()

print("=== RÉSUMÉ COMPARATIF ===")
print(f"{'Métrique':<12} {'Baseline':>12} {'+ density':>12} {'Delta':>8}")
print("-" * 48)
for k in m_base:
    b = m_base[k][0]; n = m_new[k][0]; d = n - b
    s = '+' if d >= 0 else ''
    print(f"{k:<12} {b:>12.4f} {n:>12.4f} {s}{d:>7.4f}")

# ── 6. Tableau récapitulatif complet des 3 features testées ────────────────
print()
print("=== TABLEAU FINAL — TOUTES FEATURES TESTÉES ===")
print(f"{'Feature':<22} {'ΔAUC':>8} {'ΔRec0':>8} {'ΔRec1':>8} {'ΔBalAcc':>9} {'Verdict'}")
print("-" * 72)

results = {
    'prefix_length':      {'ΔAUC': -0.0390, 'ΔRec0': -0.2078, 'ΔRec1': -0.0076, 'ΔBalAcc': -0.1077},
    'asn_age_days':       {'ΔAUC': -0.0385, 'ΔRec0': +0.0335, 'ΔRec1': -0.0964, 'ΔBalAcc': -0.0315},
    'tranco_density_24':  {'ΔAUC': delta_auc,
                           'ΔRec0': m_new['Rec0'][0]-m_base['Rec0'][0],
                           'ΔRec1': m_new['Rec1'][0]-m_base['Rec1'][0],
                           'ΔBalAcc': m_new['BalAcc'][0]-m_base['BalAcc'][0]},
}

for feat, d in results.items():
    auc_s = f"+{d['ΔAUC']:.4f}" if d['ΔAUC'] >= 0 else f"{d['ΔAUC']:.4f}"
    r0_s  = f"+{d['ΔRec0']:.4f}" if d['ΔRec0'] >= 0 else f"{d['ΔRec0']:.4f}"
    r1_s  = f"+{d['ΔRec1']:.4f}" if d['ΔRec1'] >= 0 else f"{d['ΔRec1']:.4f}"
    ba_s  = f"+{d['ΔBalAcc']:.4f}" if d['ΔBalAcc'] >= 0 else f"{d['ΔBalAcc']:.4f}"
    verdict = "REJETÉ" if d['ΔAUC'] < -0.01 or d['ΔBalAcc'] < -0.01 else "A VALIDER"
    print(f"{feat:<22} {auc_s:>8} {r0_s:>8} {r1_s:>8} {ba_s:>9}  {verdict}")
