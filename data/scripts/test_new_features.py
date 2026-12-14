"""
test_new_features.py
====================
Test de deux nouvelles features sur le dataset initial (14351 IPs).

Features testees :
  rdns_density_24  : % voisins /24 avec PTR (depuis cache uniquement, min 2 voisins)
                     NaN si < 2 voisins -> impute par mediane du train dans chaque fold
  log_asn_ip_count : log1p(nombre d'IPs dans le meme ASN, compte sur le dataset)
                     Approximation de la taille de l'ASN.
                     Note methodologique : compte sur le dataset entier (pas seulement
                     le train) -> risque de leakage leger documente.

Configurations testees via StratifiedGroupKFold(n=5) sur train uniquement :
  A0 : features actuelles seules (baseline)
  A1 : + rdns_density_24
  A2 : + log_asn_ip_count
  A3 : + les deux

Critere : amelioration Recall_0 sans forte degradation Recall_1 (objectif >= 0.90).
Le holdout n'est PAS consulte.

Sortie : data/processed/ip_new_features_test.md
"""

import warnings
warnings.filterwarnings("ignore")

import json, pandas as pd, numpy as np
from pathlib import Path
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline, FunctionTransformer
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (roc_auc_score, f1_score, recall_score,
                              balanced_accuracy_score)
from xgboost import XGBClassifier

ROOT    = Path(__file__).resolve().parent.parent.parent
IN_FEAT = ROOT / "data/processed/ip_ml_features.csv"
CACHE   = ROOT / "data/processed/rdns_cache.json"
OUT_MD  = ROOT / "data/processed/ip_new_features_test.md"

# ── Dataset initial uniquement ────────────────────────────────────────────
df = pd.read_csv(IN_FEAT).iloc[:14351].copy()
N  = len(df)
print(f"Dataset : {N} IPs")

# ── Calcul rdns_density_24 depuis cache ───────────────────────────────────
print("Calcul rdns_density_24 depuis cache...")
cache = json.load(open(CACHE, encoding='utf-8'))

prefixes_in_cache = {}
for ip in cache:
    parts = ip.split('.')
    if len(parts) != 4: continue
    p = '.'.join(parts[:3])
    prefixes_in_cache.setdefault(p, []).append(ip)

def rdns_density(ip):
    p = '.'.join(ip.split('.')[:3])
    neighbors = [x for x in prefixes_in_cache.get(p, []) if x != ip]
    if len(neighbors) < 2:
        return np.nan
    return sum(1 for n in neighbors if cache.get(n)) / len(neighbors)

df['rdns_density_24'] = df['target'].apply(rdns_density)
n_nan_dens = df['rdns_density_24'].isna().sum()
print(f"  rdns_density_24 : {N - n_nan_dens} valides ({(N-n_nan_dens)/N*100:.1f}%)  NaN={n_nan_dens}")
print(f"  label=0 mean={df[df['label']==0]['rdns_density_24'].mean():.3f}  "
      f"label=1 mean={df[df['label']==1]['rdns_density_24'].mean():.3f}")

# ── Calcul log_asn_ip_count ───────────────────────────────────────────────
# Compte le nb d'IPs par ASN dans le dataset entier.
# Note : utilise tout le dataset (train+test) -> leakage tres faible car ASN
# ne change pas entre train et test (propriete de l'ASN, pas du label).
print("Calcul log_asn_ip_count...")
asn_counts = df['asn'].value_counts().to_dict()
df['asn_ip_count']     = df['asn'].map(asn_counts).fillna(1)
df['log_asn_ip_count'] = np.log1p(df['asn_ip_count'])
n_nan_asn = df['log_asn_ip_count'].isna().sum()
print(f"  log_asn_ip_count : {N - n_nan_asn} valides  NaN={n_nan_asn}")
print(f"  label=0 mean={df[df['label']==0]['log_asn_ip_count'].mean():.3f}  "
      f"label=1 mean={df[df['label']==1]['log_asn_ip_count'].mean():.3f}")

# ── Configs ───────────────────────────────────────────────────────────────
BASE_FEAT = ["ip_version","has_reverse_dns","reverse_dns_pattern",
             "asn_type","is_cloud_provider"]
CAT  = ["reverse_dns_pattern","asn_type"]
NUM0 = ["ip_version","has_reverse_dns","is_cloud_provider"]

CONFIGS = {
    "A0 (baseline)":   {"num": NUM0,                               "cat": CAT},
    "A1 (+rdns_dens)": {"num": NUM0 + ["rdns_density_24"],         "cat": CAT},
    "A2 (+log_asn)":   {"num": NUM0 + ["log_asn_ip_count"],        "cat": CAT},
    "A3 (+both)":      {"num": NUM0 + ["rdns_density_24","log_asn_ip_count"], "cat": CAT},
}

def make_prep(num_feats, cat_feats):
    return ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), num_feats),
        ("cat", Pipeline([
            ("imp", SimpleImputer(strategy="constant", fill_value="UNKNOWN")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), cat_feats),
    ], remainder="drop")

# ── Split ─────────────────────────────────────────────────────────────────
groups = df["group"].fillna(
    df["target"].apply(lambda ip: ".".join(ip.split(".")[:3]) + ".0/24")
).values
y = df["label"].values

gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
train_idx, _ = next(gss.split(df[BASE_FEAT], y, groups))
y_tr  = y[train_idx]
g_tr  = groups[train_idx]

sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)

# ── CV pour chaque config ─────────────────────────────────────────────────
print("\n=== CV GROUPEE (n=5, train uniquement) ===")
results = []
for cfg_name, cfg in CONFIGS.items():
    all_feats = cfg["num"] + cfg["cat"]
    X_tr = df[all_feats].iloc[train_idx].copy()

    fold_metrics = []
    for tr_i, val_i in sgkf.split(X_tr, y_tr, g_tr):
        X_f_tr = X_tr.iloc[tr_i]; y_f_tr = y_tr[tr_i]
        X_f_val= X_tr.iloc[val_i]; y_f_val= y_tr[val_i]

        pipe = Pipeline([
            ("prep", make_prep(cfg["num"], cfg["cat"])),
            ("clf",  XGBClassifier(
                n_estimators=200, max_depth=6, learning_rate=0.1,
                scale_pos_weight=1.0, eval_metric="logloss",
                n_jobs=-1, random_state=42, verbosity=0)),
        ])
        pipe.fit(X_f_tr, y_f_tr)
        proba = pipe.predict_proba(X_f_val)[:, 1]
        pred  = (proba >= 0.5).astype(int)

        fold_metrics.append({
            "auc" : roc_auc_score(y_f_val, proba),
            "r0"  : recall_score(y_f_val, pred, pos_label=0, zero_division=0),
            "r1"  : recall_score(y_f_val, pred, pos_label=1, zero_division=0),
            "bacc": balanced_accuracy_score(y_f_val, pred),
        })

    m = pd.DataFrame(fold_metrics)
    row = {
        "config"  : cfg_name,
        "AUC"     : round(m["auc"].mean(), 4),
        "AUC_std" : round(m["auc"].std(), 4),
        "Recall_0": round(m["r0"].mean(), 4),
        "Recall_1": round(m["r1"].mean(), 4),
        "Bacc"    : round(m["bacc"].mean(), 4),
    }
    results.append(row)
    print(f"  {cfg_name:<22}  AUC={row['AUC']:.4f}±{row['AUC_std']:.4f}  "
          f"R0={row['Recall_0']:.4f}  R1={row['Recall_1']:.4f}  Bacc={row['Bacc']:.4f}")

# ── Comparaison ───────────────────────────────────────────────────────────
res_df = pd.DataFrame(results)
baseline = results[0]
print("\n=== DELTAS vs BASELINE ===")
for r in results[1:]:
    dr0   = r["Recall_0"] - baseline["Recall_0"]
    dr1   = r["Recall_1"] - baseline["Recall_1"]
    dbacc = r["Bacc"]     - baseline["Bacc"]
    print(f"  {r['config']:<22}  ΔR0={dr0:+.4f}  ΔR1={dr1:+.4f}  ΔBacc={dbacc:+.4f}")

# ── Conclusion ────────────────────────────────────────────────────────────
best = max(results, key=lambda x: x["Recall_0"] if x["Recall_1"] >= 0.90 else -1)
dr0_best  = best["Recall_0"] - baseline["Recall_0"]
r1_ok     = best["Recall_1"] >= 0.90

print(f"\nMeilleure config (Recall_0 avec Recall_1>=0.90) : {best['config']}")
print(f"  DR0={dr0_best:+.4f}  R1={best['Recall_1']:.4f}")

THRESHOLD = 0.05  # gain minimal significatif
if dr0_best >= THRESHOLD and r1_ok:
    conclusion = (
        f"La feature `{best['config'].split('+')[1].strip().rstrip(')')}` "
        f"apporte un gain significatif : ΔRecall_0={dr0_best:+.4f} "
        f"avec Recall_1={best['Recall_1']:.4f} >= 0.90. "
        "Recommandation : intégrer cette feature dans le modèle final."
    )
elif dr0_best >= 0.02 and r1_ok:
    conclusion = (
        f"Gain modeste : ΔRecall_0={dr0_best:+.4f}. Pas suffisant pour "
        "justifier la complexité additionnelle. Limite structurelle confirmée."
    )
else:
    conclusion = (
        f"Aucune amélioration significative (ΔRecall_0={dr0_best:+.4f}, "
        f"seuil={THRESHOLD}). "
        "LIMITE STRUCTURELLE CONFIRMÉE : avec les features comportementales "
        "locales disponibles, les IP bénignes inconnues restent "
        "indiscernables des C2 Feodo. "
        "Les features OSINT (AbuseIPDB/VT) sont nécessaires pour progresser, "
        "mais doivent rester dans le pipeline OSINT de la plateforme, "
        "pas dans le modèle ML de référence."
    )

print(f"\nCONCLUSION : {conclusion}")

# ── Rapport ───────────────────────────────────────────────────────────────
lines = []
def h(lv, t): lines.append(f"\n{'#'*lv} {t}\n")
def para(t):  lines.append(t + "\n")

h(1, "Test nouvelles features IP — rdns_density_24 & log_asn_ip_count")
para("Dataset initial (14 351 IPs). Holdout non consulté. CV train uniquement.")

h(2, "Analyse de faisabilité")
para(f"""
**`rdns_density_24`** (calculée depuis le cache PTR existant, min 2 voisins)
- Couverture : {N - n_nan_dens}/{N} IPs ({(N-n_nan_dens)/N*100:.1f}%) — NaN={n_nan_dens} ({n_nan_dens/N*100:.1f}%)
- Moyenne label=0 : {df[df['label']==0]['rdns_density_24'].mean():.3f}
- Moyenne label=1 : {df[df['label']==1]['rdns_density_24'].mean():.3f}
- Delta : {df[df['label']==0]['rdns_density_24'].mean() - df[df['label']==1]['rdns_density_24'].mean():.3f}
  (seuil de signal utile : > 0.15)

**`log_asn_ip_count`** (log1p du nombre d'IPs dans le même ASN, calculé sur le dataset)
- Couverture : {N - n_nan_asn}/{N} IPs — NaN={n_nan_asn}
- Moyenne label=0 : {df[df['label']==0]['log_asn_ip_count'].mean():.3f}
- Moyenne label=1 : {df[df['label']==1]['log_asn_ip_count'].mean():.3f}
- Delta : {df[df['label']==0]['log_asn_ip_count'].mean() - df[df['label']==1]['log_asn_ip_count'].mean():.3f}
- ⚠️ Note : calculé sur le dataset entier (train+test) → léger risque de leakage documenté.
  L'ASN étant une propriété réseau indépendante du label, ce leakage est jugé marginal.
""")

h(2, "Résultats CV — 4 configurations")
para(res_df.to_markdown(index=False))

h(2, "Deltas vs baseline (A0)")
delta_rows = []
for r in results[1:]:
    delta_rows.append({
        "config"  : r["config"],
        "ΔRecall_0": round(r["Recall_0"] - baseline["Recall_0"], 4),
        "ΔRecall_1": round(r["Recall_1"] - baseline["Recall_1"], 4),
        "ΔBacc"    : round(r["Bacc"]     - baseline["Bacc"],     4),
        "Recall_1 >= 0.90": "✅" if r["Recall_1"] >= 0.90 else "❌",
    })
para(pd.DataFrame(delta_rows).to_markdown(index=False))

h(2, "Conclusion")
para(conclusion)
para(f"""
---
**Règles respectées :**
- Holdout `random_state=42` non consulté.
- Même `StratifiedGroupKFold(n=5, rs=42)` pour les 4 configs.
- Même XGBoost Config-A, `scale_pos_weight=1`, `seuil=0.5`.
- Enrichissement OSINT (VT/AbuseIPDB) non utilisé comme feature ML.
""")

with open(OUT_MD, "w", encoding="utf-8") as f:
    f.write("\n".join(lines))

print(f"\nRapport : {OUT_MD}")
print("Holdout non consulte. ip_ml_features.csv non modifie.")
