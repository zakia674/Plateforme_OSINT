"""
balance_test.py
===============
Test controle : isoler l'effet du desequilibre de classe.

Trois configurations evaluees UNIQUEMENT via StratifiedGroupKFold(n=5) sur train.
Le holdout final n'est PAS consulte dans ce script.

Config 1 : dataset initial        (6744 benignes, 7607 malv, ratio=0.89)
Config 2 : dataset enrichi complet (23522 benignes, 7607 malv, ratio=3.09)
Config 3 : dataset enrichi reequilibre
              - sous-echantillonnage aleatoire des benignes
              - target ratio ~ 1:1 (7607 benignes sur 7607 malv)
              - random_state=42 fixe
              - sous-echantillonnage uniquement sur le TRAIN de chaque fold,
                applique APRES le split de groupe pour eviter tout leakage

Meme procedure pour les 3 :
  - GroupShuffleSplit(rs=42) pour creer train/test
  - StratifiedGroupKFold(n=5, shuffle=True, rs=42) sur train
  - XGBoost Config-A, scale_pos_weight=1 (neutre pour tester l'effet pur)
  - Metriques : AUC, F1_w, Recall_0, Recall_1, Balanced_Acc

Sortie : data/processed/ip_balance_test_report.md
"""

import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import (GroupShuffleSplit, StratifiedGroupKFold)
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (roc_auc_score, f1_score, recall_score,
                              balanced_accuracy_score)
from xgboost import XGBClassifier

ROOT    = Path(__file__).resolve().parent.parent.parent
IN_FEAT = ROOT / "data/processed/ip_ml_features.csv"
OUT_MD  = ROOT / "data/processed/ip_balance_test_report.md"

FEATURES_A = ["ip_version","has_reverse_dns","reverse_dns_pattern",
              "asn_type","is_cloud_provider"]
CAT_A = ["reverse_dns_pattern","asn_type"]
NUM_A = ["ip_version","has_reverse_dns","is_cloud_provider"]

# ── Chargement ─────────────────────────────────────────────────────────────
df_full = pd.read_csv(IN_FEAT)
df_full["country"] = df_full["country"].fillna("UNKNOWN")
N_full  = len(df_full)

# Separer initial vs enrichissement
# L'ordre de concatenation dans enrich_benign_ips.py : initial d'abord, puis nouveaux
N_initial = 14351
df_initial  = df_full.iloc[:N_initial].copy()
df_enriched = df_full.copy()   # 31129

print(f"Dataset initial   : {N_initial} ({(df_initial['label']==0).sum()} ben / {(df_initial['label']==1).sum()} malv)")
print(f"Dataset enrichi   : {N_full}  ({(df_enriched['label']==0).sum()} ben / {(df_enriched['label']==1).sum()} malv)")

def make_prep():
    return ColumnTransformer([
        ("num", "passthrough", NUM_A),
        ("cat", Pipeline([
            ("imp", SimpleImputer(strategy="constant", fill_value="UNKNOWN")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), CAT_A),
    ], remainder="drop")

def get_groups(df):
    return df["group"].fillna(
        df["target"].apply(lambda ip: ".".join(ip.split(".")[:3]) + ".0/24")
    ).values


def run_cv(df_dataset, label, undersample_ratio=None):
    """
    Evalue un dataset par CV groupee.
    undersample_ratio : si non None, sous-echantillonne les benignes dans chaque
                        fold de train pour atteindre ce ratio benin/malv.
                        Applique APRES le split de groupe.
    """
    y      = df_dataset["label"].values
    X      = df_dataset[FEATURES_A].copy()
    groups = get_groups(df_dataset)

    # Split holdout fixe (pour isoler le train — on ne lit pas les metriques test ici)
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, _ = next(gss.split(X, y, groups))

    X_tr = X.iloc[train_idx].copy()
    y_tr = y[train_idx]
    g_tr = groups[train_idx]

    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)

    fold_metrics = []
    for fold_i, (tr_i, val_i) in enumerate(sgkf.split(X_tr, y_tr, g_tr)):
        X_f_tr = X_tr.iloc[tr_i].copy()
        y_f_tr = y_tr[tr_i]
        X_f_val= X_tr.iloc[val_i].copy()
        y_f_val= y_tr[val_i]

        # Sous-echantillonnage dans le fold train uniquement
        if undersample_ratio is not None:
            n_malv = (y_f_tr == 1).sum()
            n_ben_target = min((y_f_tr == 0).sum(),
                               int(n_malv * undersample_ratio))
            idx_malv = np.where(y_f_tr == 1)[0]
            idx_ben  = np.where(y_f_tr == 0)[0]
            rng = np.random.default_rng(42)
            idx_ben_sampled = rng.choice(idx_ben, size=n_ben_target, replace=False)
            idx_keep = np.concatenate([idx_malv, idx_ben_sampled])
            idx_keep.sort()
            X_f_tr = X_f_tr.iloc[idx_keep]
            y_f_tr = y_f_tr[idx_keep]

        pipe = Pipeline([("prep", make_prep()),
                         ("clf", XGBClassifier(
                             n_estimators=200, max_depth=6, learning_rate=0.1,
                             scale_pos_weight=1.0, eval_metric="logloss",
                             n_jobs=-1, random_state=42, verbosity=0))])
        pipe.fit(X_f_tr, y_f_tr)
        proba = pipe.predict_proba(X_f_val)[:, 1]
        pred  = (proba >= 0.5).astype(int)

        fold_metrics.append({
            "auc" : roc_auc_score(y_f_val, proba),
            "f1"  : f1_score(y_f_val, pred, average="weighted", zero_division=0),
            "r0"  : recall_score(y_f_val, pred, pos_label=0, zero_division=0),
            "r1"  : recall_score(y_f_val, pred, pos_label=1, zero_division=0),
            "bacc": balanced_accuracy_score(y_f_val, pred),
        })

    m = pd.DataFrame(fold_metrics)
    result = {
        "config"   : label,
        "n_total"  : len(df_dataset),
        "n_ben"    : int((df_dataset["label"]==0).sum()),
        "n_malv"   : int((df_dataset["label"]==1).sum()),
        "ratio"    : round((df_dataset["label"]==0).sum() /
                           (df_dataset["label"]==1).sum(), 2),
        "AUC"      : round(m["auc"].mean(), 4),
        "AUC_std"  : round(m["auc"].std(), 4),
        "F1_w"     : round(m["f1"].mean(), 4),
        "Recall_0" : round(m["r0"].mean(), 4),
        "Recall_1" : round(m["r1"].mean(), 4),
        "Bacc"     : round(m["bacc"].mean(), 4),
    }
    print(f"  {label:<38} AUC={result['AUC']:.4f}±{result['AUC_std']:.4f}  "
          f"R0={result['Recall_0']:.4f}  R1={result['Recall_1']:.4f}  "
          f"Bacc={result['Bacc']:.4f}")
    return result


print("\n=== CV GROUPEE — 3 CONFIGURATIONS ===")

r1 = run_cv(df_initial,  "1. Initial (6744b/7607m, ratio=0.89)")
r2 = run_cv(df_enriched, "2. Enrichi complet (23522b/7607m, ratio=3.09)")
r3 = run_cv(df_enriched, "3. Enrichi reequilibre (sous-ech. 1:1 par fold)",
            undersample_ratio=1.0)

results = [r1, r2, r3]
res_df  = pd.DataFrame(results)

print("\n=== TABLEAU COMPARATIF ===")
print(res_df[["config","n_ben","n_malv","ratio",
              "AUC","AUC_std","F1_w","Recall_0","Recall_1","Bacc"]].to_string(index=False))

# ── Interpretation ─────────────────────────────────────────────────────────
delta_r0_rebal  = r3["Recall_0"] - r1["Recall_0"]
delta_r0_enrich = r2["Recall_0"] - r1["Recall_0"]
delta_bacc_rebal= r3["Bacc"]     - r1["Bacc"]

print(f"\n=== INTERPRETATION ===")
print(f"Delta Recall_0 (enrichi vs initial)      : {delta_r0_enrich:+.4f}")
print(f"Delta Recall_0 (reequil. vs initial)     : {delta_r0_rebal:+.4f}")
print(f"Delta Bacc     (reequil. vs initial)     : {delta_bacc_rebal:+.4f}")

if delta_r0_rebal > 0.10:
    conclusion = (
        "Le rééquilibrage améliore significativement le Recall bénin (+{:.3f}). "
        "=> Le problème principal était le DESEQUILIBRE de classe, "
        "pas uniquement les features disponibles. "
        "Recommandation : sous-échantillonner les bénignes lors de l'entraînement final."
        .format(delta_r0_rebal)
    )
elif abs(delta_r0_rebal) <= 0.05:
    conclusion = (
        "Le rééquilibrage n'améliore pas le Recall bénin ({:+.3f}). "
        "=> La dégradation vient principalement des FEATURES INSUFFISANTES : "
        "les IP bénignes inconnues (asn_type=unknown, no_rdns) sont structurellement "
        "indiscernables des C2 Feodo avec les features actuelles. "
        "Confirmer la limite structurelle."
        .format(delta_r0_rebal)
    )
else:
    conclusion = (
        "Le rééquilibrage apporte un gain modéré ({:+.3f}). "
        "=> Effet mixte : le déséquilibre contribue partiellement, "
        "mais les features insuffisantes restent le facteur limitant principal."
        .format(delta_r0_rebal)
    )

print(f"\nCONCLUSION : {conclusion}")

# ── Rapport ────────────────────────────────────────────────────────────────
lines = []
def h(lv, t): lines.append(f"\n{'#'*lv} {t}\n")
def para(t):  lines.append(t + "\n")
def tbl(d):   lines.append(d.to_markdown(index=False) + "\n")

h(1, "Test contrôlé — Effet du déséquilibre de classe")
para("Évaluation uniquement via CV groupée sur train. Le holdout n'est pas consulté.")

h(2, "Protocole")
para("""
- `GroupShuffleSplit(rs=42)` pour isoler train/test — holdout non lu.
- `StratifiedGroupKFold(n_splits=5, shuffle=True, rs=42)` sur train.
- XGBoost Config-A (sans country), `scale_pos_weight=1` pour les 3 configs.
- Rééquilibrage Config-3 : sous-échantillonnage aléatoire des bénignes
  **dans chaque fold de train** après split de groupe (aucun leakage).
- Seuil = 0.5 fixe pour les 3 (comparaison équitable).
""")

h(2, "Tableau comparatif")
display_df = res_df[["config","n_ben","n_malv","ratio",
                     "AUC","AUC_std","F1_w","Recall_0","Recall_1","Bacc"]].copy()
tbl(display_df)

h(2, "Deltas clés")
para(f"""
| Comparaison | ΔRecall_0 | ΔRecall_1 | ΔBacc |
|---|---|---|---|
| Enrichi vs Initial | {delta_r0_enrich:+.4f} | {r2['Recall_1']-r1['Recall_1']:+.4f} | {r2['Bacc']-r1['Bacc']:+.4f} |
| Rééquilibré vs Initial | {delta_r0_rebal:+.4f} | {r3['Recall_1']-r1['Recall_1']:+.4f} | {delta_bacc_rebal:+.4f} |
""")

h(2, "Conclusion")
para(conclusion)
para("""
---
**Rappel des règles respectées :**
- Aucune feature OSINT (VT, AbuseIPDB, OTX, Shodan) ajoutée au modèle.
- Aucun enrichissement BGP/prefix.
- Holdout `random_state=42` non consulté dans ce test.
- Les trois configurations sont comparées avec les mêmes règles méthodologiques.
""")

with open(OUT_MD, "w", encoding="utf-8") as f:
    f.write("\n".join(lines))

print(f"\nRapport : {OUT_MD}")
print("Holdout non consulte. ip_ml_features.csv non modifie.")
