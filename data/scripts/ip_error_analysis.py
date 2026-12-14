"""
ip_error_analysis.py
====================
Analyse des erreurs du modèle IP — lecture seule.
Aucune modification du modèle, dataset, ou code.

Focus :
  - FP (1 410) : bénins prédits malveillants
  - FN (225)   : malveillants prédits bénins
"""

import sys, warnings
from pathlib import Path

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import confusion_matrix

FEAT_CSV   = ROOT / "data" / "processed" / "ip_ml_features.csv"
MODEL_PATH = ROOT / "data" / "models" / "ip_best_model_tuned.joblib"
FEATURES_A = ["ip_version","has_reverse_dns","reverse_dns_pattern",
              "asn_type","is_cloud_provider"]
THRESHOLD  = 0.50
SEP = "=" * 62

def pct(n, total): return f"{n:>6}  ({n/total*100:>5.1f}%)"
def cmp_table(fp_col, tn_col, title):
    vals = sorted(set(fp_col.unique()) | set(tn_col.unique()))
    print(f"\n    {'Valeur':<28}  {'FP':>10}  {'TN':>10}  {'Ratio FP/TN':>12}")
    print("    " + "-"*65)
    for v in vals:
        n_fp = (fp_col == v).sum()
        n_tn = (tn_col == v).sum()
        ratio = (n_fp/len(fp_col)) / (n_tn/len(tn_col) + 1e-9)
        print(f"    {str(v):<28}  {pct(n_fp,len(fp_col)):>10}  {pct(n_tn,len(tn_col)):>10}  {ratio:>12.2f}x")

print(SEP)
print("Analyse des erreurs — modèle IP (lecture seule)")
print(SEP)

# Chargement
obj      = joblib.load(MODEL_PATH)
pipeline = obj["pipeline"]

df = pd.read_csv(FEAT_CSV)
df["country"] = df["country"].fillna("UNKNOWN")
y  = df["label"].values
groups = df["group"].fillna(
    df["target"].apply(lambda ip: ".".join(ip.split(".")[:3]) + ".0/24")
).values

gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
train_idx, test_idx = next(gss.split(df[FEATURES_A], y, groups))

test_df  = df.iloc[test_idx].copy().reset_index(drop=True)
y_test   = y[test_idx]
X_test   = test_df[FEATURES_A]
y_proba  = pipeline.predict_proba(X_test)[:, 1]
y_pred   = (y_proba >= THRESHOLD).astype(int)

test_df["y_true"]  = y_test
test_df["y_pred"]  = y_pred
test_df["y_proba"] = y_proba

tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
print(f"\nHoldout : {len(test_df)} IPs  (label=0={( y_test==0).sum()}  label=1={(y_test==1).sum()})")
print(f"TN={tn}  FP={fp}  FN={fn}  TP={tp}  (seuil={THRESHOLD})")

# Segments
fp_df = test_df[(test_df["y_true"] == 0) & (test_df["y_pred"] == 1)]  # bénins FP
tn_df = test_df[(test_df["y_true"] == 0) & (test_df["y_pred"] == 0)]  # bénins TN
fn_df = test_df[(test_df["y_true"] == 1) & (test_df["y_pred"] == 0)]  # malv  FN
tp_df = test_df[(test_df["y_true"] == 1) & (test_df["y_pred"] == 1)]  # malv  TP

print(f"\nFP (bénins → prédit malveillant) : {len(fp_df)}  (taux FP = {len(fp_df)/(y_test==0).sum()*100:.1f}%)")
print(f"TN (bénins → prédit bénin)       : {len(tn_df)}")
print(f"FN (malv → prédit bénin)         : {len(fn_df)}  (taux FN = {len(fn_df)/(y_test==1).sum()*100:.1f}%)")
print(f"TP (malv → prédit malveillant)   : {len(tp_df)}")

# ─────────────────────────────────────────────────────────────────────────
print(f"\n{SEP}")
print("ANALYSE DES FAUX POSITIFS (FP = 1 410 bénins mal classés)")
print(SEP)

# has_reverse_dns
print("\n  [1] has_reverse_dns")
cmp_table(fp_df["has_reverse_dns"], tn_df["has_reverse_dns"], "has_reverse_dns")

# reverse_dns_pattern
print("\n  [2] reverse_dns_pattern")
cmp_table(fp_df["reverse_dns_pattern"], tn_df["reverse_dns_pattern"], "reverse_dns_pattern")

# asn_type
print("\n  [3] asn_type")
cmp_table(fp_df["asn_type"], tn_df["asn_type"], "asn_type")

# is_cloud_provider
print("\n  [4] is_cloud_provider")
cmp_table(fp_df["is_cloud_provider"], tn_df["is_cloud_provider"], "is_cloud_provider")

# country top 15
print("\n  [5] country (top 15 parmi les FP)")
fp_country = fp_df["country"].value_counts().head(15)
tn_country = tn_df["country"].value_counts()
print(f"\n    {'Pays':<12}  {'FP':>10}  {'TN':>10}  {'FP%':>8}  {'TN%':>8}")
print("    " + "-"*55)
for country, n_fp in fp_country.items():
    n_tn  = tn_country.get(country, 0)
    fp_pct = n_fp / len(fp_df) * 100
    tn_pct = n_tn / len(tn_df) * 100 if len(tn_df) > 0 else 0
    print(f"    {country:<12}  {n_fp:>6} ({fp_pct:>4.1f}%)  {n_tn:>6} ({tn_pct:>4.1f}%)")

# Combinaisons critiques
print("\n  [6] Combinaisons critiques (asn_type × has_reverse_dns)")
combo_fp = fp_df.groupby(["asn_type","has_reverse_dns"]).size().reset_index(name="n_fp")
combo_tn = tn_df.groupby(["asn_type","has_reverse_dns"]).size().reset_index(name="n_tn")
combo = combo_fp.merge(combo_tn, on=["asn_type","has_reverse_dns"], how="outer").fillna(0)
combo["n_fp"] = combo["n_fp"].astype(int)
combo["n_tn"] = combo["n_tn"].astype(int)
combo["fp_pct"] = combo["n_fp"] / len(fp_df) * 100
combo["tn_pct"] = combo["n_tn"] / len(tn_df) * 100
combo = combo.sort_values("n_fp", ascending=False)
print(f"\n    {'asn_type':<18}  {'rdns':>5}  {'FP':>8}  {'%FP':>6}  {'TN':>8}  {'%TN':>6}")
print("    " + "-"*58)
for _, row in combo.iterrows():
    print(f"    {row['asn_type']:<18}  {int(row['has_reverse_dns']):>5}  "
          f"{int(row['n_fp']):>8}  {row['fp_pct']:>5.1f}%  "
          f"{int(row['n_tn']):>8}  {row['tn_pct']:>5.1f}%")

# Score de probabilité des FP
print(f"\n  [7] Distribution probabilité prédite (y_proba) des FP")
bins = [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.01]
labels = ["0.50-0.55","0.55-0.60","0.60-0.65","0.65-0.70","0.70-0.75",
          "0.75-0.80","0.80-0.85","0.85-0.90","0.90-0.95","0.95-1.00"]
fp_binned = pd.cut(fp_df["y_proba"], bins=bins, labels=labels, right=False)
fp_bin_counts = fp_binned.value_counts().sort_index()
print(f"\n    {'Plage proba':<12}  {'N FP':>8}  {'%':>6}")
for lbl, cnt in fp_bin_counts.items():
    print(f"    {str(lbl):<12}  {cnt:>8}  {cnt/len(fp_df)*100:>5.1f}%")

# ─────────────────────────────────────────────────────────────────────────
print(f"\n{SEP}")
print("ANALYSE DES FAUX NÉGATIFS (FN = 225 malveillants non détectés)")
print(SEP)

print("\n  [1] reverse_dns_pattern")
cmp_table(fn_df["reverse_dns_pattern"], tp_df["reverse_dns_pattern"], "reverse_dns_pattern")

print("\n  [2] asn_type")
cmp_table(fn_df["asn_type"], tp_df["asn_type"], "asn_type")

print("\n  [3] is_cloud_provider")
cmp_table(fn_df["is_cloud_provider"], tp_df["is_cloud_provider"], "is_cloud_provider")

print(f"\n  [4] Distribution probabilité prédite (y_proba) des FN")
fn_binned = pd.cut(fn_df["y_proba"], bins=[0,0.1,0.2,0.3,0.4,0.5],
                   labels=["0-0.10","0.10-0.20","0.20-0.30","0.30-0.40","0.40-0.50"],
                   right=False)
fn_bin_counts = fn_binned.value_counts().sort_index()
print(f"\n    {'Plage proba':<12}  {'N FN':>8}  {'%':>6}")
for lbl, cnt in fn_bin_counts.items():
    print(f"    {str(lbl):<12}  {cnt:>8}  {cnt/len(fn_df)*100:>5.1f}%")

# ─────────────────────────────────────────────────────────────────────────
print(f"\n{SEP}")
print("SYNTHÈSE — GROUPES D'IP DIFFICILES")
print(SEP)

n_fp_unknown_no_rdns = len(fp_df[(fp_df["asn_type"]=="unknown") & (fp_df["has_reverse_dns"]==0)])
n_fp_unknown         = len(fp_df[fp_df["asn_type"]=="unknown"])
n_fp_no_rdns         = len(fp_df[fp_df["has_reverse_dns"]==0])
n_fp_cloud           = len(fp_df[fp_df["is_cloud_provider"]==1])
n_fp_isp             = len(fp_df[fp_df["asn_type"].isin(["isp_tier1","isp"])])

print(f"\n  Parmi les {len(fp_df)} FP :")
print(f"  asn_type=unknown                          : {pct(n_fp_unknown, len(fp_df))}")
print(f"  has_reverse_dns=0 (pas de PTR)            : {pct(n_fp_no_rdns, len(fp_df))}")
print(f"  unknown + pas de PTR (profil Feodo)       : {pct(n_fp_unknown_no_rdns, len(fp_df))}")
print(f"  cloud provider connu (is_cloud_provider=1): {pct(n_fp_cloud, len(fp_df))}")
print(f"  ISP tier1 ou ISP                          : {pct(n_fp_isp, len(fp_df))}")

n_fn_cloud_or_rdns = len(fn_df[(fn_df["is_cloud_provider"]==1) | (fn_df["reverse_dns_pattern"].isin(["cloud_aws","cloud_gcp","cloud_azure"]))])
print(f"\n  Parmi les {len(fn_df)} FN :")
print(f"  Cloud ou PTR cloud (profil bénin-like)    : {pct(n_fn_cloud_or_rdns, len(fn_df))}")
print(f"  asn_type=unknown                          : {pct(len(fn_df[fn_df['asn_type']=='unknown']), len(fn_df))}")

# ─────────────────────────────────────────────────────────────────────────
print(f"\n{SEP}")
print("RECOMMANDATION — ENRICHISSEMENT VERS 55/45")
print(SEP)

n_mal = (df["label"]==1).sum()
n_ben = (df["label"]==0).sum()
n_total = len(df)

target_ratio_45 = 0.45  # malveillants
n_mal_needed_45 = round(n_ben * target_ratio_45 / (1 - target_ratio_45)) - n_mal

print(f"""
  Dataset actuel      : {n_total} IPs  ({n_ben} bénins / {n_mal} malveillants)
  Distribution actuelle : {n_ben/n_total*100:.1f}% bénin / {n_mal/n_total*100:.1f}% malveillant

  Pour atteindre ~55/45 avec les bénins constants ({n_ben}) :
  → Nouvelles IPs malveillantes nécessaires : ~{n_mal_needed_45}
  → Total dataset : ~{n_total + n_mal_needed_45} IPs

  Diagnostic principal :
    {n_fp_unknown_no_rdns} FP ({n_fp_unknown_no_rdns/len(fp_df)*100:.1f}%) ont exactement le profil Feodo :
    asn_type=unknown + has_reverse_dns=0.
    Ces IP bénignes sont structurellement identiques aux C2 dans l'espace des features.
    → Le problème n'est PAS le ratio bénin/malveillant.
    → Le problème est que les features actuelles ne distinguent pas
      les "petits hébergeurs bénins inconnus" des "C2 Feodo sur hébergeur inconnu".

  Pertinence du passage à 55/45 :
    ✅ Ajouter ~{n_mal_needed_45} IP malveillantes permettrait d'équilibrer le dataset
       et de réduire le biais de classe (scale_pos_weight=2.0 actuellement).
    ⚠️ Cela n'améliorera PAS le recall bénin si les nouvelles IP malveillantes
       ont le même profil "unknown/no_rdns" que les FP.
    ✅ Cela pourrait améliorer le recall bénin SI les nouvelles IP malveillantes
       couvrent des profils ASN/PTR différents de Feodo (cloud, ISP tier1).

  Recommandation :
    1. Viser 55/45 est pertinent uniquement si les nouvelles IP malveillantes
       apportent de la diversité ASN (cloud_hosting, isp_tier1, edu).
    2. Sources recommandées :
       - Abuse.ch ThreatFox (C2 divers, pas que Feodo)
       - CISA KEV IPs connues
       - URLhaus IPs d'hébergement malveillant
       - Feodo Standard (moins agressif, profils ASN différents)
    3. Profils prioritaires à couvrir dans les nouvelles malveillantes :
       - asn_type=cloud_hosting (actuellement quasi-absent dans label=1)
       - reverse_dns_pattern=cloud_aws/gcp/azure (idem)
       - isp_tier1 malveillants (ISP détournés)
    4. Distribution cible recommandée : 60/40 plutôt que 55/45
       → {round(n_ben * 0.40 / 0.60) - n_mal} nouvelles IP malveillantes
       → Limite l'effet scale_pos_weight et ajoute plus de signal par classe.
    5. Si la diversité ne peut pas être garantie (uniquement Feodo), ne pas enrichir —
       le recall bénin ne s'améliorera pas et le FP count restera identique.
""")
