"""
Analyse complète de représentativité et qualité du dataset avant entraînement ML.
"""
import pandas as pd
import numpy as np
import os

CURRENT = "data/datasets/dataset_osint.csv"
RAW     = "data/datasets/dataset_osint_raw.csv"

FEATURES_ML = [
    "vt_malicious", "vt_suspicious",
    "abuse_score", "abuse_reports",
    "ports_open", "vulnerabilities",
    "domain_age_days", "recently_created",
    "country", "isp",
    "vulnerability_count", "critical_vulnerability_count",
    "high_vulnerability_count", "max_cvss", "average_cvss",
    "kev_count", "has_known_exploited_vulnerability",
]

FEATURES_INTERDITES = [
    "source", "target_type", "malware_family", "threat_type",
    "confidence_level", "tags", "first_seen",
]

def sep(t="", w=70):
    if t:
        print(f"\n{'='*w}\n  {t}\n{'='*w}")
    else:
        print("-"*w)

# ---------------------------------------------------------------------------
df = pd.read_csv(CURRENT, dtype=str, low_memory=False)
df["label"] = pd.to_numeric(df["label"], errors="coerce")
print(f"Fichier chargé : {CURRENT}  ({len(df)} lignes)")

# ---------------------------------------------------------------------------
sep("1. DISTRIBUTION GLOBALE")
# ---------------------------------------------------------------------------

n_total = len(df)
n_mal   = int((df["label"] == 1).sum())
n_ben   = int((df["label"] == 0).sum())
n_nan   = int(df["label"].isna().sum())

print(f"\n  Total cibles uniques : {n_total}")
print(f"  label=1 (malveillant): {n_mal}  ({n_mal/n_total*100:.1f}%)")
print(f"  label=0 (bénin)      : {n_ben}  ({n_ben/n_total*100:.1f}%)")
if n_nan:
    print(f"  label=NaN (invalide) : {n_nan}")
print(f"  Ratio malic/bénin    : {n_mal/max(n_ben,1):.2f}x")

# ---------------------------------------------------------------------------
sep("2. DISTRIBUTION PAR TARGET_TYPE")
# ---------------------------------------------------------------------------

pivot = df.groupby(["target_type", "label"]).size().unstack(fill_value=0)
pivot.columns = [f"label={int(c)}" for c in pivot.columns]
pivot.insert(0, "total", pivot.sum(axis=1))
pivot["% malic"] = (pivot.get("label=1", 0) / pivot["total"] * 100).round(1)

print()
print(f"  {'target_type':<10} {'total':>7} {'label=0':>8} {'label=1':>8} {'% malic':>8}")
print(f"  {'-'*10} {'-'*7} {'-'*8} {'-'*8} {'-'*8}")
for tt, row in pivot.iterrows():
    print(f"  {tt:<10} {int(row['total']):>7} "
          f"{int(row.get('label=0', 0)):>8} "
          f"{int(row.get('label=1', 0)):>8} "
          f"{row['% malic']:>7.1f}%")

sum_by_type = pivot["total"].sum()
print(f"\n  Somme par type       : {int(sum_by_type)}")
print(f"  Total réel           : {n_total}")
diff = n_total - int(sum_by_type)
print(f"  Écart                : {diff}")

# ---------------------------------------------------------------------------
sep("3. LIGNES NON COMPTÉES DANS LA RÉPARTITION PAR TYPE")
# ---------------------------------------------------------------------------

valid_types = ["domain", "ip", "url"]
mask_missing = ~df["target_type"].isin(valid_types)
df_missing = df[mask_missing]

print(f"\n  Lignes avec target_type hors domain/ip/url : {len(df_missing)}")
if len(df_missing) > 0:
    print()
    print(f"  {'target_type':<15} {'label':>6} {'source':<20} {'target'}")
    print(f"  {'-'*14} {'-'*6} {'-'*19} {'-'*40}")
    for _, r in df_missing.iterrows():
        tgt = str(r.get("target", ""))[:50]
        print(f"  {str(r.get('target_type','')):<15} "
              f"{str(r.get('label',''))[:6]:>6} "
              f"{str(r.get('source','')):<20} "
              f"{tgt}")
else:
    print("  Aucune ligne hors domain/ip/url.")
    # Chercher l'écart autrement : NaN dans target_type ?
    nan_tt = df["target_type"].isna().sum()
    print(f"  target_type NaN      : {nan_tt}")
    if nan_tt:
        print("  => Ces lignes ont target_type=NaN → exclues du groupby")

# Vérifier aussi les labels non 0/1
print()
label_vals = df["label"].value_counts(dropna=False)
print("  Valeurs uniques de label :")
for val, cnt in label_vals.items():
    print(f"    {str(val):<8} : {cnt}")

# ---------------------------------------------------------------------------
sep("4. DISTRIBUTION PAR SOURCE")
# ---------------------------------------------------------------------------

src_pivot = df.groupby(["source", "label"]).size().unstack(fill_value=0)
src_pivot.columns = [f"label={int(c)}" for c in src_pivot.columns]
src_pivot.insert(0, "total", src_pivot.sum(axis=1))

# target_type distribution par source
src_tt = df.groupby(["source", "target_type"]).size().unstack(fill_value=0)

print()
print(f"  {'source':<15} {'total':>7} {'label=0':>8} {'label=1':>8}  types")
print(f"  {'-'*14} {'-'*7} {'-'*8} {'-'*8}  {'-'*30}")
for src, row in src_pivot.iterrows():
    types_str = "  ".join(
        f"{tt}={int(src_tt.loc[src, tt])}"
        for tt in src_tt.columns
        if src in src_tt.index and src_tt.loc[src, tt] > 0
    )
    l0 = int(row.get("label=0", 0))
    l1 = int(row.get("label=1", 0))
    total = int(row["total"])
    pct_mono = max(l0, l1) / total * 100
    flag = "  ← MONO-LABEL" if pct_mono >= 95 else ""
    print(f"  {src:<15} {total:>7} {l0:>8} {l1:>8}  {types_str}{flag}")

# ---------------------------------------------------------------------------
sep("5. VALEURS MANQUANTES PAR FEATURE")
# ---------------------------------------------------------------------------

print()
print(f"  {'Feature':<45} {'None%':>7}  Remarque")
print(f"  {'-'*44} {'-'*7}  {'-'*25}")

NOT_APPLICABLE = {
    "ip":     {"domain_age_days", "recently_created", "registrar"},
    "domain": {"ports_open", "vulnerabilities", "abuse_score", "abuse_reports",
               "vulnerability_count", "critical_vulnerability_count",
               "high_vulnerability_count", "max_cvss", "average_cvss",
               "kev_count", "has_known_exploited_vulnerability"},
    "url":    {"ports_open", "vulnerabilities", "abuse_score", "abuse_reports",
               "domain_age_days", "recently_created", "registrar",
               "vulnerability_count", "critical_vulnerability_count",
               "high_vulnerability_count", "max_cvss", "average_cvss",
               "kev_count", "has_known_exploited_vulnerability",
               "country", "isp"},
}

for feat in FEATURES_ML:
    if feat not in df.columns:
        print(f"  {feat:<45} {'N/A':>7}  colonne absente")
        continue
    pct = df[feat].isna().sum() / n_total * 100
    # Vérifier si structurellement N/A pour certains types
    na_for = [tt for tt, nas in NOT_APPLICABLE.items() if feat in nas]
    note = f"N/A pour {'/'.join(na_for)}" if na_for else ""
    flag = "  !" if pct >= 80 and not na_for else ""
    print(f"  {feat:<45} {pct:>6.1f}%  {note}{flag}")

# ---------------------------------------------------------------------------
sep("6. VALEURS MANQUANTES PAR TARGET_TYPE")
# ---------------------------------------------------------------------------

for tt in ["domain", "ip", "url"]:
    sub = df[df["target_type"] == tt]
    na_set = NOT_APPLICABLE.get(tt, set())
    print(f"\n  target_type={tt}  (n={len(sub)})")
    for feat in FEATURES_ML:
        if feat not in df.columns or feat in na_set:
            continue
        pct = sub[feat].isna().sum() / len(sub) * 100
        if pct > 0:
            flag = "  !" if pct >= 80 else ""
            print(f"    {feat:<43} {pct:>6.1f}%{flag}")

# ---------------------------------------------------------------------------
sep("7. VALEURS MANQUANTES PAR LABEL")
# ---------------------------------------------------------------------------

for lbl in [0, 1]:
    sub = df[df["label"] == lbl]
    print(f"\n  label={lbl}  (n={len(sub)})")
    for feat in FEATURES_ML:
        if feat not in df.columns:
            continue
        pct = sub[feat].isna().sum() / len(sub) * 100
        if pct > 0:
            print(f"    {feat:<43} {pct:>6.1f}%")

# ---------------------------------------------------------------------------
sep("8. FEATURES INTERDITES — VÉRIFICATION LEAKAGE")
# ---------------------------------------------------------------------------

print()
print("  Features interdites du modèle (vérification présence/leakage) :")
for feat in FEATURES_INTERDITES:
    if feat not in df.columns:
        print(f"  {feat:<25}  ABSENTE du dataset")
        continue
    pct_null = df[feat].isna().sum() / n_total * 100
    # Corrélation avec label
    n_lbl0_notnull = df[(df["label"] == 0) & df[feat].notna()].shape[0]
    n_lbl1_notnull = df[(df["label"] == 1) & df[feat].notna()].shape[0]
    pct0 = n_lbl0_notnull / max(n_ben, 1) * 100
    pct1 = n_lbl1_notnull / max(n_mal, 1) * 100
    flag = "  ← LEAKAGE" if pct1 >= 50 and pct0 < 5 else ""
    print(f"  {feat:<25}  null={pct_null:.1f}%  "
          f"rempli label=0:{pct0:.1f}%  rempli label=1:{pct1:.1f}%{flag}")

# ---------------------------------------------------------------------------
sep("9. BIAIS DES FEATURES ML AUTORISÉES")
# ---------------------------------------------------------------------------

print()
print("  Corrélation feature → label (médianes par label) :")
num_feats = [f for f in FEATURES_ML if f in df.columns
             and f not in {"ports_open", "vulnerabilities", "recently_created",
                           "has_known_exploited_vulnerability", "country", "isp"}]

for feat in num_feats:
    col = pd.to_numeric(df[feat], errors="coerce")
    m0 = col[df["label"] == 0].median()
    m1 = col[df["label"] == 1].median()
    avail0 = col[df["label"] == 0].notna().sum()
    avail1 = col[df["label"] == 1].notna().sum()
    if pd.isna(m0) and pd.isna(m1):
        continue
    diff_flag = ""
    if not pd.isna(m0) and not pd.isna(m1) and m0 != m1:
        ratio = abs(m1 - m0) / (abs(m0) + 1e-6)
        if ratio > 2:
            diff_flag = "  ← signal fort"
    print(f"  {feat:<35}  médiane lbl=0:{str(round(m0,1)):<8}  "
          f"médiane lbl=1:{str(round(m1,1)):<8}  "
          f"(n0={avail0}, n1={avail1}){diff_flag}")

# ---------------------------------------------------------------------------
sep("10. DOUBLONS ET COLLISIONS")
# ---------------------------------------------------------------------------

dupes_exact = df.duplicated().sum()
dupes_key   = df.duplicated(subset=["target_type", "target"]).sum()
print(f"\n  Doublons exacts              : {dupes_exact}")
print(f"  Doublons (target_type,target): {dupes_key}")

# Cibles présentes avec plusieurs sources
multi_src = (
    df.groupby(["target_type", "target"])["source"]
    .nunique()
    .reset_index()
    .rename(columns={"source": "n_sources"})
)
multi_src = multi_src[multi_src["n_sources"] > 1]
print(f"  Cibles avec plusieurs sources: {len(multi_src)}")
if len(multi_src) > 0:
    for _, r in multi_src.head(10).iterrows():
        srcs = df[(df["target_type"] == r["target_type"]) &
                  (df["target"] == r["target"])]["source"].tolist()
        print(f"    [{r['target_type']}] {r['target'][:50]}  sources={srcs}")

# Collisions de labels
label_conflict = (
    df.groupby(["target_type", "target"])["label"]
    .nunique()
    .reset_index()
    .rename(columns={"label": "n_labels"})
)
label_conflict = label_conflict[label_conflict["n_labels"] > 1]
print(f"  Collisions de labels         : {len(label_conflict)}")
if len(label_conflict) > 0:
    for _, r in label_conflict.iterrows():
        rows = df[(df["target_type"] == r["target_type"]) &
                  (df["target"] == r["target"])][["label","source"]]
        print(f"    [{r['target_type']}] {r['target'][:50]}")
        print(f"      {rows.to_string(index=False)}")

# ---------------------------------------------------------------------------
sep("11. CONCLUSION ET RECOMMANDATIONS")
# ---------------------------------------------------------------------------

print(f"""
  DISTRIBUTION ACTUELLE
  ---------------------
  Total        : {n_total}
  label=1      : {n_mal} ({n_mal/n_total*100:.1f}%)
  label=0      : {n_ben} ({n_ben/n_total*100:.1f}%)

  Par target_type :""")
for tt, row in pivot.iterrows():
    print(f"    {tt:<10}  total={int(row['total']):<5}  "
          f"lbl0={int(row.get('label=0',0)):<5}  "
          f"lbl1={int(row.get('label=1',0)):<5}  "
          f"% malic={row['% malic']:.1f}%")

print("""
  REPRÉSENTATIVITÉ
  ----------------""")

# URL bénignes
n_url_ben = int(df[(df["target_type"]=="url") & (df["label"]==0)].shape[0])
n_url_mal = int(df[(df["target_type"]=="url") & (df["label"]==1)].shape[0])
n_ip_ben  = int(df[(df["target_type"]=="ip")  & (df["label"]==0)].shape[0])
n_ip_mal  = int(df[(df["target_type"]=="ip")  & (df["label"]==1)].shape[0])
n_dom_ben = int(df[(df["target_type"]=="domain") & (df["label"]==0)].shape[0])
n_dom_mal = int(df[(df["target_type"]=="domain") & (df["label"]==1)].shape[0])

issues = []
if n_url_ben == 0:
    issues.append("  CRITIQUE : 0 URL bénigne → modèle ne peut pas apprendre à distinguer URLs")
elif n_url_ben / max(n_url_mal,1) < 0.15:
    issues.append(f"  ATTENTION : URLs bénignes très sous-représentées ({n_url_ben} vs {n_url_mal} malic)")

if n_ip_ben / max(n_ip_mal,1) < 0.15:
    issues.append(f"  ATTENTION : IPs bénignes sous-représentées ({n_ip_ben} vs {n_ip_mal} malic)")

if not issues:
    issues.append("  Distribution acceptable pour un premier entraînement.")

for i in issues:
    print(i)

print(f"""
  QUALITÉ DES FEATURES ML
  -----------------------
  Features utilisables (<50% None globalement) :""")
usable = []
sparse = []
for feat in FEATURES_ML:
    if feat not in df.columns:
        continue
    pct = df[feat].isna().sum() / n_total * 100
    if pct < 50:
        usable.append((feat, pct))
    else:
        sparse.append((feat, pct))

for f, p in usable:
    print(f"    + {f:<42}  None={p:.1f}%")
print(f"\n  Features sparses (>50% None — à utiliser avec précaution) :")
for f, p in sparse:
    print(f"    ~ {f:<42}  None={p:.1f}%")

print(f"""
  DÉCISION RECOMMANDÉE
  --------------------
  URL bénignes actuelles : {n_url_ben}  (ratio {n_url_ben/max(n_url_mal,1)*100:.1f}% des URLs malic)
  IP bénignes actuelles  : {n_ip_ben}   (ratio {n_ip_ben/max(n_ip_mal,1)*100:.1f}% des IPs malic)
  Domain bénignes        : {n_dom_ben} (ratio {n_dom_ben/max(n_dom_mal,1)*100:.1f}% des domains malic)
""")

if n_url_ben < 50:
    needed_url = max(50 - n_url_ben, 0)
    print(f"  => Recommandé : ajouter ~{needed_url} URLs bénignes supplémentaires (cible : ratio 1:5)")
if n_ip_ben < 80:
    needed_ip = max(80 - n_ip_ben, 0)
    print(f"  => Recommandé : ajouter ~{needed_ip} IPs bénignes supplémentaires (cible : ratio 1:5)")
if n_url_ben >= 50 and n_ip_ben >= 80:
    print("  => Dataset suffisant pour débuter l'entraînement.")
    print("     Utiliser class_weight='balanced' ou scale_pos_weight pour corriger le déséquilibre.")
