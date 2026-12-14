"""
Audit final du dataset avant entraînement ML.
Vérifie : doublons, collisions, distribution, leakage, None/NaN, cohérence.
"""
import pandas as pd
import numpy as np

PATH = "data/datasets/dataset_osint.csv"
df = pd.read_csv(PATH, dtype=str, low_memory=False)
df["label"] = pd.to_numeric(df["label"], errors="coerce")

FEATURES_INTERDITES = [
    "source", "target_type",
    "malware_family", "threat_type", "confidence_level", "tags", "first_seen",
]

FEATURES_ML = [
    "vt_malicious", "vt_suspicious",
    "abuse_score", "abuse_reports",
    "ports_open", "domain_age_days", "recently_created",
    "country", "isp",
    "vulnerability_count", "critical_vulnerability_count",
    "high_vulnerability_count", "max_cvss", "average_cvss",
    "kev_count", "has_known_exploited_vulnerability",
]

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

n = len(df)

def sep(t):
    print(f"\n{'='*65}\n  {t}\n{'='*65}")

ok_count   = 0
warn_count = 0
fail_count = 0

def OK(msg):
    global ok_count
    ok_count += 1
    print(f"  [OK]   {msg}")

def WARN(msg):
    global warn_count
    warn_count += 1
    print(f"  [WARN] {msg}")

def FAIL(msg):
    global fail_count
    fail_count += 1
    print(f"  [FAIL] {msg}")

# ===========================================================================
sep("1. DOUBLONS ET COLLISIONS DE LABELS")
# ===========================================================================

dupes_exact = df.duplicated().sum()
dupes_key   = df.duplicated(subset=["target_type", "target"]).sum()

if dupes_exact == 0:
    OK(f"Aucun doublon exact")
else:
    FAIL(f"{dupes_exact} doublon(s) exact(s) dans le dataset")

if dupes_key == 0:
    OK(f"Aucun doublon (target_type, target)")
else:
    FAIL(f"{dupes_key} doublon(s) par clé (target_type, target)")

# Collisions de labels
label_conflict = (
    df.groupby(["target_type", "target"])["label"]
    .nunique().reset_index().rename(columns={"label": "n_labels"})
)
label_conflict = label_conflict[label_conflict["n_labels"] > 1]
if len(label_conflict) == 0:
    OK("Aucune collision de labels")
else:
    FAIL(f"{len(label_conflict)} collision(s) de labels")
    for _, r in label_conflict.head(5).iterrows():
        print(f"    [{r['target_type']}] {r['target'][:60]}")

# Labels valides
invalid_labels = df[~df["label"].isin([0, 1])]["label"].value_counts()
if len(invalid_labels) == 0:
    OK("Tous les labels sont 0 ou 1")
else:
    FAIL(f"Labels invalides : {invalid_labels.to_dict()}")

# ===========================================================================
sep("2. DISTRIBUTION target_type × label")
# ===========================================================================

pivot = df.groupby(["target_type", "label"]).size().unstack(fill_value=0)
pivot.columns = [f"lbl={int(c)}" for c in pivot.columns]
pivot.insert(0, "total", pivot.sum(axis=1))
pivot["pct_mal"] = (pivot.get("lbl=1", 0) / pivot["total"] * 100).round(1)

print()
print(f"  {'type':<10} {'total':>7} {'lbl=0':>7} {'lbl=1':>7} {'%mal':>7}")
print(f"  {'-'*10} {'-'*7} {'-'*7} {'-'*7} {'-'*7}")
for tt, row in pivot.iterrows():
    l0 = int(row.get("lbl=0", 0))
    l1 = int(row.get("lbl=1", 0))
    pct = row["pct_mal"]
    flag = "  <- mono-label" if pct >= 98 or pct <= 2 else ""
    print(f"  {tt:<10} {int(row['total']):>7} {l0:>7} {l1:>7} {pct:>6.1f}%{flag}")
l0_tot = int((df["label"]==0).sum())
l1_tot = int((df["label"]==1).sum())
print(f"  {'TOTAL':<10} {n:>7} {l0_tot:>7} {l1_tot:>7} {l1_tot/n*100:>6.1f}%")
print()

# URL 100% malic ?
url_sub = df[df["target_type"]=="url"]
url_pct_mal = (url_sub["label"]==1).sum() / max(len(url_sub),1) * 100
if url_pct_mal < 75:
    OK(f"URLs : {url_pct_mal:.1f}% malveillantes — mixte acceptable")
elif url_pct_mal < 90:
    WARN(f"URLs : {url_pct_mal:.1f}% malveillantes — biais fort mais acceptable")
else:
    FAIL(f"URLs : {url_pct_mal:.1f}% malveillantes — quasi mono-label, leakage target_type")

ip_pct_mal = (df[df["target_type"]=="ip"]["label"]==1).sum() / max(len(df[df["target_type"]=="ip"]),1) * 100
if ip_pct_mal < 80:
    OK(f"IPs : {ip_pct_mal:.1f}% malveillantes — acceptable")
else:
    WARN(f"IPs : {ip_pct_mal:.1f}% malveillantes — biais fort")

dom_pct_mal = (df[df["target_type"]=="domain"]["label"]==1).sum() / max(len(df[df["target_type"]=="domain"]),1) * 100
if 40 <= dom_pct_mal <= 60:
    OK(f"Domaines : {dom_pct_mal:.1f}% malveillantes — bien équilibrés")
else:
    WARN(f"Domaines : {dom_pct_mal:.1f}% malveillantes")

# ===========================================================================
sep("3. FEATURES INTERDITES — VÉRIFICATION LEAKAGE")
# ===========================================================================

print()
for feat in FEATURES_INTERDITES:
    if feat not in df.columns:
        WARN(f"{feat} : absente du dataset (OK pour ML, vérifier raw)")
        continue
    n_lbl0 = df[(df["label"]==0) & df[feat].notna()].shape[0]
    n_lbl1 = df[(df["label"]==1) & df[feat].notna()].shape[0]
    pct0 = n_lbl0 / max(l0_tot, 1) * 100
    pct1 = n_lbl1 / max(l1_tot, 1) * 100
    if pct1 >= 50 and pct0 < 5:
        FAIL(f"{feat} : LEAKAGE — label=0:{pct0:.1f}% rempli  label=1:{pct1:.1f}% rempli")
    elif feat in ("source", "target_type"):
        # Ces deux sont toujours remplis — le leakage vient de leur corrélation structurelle
        WARN(f"{feat} : 100% rempli — corrélation structurelle avec label, NE PAS inclure dans X")
    else:
        OK(f"{feat} : null={df[feat].isna().sum()/n*100:.1f}%  lbl=0:{pct0:.1f}%  lbl=1:{pct1:.1f}%")

# ===========================================================================
sep("4. NONE/NaN PAR FEATURE, LABEL ET TARGET_TYPE")
# ===========================================================================

print()
print(f"  {'Feature':<40} {'Global%':>8}  lbl=0%  lbl=1%  Verdict")
print(f"  {'-'*39} {'-'*8}  {'-'*6}  {'-'*6}  {'-'*20}")

for feat in FEATURES_ML:
    if feat not in df.columns:
        continue
    pct_g  = df[feat].isna().sum() / n * 100
    pct_l0 = df[df["label"]==0][feat].isna().sum() / max(l0_tot,1) * 100
    pct_l1 = df[df["label"]==1][feat].isna().sum() / max(l1_tot,1) * 100

    # Vérifier si None est concentré sur un seul label (proxy potentiel)
    diff = abs(pct_l0 - pct_l1)
    if pct_l0 >= 95 and pct_l1 <= 20:
        verdict = "PROXY (None=lbl0)"
    elif pct_l1 >= 95 and pct_l0 <= 20:
        verdict = "PROXY (None=lbl1)"
    elif diff >= 40:
        verdict = f"biais None (diff={diff:.0f}%)"
    elif pct_g >= 90:
        verdict = "très sparse"
    elif pct_g >= 50:
        verdict = "sparse"
    else:
        verdict = "ok"

    flag = "  !" if "PROXY" in verdict else ""
    print(f"  {feat:<40} {pct_g:>7.1f}%  {pct_l0:>5.1f}%  {pct_l1:>5.1f}%  {verdict}{flag}")

# ===========================================================================
sep("5. PROXIES ET LEAKAGE DANS FEATURES ML")
# ===========================================================================

print()
print("  Médiane par label (features numériques) :")
print(f"  {'Feature':<35} {'med lbl=0':>10} {'med lbl=1':>10}  Signal")
print(f"  {'-'*34} {'-'*10} {'-'*10}  {'-'*20}")

num_feats = ["vt_malicious", "vt_suspicious", "abuse_score", "abuse_reports",
             "domain_age_days", "vulnerability_count", "max_cvss", "kev_count"]
for feat in num_feats:
    if feat not in df.columns:
        continue
    col = pd.to_numeric(df[feat], errors="coerce")
    m0 = col[df["label"]==0].median()
    m1 = col[df["label"]==1].median()
    n0 = col[df["label"]==0].notna().sum()
    n1 = col[df["label"]==1].notna().sum()
    if pd.isna(m0) or pd.isna(m1):
        signal = "non comparable (NaN)"
    else:
        ratio = abs(m1-m0) / (abs(m0)+1e-6)
        if ratio > 5:
            signal = "signal fort"
        elif ratio > 1:
            signal = "signal modéré"
        else:
            signal = "signal faible"
    m0_s = f"{m0:.1f}" if not pd.isna(m0) else "NaN"
    m1_s = f"{m1:.1f}" if not pd.isna(m1) else "NaN"
    print(f"  {feat:<35} {m0_s:>10} {m1_s:>10}  {signal} (n0={n0},n1={n1})")

# Vérifier vulnerability_count — disponible uniquement pour label=1
print()
vc_l0 = df[(df["label"]==0) & df["vulnerability_count"].notna()].shape[0]
vc_l1 = df[(df["label"]==1) & df["vulnerability_count"].notna()].shape[0]
if vc_l0 == 0 and vc_l1 > 0:
    WARN(f"vulnerability_count : remplie uniquement pour label=1 ({vc_l1} lignes)")
    print(f"       => Si utilisée dans X, elle devient un proxy indirect du label")
    print(f"       => Recommandation : EXCLURE de X ou traiter avec NaN natif (XGBoost)")
else:
    OK(f"vulnerability_count : présente pour les deux labels")

# ===========================================================================
sep("6. COHÉRENCE GLOBALE")
# ===========================================================================

# Vérifier None vs "" distinction
print()
for feat in ["ports_open", "domain_age_days", "abuse_score"]:
    if feat not in df.columns:
        continue
    n_empty = (df[feat].astype(str).str.strip() == "").sum()
    n_none  = df[feat].isna().sum()
    if n_empty > 0:
        WARN(f"{feat} : {n_empty} chaînes vides '' (attendu : None uniquement pour N/A)")
    else:
        OK(f"{feat} : aucune chaîne vide — None/valeur correctement distingués")

# Vérifier TI features = None pour label=0
for feat in ["malware_family", "threat_type", "first_seen"]:
    if feat not in df.columns:
        continue
    leaking = df[(df["label"]==0) & df[feat].notna()]
    if len(leaking) == 0:
        OK(f"{feat} = None pour tous les label=0 (pas de leakage TI)")
    else:
        FAIL(f"{feat} : {len(leaking)} lignes label=0 avec valeur non-None")

# Vérifier cohérence collected_at
df["collected_at"] = pd.to_datetime(df["collected_at"], errors="coerce")
n_bad_dates = df["collected_at"].isna().sum()
if n_bad_dates == 0:
    OK("collected_at : toutes les dates sont valides")
else:
    WARN(f"collected_at : {n_bad_dates} valeurs non parsables")

# ===========================================================================
sep("7. RÉSUMÉ FINAL")
# ===========================================================================

total_checks = ok_count + warn_count + fail_count
print(f"""
  Résultats :
    OK   : {ok_count}
    WARN : {warn_count}
    FAIL : {fail_count}
    Total checks : {total_checks}

  Dataset : {n} cibles uniques
    label=0 (bénin)   : {l0_tot} ({l0_tot/n*100:.1f}%)
    label=1 (malic)   : {l1_tot} ({l1_tot/n*100:.1f}%)
""")

if fail_count == 0 and warn_count <= 4:
    print("  ✅  DATASET PRÊT POUR ML")
    print()
    print("  Features recommandées pour X :")
    print("    vt_malicious, vt_suspicious")
    print("    abuse_score, abuse_reports  (IPs uniquement)")
    print("    domain_age_days, recently_created  (domaines uniquement)")
    print("    ports_open  (IPs uniquement, encoder nombre)")
    print("    country  (encoder ou ignorer — haute cardinalité)")
    print()
    print("  Features à exclure de X (leakage ou structurellement biaisées) :")
    print("    source, target_type")
    print("    malware_family, threat_type, confidence_level, tags, first_seen")
    print("    vulnerability_count, max_cvss, kev_count  (proxy indirect label=1)")
    print()
    print("  Algorithmes recommandés :")
    print("    XGBoost (missing=NaN natif) + class_weight via scale_pos_weight")
    print("    Random Forest + SimpleImputer(strategy='median')")
    print("    Évaluation : F1-macro, AUC-ROC, matrice de confusion")
elif fail_count > 0:
    print("  ❌  CORRECTIONS NÉCESSAIRES AVANT ML")
    print("  Voir les lignes [FAIL] ci-dessus.")
else:
    print("  ⚠️   DATASET ACCEPTABLE — vérifier les WARN avant ML")
