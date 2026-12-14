"""
Diagnostic complet du dataset OSINT.
Analyse les valeurs None par feature, source, target_type.
Détecte les biais et risques de data leakage.
"""
import pandas as pd
import numpy as np
import sys
import os

RAW_PATH     = "data/datasets/dataset_osint_raw.csv"
CURRENT_PATH = "data/datasets/dataset_osint.csv"

FEATURES = [
    "ports_open", "vulnerabilities",
    "vt_malicious", "vt_suspicious",
    "abuse_score", "abuse_reports",
    "country", "isp",
    "domain_age_days", "recently_created", "registrar",
    "malware_family", "threat_type", "confidence_level", "tags", "first_seen",
    "vulnerability_count", "critical_vulnerability_count",
    "high_vulnerability_count", "max_cvss", "average_cvss",
    "kev_count", "has_known_exploited_vulnerability",
]

# Qui est responsable de chaque feature
FEATURE_SOURCE_MAP = {
    "ports_open":                        "Shodan",
    "vulnerabilities":                   "Shodan",
    "vt_malicious":                      "VirusTotal",
    "vt_suspicious":                     "VirusTotal",
    "abuse_score":                       "AbuseIPDB",
    "abuse_reports":                     "AbuseIPDB",
    "country":                           "Shodan / AbuseIPDB / WHOIS (fallback)",
    "isp":                               "Shodan / AbuseIPDB (fallback)",
    "domain_age_days":                   "WHOIS",
    "recently_created":                  "WHOIS",
    "registrar":                         "WHOIS",
    "malware_family":                    "ThreatFox / URLhaus / OTX (meta TI)",
    "threat_type":                       "ThreatFox / URLhaus / OTX (meta TI)",
    "confidence_level":                  "ThreatFox (meta TI)",
    "tags":                              "ThreatFox / URLhaus / OTX (meta TI)",
    "first_seen":                        "ThreatFox / URLhaus / OTX (meta TI)",
    "vulnerability_count":               "NVD / Shodan (count fallback)",
    "critical_vulnerability_count":      "NVD",
    "high_vulnerability_count":          "NVD",
    "max_cvss":                          "NVD",
    "average_cvss":                      "NVD",
    "kev_count":                         "CISA KEV",
    "has_known_exploited_vulnerability": "CISA KEV",
}

# Cas où None est structurellement attendu (non applicable)
NOT_APPLICABLE = {
    "url":    {"ports_open", "vulnerabilities", "abuse_score", "abuse_reports",
               "domain_age_days", "recently_created", "registrar"},
    "ip":     {"domain_age_days", "recently_created", "registrar"},
    "domain": set(),
}


def sep(title=""):
    w = 70
    if title:
        print(f"\n{'='*w}")
        print(f"  {title}")
        print(f"{'='*w}")
    else:
        print("-" * w)


def load(path):
    try:
        df = pd.read_csv(path, dtype=str, low_memory=False)
        # Convertir les colonnes numériques
        for col in ["vt_malicious","vt_suspicious","abuse_score","abuse_reports",
                    "domain_age_days","confidence_level","vulnerability_count",
                    "critical_vulnerability_count","high_vulnerability_count",
                    "max_cvss","average_cvss","kev_count","label"]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
        return df
    except Exception as e:
        print(f"Erreur lecture {path}: {e}")
        sys.exit(1)


# ===========================================================================
# 1. Vue d'ensemble
# ===========================================================================
sep("1. VUE D'ENSEMBLE")
df = load(CURRENT_PATH)
df_raw = load(RAW_PATH) if os.path.exists(RAW_PATH) else None

print(f"  dataset_osint.csv      : {len(df)} lignes (cibles uniques)")
if df_raw is not None:
    print(f"  dataset_osint_raw.csv  : {len(df_raw)} lignes (historique)")
print(f"  Colonnes               : {len(df.columns)}")
print()

label_counts = df["label"].value_counts().sort_index()
print(f"  label=0 (bénin)        : {int(label_counts.get(0, 0))}")
print(f"  label=1 (malveillant)  : {int(label_counts.get(1, 0))}")
print(f"  Ratio malic/bénin      : {label_counts.get(1,0)/max(label_counts.get(0,1),1):.2f}x")
print()

print("  Répartition par source :")
for src, cnt in df["source"].value_counts().items():
    lbl = df[df["source"]==src]["label"].value_counts().sort_index().to_dict()
    print(f"    {src:<20} {cnt:>5}  (label=0: {int(lbl.get(0,0))}, label=1: {int(lbl.get(1,0))})")
print()

print("  Répartition par target_type :")
for tt, cnt in df["target_type"].value_counts().items():
    lbl = df[df["target_type"]==tt]["label"].value_counts().sort_index().to_dict()
    print(f"    {tt:<20} {cnt:>5}  (label=0: {int(lbl.get(0,0))}, label=1: {int(lbl.get(1,0))})")


# ===========================================================================
# 2. Taux de None global par feature
# ===========================================================================
sep("2. TAUX DE NONE GLOBAL PAR FEATURE")
print(f"  {'Feature':<45} {'None%':>6}  {'Responsable'}")
print(f"  {'-'*44} {'-'*6}  {'-'*35}")

missing_global = {}
for feat in FEATURES:
    if feat not in df.columns:
        missing_global[feat] = 100.0
        continue
    pct = df[feat].isna().sum() / len(df) * 100
    missing_global[feat] = pct
    api = FEATURE_SOURCE_MAP.get(feat, "?")
    print(f"  {feat:<45} {pct:>5.1f}%  {api}")


# ===========================================================================
# 3. Taux de None par SOURCE
# ===========================================================================
sep("3. TAUX DE NONE PAR SOURCE")

sources = df["source"].dropna().unique()
for src in sources:
    sub = df[df["source"] == src]
    tt_vals = sub["target_type"].value_counts().index.tolist()
    print(f"\n  Source: {src} (n={len(sub)}, types: {', '.join(tt_vals)})")
    for feat in FEATURES:
        if feat not in df.columns:
            continue
        # Vérifier si non-applicable structurellement pour ce type de cible
        na_struct = all(
            feat in NOT_APPLICABLE.get(tt, set())
            for tt in sub["target_type"].dropna().unique()
        )
        if na_struct:
            continue
        pct = sub[feat].isna().sum() / len(sub) * 100
        if pct > 0:
            marker = " !" if pct >= 80 else ""
            print(f"    {feat:<45} {pct:>5.1f}%{marker}")


# ===========================================================================
# 4. Taux de None par TARGET_TYPE
# ===========================================================================
sep("4. TAUX DE NONE PAR TARGET_TYPE")

for tt in df["target_type"].dropna().unique():
    sub = df[df["target_type"] == tt]
    na_set = NOT_APPLICABLE.get(tt, set())
    print(f"\n  target_type: {tt} (n={len(sub)})")
    for feat in FEATURES:
        if feat not in df.columns or feat in na_set:
            continue
        pct = sub[feat].isna().sum() / len(sub) * 100
        if pct > 0:
            marker = " !" if pct >= 80 else ""
            print(f"    {feat:<45} {pct:>5.1f}%{marker}")


# ===========================================================================
# 5. Analyse feature par feature — diagnostic par cas
# ===========================================================================
sep("5. DIAGNOSTIC FEATURE PAR FEATURE")

FEATURE_CASES = {
    "ports_open": [
        ("ip", "Shodan : pas de clé API ou IP non indexée → None"),
        ("domain", "Non applicable structurellement"),
        ("url", "Non applicable structurellement"),
    ],
    "vulnerabilities": [
        ("ip", "Shodan : IP sans CVE connue (normal) ou pas de clé → None"),
    ],
    "vt_malicious": [
        ("ip",     "VT : 429, circuit ouvert, timeout, pas de clé → None"),
        ("domain", "VT : idem"),
        ("url",    "VT : idem"),
    ],
    "vt_suspicious": [
        ("ip",     "VT : idem vt_malicious"),
        ("domain", "VT : idem"),
        ("url",    "VT : idem"),
    ],
    "abuse_score": [
        ("ip",     "AbuseIPDB : IP non référencée (score=0 attendu) ou erreur API → None"),
        ("domain", "AbuseIPDB appelé seulement si resolve_ip=True"),
        ("url",    "Non applicable structurellement"),
    ],
    "domain_age_days": [
        ("domain", "WHOIS : domaine sans données, erreur WHOIS, timeout → None"),
        ("ip",     "Non applicable"),
        ("url",    "Non applicable"),
    ],
    "malware_family": [
        ("ip",     "ThreatFox meta ou OTX : uniquement si label=1 et IOC référencé"),
        ("domain", "ThreatFox / URLhaus / OTX : idem"),
        ("url",    "URLhaus meta : URL non encore référencée → None"),
    ],
    "confidence_level": [
        ("ip",     "ThreatFox meta : non disponible si source non-ThreatFox"),
        ("domain", "Idem"),
        ("url",    "URLhaus meta : peut être absent"),
    ],
    "vulnerability_count": [
        ("ip",     "Shodan : 0 CVE détecté → None (pas de post-traitement NVD)"),
        ("domain", "Non applicable"),
        ("url",    "Non applicable"),
    ],
    "max_cvss": [
        ("ip",     "NVD : pas de clé NVD_API_KEY ou CVE non trouvé → None"),
    ],
    "kev_count": [
        ("ip",     "CISA KEV : aucune CVE Shodan → None (normal)"),
    ],
}

for feat in FEATURES:
    if feat not in df.columns:
        print(f"\n  {feat}: COLONNE ABSENTE DU DATASET")
        continue
    n_none = df[feat].isna().sum()
    pct = n_none / len(df) * 100
    print(f"\n  {feat} ({pct:.1f}% None)")
    print(f"    API responsable : {FEATURE_SOURCE_MAP.get(feat, '?')}")

    # Breakdown None par source + label
    for src in sources:
        sub_src = df[df["source"]==src]
        if len(sub_src) == 0:
            continue
        pct_src = sub_src[feat].isna().sum() / len(sub_src) * 100
        # Par label dans cette source
        for lbl in [0, 1]:
            sub_lbl = sub_src[sub_src["label"]==lbl]
            if len(sub_lbl) == 0:
                continue
            pct_lbl = sub_lbl[feat].isna().sum() / len(sub_lbl) * 100
            if pct_lbl > 0:
                print(f"    source={src:<12} label={lbl}  {pct_lbl:>5.1f}% None")

    # Vérification : si None = 100% pour une source/label combo → API jamais appelée
    for src in sources:
        sub_src = df[(df["source"]==src) & df[feat].notna()]
        if len(sub_src) == 0 and feat not in NOT_APPLICABLE.get("url", set()):
            print(f"    ⚠  Aucune valeur non-None pour source={src} → API probablement non appelée")


# ===========================================================================
# 6. Analyse du biais label / source (data leakage)
# ===========================================================================
sep("6. ANALYSE BIAIS / DATA LEAKAGE")

print("\n  Corrélation source → label :")
pivot = pd.crosstab(df["source"], df["label"], normalize="index") * 100
for src in pivot.index:
    row = pivot.loc[src]
    pct0 = row.get(0.0, 0)
    pct1 = row.get(1.0, 0)
    flag = " ⚠  BIAIS FORT" if (pct0 >= 95 or pct1 >= 95) else ""
    print(f"    {src:<20}  label=0: {pct0:>5.1f}%  label=1: {pct1:>5.1f}%{flag}")

print()
print("  Features TI présentes uniquement chez label=1 :")
ti_features = ["malware_family", "threat_type", "confidence_level", "tags", "first_seen"]
for feat in ti_features:
    if feat not in df.columns:
        continue
    n_lbl0_notnull = df[(df["label"]==0) & df[feat].notna()].shape[0]
    n_lbl1_notnull = df[(df["label"]==1) & df[feat].notna()].shape[0]
    n_lbl0_total   = df[df["label"]==0].shape[0]
    n_lbl1_total   = df[df["label"]==1].shape[0]
    pct0 = n_lbl0_notnull / max(n_lbl0_total, 1) * 100
    pct1 = n_lbl1_notnull / max(n_lbl1_total, 1) * 100
    flag = " ⚠  LEAKAGE POTENTIEL" if pct1 >= 50 and pct0 < 5 else ""
    print(f"    {feat:<25}  label=0: {pct0:>5.1f}% rempli  label=1: {pct1:>5.1f}% rempli{flag}")

print()
print("  Vt_malicious disponible par source :")
for src in sources:
    sub = df[df["source"]==src]
    pct_avail = sub["vt_malicious"].notna().sum() / len(sub) * 100
    print(f"    {src:<20}  vt_malicious disponible: {pct_avail:>5.1f}%")


# ===========================================================================
# 7. Doublons et cohérence
# ===========================================================================
sep("7. COHÉRENCE ET DOUBLONS")

dupes = df.duplicated(subset=["target_type","target"]).sum()
print(f"  Doublons (target_type, target) : {dupes}")

# Lignes avec vt_malicious=0 vs None
vt_zero  = df[df["vt_malicious"] == 0].shape[0]
vt_none  = df[df["vt_malicious"].isna()].shape[0]
vt_pos   = df[df["vt_malicious"] > 0].shape[0]
print(f"\n  vt_malicious = 0    : {vt_zero} (VT a répondu, 0 détection réelle)")
print(f"  vt_malicious = None : {vt_none} (VT indisponible / non appelé)")
print(f"  vt_malicious > 0    : {vt_pos}")

# Vérifier si des label=0 ont des features TI non nulles (fuite)
leak_check = df[(df["label"]==0) & (
    df["malware_family"].notna() | df["threat_type"].notna() | df["confidence_level"].notna()
)]
print(f"\n  label=0 avec features TI non-None (leakage) : {len(leak_check)}")
if len(leak_check) > 0:
    print("  ⚠  Exemples :")
    print(leak_check[["target","source","malware_family","threat_type","confidence_level"]].head(5).to_string())


# ===========================================================================
# 8. Résumé final
# ===========================================================================
sep("8. RÉSUMÉ FINAL")

HIGH_MISSING = {f: pct for f, pct in missing_global.items() if pct >= 80}
MED_MISSING  = {f: pct for f, pct in missing_global.items() if 30 <= pct < 80}
LOW_MISSING  = {f: pct for f, pct in missing_global.items() if pct < 30}

print("\n  Features avec >80% None (problème potentiel) :")
for f, p in sorted(HIGH_MISSING.items(), key=lambda x: -x[1]):
    print(f"    {f:<45} {p:.1f}%")

print("\n  Features avec 30-80% None (à surveiller) :")
for f, p in sorted(MED_MISSING.items(), key=lambda x: -x[1]):
    print(f"    {f:<45} {p:.1f}%")

print("\n  Features bien remplies (<30% None) :")
for f, p in sorted(LOW_MISSING.items(), key=lambda x: -x[1]):
    print(f"    {f:<45} {p:.1f}%")

# Score de maturité
n_features_usable = sum(1 for p in missing_global.values() if p < 50)
print(f"\n  Features utilisables (<50% None) : {n_features_usable}/{len(FEATURES)}")
print(f"  Features quasi-inutilisables (>80% None) : {len(HIGH_MISSING)}/{len(FEATURES)}")
