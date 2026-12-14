import pandas as pd
import numpy as np
import sys

PATH = "data/datasets/dataset_osint.csv"
df = pd.read_csv(PATH, dtype=str, low_memory=False)

NUM_COLS = ["vt_malicious","vt_suspicious","abuse_score","abuse_reports",
            "domain_age_days","vulnerability_count","label"]
for c in NUM_COLS:
    if c in df.columns:
        df[c] = pd.to_numeric(df[c], errors="coerce")

def sep(t=""):
    w = 65
    if t:
        print("\n" + "="*w)
        print("  " + t)
        print("="*w)
    else:
        print("-"*w)

# ============================================================
# 1. Tableau target_type / label
# ============================================================
sep("1. REPARTITION PAR TARGET_TYPE ET LABEL")

pivot = df.groupby(["target_type","label"]).size().unstack(fill_value=0)
pivot.columns = [f"label={int(c)}" for c in pivot.columns]
pivot.insert(0, "total", pivot.sum(axis=1))
pivot["pct_mal"] = (pivot.get("label=1",0) / pivot["total"] * 100).round(1)

print()
print(f"  {'target_type':<10} {'total':>7} {'label=0':>8} {'label=1':>8} {'% malic':>8}")
print(f"  {'-'*10} {'-'*7} {'-'*8} {'-'*8} {'-'*8}")
for tt, row in pivot.iterrows():
    print(f"  {tt:<10} {int(row['total']):>7} "
          f"{int(row.get('label=0',0)):>8} "
          f"{int(row.get('label=1',0)):>8} "
          f"{row['pct_mal']:>7.1f}%")
l0 = int((df["label"]==0).sum())
l1 = int((df["label"]==1).sum())
print(f"  {'TOTAL':<10} {len(df):>7} {l0:>8} {l1:>8} {l1/len(df)*100:>7.1f}%")

# ============================================================
# 2. Taux None par target_type pour features cles
# ============================================================
sep("2. TAUX DE NONE PAR TARGET_TYPE (features cles)")

KEY_FEATURES = [
    "vt_malicious","vt_suspicious",
    "abuse_score","abuse_reports",
    "ports_open","vulnerabilities",
    "domain_age_days","recently_created",
]

NA_STRUCT = {
    "ip":     {"domain_age_days","recently_created"},
    "domain": {"ports_open","vulnerabilities","abuse_score","abuse_reports"},
    "url":    {"ports_open","vulnerabilities","abuse_score","abuse_reports",
               "domain_age_days","recently_created"},
}

for tt in ["domain","ip","url"]:
    sub = df[df["target_type"]==tt]
    if len(sub)==0:
        continue
    print(f"\n  target_type={tt}  (n={len(sub)})")
    print(f"    {'Feature':<25} {'None%':>7}  Note")
    print(f"    {'-'*24} {'-'*7}  {'-'*30}")
    for feat in KEY_FEATURES:
        if feat not in df.columns:
            continue
        if feat in NA_STRUCT.get(tt, set()):
            print(f"    {feat:<25} {'N/A':>7}  non applicable pour {tt}")
            continue
        pct = df.loc[df["target_type"]==tt, feat].isna().sum() / len(sub) * 100
        note = " <- a investiguer" if pct >= 60 else ""
        print(f"    {feat:<25} {pct:>6.1f}%{note}")

# ============================================================
# 3. Correlation target_type -> label
# ============================================================
sep("3. CORRELATION target_type -> label (risque leakage)")

print()
ct = pd.crosstab(df["target_type"], df["label"], normalize="index") * 100
ct.columns = [f"label={int(c)}" for c in ct.columns]
print(f"  {'target_type':<10} {'lbl=0':>7} {'lbl=1':>7}  Evaluation")
print(f"  {'-'*10} {'-'*7} {'-'*7}  {'-'*38}")
for tt, row in ct.iterrows():
    p0 = row.get("label=0", 0)
    p1 = row.get("label=1", 0)
    if p1 >= 95:
        ev = "LEAKAGE FORT si target_type inclus comme feature"
    elif p1 >= 75:
        ev = "biais fort"
    elif p0 >= 95:
        ev = "LEAKAGE FORT si target_type inclus comme feature"
    elif p0 >= 75:
        ev = "biais fort"
    else:
        ev = "mixte - biais modere"
    print(f"  {tt:<10} {p0:>6.1f}% {p1:>6.1f}%  {ev}")

print()
print("  Conclusion :")
print("  url=296 -> 100% label=1 -> inclure target_type = leakage certain")
print("  ip=383  ->  94.8% label=1 -> leakage fort")
print("  domain  ->  57.4% label=0 -> biais modere acceptable")
print("  => target_type NE DOIT PAS etre une feature du modele")

# ============================================================
# 4. Diagnostic AbuseIPDB : None vs 0
# ============================================================
sep("4. DIAGNOSTIC AbuseIPDB : None vs 0")

abuse_col = "abuse_score"
if abuse_col in df.columns:
    n_total = len(df)
    n_none  = df[abuse_col].isna().sum()
    n_zero  = (df[abuse_col] == 0).sum()
    n_pos   = (df[abuse_col] > 0).sum()

    print(f"\n  abuse_score = None  : {n_none} ({n_none/n_total*100:.1f}%)")
    print(f"  abuse_score = 0     : {n_zero} ({n_zero/n_total*100:.1f}%)")
    print(f"  abuse_score > 0     : {n_pos} ({n_pos/n_total*100:.1f}%)")

    print()
    print("  Par target_type :")
    for tt in ["ip","domain","url"]:
        sub = df[df["target_type"]==tt]
        if len(sub)==0:
            continue
        n_none_tt = sub[abuse_col].isna().sum()
        n_zero_tt = (sub[abuse_col]==0).sum()
        n_pos_tt  = (sub[abuse_col]>0).sum()
        print(f"    {tt:<8} None={n_none_tt} ({n_none_tt/len(sub)*100:.1f}%)  "
              f"0={n_zero_tt} ({n_zero_tt/len(sub)*100:.1f}%)  "
              f">0={n_pos_tt} ({n_pos_tt/len(sub)*100:.1f}%)")

    print()
    print("  Par source :")
    for src in df["source"].dropna().unique():
        sub = df[df["source"]==src]
        n_none_s = sub[abuse_col].isna().sum()
        n_zero_s = (sub[abuse_col]==0).sum()
        n_pos_s  = (sub[abuse_col]>0).sum()
        print(f"    {src:<15} None={n_none_s} ({n_none_s/len(sub)*100:.1f}%)  "
              f"0={n_zero_s} ({n_zero_s/len(sub)*100:.1f}%)  "
              f">0={n_pos_s} ({n_pos_s/len(sub)*100:.1f}%)")

    print()
    print("  Diagnostic AbuseIPDB (code scraper) :")
    print("  - API AbuseIPDB retourne toujours abuseConfidenceScore dans 'data'")
    print("    meme si IP inconnue -> score = 0, totalReports = 0")
    print("  - parse() lit data.get('abuseConfidenceScore', 0) -> jamais None cote API")
    print("  - Dans generate_dataset.py, enrich_ip() fait :")
    print("    row['abuse_score'] = d.get('abuse_confidence_score')")
    print("    Si la cle est presente avec valeur 0 -> stocke 0 (correct)")
    print("    Si scraper leve exception ou status=error -> reste None (correct)")
    print("  - CONCLUSION : None dans abuse_score signifie :")
    print("    a) AbuseIPDB n'a pas ete appele (domain/url sans resolve_ip)")
    print("    b) Exception reseau / timeout")
    print("    c) Clef API absente -> ValueError au __init__ -> exception")
    print("  - 0 signifie : IP connue d'AbuseIPDB, aucun signalement")
    print("  - PAS de confusion 0/None dans le scraper actuel")

# ============================================================
# 5. Schema ML : features incluses / exclues
# ============================================================
sep("5. SCHEMA ML - PROPOSITION DE FEATURES")

ALL_COLS = [c for c in df.columns if c not in ("target_type","target","label","collected_at")]

EXCLUDE = {
    "source", "malware_family", "threat_type",
    "confidence_level", "tags", "first_seen",
}

EXCLUDE_ALSO = {"target_type"}  # leakage prouve ci-dessus

COMMON = ["vt_malicious","vt_suspicious"]

IP_ONLY = [
    "ports_open",          # Shodan - ports detectes
    "vulnerabilities",     # Shodan - CVEs (str, a encoder)
    "abuse_score",         # AbuseIPDB
    "abuse_reports",       # AbuseIPDB
    "country",             # Shodan/AbuseIPDB
    "isp",                 # Shodan/AbuseIPDB (a encoder ou ignorer)
    "vulnerability_count", # NVD/Shodan
    "critical_vulnerability_count",
    "high_vulnerability_count",
    "max_cvss",
    "average_cvss",
    "kev_count",
    "has_known_exploited_vulnerability",
]

DOMAIN_ONLY = [
    "domain_age_days",
    "recently_created",
    "registrar",           # a encoder ou ignorer (haute cardinalite)
    "country",             # WHOIS
]

URL_ONLY = []  # URLs n'ont que vt_malicious/vt_suspicious de disponible

print()
print("  FEATURES EXCLUES (leakage ou biais parfait) :")
for f in sorted(EXCLUDE | EXCLUDE_ALSO):
    reason = "leakage TI" if f in EXCLUDE else "leakage target_type"
    print(f"    - {f:<35}  ({reason})")

print()
print("  FEATURES COMMUNES (domain + ip + url) :")
for f in COMMON:
    n_none = df[f].isna().sum() if f in df.columns else "N/A"
    pct = f"{n_none/len(df)*100:.1f}%" if isinstance(n_none,int) else "N/A"
    print(f"    + {f:<35}  None={pct}")

print()
print("  FEATURES SPECIFIQUES IPs :")
for f in IP_ONLY:
    if f not in df.columns:
        continue
    sub = df[df["target_type"]=="ip"]
    pct = sub[f].isna().sum()/len(sub)*100 if len(sub)>0 else 0
    usable = "ok" if pct < 70 else "sparse (>70% None)"
    print(f"    + {f:<35}  None={pct:.1f}%  {usable}")

print()
print("  FEATURES SPECIFIQUES DOMAINES :")
already = set()
for f in DOMAIN_ONLY:
    if f not in df.columns or f in already:
        continue
    already.add(f)
    sub = df[df["target_type"]=="domain"]
    pct = sub[f].isna().sum()/len(sub)*100 if len(sub)>0 else 0
    usable = "ok" if pct < 70 else "sparse (>70% None)"
    print(f"    + {f:<35}  None={pct:.1f}%  {usable}")

print()
print("  FEATURES SPECIFIQUES URLs :")
print("    Seules vt_malicious/vt_suspicious disponibles (60.8% None)")
print("    URLs actuellement toutes label=1 -> envisager un sous-modele dedie")

print()
print("  SCHEMA FINAL RECOMMANDE (features retenues pour XGBoost/RF) :")
FINAL = [
    ("vt_malicious",                   "numerique",  "commun"),
    ("vt_suspicious",                  "numerique",  "commun"),
    ("abuse_score",                    "numerique",  "ip only"),
    ("abuse_reports",                  "numerique",  "ip only"),
    ("ports_open",                     "count/bool", "ip only - encoder nb de ports"),
    ("domain_age_days",                "numerique",  "domain only"),
    ("recently_created",               "booleen",    "domain only"),
    ("vulnerability_count",            "numerique",  "ip only - 96% None"),
    ("has_known_exploited_vulnerability","booleen",  "ip only - 96% None"),
    ("max_cvss",                       "numerique",  "ip only - 96% None"),
    ("country",                        "categoriel", "encoder ou ignorer"),
]
print()
print(f"  {'Feature':<35} {'Type':<12} {'Notes'}")
print(f"  {'-'*34} {'-'*11} {'-'*30}")
for feat, ftype, notes in FINAL:
    if feat in df.columns:
        pct = df[feat].isna().sum()/len(df)*100
        print(f"  {feat:<35} {ftype:<12} {notes}  (None={pct:.1f}%)")

print()
print("  ALGORITHMES RECOMMANDES :")
print("  - XGBoost avec missing=NaN : gere nativement les None")
print("  - Random Forest avec SimpleImputer(strategy='median')")
print("  - NE PAS utiliser de regression logistique sans imputation")
print()
print("  TRAITEMENT DESEQUILIBRE :")
print("  - Ratio 2:1 modere -> class_weight='balanced' ou scale_pos_weight=0.49")
print("  - Evaluer sur F1-macro et AUC-ROC, pas uniquement accuracy")
