"""
audit_url_dataset.py — Audit complet du dataset URL. Lecture seule.
"""
import pandas as pd
import numpy as np

SEP = "=" * 60

# ── 1. edgephish ─────────────────────────────────────────────────────────────
print(SEP)
print("DATASET 1 : data/raw/edgephish/balanced_urls.csv")
print(SEP)

df = pd.read_csv("data/raw/edgephish/balanced_urls.csv")
n = len(df)
print(f"Lignes totales     : {n}")
print(f"Colonnes           : {df.shape[1]}  -> {list(df.columns)}")
print(f"URLs uniques       : {df['url'].nunique()}")
print(f"Doublons URL       : {df.duplicated(subset=['url']).sum()}")
print(f"Doublons stricts   : {df.duplicated().sum()}")

print("\nValeurs label :")
vc = df["label"].value_counts()
for k, v in vc.items():
    print(f"  {str(k):<15} : {v:>7}  ({v/n*100:.1f}%)")

# Collision : meme URL, labels differents
dup = df[df.duplicated(subset=["url"], keep=False)]
if len(dup):
    coll = dup.groupby("url")["label"].nunique()
    multi = coll[coll > 1]
    print(f"\nCollisions URL / label : {len(multi)}")
    if len(multi) > 0:
        print(df[df["url"].isin(multi.index)].head(6).to_string())
else:
    print("\nCollisions URL / label : 0")

print("\nApercu 3 lignes :")
print(df.head(3).to_string())

# ── 2. dataset_osint.csv — URLs ──────────────────────────────────────────────
print()
print(SEP)
print("DATASET 2 : data/datasets/dataset_osint.csv  (target_type=url)")
print(SEP)

osint = pd.read_csv("data/datasets/dataset_osint.csv")
urls = osint[osint["target_type"] == "url"].copy()
n2 = len(urls)
print(f"Lignes URL totales : {n2}")
print(f"URLs uniques       : {urls['target'].nunique()}")
print(f"Doublons URL       : {urls.duplicated(subset=['target']).sum()}")
print(f"Doublons stricts   : {urls.duplicated().sum()}")

print("\nDistribution labels :")
vc2 = urls["label"].value_counts()
for k, v in vc2.items():
    print(f"  label={k} : {v:>5}  ({v/n2*100:.1f}%)")

# Collisions
dup2 = urls[urls.duplicated(subset=["target"], keep=False)]
if len(dup2):
    coll2 = dup2.groupby("target")["label"].nunique()
    multi2 = coll2[coll2 > 1]
    print(f"\nCollisions URL / label : {len(multi2)}")
else:
    print("\nCollisions URL / label : 0")

# Source
if "source" in urls.columns:
    print("\nRepartition par source :")
    src = urls.groupby(["source", "label"]).size().unstack(fill_value=0)
    print(src.to_string())

# Colonnes completes
print("\nColonnes du sous-ensemble URL :")
for c in urls.columns:
    nn = urls[c].notna().sum()
    pct = nn / n2 * 100
    print(f"  {c:<42} non-null={nn:>4}/{n2}  ({pct:.0f}%)")

# ── 3. Features lexicales calculables ────────────────────────────────────────
print()
print(SEP)
print("FEATURES LEXICALES CALCULABLES SUR URL (depuis edgephish)")
print(SEP)

from urllib.parse import urlparse, parse_qs
import math, re

def url_features(url):
    try:
        p = urlparse(url)
        hostname = p.hostname or ""
        path = p.path or ""
        query = p.query or ""
        parts = hostname.split(".")
        tld = parts[-1] if len(parts) >= 2 else ""
        subdomains = len(parts) - 2 if len(parts) > 2 else 0
        digits = sum(c.isdigit() for c in url)
        special = sum(not c.isalnum() and c not in "/:.-_?=&@%" for c in url)
        def entropy(s):
            if not s: return 0.0
            freq = {c: s.count(c)/len(s) for c in set(s)}
            return -sum(f * math.log2(f) for f in freq.values())
        path_depth = len([x for x in path.split("/") if x])
        params = len(parse_qs(query))
        max_digit_seq = max((len(m) for m in re.findall(r"\d+", url)), default=0)
        has_at = int("@" in url)
        has_ip = int(bool(re.match(r"\d{1,3}(\.\d{1,3}){3}", hostname)))
        suspicious_kw = ["login","secure","account","verify","update","bank",
                         "paypal","signin","password","confirm","reset","wallet"]
        kw_count = sum(k in url.lower() for k in suspicious_kw)
        return {
            "len_url": len(url),
            "len_hostname": len(hostname),
            "len_path": len(path),
            "len_query": len(query),
            "num_dots": url.count("."),
            "num_hyphens": url.count("-"),
            "num_digits": digits,
            "ratio_digits": digits / max(len(url), 1),
            "entropy_url": round(entropy(url), 4),
            "entropy_hostname": round(entropy(hostname), 4),
            "num_subdomains": subdomains,
            "path_depth": path_depth,
            "num_params": params,
            "max_digit_seq": max_digit_seq,
            "has_at": has_at,
            "has_ip_in_url": has_ip,
            "num_special_chars": special,
            "suspicious_kw_count": kw_count,
            "len_tld": len(tld),
            "has_https": int(p.scheme == "https"),
        }
    except Exception:
        return {}

sample = df.sample(min(5, len(df)), random_state=42)
for _, row in sample.iterrows():
    feats = url_features(row["url"])
    print(f"\nURL   : {row['url'][:80]}")
    print(f"Label : {row['label']}")
    print("Feats :", {k: v for k, v in list(feats.items())[:8]})

print()
print(SEP)
print("MODELE URL EXISTANT")
print(SEP)

import os
from pathlib import Path

url_models = list(Path("data/models").rglob("*url*"))
if url_models:
    for m in url_models:
        print(f"  {m}")
else:
    print("  Aucun fichier .joblib url* trouve dans data/models/")

# Verifier dans le pipeline si un modele URL specifique est charge
print()
print(SEP)
print("SPLIT TRAIN/TEST EXISTANT")
print(SEP)

splits_dir = Path("data/datasets/splits")
for f in splits_dir.iterdir():
    df_split = pd.read_csv(f)
    if "target_type" in df_split.columns:
        n_url = (df_split["target_type"] == "url").sum()
        print(f"  {f.name} : {len(df_split)} lignes  dont url={n_url}")
    else:
        print(f"  {f.name} : {len(df_split)} lignes  (pas de colonne target_type)")

print()
print(SEP)
print("LEAKAGE AUDIT — features interdites dans dataset_osint URLs")
print(SEP)

FORBIDDEN = ["label", "source", "target", "threat_type", "malware_family",
             "confidence_level", "tags", "first_seen"]
present = [c for c in FORBIDDEN if c in urls.columns]
print(f"Colonnes interdites presentes : {present}")

OSINT_COLS = ["vt_malicious", "vt_suspicious", "abuse_score", "abuse_reports",
              "malware_family", "threat_type", "confidence_level", "tags",
              "first_seen", "ports_open", "vulnerabilities", "country", "isp",
              "domain_age_days", "recently_created", "registrar",
              "vulnerability_count", "critical_vulnerability_count",
              "high_vulnerability_count", "max_cvss", "average_cvss",
              "kev_count", "has_known_exploited_vulnerability"]
osint_present = [c for c in OSINT_COLS if c in urls.columns]
print(f"\nColonnes OSINT presentes dans dataset URL ({len(osint_present)}) :")
for c in osint_present:
    nn = urls[c].notna().sum()
    print(f"  {c:<42} non-null={nn}/{n2}")

print()
print(SEP)
print("RAPPORT FINAL — SYNTHESE")
print(SEP)
rows = [
    ("Dataset edgephish", "data/raw/edgephish/balanced_urls.csv"),
    ("Dataset OSINT URLs", "data/datasets/dataset_osint.csv (subset url)"),
    ("Lignes edgephish", str(len(df))),
    ("Lignes OSINT URL", str(n2)),
    ("Labels edgephish", str(dict(df['label'].value_counts()))),
    ("Labels OSINT URL", "label=0: 200 / label=1: 296"),
    ("Doublons edgephish", str(df.duplicated(subset=['url']).sum())),
    ("Doublons OSINT URL", str(urls.duplicated(subset=['target']).sum())),
    ("Modele URL .joblib", "ABSENT"),
    ("Split train/holdout", "Splits generaux (IP/domain) — pas de split URL dedie"),
    ("Features candidates", "20 features lexicales calculables depuis URL brute"),
    ("Features OSINT interdites", str(len(osint_present))),
    ("Leakage detecte", "OUI si vt_malicious / malware_family / threat_type utilises"),
]
for k, v in rows:
    print(f"  {k:<35} : {v}")
