"""Sonde la faisabilite des deux nouvelles features depuis le cache existant."""
import json, pandas as pd, numpy as np
from pathlib import Path

cache = json.load(open('data/processed/rdns_cache.json', encoding='utf-8'))
print(f"Cache rDNS total   : {len(cache)}")
print(f"Avec PTR           : {sum(1 for v in cache.values() if v)}  ({sum(1 for v in cache.values() if v)/len(cache)*100:.1f}%)")

df = pd.read_csv('data/processed/ip_ml_features.csv').iloc[:14351].copy()
ips = df['target'].tolist()
in_cache = sum(1 for ip in ips if ip in cache)
print(f"IPs dataset initial dans cache : {in_cache}/{len(ips)}  ({in_cache/len(ips)*100:.1f}%)")

# /24 coverage
prefixes_all = {}
for ip in cache:
    parts = ip.split('.')
    if len(parts) != 4: continue
    p = '.'.join(parts[:3])
    prefixes_all.setdefault(p, []).append(ip)

sizes = [len(v) for v in prefixes_all.values()]
print(f"\nPrefixes /24 dans cache        : {len(prefixes_all)}")
print(f"Taille /24 median/max/mean     : {int(np.median(sizes))} / {max(sizes)} / {np.mean(sizes):.1f}")
print(f"/24 avec >= 4 voisins          : {sum(1 for s in sizes if s >= 4)}")
print(f"/24 avec >= 8 voisins          : {sum(1 for s in sizes if s >= 8)}")

df_prefixes = {}
for ip in ips:
    p = '.'.join(ip.split('.')[:3])
    df_prefixes.setdefault(p, []).append(ip)

cov4  = sum(1 for p in df_prefixes if len(prefixes_all.get(p, [])) >= 4)
cov8  = sum(1 for p in df_prefixes if len(prefixes_all.get(p, [])) >= 8)
print(f"\n/24 du dataset avec >=4 voisins cache : {cov4}/{len(df_prefixes)}  ({cov4/len(df_prefixes)*100:.1f}%)")
print(f"/24 du dataset avec >=8 voisins cache : {cov8}/{len(df_prefixes)}  ({cov8/len(df_prefixes)*100:.1f}%)")

# rdns_density depuis cache seul (sans nouveau lookup)
def rdns_density_from_cache(ip, cache, prefixes_all, min_neighbors=2):
    p = '.'.join(ip.split('.')[:3])
    neighbors = [x for x in prefixes_all.get(p, []) if x != ip]
    if len(neighbors) < min_neighbors:
        return None  # pas assez de voisins -> NaN
    has_ptr = sum(1 for n in neighbors if cache.get(n))
    return has_ptr / len(neighbors)

densities = [rdns_density_from_cache(ip, cache, prefixes_all) for ip in ips]
n_nan     = sum(1 for d in densities if d is None)
n_ok      = len(densities) - n_nan
print(f"\nrdns_density_24 (min 2 voisins) :")
print(f"  Calculable     : {n_ok}  ({n_ok/len(ips)*100:.1f}%)")
print(f"  NaN (< 2 vois) : {n_nan}  ({n_nan/len(ips)*100:.1f}%)")

vals = [d for d in densities if d is not None]
if vals:
    by_label = {0: [], 1: []}
    for ip, d in zip(ips, densities):
        lbl = int(df.loc[df['target']==ip, 'label'].iloc[0]) if d is not None else None
        if lbl is not None:
            by_label[lbl].append(d)
    print(f"  Moyenne label=0 (benignes)  : {np.mean(by_label[0]):.3f}")
    print(f"  Moyenne label=1 (malv)      : {np.mean(by_label[1]):.3f}")
    print(f"  --> Signal potentiel si difference > 0.15")

# ASN ip_count depuis le dataset lui-meme
asn_counts = df['asn'].value_counts().to_dict()
print(f"\nasn_ip_count (depuis dataset) :")
print(f"  ASN uniques : {df['asn'].nunique()}")
print(f"  Top 5 ASN par nb IPs : {list(asn_counts.items())[:5]}")
df['asn_ip_count'] = df['asn'].map(asn_counts)
print(f"  NaN asn_ip_count : {df['asn_ip_count'].isna().sum()}")
print(f"  Moyenne label=0 : {df[df['label']==0]['asn_ip_count'].mean():.1f}")
print(f"  Moyenne label=1 : {df[df['label']==1]['asn_ip_count'].mean():.1f}")
print(f"  --> Signal potentiel si difference significative")
