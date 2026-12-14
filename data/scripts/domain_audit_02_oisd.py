import pandas as pd
import numpy as np

df = pd.read_csv('data/datasets/dataset_domain_raw.csv')

# ============ AUDIT OISD ============
oisd = df[df['source'] == 'oisd'].copy()
print("=== AUDIT OISD ===")
print("Total OISD:", len(oisd))
print()

print("--- Threat Category ---")
print(oisd['threat_category'].value_counts(dropna=False))
print()

print("--- Threat Type ---")
print(oisd['threat_type'].value_counts(dropna=False))
print()

print("--- Malware Family ---")
print(oisd['malware_family'].value_counts(dropna=False).head(10))
print()

print("--- Confidence Level ---")
print(oisd['confidence_level'].describe())
print()

print("--- Tags ---")
print(oisd['tags'].value_counts(dropna=False).head(10))
print()

# ============ AUDIT PAR SOURCE ============
print("=== AUDIT PAR SOURCE (catégories) ===")
sources = ['threatfox', 'urlhaus', 'urlhaus_full', 'openphish', 'edgephish', 'cybercrime_tracker']

for src in sources:
    sub = df[df['source'] == src]
    print(f"\n--- {src.upper()} (n={len(sub)}) ---")
    print("Threat Category:")
    print(sub['threat_category'].value_counts(dropna=False))
    print("Threat Type:")
    print(sub['threat_type'].value_counts(dropna=False))

# ============ MATRICE SOURCE x THREAT_CATEGORY ============
print()
print("=== MATRICE SOURCE x THREAT_CATEGORY ===")
matrix = pd.crosstab(df['source'], df['threat_category'], dropna=False, margins=True)
print(matrix.to_string())
