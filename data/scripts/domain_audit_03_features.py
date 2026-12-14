import pandas as pd
import numpy as np
import math
import re
from collections import Counter

df = pd.read_csv('data/datasets/dataset_domain_raw.csv')

# ============ FEATURES DÉRIVÉES POTENTIELLES ============
# Extraire le domaine normalisé pour analyse
def extract_registered_domain(target):
    t = str(target).lower().strip()
    t = re.sub(r'^(https?://)?(www\.)?', '', t)
    t = t.rstrip('/')
    t = t.split('/')[0].split('?')[0].split(':')[0]
    return t

def shannon_entropy(s):
    if not s or len(s) == 0:
        return 0.0
    freq = Counter(s)
    total = len(s)
    return -sum((c/total) * math.log2(c/total) for c in freq.values())

def count_digits(s):
    return sum(1 for c in s if c.isdigit())

def count_special_chars(s):
    return sum(1 for c in s if c in '-_.')

def get_tld(domain):
    parts = domain.split('.')
    return parts[-1] if len(parts) > 1 else ''

def get_sld(domain):
    parts = domain.split('.')
    return parts[-2] if len(parts) > 1 else domain

df['domain_clean'] = df['target'].apply(extract_registered_domain)
df['subdomain_count'] = df['domain_clean'].apply(lambda x: max(0, len(x.split('.')) - 2))
df['domain_len'] = df['domain_clean'].apply(len)
df['hostname_len'] = df['domain_clean'].apply(lambda x: len(x.split('.')[0]) if '.' in x else len(x))
df['num_digits'] = df['domain_clean'].apply(count_digits)
df['num_special'] = df['domain_clean'].apply(count_special_chars)
df['entropy'] = df['domain_clean'].apply(lambda x: shannon_entropy(x.replace('.', '')))
df['tld'] = df['domain_clean'].apply(get_tld)
df['sld'] = df['domain_clean'].apply(get_sld)
df['has_ip_pattern'] = df['domain_clean'].apply(lambda x: 1 if re.match(r'^\d+\.\d+\.\d+\.\d+', x) else 0)
df['num_subdomains'] = df['domain_clean'].apply(lambda x: len(x.split('.')) - 2 if len(x.split('.')) > 2 else 0)

# ============ ANALYSE DES COLONNES ORIGINALES ============
print("=== ANALYSE DES COLONNES ORIGINALES ===\n")

for col in df.columns:
    if col in ['domain_clean', 'subdomain_count', 'domain_len', 'hostname_len',
               'num_digits', 'num_special', 'entropy', 'tld', 'sld',
               'has_ip_pattern', 'num_subdomains']:
        continue
    n_unique = df[col].nunique(dropna=False)
    missing_pct = df[col].isna().mean() * 100
    ex = df[col].dropna().head(3).tolist()
    l0 = df[df['label']==0][col].value_counts(dropna=False).head(3).to_dict()
    l1 = df[df['label']==1][col].value_counts(dropna=False).head(3).to_dict()
    print(f"COLUMN: {col}")
    print(f"  n_unique: {n_unique}  |  missing: {missing_pct:.1f}%")
    print(f"  examples: {ex}")
    print(f"  label=0 top: {l0}")
    print(f"  label=1 top: {l1}")
    print()

# ============ ANALYSE DES FEATURES DÉRIVÉES ============
print("=== ANALYSE DES FEATURES DÉRIVÉES (candidates ML) ===\n")

derived_cols = ['domain_len','hostname_len','subdomain_count','num_digits',
                'num_special','entropy','has_ip_pattern']

for col in derived_cols:
    missing_pct = df[col].isna().mean() * 100
    l0 = df[df['label']==0][col].describe()[['mean','std','min','max']]
    l1 = df[df['label']==1][col].describe()[['mean','std','min','max']]
    print(f"FEATURE: {col}")
    print(f"  missing: {missing_pct:.1f}%")
    print(f"  label=0: mean={l0['mean']:.2f} std={l0['std']:.2f} min={l0['min']:.0f} max={l0['max']:.0f}")
    print(f"  label=1: mean={l1['mean']:.2f} std={l1['std']:.2f} min={l1['min']:.0f} max={l1['max']:.0f}")
    print()

# ============ TLD DISTRIBUTION ============
print("=== TLD DISTRIBUTION (top 15 par label) ===")
tld_by_label = pd.crosstab(df['tld'], df['label'], margins=True).sort_values('All', ascending=False)
print(tld_by_label.head(20).to_string())

print()
print("=== TLD DISTRIBUTION PAR SOURCE (top 10) ===")
tld_by_source = pd.crosstab(df['tld'], df['source']).sort_values('tranco', ascending=False)
print(tld_by_source.head(15).to_string())
