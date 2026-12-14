import pandas as pd
import numpy as np

df = pd.read_csv('data/datasets/dataset_domain_raw.csv')

# ============ NORMALISATION ============
df['target_norm'] = (
    df['target']
    .str.lower()
    .str.strip()
    .str.replace(r'^(https?://)?(www\.)?', '', regex=True)
    .str.rstrip('/')
)

# ============ DOUBLONS EXACTS ============
exact_dup_count = df['target'].duplicated().sum()
print("=== 1. DUPLICATES EXACT (target brut) ===")
print("Targets dupliquées:", exact_dup_count)

# ============ DOUBLONS APRÈS NORMALISATION ============
norm_dup_count = df['target_norm'].duplicated().sum()
print()
print("=== 2. DUPLICATES APRÈS NORMALISATION ===")
print("Targets normalisées dupliquées:", norm_dup_count)
print("Supplémentaires vs exact:", norm_dup_count - exact_dup_count)

# ============ DOUBLONS ENTRE SOURCES ============
print()
print("=== 3. DOUBLONS ENTRE SOURCES (même target_norm, sources différentes) ===")
cross_source = df[df.duplicated(subset=['target_norm'], keep=False)].groupby('target_norm')['source'].nunique()
multi_source = cross_source[cross_source > 1]
print("Targets présentes dans plusieurs sources:", len(multi_source))
if len(multi_source) > 0:
    top5 = multi_source.index[:5]
    examples = df[df['target_norm'].isin(top5)][['target_norm','source','label','threat_category']].sort_values('target_norm')
    print(examples.to_string())

# ============ COLLISIONS LABEL 0/1 ============
print()
print("=== 4. COLLISIONS LABEL 0/1 ===")
label_per_target = df.groupby('target_norm')['label'].nunique()
collisions = label_per_target[label_per_target > 1]
print("Nombre de collisions bénin/malveillant:", len(collisions))
if len(collisions) > 0:
    collision_df = df[df['target_norm'].isin(collisions.index)][
        ['target','target_norm','source','label','threat_category']
    ].sort_values('target_norm')
    print(collision_df.to_string())

# ============ VÉRIFICATION DATASET FINAL ============
print()
print("=== 5. VÉRIFICATION: aucun target_norm avec label 0 ET 1 simultanément ===")
label_check = df.groupby('target_norm')['label'].apply(lambda x: sorted(x.unique().tolist()))
bad = label_check[label_check.apply(lambda x: 0 in x and 1 in x)]
print("Violations trouvées:", len(bad))
if len(bad) > 0:
    print(bad)
