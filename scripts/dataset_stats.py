import pandas as pd

df = pd.read_csv('data/datasets/dataset_osint.csv')

print('=== DATASET OSINT - STATISTIQUES ===')
print('Cibles uniques     :', df['target'].nunique())
print('Total lignes       :', len(df))
print()

label_counts = df['label'].value_counts().sort_index()
print('--- Labels ---')
print('label=0 (benign)   :', label_counts.get(0, 0))
print('label=1 (malicious):', label_counts.get(1, 0))
print()

print('--- Repartition par source ---')
for src, cnt in df['source'].value_counts().items():
    print(' ', src.ljust(30), cnt)
print()

print('--- Repartition par target_type ---')
for tt, cnt in df['target_type'].value_counts().items():
    print(' ', tt.ljust(30), cnt)
print()

print('--- Taux de valeurs manquantes ---')
missing = (df.isnull().sum() / len(df) * 100).sort_values(ascending=False)
for col, pct in missing.items():
    print(' ', col.ljust(45), str(round(pct, 1)).rjust(5), '%')
print()

dupes = df.duplicated(subset=['target']).sum()
print('--- Doublons ---')
print('Doublons (target)  :', dupes)
print()

df['collected_at'] = pd.to_datetime(df['collected_at'])
latest = df['collected_at'].max()
new_targets = df[df['collected_at'] >= latest - pd.Timedelta(hours=24)]['target'].nunique()
print('--- Nouvelles cibles (24h) ---')
print('Nouvelles cibles   :', new_targets)
print('Derniere collecte  :', latest)
