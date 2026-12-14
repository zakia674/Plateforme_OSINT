"""
Vérifie quelles URLs du run récent étaient déjà dans le dataset.
"""
import pandas as pd
import csv

CURRENT    = "data/datasets/dataset_osint.csv"
TRANCO_CSV = "data/raw/tranco.csv"

df = pd.read_csv(CURRENT, dtype=str)
df["label"] = pd.to_numeric(df["label"], errors="coerce")

# URLs bénignes actuelles
benign_urls = set(df[(df["target_type"]=="url") & (df["label"]==0)]["target"].str.strip())
all_urls    = set(df[df["target_type"]=="url"]["target"].str.strip())

print(f"URLs totales dans dataset     : {len(all_urls)}")
print(f"  dont bénignes (label=0)     : {len(benign_urls)}")
print(f"  dont malveillantes (label=1): {len(all_urls) - len(benign_urls)}")
print()

# Domaines Tranco
tranco = []
with open(TRANCO_CSV, encoding="utf-8") as f:
    reader = csv.reader(f)
    for row in reader:
        if len(row) >= 2:
            tranco.append(row[1].strip().lower())

# Les 200 premiers domaines Tranco → candidats utilisés dans ce run
# (tranco_limit par défaut dans build_benign_url_rows = benign_urls*3 = 150)
candidates_this_run = [f"https://{d}/" for d in tranco[100:300]]  # après les 100 déjà utilisés

already_in = [u for u in candidates_this_run if u in all_urls]
truly_new  = [u for u in candidates_this_run if u not in all_urls]

print(f"Candidats testés ce run (tranco 101-300) : {len(candidates_this_run)}")
print(f"  déjà présents dans dataset             : {len(already_in)}")
print(f"  réellement nouveaux                    : {len(truly_new)}")
print()

if already_in:
    print("URLs déjà présentes :")
    for u in already_in[:20]:
        row = df[df["target"]== u].iloc[0] if not df[df["target"]==u].empty else None
        if row is not None:
            print(f"  {u[:55]:<57}  label={row['label']}  source={row['source']}")

print()
print("=> Le run a validé des URLs déjà dans le dataset via le cache VT.")
print("   _load_existing_targets() lit dataset_osint.csv AVANT l'enrichissement.")
print("   Mais si une URL est dans le cache VT ET dans le dataset,")
print("   elle passe la validation et est retournée — mais export_and_validate")
print("   la déduplique et ne l'ajoute pas (elle existe déjà).")
print()
print("Source des URLs bénignes dans le dataset:")
src_counts = df[(df["target_type"]=="url") & (df["label"]==0)]["source"].value_counts()
print(src_counts.to_string())
