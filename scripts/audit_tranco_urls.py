"""
Audit des URLs bénignes Tranco disponibles vs déjà utilisées.
"""
import pandas as pd
import csv
import os

CURRENT    = "data/datasets/dataset_osint.csv"
TRANCO_CSV = "data/raw/tranco.csv"

# --- URLs bénignes déjà dans le dataset ---
df = pd.read_csv(CURRENT, dtype=str)
df["label"] = pd.to_numeric(df["label"], errors="coerce")

benign_urls = df[(df["target_type"] == "url") & (df["label"] == 0)]["target"].str.strip().tolist()

# Extraire les domaines depuis les URLs bénignes (https://<domain>/)
used_domains = set()
for url in benign_urls:
    domain = url.replace("https://", "").replace("http://", "").rstrip("/")
    used_domains.add(domain.lower())

print(f"URLs bénignes actuelles dans le dataset : {len(benign_urls)}")
print(f"Domaines Tranco déjà utilisés           : {len(used_domains)}")

# --- Domaines disponibles dans Tranco ---
tranco_domains = []
if os.path.exists(TRANCO_CSV):
    with open(TRANCO_CSV, encoding="utf-8") as f:
        reader = csv.reader(f)
        for row in reader:
            if len(row) >= 2:
                tranco_domains.append(row[1].strip().lower())

print(f"Domaines dans tranco.csv                : {len(tranco_domains)}")

# --- Candidats non encore utilisés ---
new_candidates = [d for d in tranco_domains if d not in used_domains]
print(f"Candidats Tranco non encore utilisés    : {len(new_candidates)}")
print()

# --- Estimation réaliste (taux rejet ~50%) ---
taux_validation = 0.50
estimé_valides = int(len(new_candidates) * taux_validation)
print(f"Estimation URLs bénignes obtenues si on teste tous ({taux_validation*100:.0f}% validées) : ~{estimé_valides}")
print()

# --- Peut-on obtenir 30-50 nouvelles URLs ? ---
needed_candidates = int(50 / taux_validation)  # candidats pour 50 validées
print(f"Candidats nécessaires pour ~50 nouvelles URLs bénignes : ~{needed_candidates}")

if len(new_candidates) >= needed_candidates:
    print(f"=> OUI, suffisamment de candidats disponibles ({len(new_candidates)} >= {needed_candidates})")
elif len(new_candidates) >= int(30 / taux_validation):
    print(f"=> PEUT-ÊTRE, candidats suffisants pour ~30 nouvelles URLs ({len(new_candidates)} candidats)")
else:
    print(f"=> NON, candidats insuffisants ({len(new_candidates)} < {needed_candidates})")
    print("   Il faudrait télécharger une liste Tranco plus grande (top 2k-5k)")

print()
print("Premiers 20 candidats disponibles :")
for d in new_candidates[:20]:
    print(f"  https://{d}/")

# --- Résumé de la situation URL ---
print()
print("=== RÉSUMÉ ===")
n_url_mal = int(df[(df["target_type"]=="url") & (df["label"]==1)].shape[0])
n_url_ben = len(benign_urls)
print(f"URLs malveillantes : {n_url_mal}")
print(f"URLs bénignes      : {n_url_ben}")
print(f"Ratio ben/malic    : {n_url_ben/max(n_url_mal,1)*100:.1f}%")
print(f"Cible +50 bénignes => ratio cible : {(n_url_ben+50)/max(n_url_mal,1)*100:.1f}%")
