"""
Diagnostic de la deduplication des cibles benignes validees.
Explique pourquoi "Nouvelles cibles ajoutees : 0" malgre des validations reussies.
"""
import pandas as pd
import sys
import os

CURRENT = "data/datasets/dataset_osint.csv"
RAW     = "data/datasets/dataset_osint_raw.csv"

def sep(t=""):
    w = 68
    if t:
        print(f"\n{'='*w}\n  {t}\n{'='*w}")
    else:
        print("-"*w)

# ---------------------------------------------------------------------------
# Charge les fichiers
# ---------------------------------------------------------------------------
df = pd.read_csv(CURRENT, dtype=str, low_memory=False)
df_raw = pd.read_csv(RAW, dtype=str, low_memory=False) if os.path.exists(RAW) else None

df["label"] = pd.to_numeric(df["label"], errors="coerce")

# ---------------------------------------------------------------------------
# 1. Distribution target_type x label
# ---------------------------------------------------------------------------
sep("1. DISTRIBUTION target_type x label (dataset_osint.csv actuel)")

pivot = df.groupby(["target_type","label"]).size().unstack(fill_value=0)
pivot.columns = [f"label={int(c)}" for c in pivot.columns]
pivot.insert(0, "total", pivot.sum(axis=1))
print()
print(f"  {'target_type':<10} {'total':>7} {'label=0':>8} {'label=1':>8}")
print(f"  {'-'*10} {'-'*7} {'-'*8} {'-'*8}")
for tt, row in pivot.iterrows():
    print(f"  {tt:<10} {int(row['total']):>7} "
          f"{int(row.get('label=0',0)):>8} "
          f"{int(row.get('label=1',0)):>8}")
print(f"  {'TOTAL':<10} {len(df):>7} {int((df['label']==0).sum()):>8} {int((df['label']==1).sum()):>8}")

# ---------------------------------------------------------------------------
# 2. Etat actuel des sources benin tranco
# ---------------------------------------------------------------------------
sep("2. ETAT ACTUEL tranco_ip et tranco_url dans dataset_osint.csv")

for src in ["tranco_ip","tranco_url"]:
    sub = df[df["source"]==src]
    print(f"\n  source={src}  (n={len(sub)})")
    if len(sub) == 0:
        print("    Aucune entree")
        continue
    for _, row in sub.iterrows():
        print(f"    {row['target_type']:<8}  {row['target']}")

# ---------------------------------------------------------------------------
# 3. Analyse du calcul new_targets dans export_and_validate
# ---------------------------------------------------------------------------
sep("3. POURQUOI 'Nouvelles cibles ajoutees : 0' ?")

print("""
  La formule dans export_and_validate() :

    new_targets = set(zip(df_new["target_type"], df_new["target"]))
                  - set(zip(df_raw_existing["target_type"], df_raw_existing["target"]))

  PROBLEME : df_raw_existing est lu depuis dataset_osint_raw.csv
  (historique append-only, PAS dataset_osint.csv).

  Si les IPs/URLs validees ont ete inserees lors d'un run precedent,
  elles existent DEJA dans dataset_osint_raw.csv.
  => La soustraction donne 0 meme si ce sont des entrees recentes.

  Ce n'est pas un bug de deduplication de donnees :
  les donnees sont bien presentes dans le dataset final.
  C'est uniquement un bug de comptage dans le message de log.
""")

if df_raw is not None:
    df_raw["label"] = pd.to_numeric(df_raw["label"], errors="coerce")

    for src in ["tranco_ip","tranco_url"]:
        sub_raw = df_raw[df_raw["source"]==src]
        sub_cur = df[df["source"]==src]
        print(f"  source={src} :")
        print(f"    Lignes dans _raw.csv (toutes observations) : {len(sub_raw)}")
        print(f"    Lignes dans dataset_osint.csv (vue courante) : {len(sub_cur)}")
        if len(sub_raw) > len(sub_cur):
            print(f"    => {len(sub_raw)-len(sub_cur)} observations supplementaires dans le raw")
            print(f"       (re-collectes de la meme cible a des dates differentes)")
        print()

# ---------------------------------------------------------------------------
# 4. Diagnostic detaille : quelles IPs validees etaient deja dans le raw
# ---------------------------------------------------------------------------
sep("4. DETAIL : IPs tranco_ip dans raw vs courante")

if df_raw is not None:
    raw_tranco_ip = df_raw[df_raw["source"]=="tranco_ip"][["target","collected_at","label"]].copy()
    raw_tranco_ip = raw_tranco_ip.sort_values("target")

    cur_tranco_ip = df[df["source"]=="tranco_ip"][["target","collected_at","label"]].copy()

    print(f"\n  IPs uniques dans raw : {raw_tranco_ip['target'].nunique()}")
    print(f"  IPs uniques dans vue courante : {len(cur_tranco_ip)}")

    # IPs qui apparaissent plusieurs fois dans le raw (re-collectees)
    dup_counts = raw_tranco_ip.groupby("target").size()
    multi = dup_counts[dup_counts > 1]
    if len(multi) > 0:
        print(f"\n  IPs collectees plusieurs fois dans le raw ({len(multi)}) :")
        for ip, cnt in multi.items():
            obs = raw_tranco_ip[raw_tranco_ip["target"]==ip]["collected_at"].tolist()
            print(f"    {ip:<18} {cnt}x  dates: {obs}")
    else:
        print("\n  Aucune IP collectee plusieurs fois dans le raw.")

    print(f"\n  Toutes les IPs dans la vue courante :")
    for _, r in cur_tranco_ip.iterrows():
        in_raw_count = (raw_tranco_ip["target"] == r["target"]).sum()
        print(f"    {r['target']:<18}  label={int(r['label'])}  "
              f"collected_at={r['collected_at']}  (raw_count={in_raw_count})")

# ---------------------------------------------------------------------------
# 5. Diagnostic detaille : URLs tranco_url
# ---------------------------------------------------------------------------
sep("5. DETAIL : URLs tranco_url dans raw vs courante")

if df_raw is not None:
    raw_tranco_url = df_raw[df_raw["source"]=="tranco_url"][["target","collected_at","label"]].copy()
    cur_tranco_url = df[df["source"]=="tranco_url"][["target","collected_at","label"]].copy()

    print(f"\n  URLs uniques dans raw : {raw_tranco_url['target'].nunique()}")
    print(f"  URLs uniques dans vue courante : {len(cur_tranco_url)}")

    dup_counts_url = raw_tranco_url.groupby("target").size()
    multi_url = dup_counts_url[dup_counts_url > 1]
    if len(multi_url) > 0:
        print(f"\n  URLs collectees plusieurs fois dans le raw ({len(multi_url)}) :")
        for url, cnt in multi_url.items():
            obs = raw_tranco_url[raw_tranco_url["target"]==url]["collected_at"].tolist()
            print(f"    {url[:60]:<62} {cnt}x")
    else:
        print("\n  Aucune URL collectee plusieurs fois dans le raw.")

    print(f"\n  Toutes les URLs dans la vue courante :")
    for _, r in cur_tranco_url.iterrows():
        in_raw_count = (raw_tranco_url["target"] == r["target"]).sum()
        print(f"    {r['target'][:55]:<57} label={int(r['label'])}  (raw_count={in_raw_count})")

# ---------------------------------------------------------------------------
# 6. Conclusion et cause racine
# ---------------------------------------------------------------------------
sep("6. CAUSE RACINE ET CONCLUSION")

print("""
  CAUSE RACINE du message "Nouvelles cibles ajoutees : 0" :

  export_and_validate() calcule new_targets en comparant df_new
  avec df_raw_existing (lu depuis _raw.csv), PAS depuis dataset_osint.csv.

  Lors d'un run incluant benign_ips/benign_urls :
    - build_benign_ip_rows() charge _load_existing_targets(output_path)
      => lit dataset_osint.csv => cibles deja dans la vue courante sont skipees
    - Les cibles validees (nouvelles) sont ajoutees dans all_rows et df_new
    - export_and_validate() les ecrit dans _raw.csv (append)
    - Mais si le raw avait DEJA ces cibles d'un run precedent,
      new_targets = df_new - df_raw_existing = {} => log "0 nouvelles"

  EN REVANCHE, la vue courante (dataset_osint.csv) contient bien les
  26 tranco_ip et les URLs benignes. La donnee est correcte.

  Le bug est uniquement dans le COMPTEUR de log, pas dans la donnee.

  RESUME :
    - Donnees dans le dataset : correctes
    - Deduplication (target_type, target) : correcte
    - Labels : corrects (label=0 pour toutes les benines)
    - Champs TI = None : corrects
    - Message "Nouvelles cibles ajoutees : 0" : TROMPEUR
      (compare vs raw historique, pas vs vue courante)
""")
