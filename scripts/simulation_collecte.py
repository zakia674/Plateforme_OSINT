"""
Simulation de collecte ciblée — aucune donnée modifiée.
"""
import pandas as pd
import csv
import os

CURRENT    = "data/datasets/dataset_osint.csv"
TRANCO_CSV = "data/raw/tranco.csv"

df = pd.read_csv(CURRENT, dtype=str)
df["label"] = pd.to_numeric(df["label"], errors="coerce")

def sep(t):
    print(f"\n{'='*65}\n  {t}\n{'='*65}")

# ---------------------------------------------------------------------------
# 1. État actuel
# ---------------------------------------------------------------------------
sep("1. ÉTAT ACTUEL")

stats = {}
for tt in ["domain","ip","url"]:
    sub = df[df["target_type"]==tt]
    n0 = int((sub["label"]==0).sum())
    n1 = int((sub["label"]==1).sum())
    stats[tt] = {"total": len(sub), "ben": n0, "mal": n1,
                 "pct_mal": n1/max(len(sub),1)*100}

print(f"\n  {'type':<10} {'total':>7} {'ben':>7} {'mal':>7} {'%mal':>7}")
print(f"  {'-'*10} {'-'*7} {'-'*7} {'-'*7} {'-'*7}")
for tt, s in stats.items():
    print(f"  {tt:<10} {s['total']:>7} {s['ben']:>7} {s['mal']:>7} {s['pct_mal']:>6.1f}%")
print(f"  TOTAL      {len(df):>7} {int((df['label']==0).sum()):>7} {int((df['label']==1).sum()):>7}")

# ---------------------------------------------------------------------------
# 2. Objectifs et delta nécessaire
# ---------------------------------------------------------------------------
sep("2. OBJECTIFS ET DELTA NÉCESSAIRE")

targets = {
    "ip_ben":   {"cible_min": 180, "cible_max": 200,
                 "actuel": stats["ip"]["ben"]},
    "url_ben":  {"cible_min": 180, "cible_max": 200,
                 "actuel": stats["url"]["ben"]},
    "dom_mal":  {"cible_min": 450, "cible_max": 500,
                 "actuel": stats["domain"]["mal"]},
}

print()
for key, t in targets.items():
    delta_min = max(0, t["cible_min"] - t["actuel"])
    delta_max = max(0, t["cible_max"] - t["actuel"])
    t["delta_min"] = delta_min
    t["delta_max"] = delta_max
    status = "OK" if delta_min == 0 else f"+{delta_min} à +{delta_max} nécessaires"
    print(f"  {key:<12}  actuel={t['actuel']:<4}  cible={t['cible_min']}-{t['cible_max']}  => {status}")

# ---------------------------------------------------------------------------
# 3. Taux de validation observés
# ---------------------------------------------------------------------------
sep("3. TAUX DE VALIDATION OBSERVÉS (données historiques)")

print("""
  Taux observés lors des collectes précédentes :

  IP bénignes (tranco_ip) :
    VT rejet        : ~10%  (vt_malicious ou vt_suspicious > 0)
    AbuseIPDB rejet : ~16%  (abuse_score > 0)
    Doublons DNS    : ~5%   (même IP résolue depuis plusieurs domaines)
    Taux net validé : ~69%  => 1 candidat IP sur ~1.45 est validé
    Note : si dataset_path corrigé, 0 doublon dataset

  URL bénignes (tranco_url) :
    VT rejet        : ~6%   (vt_malicious ou vt_suspicious > 0)
    Doublons dataset: 0%    (bug corrigé)
    Taux net validé : ~94%  => presque tous les candidats non-cachés passent
    Note : cache VT accélère mais ne crée plus de faux doublons
""")

# ---------------------------------------------------------------------------
# 4. Candidats nécessaires
# ---------------------------------------------------------------------------
sep("4. CANDIDATS NÉCESSAIRES")

# IP bénignes
ip_needed     = targets["ip_ben"]["delta_max"]    # 66
ip_rate       = 0.69                               # taux validation net
ip_candidates = int(ip_needed / ip_rate * 1.2)    # marge +20%
ip_tranco     = ip_candidates * 3                  # résolution DNS (1 IP par domaine)

# URL bénignes
url_needed    = targets["url_ben"]["delta_max"]    # 50
url_rate      = 0.94
url_candidates= int(url_needed / ip_rate * 1.2)   # marge
url_tranco    = url_candidates + 150               # 150 déjà utilisés dans dataset

# Domaines malveillants (ThreatFox)
dom_needed    = targets["dom_mal"]["delta_max"]    # ~150
# ThreatFox taux : ~63% domaines enrichis sans timeout sur 50 max
# En pratique : 50 domaines / run, plusieurs runs nécessaires
dom_runs      = -(-dom_needed // 50)               # ceil division

print(f"""
  IP bénignes (+{ip_needed}) :
    Taux validation : {ip_rate*100:.0f}%
    Candidats bruts nécessaires : ~{ip_candidates}
    Domaines Tranco à charger   : ~{ip_tranco} (résolution DNS)
    Commande estimée : --benign-ips {ip_needed} (tranco_limit auto={ip_tranco})

  URL bénignes (+{url_needed}) :
    Taux validation : {url_rate*100:.0f}%
    Candidats bruts nécessaires : ~{url_candidates}
    Tranco limit nécessaire     : ~{url_tranco} (dépasse les {150} déjà utilisés)
    Commande estimée : --benign-urls {url_needed} (tranco_limit auto={max(url_tranco, 600)})

  Domaines malveillants (+{dom_needed}) :
    Source : ThreatFox (domaines)
    Taux enrichissement : ~70% (timeouts, WHOIS lent, etc.)
    Runs nécessaires    : ~{dom_runs} runs de --max-domains 50 chacun
    Commande estimée    : --max-domains 50 --max-ips 0 --no-urlhaus --no-safe (×{dom_runs})
""")

# ---------------------------------------------------------------------------
# 5. Disponibilité des candidats
# ---------------------------------------------------------------------------
sep("5. DISPONIBILITÉ DES CANDIDATS TRANCO")

# Charger Tranco
tranco = []
if os.path.exists(TRANCO_CSV):
    with open(TRANCO_CSV, encoding="utf-8") as f:
        for row in csv.reader(f):
            if len(row) >= 2:
                tranco.append(row[1].strip().lower())

existing_urls = set(df[df["target_type"]=="url"]["target"].str.strip())
existing_ips  = set(df[df["target_type"]=="ip"]["target"].str.strip())

# URLs Tranco pas encore dans dataset
new_url_cands = [f"https://{d}/" for d in tranco if f"https://{d}/" not in existing_urls]

print(f"""
  Fichier Tranco : {len(tranco)} domaines disponibles
  URLs déjà dans dataset : {len(existing_urls)}
  Candidats URL nouveaux (top Tranco non-utilisés) : {len(new_url_cands)}
  Suffisant pour +{url_needed} URLs ? {"OUI" if len(new_url_cands) >= url_candidates else "NON"}

  IPs : résolution DNS à la volée → disponibilité non bornée par Tranco
  (chaque domaine Tranco non encore résolu peut donner une IP nouvelle)
  Domaines Tranco disponibles pour résolution : {len(tranco) - 150} (après les ~150 déjà utilisés)
""")

# ThreatFox domaines
tf_dom_existing = int(stats["domain"]["mal"])
print(f"  Domaines malveillants actuels (ThreatFox) : {tf_dom_existing}")
print(f"  ThreatFox liste fraîche à chaque run — pas de limite de candidats")
print(f"  Attention : ThreatFox peut renvoyer des domaines déjà collectés")
print(f"  => Le pipeline déduplique automatiquement via (target_type, target)")

# ---------------------------------------------------------------------------
# 6. Distribution estimée après collecte
# ---------------------------------------------------------------------------
sep("6. DISTRIBUTION FINALE ESTIMÉE")

est = {
    "domain": {"ben": stats["domain"]["ben"],
               "mal": stats["domain"]["mal"] + targets["dom_mal"]["delta_max"]},
    "ip":     {"ben": stats["ip"]["ben"] + targets["ip_ben"]["delta_max"],
               "mal": stats["ip"]["mal"]},
    "url":    {"ben": stats["url"]["ben"] + targets["url_ben"]["delta_max"],
               "mal": stats["url"]["mal"]},
}

total_ben = sum(v["ben"] for v in est.values())
total_mal = sum(v["mal"] for v in est.values())
total     = total_ben + total_mal

print(f"\n  {'type':<10} {'ben':>7} {'mal':>7} {'total':>7} {'%mal':>7}")
print(f"  {'-'*10} {'-'*7} {'-'*7} {'-'*7} {'-'*7}")
for tt, v in est.items():
    tot = v["ben"] + v["mal"]
    pct = v["mal"] / max(tot,1) * 100
    print(f"  {tt:<10} {v['ben']:>7} {v['mal']:>7} {tot:>7} {pct:>6.1f}%")
print(f"  {'TOTAL':<10} {total_ben:>7} {total_mal:>7} {total:>7} "
      f"{total_mal/max(total,1)*100:>6.1f}%")

print(f"""
  Ratio bénin/malveillant estimé : {total_ben/max(total_mal,1):.2f}x
  (actuellement {int((df['label']==0).sum())}/{int((df['label']==1).sum())} = {int((df['label']==0).sum())/max(int((df['label']==1).sum()),1):.2f}x)
""")

# ---------------------------------------------------------------------------
# 7. Recommandation
# ---------------------------------------------------------------------------
sep("7. RECOMMANDATION")

print(f"""
  CONCLUSION :

  1. IP bénignes (+{ip_needed}) :
     Faisable. ~{ip_candidates} candidats DNS suffisent, taux de validation ~69%.
     Commande : --benign-ips {ip_needed} --benign-urls 0

  2. URL bénignes (+{url_needed}) :
     Faisable. {len(new_url_cands)} candidats Tranco disponibles >> {url_candidates} nécessaires.
     Cache VT accélère la collecte (domaines top-Tranco déjà connus de VT).
     Commande : --benign-urls {url_needed} --benign-ips 0

  3. Domaines malveillants (+{dom_needed}) :
     ATTENTION : ThreatFox fournit des IOC frais à chaque run MAIS
     les domaines déjà collectés sont dédupliqués automatiquement.
     Le pipeline ThreatFox limite à --max-domains N par run.
     Pour +{dom_needed} : prévoir {dom_runs} runs × 50 domaines, avec risque que
     ThreatFox retourne des domaines déjà dans le dataset.
     Recommandation : tester 1 run de --max-domains 150 d'abord et
     vérifier combien de nouveaux domaines sont réellement ajoutés.

  ORDRE RECOMMANDÉ :
    1. Run IP + URL bénignes (1 seule commande, rapide)
    2. Run domaines malveillants (vérifier l'ajout net avant de relancer)
    3. Analyse finale de représentativité avant ML

  Commande combinée IP + URL :
  venv\\Scripts\\python generate_dataset.py \\
    --no-urlhaus --no-safe --no-tranco --max-ips 0 --max-domains 0 \\
    --benign-urls {url_needed} --benign-ips {ip_needed} --concurrency 3
""")
