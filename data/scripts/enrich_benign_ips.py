"""
enrich_benign_ips.py
=====================
Enrichissement des IP benignes par extension Tranco rangs 5001-20000.

Objectif : augmenter la couverture des profils sous-representes :
  - asn_type=unknown
  - has_reverse_dns=0 / reverse_dns_pattern=none

Critere de reentrainement : +50% sur asn_unk ET/OU no_rdns vs dataset actuel.

Protocole :
  1. Resoudre Tranco rangs 5001-20000 (ThreadPool 64, timeout 1.5s).
  2. Exclure : IP deja presentes, IP Feodo, IP privees/reservees.
  3. Appliquer GeoLite2 offline pour features.
  4. rDNS depuis cache existant + nouveaux lookups.
  5. Mesurer le gain sur les profils cibles.
  6. Decider du reentrainement selon le critere.
  7. Si reentrainement : refaire exactement la procedure ML validee.

Controle qualite :
  - Domaine resolu DNS IPv4 -> conserve
  - Domaine non-resolu -> exclu
  - Parking/expired : NON verifie (pas d'acces HTTP) -> documente comme limite
  - IP deja dans le dataset -> exclu (doublon)
  - IP Feodo -> exclue
  - IP non-routable -> exclue
"""

import csv, io, ipaddress, json, re, socket, time, collections
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import pandas as pd
import numpy as np

ROOT          = Path(__file__).resolve().parent.parent.parent
IN_FEAT       = ROOT / "data/processed/ip_ml_features.csv"
IN_TRANCO     = ROOT / "data/raw/tranco.csv"
IN_FEODO      = ROOT / "data/raw/feodo/ipblocklist_aggressive (2).csv"
RDNS_CACHE    = ROOT / "data/processed/rdns_cache.json"
MMDB_ASN      = ROOT / "data/raw/maxmind/GeoLite2-ASN.mmdb"
MMDB_COUNTRY  = ROOT / "data/raw/maxmind/GeoLite2-Country.mmdb"
OUT_FEAT      = ROOT / "data/processed/ip_ml_features.csv"   # mis a jour in-place
OUT_BENIGN_NEW= ROOT / "data/processed/ips_benign_enriched.csv"
OUT_REPORT    = ROOT / "data/processed/ip_enrichment_report.md"

TRANCO_START  = 5001
TRANCO_END    = 20000
IP_RE         = re.compile(r"^\d{1,3}(\.\d{1,3}){3}$")

PRIVATE_NETS = [
    ipaddress.ip_network(n) for n in [
        "10.0.0.0/8","172.16.0.0/12","192.168.0.0/16",
        "127.0.0.0/8","169.254.0.0/16","224.0.0.0/4",
        "240.0.0.0/4","0.0.0.0/8","100.64.0.0/10",
        "192.0.2.0/24","198.51.100.0/24","203.0.113.0/24",
        "192.0.0.0/24","198.18.0.0/15",
    ]
]

CLOUD_ASNS = {16509,14618,15169,396982,8075,3598,8068,13335,209242,
              20940,16625,54113,16276,24940,14061,63949,20473}

PTR_PATTERNS = [
    (re.compile(r"amazonaws|\.aws\.|ec2-",re.I),               "cloud_aws"),
    (re.compile(r"googleusercontent|\.gcp\.|compute\.internal",re.I),"cloud_gcp"),
    (re.compile(r"\.azure\.|microsoft\.com|\.msn\.com",re.I),  "cloud_azure"),
    (re.compile(r"cloudflare",re.I),                           "cloud_cf"),
    (re.compile(r"akamai|akam\.net|akamaiedge",re.I),          "cloud_akamai"),
    (re.compile(r"fastly",re.I),                               "cloud_fastly"),
    (re.compile(r"ovh\.|hetzner|digitalocean|linode|vultr",re.I),"hosting"),
    (re.compile(r"static|fixed|dedicated|\.server\.|vps",re.I),"hosting"),
    (re.compile(r"dsl|cable|adsl|ftth|fiber|broadband|residential|\.home\.|cpe|dynamic",re.I),"isp_residential"),
    (re.compile(r"edu\.|university|univ\.|\.ac\.",re.I),       "edu"),
    (re.compile(r"\b\d{1,3}[.\-]\d{1,3}[.\-]\d{1,3}[.\-]\d{1,3}\b"),"generic_ip_in_ptr"),
]

ASN_TYPE_RULES = [
    (re.compile(r"amazon|aws|google|microsoft|azure|cloudflare|akamai|fastly|"
                r"digitalocean|linode|vultr|hetzner|ovh|scaleway|gandi",re.I),"cloud_hosting"),
    (re.compile(r"university|univ\b|college|school\b|edu\b|research|cnrs|inria|cern",re.I),"edu"),
    (re.compile(r"government|gouv\.|gov\b",re.I),"gov"),
    (re.compile(r"telecom|telekom|t-mobile|at&t|verizon|comcast|orange\b|sfr\b|"
                r"bouygues|vodafone|deutsche telekom|ntt\b|kddi|telia|swisscom|"
                r"proximus|bt group|charter|cox\b|rogers|bell\b",re.I),"isp_tier1"),
    (re.compile(r"\bisp\b|internet service|broadband|cable\b|fiber\b",re.I),"isp"),
]

def is_private(ip_str):
    try:
        ip = ipaddress.ip_address(ip_str)
        return any(ip in net for net in PRIVATE_NETS)
    except ValueError:
        return True

def classify_ptr(ptr):
    if not ptr: return "none"
    for pat, lbl in PTR_PATTERNS:
        if pat.search(ptr): return lbl
    return "generic"

def classify_asn_type(asn_desc, asn_num):
    if asn_num and int(asn_num) in CLOUD_ASNS: return "cloud_hosting"
    for pat, lbl in ASN_TYPE_RULES:
        if pat.search(asn_desc or ""): return lbl
    return "unknown"

def get_rdns(ip):
    try:
        socket.setdefaulttimeout(1.5)
        return socket.gethostbyaddr(ip)[0]
    except Exception:
        return None

def lookup_maxmind(ip, asn_reader, country_reader):
    result = {"asn": None, "asn_description": None, "prefix_length": None, "country": None}
    try:
        r = asn_reader.asn(ip)
        result["asn"]             = r.autonomous_system_number
        result["asn_description"] = r.autonomous_system_organization
    except Exception: pass
    try:
        r = country_reader.country(ip)
        result["country"] = r.country.iso_code
    except Exception: pass
    return result

def make_group(ip, asn):
    if asn:
        return f"ASN{int(asn)}"
    parts = ip.split(".")
    return ".".join(parts[:3]) + ".0/24"

# ── Chargement donnees existantes ─────────────────────────────────────────
print("=== CHARGEMENT ===")
df_existing = pd.read_csv(IN_FEAT)
existing_ips = set(df_existing["target"].astype(str).tolist())
print(f"Dataset actuel : {len(df_existing)} IPs dont {len(existing_ips)} uniques")

b_cur = df_existing[df_existing["label"] == 0]
asn_unk_before   = int((b_cur["asn_type"] == "unknown").sum())
no_rdns_before   = int((b_cur["has_reverse_dns"] == 0).sum())
rdns_none_before = int((b_cur["reverse_dns_pattern"] == "none").sum())
print(f"Avant enrichissement:")
print(f"  asn_type=unknown (benignes) : {asn_unk_before}")
print(f"  has_reverse_dns=0 (benignes): {no_rdns_before}")

# ── Feodo set ─────────────────────────────────────────────────────────────
with open(IN_FEODO, encoding="utf-8") as f:
    content = f.read()
data_lines = [l for l in content.splitlines() if not l.startswith("#") and l.strip()]
feodo_reader = csv.DictReader(io.StringIO("\n".join(data_lines)))
feodo_ips = {r.get("dst_ip","").strip().strip('"') for r in feodo_reader
             if IP_RE.match(r.get("dst_ip","").strip().strip('"'))}
print(f"Feodo IPs : {len(feodo_ips)}")

# ── Tranco rangs 5001-20000 ───────────────────────────────────────────────
print(f"\n=== TRANCO RANGS {TRANCO_START}-{TRANCO_END} ===")
with open(IN_TRANCO, encoding="utf-8") as f:
    reader = csv.reader(f)
    tranco_ext = []
    for row in reader:
        if len(row) < 2: continue
        rank = int(row[0])
        if rank < TRANCO_START: continue
        if rank > TRANCO_END: break
        domain = row[1].strip().lower().rstrip(".")
        if domain: tranco_ext.append(domain)

print(f"Domaines a resoudre : {len(tranco_ext)}")

# ── rDNS cache ────────────────────────────────────────────────────────────
rdns_cache = {}
if RDNS_CACHE.exists():
    with open(RDNS_CACHE, encoding="utf-8") as f:
        try: rdns_cache = json.load(f)
        except Exception: rdns_cache = {}
print(f"Cache rDNS existant : {len(rdns_cache)} entrees")

# ── Resolution DNS des domaines ───────────────────────────────────────────
print("Resolution DNS (64 workers)...")
t0 = time.time()
domain_to_ips = {}

def resolve_domain(domain):
    try:
        results = socket.getaddrinfo(domain, None, socket.AF_INET)
        ips = {res[4][0] for res in results if IP_RE.match(res[4][0])}
        return domain, list(ips), None
    except Exception as e:
        return domain, [], str(e)

with ThreadPoolExecutor(max_workers=64) as ex:
    futures = {ex.submit(resolve_domain, d): d for d in tranco_ext}
    done = 0
    for fut in as_completed(futures):
        domain, ips, err = fut.result()
        done += 1
        if ips:
            domain_to_ips[domain] = ips
        if done % 2000 == 0:
            print(f"  {done}/{len(tranco_ext)}")

resolved_domains = len(domain_to_ips)
failed_domains   = len(tranco_ext) - resolved_domains
print(f"Resolus: {resolved_domains}  Echecs: {failed_domains}  ({time.time()-t0:.0f}s)")

# ── Collecte des IP candidates ────────────────────────────────────────────
candidate_map = {}   # ip -> domain
for domain, ips in domain_to_ips.items():
    for ip in ips:
        if ip not in candidate_map:
            candidate_map[ip] = domain

print(f"IP brutes obtenues  : {len(candidate_map)}")

# Filtres
excl_existing = {ip for ip in candidate_map if ip in existing_ips}
excl_feodo    = {ip for ip in candidate_map if ip in feodo_ips and ip not in existing_ips}
excl_private  = {ip for ip in candidate_map
                 if ip not in existing_ips and ip not in feodo_ips and is_private(ip)}
kept_ips = {ip: dom for ip, dom in candidate_map.items()
            if ip not in existing_ips and ip not in feodo_ips and not is_private(ip)}

print(f"Exclues (deja presentes)  : {len(excl_existing)}")
print(f"Exclues (Feodo overlap)   : {len(excl_feodo)}")
print(f"Exclues (privees/reserv.) : {len(excl_private)}")
print(f"IP candidates retenues    : {len(kept_ips)}")
print("Note : parking/expired non verifie (pas d'acces HTTP) — limite documentee")

# ── rDNS pour nouvelles IPs ───────────────────────────────────────────────
new_ips = list(kept_ips.keys())
need_rdns = [ip for ip in new_ips if ip not in rdns_cache]
print(f"\nrDNS nouveaux : {len(need_rdns)} / {len(new_ips)} (en cache : {len(new_ips)-len(need_rdns)})")

if need_rdns:
    print("Lookup rDNS (64 workers)...")
    t1 = time.time()
    with ThreadPoolExecutor(max_workers=64) as ex:
        futures = {ex.submit(get_rdns, ip): ip for ip in need_rdns}
        done = 0
        for fut in as_completed(futures):
            ip = futures[fut]
            rdns_cache[ip] = fut.result()
            done += 1
            if done % 2000 == 0:
                print(f"  {done}/{len(need_rdns)}")
                with open(RDNS_CACHE, "w", encoding="utf-8") as f:
                    json.dump(rdns_cache, f)
    with open(RDNS_CACHE, "w", encoding="utf-8") as f:
        json.dump(rdns_cache, f)
    print(f"rDNS done ({time.time()-t1:.0f}s)")

# ── GeoLite2 offline ──────────────────────────────────────────────────────
print("\nGeoLite2 lookup...")
import geoip2.database
geo_map = {}
with geoip2.database.Reader(str(MMDB_ASN)) as asn_r, \
     geoip2.database.Reader(str(MMDB_COUNTRY)) as ctry_r:
    for ip in new_ips:
        geo_map[ip] = lookup_maxmind(ip, asn_r, ctry_r)
print(f"GeoLite2 done : {sum(1 for v in geo_map.values() if v['asn'])} ASN trouves")

# ── Assemblage des nouvelles lignes ───────────────────────────────────────
new_rows = []
for ip in new_ips:
    try:
        ip_ver = ipaddress.ip_address(ip).version
    except ValueError:
        ip_ver = 4

    ptr    = rdns_cache.get(ip)
    has_r  = int(ptr is not None)
    rdns_p = classify_ptr(ptr)
    geo    = geo_map.get(ip, {})
    asn    = geo.get("asn")
    asn_d  = geo.get("asn_description")
    ctry   = geo.get("country")
    a_type = classify_asn_type(asn_d, asn)
    is_cld = int(bool(asn and int(asn) in CLOUD_ASNS))
    grp    = make_group(ip, asn)

    new_rows.append({
        "target"              : ip,
        "label"               : 0,
        "ip_version"          : ip_ver,
        "is_private_reserved" : 0,
        "has_reverse_dns"     : has_r,
        "reverse_dns_pattern" : rdns_p,
        "asn"                 : asn,
        "asn_description"     : asn_d,
        "asn_type"            : a_type,
        "prefix_length"       : None,
        "country"             : ctry,
        "is_cloud_provider"   : is_cld,
        "group"               : grp,
        "domain_source"       : kept_ips[ip],
    })

print(f"\nNouvelles lignes construites : {len(new_rows)}")

# ── Mesure du gain sur les profils cibles ─────────────────────────────────
new_df = pd.DataFrame(new_rows)
new_unk  = int((new_df["asn_type"] == "unknown").sum())
new_nrdns= int((new_df["has_reverse_dns"] == 0).sum())
gain_unk  = new_unk  / asn_unk_before  if asn_unk_before > 0 else 0
gain_rdns = new_nrdns / no_rdns_before if no_rdns_before > 0 else 0

print(f"\n=== MESURE DU GAIN ===")
print(f"Nouvelles IP asn_type=unknown  : {new_unk}   gain={gain_unk*100:.1f}% vs seuil 50%")
print(f"Nouvelles IP has_rdns=0        : {new_nrdns}  gain={gain_rdns*100:.1f}% vs seuil 50%")
criterion_met = (gain_unk >= 0.50) or (gain_rdns >= 0.50)
print(f"Critere +50% atteint : {criterion_met}")

# ── Sauvegarde des nouvelles IP benignes (toujours, pour tracabilite) ─────
new_df.to_csv(OUT_BENIGN_NEW, index=False)
print(f"\nNouvelles IP benignes sauvegardees : {OUT_BENIGN_NEW}")

if criterion_met:
    # ── Fusion avec dataset existant ─────────────────────────────────────
    print("\n=== FUSION AVEC DATASET EXISTANT ===")
    # Aligner les colonnes
    cols_existing = df_existing.columns.tolist()
    for c in cols_existing:
        if c not in new_df.columns:
            new_df[c] = None
    # Supprimer 'domain_source' si absent de l'existant
    if "domain_source" not in cols_existing:
        new_df = new_df.drop(columns=["domain_source"], errors="ignore")
    new_df_aligned = new_df[[c for c in cols_existing if c in new_df.columns]]
    df_merged = pd.concat([df_existing, new_df_aligned], ignore_index=True)
    df_merged.to_csv(OUT_FEAT, index=False)
    print(f"Dataset mis a jour : {len(df_merged)} lignes ({OUT_FEAT})")

    # ── Stats apres enrichissement ────────────────────────────────────────
    b_after = df_merged[df_merged["label"] == 0]
    asn_unk_after   = int((b_after["asn_type"] == "unknown").sum())
    no_rdns_after   = int((b_after["has_reverse_dns"] == 0).sum())
    print(f"\nApres enrichissement:")
    print(f"  asn_type=unknown : {asn_unk_before} -> {asn_unk_after}  (+{asn_unk_after-asn_unk_before}  {(asn_unk_after-asn_unk_before)/asn_unk_before*100:.1f}%)")
    print(f"  has_rdns=0       : {no_rdns_before} -> {no_rdns_after}  (+{no_rdns_after-no_rdns_before}  {(no_rdns_after-no_rdns_before)/no_rdns_before*100:.1f}%)")
    print(f"\n  label=0 : {(df_merged['label']==0).sum()}")
    print(f"  label=1 : {(df_merged['label']==1).sum()}")
else:
    print("\n=== CRITERE NON ATTEINT ===")
    print(f"Gain asn_unk={gain_unk*100:.1f}%  Gain no_rdns={gain_rdns*100:.1f}%")
    print("Le reentrainement n'est pas justifie.")
    print("Le dataset existant reste inchange.")
    # Restaurer backup si besoin (dataset non modifie car criterion_met=False)

# ── Rapport ───────────────────────────────────────────────────────────────
lines = []
def h(lv, t): lines.append(f"\n{'#'*lv} {t}\n")
def para(t): lines.append(t + "\n")

h(1, "Rapport — Enrichissement IP bénignes")
para(f"Source extension : Tranco rangs {TRANCO_START}–{TRANCO_END}")

h(2, "Etat avant enrichissement")
para(f"""
| Profil | Avant |
|---|---|
| Total IP bénignes | {len(b_cur)} |
| asn_type=unknown | {asn_unk_before} ({asn_unk_before/len(b_cur)*100:.1f}%) |
| has_reverse_dns=0 | {no_rdns_before} ({no_rdns_before/len(b_cur)*100:.1f}%) |
""")

h(2, "Pipeline d'enrichissement")
para(f"""
- Domaines Tranco testés : {len(tranco_ext)}
- Domaines résolus : {resolved_domains}  ({resolved_domains/len(tranco_ext)*100:.1f}%)
- Domaines échoués : {failed_domains}
- IP brutes : {len(candidate_map)}
- Exclues (déjà présentes) : {len(excl_existing)}
- Exclues (Feodo) : {len(excl_feodo)}
- Exclues (privées/réservées) : {len(excl_private)}
- **IP retenues** : {len(kept_ips)}
- **Limite** : parking/expired non vérifié (pas d'accès HTTP disponible)
""")

h(2, "Profil des nouvelles IP bénignes")
para(f"""
| Profil | Nouvelles IP | Gain vs actuel |
|---|---|---|
| asn_type=unknown | {new_unk} | {gain_unk*100:.1f}% |
| has_reverse_dns=0 | {new_nrdns} | {gain_rdns*100:.1f}% |

Critère +50% : {'✅ ATTEINT' if criterion_met else '❌ NON ATTEINT'}
""")

new_asn_dist = new_df["asn_type"].value_counts().to_frame("count_new").reset_index()
new_asn_dist.columns = ["asn_type","count_new"]
para("**Distribution asn_type nouvelles IP :**")
para(new_asn_dist.to_markdown(index=False))

h(2, "Décision")
if criterion_met:
    b_after_tmp = df_merged[df_merged["label"]==0] if criterion_met else b_cur
    para(f"""
✅ **Critère atteint — réentraînement justifié.**

| Profil | Avant | Après | Delta |
|---|---|---|---|
| asn_type=unknown | {asn_unk_before} | {int((b_after_tmp['asn_type']=='unknown').sum())} | +{int((b_after_tmp['asn_type']=='unknown').sum())-asn_unk_before} |
| has_reverse_dns=0 | {no_rdns_before} | {int((b_after_tmp['has_reverse_dns']==0).sum())} | +{int((b_after_tmp['has_reverse_dns']==0).sum())-no_rdns_before} |
| Total bénignes | {len(b_cur)} | {int((df_merged['label']==0).sum())} | +{int((df_merged['label']==0).sum())-len(b_cur)} |

→ Lancer `train_ip_models.py` puis `tune_ip_model.py` avec le dataset enrichi.
→ Comparer AUC, recall_0, recall_1, balanced_accuracy avec le modèle actuel.
""")
else:
    para(f"""
❌ **Critère non atteint.**

Gain asn_unk={gain_unk*100:.1f}% / Gain no_rdns={gain_rdns*100:.1f}% (seuil : 50%)

Le dataset existant reste inchangé. Le réentraînement n'est pas justifié.
Options pour la suite :
1. Intégrer DNSWL (nécessite inscription MaxMind ou alternative).
2. Enrichissement partiel de réputation (VT/AbuseIPDB sur sous-échantillon).
3. Accepter les limites actuelles du dataset et documenter le biais résiduel.
""")

with open(OUT_REPORT, "w", encoding="utf-8") as f:
    f.write("\n".join(lines))

print(f"\nRapport : {OUT_REPORT}")
