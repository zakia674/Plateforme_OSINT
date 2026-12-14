"""
urlhaus_pilot.py
================
Pilote URLhaus — collecte ~300-500 IP malveillantes NOUVELLES et
applique exactement le même feature engineering que build_ip_ml_features.py.

RÈGLES STRICTES :
  - Aucune modification de ip_ml_features.csv ni d'aucun fichier existant
  - Aucun réentraînement
  - Résultats dans data/processed/urlhaus_pilot_report.md (nouveau fichier)
  - Cache rDNS écrit dans data/processed/rdns_cache_urlhaus_pilot.json (séparé)

Source URLhaus :
  - CSV export récent : https://urlhaus.abuse.ch/downloads/csv_recent/
  - Format : id, dateadded, url, url_status, last_online, threat, tags
  - Extraction de l'IP depuis la colonne url (IPv4 directe dans l'URL)

Décision (même règle que ThreatFox) :
  Si > 40% unknown+no_rdns → "NE PAS ENRICHIR"
  Sinon                    → "DIVERSITÉ SUFFISANTE — enrichissement possible"
"""

import csv
import io
import ipaddress
import json
import re
import socket
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import httpx

ROOT         = Path(__file__).resolve().parent.parent.parent
EXISTING     = ROOT / "data/processed/ip_ml_features.csv"
MMDB_ASN     = ROOT / "data/raw/maxmind/GeoLite2-ASN.mmdb"
MMDB_COUNTRY = ROOT / "data/raw/maxmind/GeoLite2-Country.mmdb"
RDNS_CACHE   = ROOT / "data/processed/rdns_cache_urlhaus_pilot.json"
REPORT_OUT   = ROOT / "data/processed/urlhaus_pilot_report.md"

URLHAUS_CSV_URL = "https://urlhaus.abuse.ch/downloads/csv_recent/"

TARGET_NEW_IPS = 500

# ── Reproduction exacte du FE de build_ip_ml_features.py ───────────────────

PRIVATE_NETS = [
    ipaddress.ip_network(n) for n in [
        "10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16",
        "127.0.0.0/8", "169.254.0.0/16", "224.0.0.0/4",
        "240.0.0.0/4", "0.0.0.0/8", "100.64.0.0/10",
        "192.0.2.0/24", "198.51.100.0/24", "203.0.113.0/24",
        "192.0.0.0/24", "198.18.0.0/15",
    ]
]

CLOUD_ASNS = {
    16509, 14618,        # AWS
    15169, 396982,       # Google / GCP
    8075,  3598, 8068,   # Microsoft / Azure
    13335, 209242,       # Cloudflare
    20940, 16625,        # Akamai
    54113,               # Fastly
    16276,               # OVH
    24940,               # Hetzner
    14061,               # DigitalOcean
    63949,               # Linode / Akamai
    20473,               # Vultr
}

PTR_PATTERNS = [
    (re.compile(r"amazonaws|\.aws\.|ec2-", re.I),                        "cloud_aws"),
    (re.compile(r"googleusercontent|\.gcp\.|compute\.internal", re.I),  "cloud_gcp"),
    (re.compile(r"\.azure\.|microsoft\.com|\.msn\.com", re.I),          "cloud_azure"),
    (re.compile(r"cloudflare", re.I),                                    "cloud_cf"),
    (re.compile(r"akamai|akam\.net|akamaiedge", re.I),                  "cloud_akamai"),
    (re.compile(r"fastly", re.I),                                        "cloud_fastly"),
    (re.compile(r"ovh\.|hetzner|digitalocean|linode|vultr", re.I),      "hosting"),
    (re.compile(r"static|fixed|dedicated|\.server\.|vps", re.I),        "hosting"),
    (re.compile(r"dsl|cable|adsl|ftth|fiber|broadband|residential|"
                r"\.home\.|cpe|dynamic", re.I),                          "isp_residential"),
    (re.compile(r"edu\.|university|univ\.|\.ac\.", re.I),               "edu"),
    (re.compile(r"\b\d{1,3}[.\-]\d{1,3}[.\-]\d{1,3}[.\-]\d{1,3}\b"),  "generic_ip_in_ptr"),
]

ASN_TYPE_RULES = [
    (re.compile(r"amazon|aws|google|microsoft|azure|cloudflare|akamai|fastly|"
                r"digitalocean|linode|vultr|hetzner|ovh|scaleway|gandi", re.I), "cloud_hosting"),
    (re.compile(r"university|univ\b|college|school\b|edu\b|research|"
                r"cnrs|inria|cern", re.I),                                       "edu"),
    (re.compile(r"government|gouv\.|gov\b", re.I),                              "gov"),
    (re.compile(r"telecom|telekom|t-mobile|at&t|verizon|comcast|orange\b|"
                r"sfr\b|bouygues|vodafone|deutsche telekom|ntt\b|kddi|telia|"
                r"swisscom|proximus|bt group|charter|cox\b|rogers|bell\b", re.I),"isp_tier1"),
    (re.compile(r"\bisp\b|internet service|broadband|cable\b|fiber\b|"
                r"access\b|provider", re.I),                                     "isp"),
]

# Regex extraction IPv4 depuis une URL
_IPV4_RE = re.compile(r"https?://(\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3})[:/]?")


def is_private(ip_str: str) -> bool:
    try:
        ip = ipaddress.ip_address(ip_str)
        return any(ip in net for net in PRIVATE_NETS)
    except ValueError:
        return True


def classify_ptr(ptr: str | None) -> str:
    if not ptr:
        return "none"
    for pat, lbl in PTR_PATTERNS:
        if pat.search(ptr):
            return lbl
    return "generic"


def classify_asn_type(asn_desc: str | None, asn_num: int | None) -> str:
    if asn_num and int(asn_num) in CLOUD_ASNS:
        return "cloud_hosting"
    for pat, lbl in ASN_TYPE_RULES:
        if pat.search(asn_desc or ""):
            return lbl
    return "unknown"


def get_rdns(ip: str) -> str | None:
    try:
        socket.setdefaulttimeout(1.5)
        return socket.gethostbyaddr(ip)[0]
    except Exception:
        return None


# ── Étape 1 : télécharger et parser le CSV URLhaus ─────────────────────────
def fetch_urlhaus_ips(existing_ips: set) -> dict:
    """
    Télécharge le CSV URLhaus récent et extrait les IPs nouvelles.
    Filtre : URLs contenant une IPv4 directe (pas de hostname).
    Retourne dict ip -> metadata.
    """
    print("  Téléchargement URLhaus CSV (récent)...")
    try:
        resp = httpx.get(URLHAUS_CSV_URL, timeout=30, follow_redirects=True)
        resp.raise_for_status()
    except Exception as e:
        raise RuntimeError(f"Erreur téléchargement URLhaus : {e}")

    raw   = resp.text
    lines = raw.splitlines()
    print(f"  Lignes brutes reçues : {len(lines)}")

    ips_found = {}
    reader = csv.reader(io.StringIO(raw))
    for row in reader:
        if not row or row[0].strip().startswith("#"):
            continue
        if len(row) < 4:
            continue

        # Format : id, dateadded, url, url_status, last_online, threat, tags
        url_val    = row[2].strip().strip('"') if len(row) > 2 else ""
        url_status = row[3].strip().strip('"') if len(row) > 3 else ""
        threat     = row[5].strip().strip('"') if len(row) > 5 else ""
        tags       = row[6].strip().strip('"') if len(row) > 6 else ""

        # Extraire l'IP depuis l'URL
        m = _IPV4_RE.match(url_val)
        if not m:
            continue
        ip = m.group(1)

        try:
            ipaddress.IPv4Address(ip)
        except ValueError:
            continue

        if is_private(ip):
            continue

        if ip in existing_ips:
            continue

        if ip not in ips_found:
            ips_found[ip] = {
                "threat"     : threat,
                "tags"       : tags,
                "url_status" : url_status,
            }

    print(f"  IPs nouvelles extraites (après filtre) : {len(ips_found)}")
    return ips_found


# ── Étape 2 : GeoLite2 ─────────────────────────────────────────────────────
def geoip_lookup(ips: list[str]) -> dict:
    import geoip2.database

    geo_map = {}
    with geoip2.database.Reader(str(MMDB_ASN)) as asn_r, \
         geoip2.database.Reader(str(MMDB_COUNTRY)) as ctry_r:
        for ip in ips:
            asn_num = None; asn_desc = None; country = None
            try:
                r = asn_r.asn(ip)
                asn_num  = r.autonomous_system_number
                asn_desc = r.autonomous_system_organization
            except Exception:
                pass
            try:
                r = ctry_r.country(ip)
                country = r.country.iso_code
            except Exception:
                pass
            geo_map[ip] = {"asn": asn_num, "asn_description": asn_desc, "country": country}
    return geo_map


# ── Étape 3 : rDNS parallèle ───────────────────────────────────────────────
def resolve_rdns(ips: list[str]) -> dict:
    cache = {}
    if RDNS_CACHE.exists():
        with open(RDNS_CACHE, encoding="utf-8") as f:
            try:
                cache = json.load(f)
            except Exception:
                cache = {}

    to_resolve = [ip for ip in ips if ip not in cache]
    print(f"  rDNS : en cache={len(cache)}, à résoudre={len(to_resolve)}")

    if to_resolve:
        with ThreadPoolExecutor(max_workers=64) as ex:
            futures = {ex.submit(get_rdns, ip): ip for ip in to_resolve}
            done = 0
            for fut in as_completed(futures):
                ip = futures[fut]
                cache[ip] = fut.result()
                done += 1
                if done % 100 == 0:
                    print(f"    rDNS {done}/{len(to_resolve)}...")

        with open(RDNS_CACHE, "w", encoding="utf-8") as f:
            json.dump(cache, f)

    return cache


# ── Étape 4 : assemblage features ──────────────────────────────────────────
def build_features(ips_meta: dict, geo_map: dict, rdns_map: dict) -> list[dict]:
    rows = []
    for ip, meta in ips_meta.items():
        try:
            ip_ver = ipaddress.ip_address(ip).version
        except ValueError:
            ip_ver = 4

        ptr    = rdns_map.get(ip)
        has_r  = int(ptr is not None)
        rdns_p = classify_ptr(ptr)

        geo    = geo_map.get(ip, {})
        asn    = geo.get("asn")
        asn_d  = geo.get("asn_description")
        ctry   = geo.get("country")
        a_type = classify_asn_type(asn_d, asn)
        is_cld = int(bool(asn and int(asn) in CLOUD_ASNS))

        rows.append({
            "target"              : ip,
            "ip_version"          : ip_ver,
            "has_reverse_dns"     : has_r,
            "reverse_dns_pattern" : rdns_p,
            "asn"                 : asn,
            "asn_description"     : asn_d,
            "asn_type"            : a_type,
            "country"             : ctry,
            "is_cloud_provider"   : is_cld,
            "threat"              : meta.get("threat", ""),
            "tags"                : meta.get("tags", ""),
            "url_status"          : meta.get("url_status", ""),
        })
    return rows


# ── Étape 5 : analyse et rapport ────────────────────────────────────────────
def analyze_and_report(rows: list[dict], total_extracted: int, existing_ips: set) -> tuple:
    import pandas as pd

    df = pd.DataFrame(rows)
    N  = len(df)

    unk_no_rdns   = ((df["asn_type"]=="unknown") & (df["has_reverse_dns"]==0)).sum()
    unk_rdns      = ((df["asn_type"]=="unknown") & (df["has_reverse_dns"]==1)).sum()
    cloud_hosting = (df["asn_type"]=="cloud_hosting").sum()
    hosting_rdns  = (df["reverse_dns_pattern"]=="hosting").sum()
    isp_tier1     = (df["asn_type"]=="isp_tier1").sum()
    isp_          = (df["asn_type"]=="isp").sum()
    covered       = (df["asn_type"].isin(["unknown","cloud_hosting","isp_tier1","isp"])).sum()

    profils = {
        "unknown + no_rdns" : int(unk_no_rdns),
        "unknown + rdns"    : int(unk_rdns),
        "isp_tier1"         : int(isp_tier1),
        "cloud_hosting"     : int(cloud_hosting),
        "hosting (rdns)"    : int(hosting_rdns),
        "isp"               : int(isp_),
        "autres"            : int(N - covered),
    }

    pct_unk_no_rdns = unk_no_rdns / N * 100 if N > 0 else 0

    if pct_unk_no_rdns > 40:
        decision = "NE PAS ENRICHIR"
        decision_reason = (
            f"{pct_unk_no_rdns:.1f}% des nouvelles IP sont unknown+no_rdns "
            f"(seuil = 40%). Profil trop similaire à la zone de confusion existante."
        )
    else:
        decision = "DIVERSITÉ SUFFISANTE — enrichissement ciblé possible"
        decision_reason = (
            f"Seulement {pct_unk_no_rdns:.1f}% unknown+no_rdns (< 40%). "
            f"Diversité de profils suffisante pour envisager un enrichissement "
            f"progressif et ciblé de 3 000 à 5 000 IP."
        )

    lines = []
    lines.append("# Rapport Pilote URLhaus — Analyse profils IP malveillantes")
    lines.append("")
    lines.append(f"Date d'exécution : {time.strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"Source           : {URLHAUS_CSV_URL}")
    lines.append("")
    lines.append("## Paramètres")
    lines.append("")
    lines.append(f"- IPs dans le dataset existant (ip_ml_features.csv) : {len(existing_ips)}")
    lines.append(f"- IPs nouvelles extraites d'URLhaus                 : {total_extracted}")
    lines.append(f"- IPs analysées dans ce pilote                      : {N}")
    lines.append(f"- Aucun fichier existant modifié                    : ✅")
    lines.append(f"- Aucun réentraînement                              : ✅")
    lines.append("")
    lines.append("## Baseline modèle actuel (référence officielle)")
    lines.append("")
    lines.append("| Métrique | Valeur |")
    lines.append("|---|---|")
    lines.append("| AUC-ROC holdout | 0.7837 |")
    lines.append("| Recall malveillant | 0.8461 |")
    lines.append("| Recall bénin | 0.3946 |")
    lines.append("| Seuil production | 0.50 |")
    lines.append("| Holdout | 3 791 / 31 129 lignes |")
    lines.append("")
    lines.append("## 1. Profils des nouvelles IP URLhaus")
    lines.append("")
    lines.append("| Profil | N | % |")
    lines.append("|---|---|---|")
    for pname, pn in profils.items():
        pct = pn / N * 100 if N > 0 else 0
        lines.append(f"| {pname} | {pn} | {pct:.1f}% |")
    lines.append("")

    lines.append("## 2. Distribution détaillée")
    lines.append("")
    lines.append("### `is_cloud_provider`")
    lines.append("")
    lines.append("| Valeur | N | % |")
    lines.append("|---|---|---|")
    for v, n in df["is_cloud_provider"].value_counts().items():
        label = "Cloud (1)" if v == 1 else "Non-cloud (0)"
        lines.append(f"| {label} | {n} | {n/N*100:.1f}% |")
    lines.append("")

    lines.append("### `reverse_dns_pattern`")
    lines.append("")
    lines.append("| Pattern | N | % |")
    lines.append("|---|---|---|")
    for v, n in df["reverse_dns_pattern"].value_counts().items():
        lines.append(f"| {v} | {n} | {n/N*100:.1f}% |")
    lines.append("")

    no_country = df["country"].isna().sum()
    no_rdns    = (df["has_reverse_dns"] == 0).sum()
    lines.append("### Statistiques manquantes")
    lines.append("")
    lines.append(f"- IP sans country : {no_country} ({no_country/N*100:.1f}%)")
    lines.append(f"- IP sans rDNS    : {no_rdns} ({no_rdns/N*100:.1f}%)")
    lines.append(f"- IP avec rDNS    : {N - no_rdns} ({(N-no_rdns)/N*100:.1f}%)")
    lines.append("")

    lines.append("### Pays (top 20)")
    lines.append("")
    lines.append("| Pays | N | % |")
    lines.append("|---|---|---|")
    for v, n in df["country"].fillna("NaN").value_counts().head(20).items():
        lines.append(f"| {v} | {n} | {n/N*100:.1f}% |")
    lines.append("")

    lines.append("### Top 15 ASN")
    lines.append("")
    lines.append("| ASN | N | Description |")
    lines.append("|---|---|---|")
    for v, n in df["asn"].value_counts().head(15).items():
        rows_asn = df[df["asn"]==v]
        desc     = rows_asn["asn_description"].iloc[0] if len(rows_asn) > 0 else ""
        asn_str  = f"AS{int(v)}" if v and not (isinstance(v, float) and v != v) else "NaN"
        lines.append(f"| {asn_str} | {n} | {str(desc)[:50]} |")
    lines.append("")

    lines.append("### Top 10 threats / tags")
    lines.append("")
    lines.append("| Threat | N | % |")
    lines.append("|---|---|---|")
    for v, n in df["threat"].value_counts().head(10).items():
        if v:
            lines.append(f"| {v} | {n} | {n/N*100:.1f}% |")
    lines.append("")

    lines.append("## 3. Comparaison directe ThreatFox vs URLhaus vs Feodo")
    lines.append("")
    lines.append("| Profil | Feodo (actuel) | ThreatFox Pilote | URLhaus Pilote |")
    lines.append("|---|---|---|---|")
    tf_profiles = {
        "unknown + no_rdns" : (1905, 25.0, 309, 61.8),
        "unknown + rdns"    : (2367, 31.1, 119, 23.8),
        "isp_tier1"         : (2387, 31.4, 15,   3.0),
        "cloud_hosting"     : (745,   9.8, 55,  11.0),
        "hosting (rdns)"    : (588,   7.7, 34,   6.8),
        "isp"               : (199,   2.6,  2,   0.4),
    }
    for pname, (fn, fp, tn, tp) in tf_profiles.items():
        un = profils.get(pname, 0)
        up = un / N * 100 if N > 0 else 0
        lines.append(f"| {pname} | {fn} ({fp:.1f}%) | {tn} ({tp:.1f}%) | {un} ({up:.1f}%) |")
    lines.append("")

    lines.append("## 4. Décision pilote URLhaus")
    lines.append("")
    lines.append("**Seuil de décision** : > 40% unknown+no_rdns → ne pas enrichir")
    lines.append("")
    lines.append(f"**Résultat** : {pct_unk_no_rdns:.1f}% unknown+no_rdns")
    lines.append("")
    lines.append(f"### → {decision}")
    lines.append("")
    lines.append(decision_reason)
    lines.append("")
    lines.append("---")
    lines.append("*Aucune modification de dataset. Aucun réentraînement.*")
    lines.append("*Ce rapport est uniquement analytique.*")

    return "\n".join(lines), decision, pct_unk_no_rdns, df


# ── Main ────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import pandas as pd

    print("=" * 64)
    print("PILOTE URLHAUS — Analyse profils IP")
    print("=" * 64)
    print()

    print("Chargement dataset existant...")
    existing_df  = pd.read_csv(EXISTING)
    existing_ips = set(existing_df["target"].astype(str).str.strip())
    print(f"  IPs existantes : {len(existing_ips)}")
    print()

    print("Étape 1 — Téléchargement URLhaus CSV...")
    ips_meta = fetch_urlhaus_ips(existing_ips)

    if not ips_meta:
        print("ERREUR : aucune IP nouvelle trouvée dans URLhaus.")
        exit(1)

    ips_list       = list(ips_meta.keys())[:TARGET_NEW_IPS]
    ips_meta_pilot = {ip: ips_meta[ip] for ip in ips_list}
    print(f"  Pilote limité à : {len(ips_list)} IPs")
    print()

    print("Étape 2 — Lookup GeoLite2 (ASN + Country)...")
    t2 = time.time()
    geo_map = geoip_lookup(ips_list)
    asn_ok  = sum(1 for v in geo_map.values() if v["asn"])
    ctry_ok = sum(1 for v in geo_map.values() if v["country"])
    print(f"  ASN résolus     : {asn_ok}/{len(ips_list)}")
    print(f"  Country résolus : {ctry_ok}/{len(ips_list)}")
    print(f"  Temps           : {time.time()-t2:.1f}s")
    print()

    print("Étape 3 — rDNS parallèle (64 workers, timeout 1.5s)...")
    t3 = time.time()
    rdns_map = resolve_rdns(ips_list)
    rdns_ok  = sum(1 for ip in ips_list if rdns_map.get(ip))
    print(f"  rDNS résolus    : {rdns_ok}/{len(ips_list)}")
    print(f"  Temps           : {time.time()-t3:.1f}s")
    print()

    print("Étape 4 — Assemblage features...")
    rows = build_features(ips_meta_pilot, geo_map, rdns_map)
    print(f"  Features assemblées : {len(rows)} IPs")
    print()

    print("Étape 5 — Analyse et rapport...")
    report_md, decision, pct_unk, df_pilot = analyze_and_report(
        rows, len(ips_meta), existing_ips
    )

    with open(REPORT_OUT, "w", encoding="utf-8") as f:
        f.write(report_md)
    print(f"  Rapport écrit : {REPORT_OUT}")
    print()

    N = len(rows)
    print("=" * 64)
    print("RÉSUMÉ PILOTE URLHAUS")
    print("=" * 64)
    print(f"  IPs analysées          : {N}")
    unk_nr = ((df_pilot["asn_type"]=="unknown") & (df_pilot["has_reverse_dns"]==0)).sum()
    unk_r  = ((df_pilot["asn_type"]=="unknown") & (df_pilot["has_reverse_dns"]==1)).sum()
    cld    = (df_pilot["asn_type"]=="cloud_hosting").sum()
    isp1   = (df_pilot["asn_type"]=="isp_tier1").sum()
    hst    = (df_pilot["reverse_dns_pattern"]=="hosting").sum()
    isp_   = (df_pilot["asn_type"]=="isp").sum()
    rdns_n = (df_pilot["has_reverse_dns"]==1).sum()
    print(f"  unknown + no_rdns      : {unk_nr} ({unk_nr/N*100:.1f}%)")
    print(f"  unknown + rdns         : {unk_r}  ({unk_r/N*100:.1f}%)")
    print(f"  cloud_hosting          : {cld}  ({cld/N*100:.1f}%)")
    print(f"  isp_tier1              : {isp1}  ({isp1/N*100:.1f}%)")
    print(f"  hosting (rdns)         : {hst}  ({hst/N*100:.1f}%)")
    print(f"  isp                    : {isp_}  ({isp_/N*100:.1f}%)")
    print(f"  Avec rDNS              : {rdns_n} ({rdns_n/N*100:.1f}%)")
    print()
    print(f"  Seuil de décision      : 40% unknown+no_rdns")
    print(f"  Résultat               : {pct_unk:.1f}%  →  {decision}")
    print()
    print(f"  Fichiers modifiés      : AUCUN (ip_ml_features.csv intact)")
    print(f"  Cache rDNS prod        : NON TOUCHÉ")
    print(f"  Réentraînement         : NON")
    print()
    print(f"Rapport complet : {REPORT_OUT}")
