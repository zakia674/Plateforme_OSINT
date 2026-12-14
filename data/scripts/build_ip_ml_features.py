"""
build_ip_ml_features.py  v5
============================
Source  : data/processed/ips.csv
Sorties : data/processed/ip_ml_features.csv

SOURCES UTILISEES
-----------------
ip_version, is_private_reserved
    -> ipaddress (stdlib Python, offline, exact)

has_reverse_dns, reverse_dns_pattern
    -> socket.gethostbyaddr (DNS systeme, lookup PTR reel par IP)
    -> timeout 1.5s, 64 workers paralleles

asn, asn_description
    -> GeoLite2-ASN.mmdb (MaxMind, offline, build 2025-05-24)
    -> champ : autonomous_system_number, autonomous_system_organization
    -> limitation : GeoLite2 peut manquer certains petits blocs regionaux

asn_type
    -> classification interne par regex sur asn_description
       + liste d'ASN cloud connus (sources documentees ci-dessous)
    -> valeur par defaut : "unknown" si aucune regle ne matche

prefix_length
    -> NON disponible dans GeoLite2-ASN (ne fournit pas le CIDR du bloc)
    -> laisse a None pour toutes les IPs — aucune valeur inventee

country
    -> GeoLite2-Country.mmdb (MaxMind, offline, build 2025-05-24)
    -> champ : country.iso_code (ISO 3166-1 alpha-2)
    -> None si l'IP n'est pas dans la base (ex: IPs privees, certains bogons)

is_cloud_provider
    -> source 1 : liste ASN publics connus (documentee ci-dessous)
    -> source 2 : regex sur asn_description
    -> 1 si au moins une source confirme, 0 sinon

group (pour split train/test)
    -> ASN{num} si ASN disponible
    -> prefixe /24 sinon (ex: 185.220.101.0/24)
    -> objectif : eviter qu'un meme reseau soit dans train ET test

FEATURES INTERDITES (non incluses)
------------------------------------
source, label, malware, c2_status, first_seen_utc, dst_port
VirusTotal, AbuseIPDB, OTX, Shodan

CLOUD_ASNS — SOURCES
---------------------
AWS       : https://ip-ranges.amazonaws.com/ip-ranges.json        -> ASN 16509, 14618
Google    : https://www.gstatic.com/ipranges/cloud.json            -> ASN 15169, 396982
Microsoft : Microsoft Azure IP Ranges (published)                  -> ASN 8075, 3598, 8068
Cloudflare: https://www.cloudflare.com/ips/                        -> ASN 13335, 209242
Akamai    : Akamai published ASNs                                  -> ASN 20940, 16625
Fastly    : https://api.fastly.com/public-ip-list                  -> ASN 54113
OVH       : RIR record RIPE                                        -> ASN 16276
Hetzner   : RIR record RIPE                                        -> ASN 24940
DigitalOcean : ARIN record                                         -> ASN 14061
Linode/Akamai: ARIN record                                         -> ASN 63949
Vultr     : ARIN record                                            -> ASN 20473
"""

import csv, ipaddress, json, re, socket, time, collections
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT         = Path(__file__).resolve().parent.parent.parent
IN_IPS       = ROOT / "data/processed/ips.csv"
OUT_FEAT     = ROOT / "data/processed/ip_ml_features.csv"
MMDB_ASN     = ROOT / "data/raw/maxmind/GeoLite2-ASN.mmdb"
MMDB_COUNTRY = ROOT / "data/raw/maxmind/GeoLite2-Country.mmdb"
RDNS_CACHE   = ROOT / "data/processed/rdns_cache.json"

# ── Reseaux non-routables ──────────────────────────────────────────────────
PRIVATE_NETS = [
    ipaddress.ip_network(n) for n in [
        "10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16",
        "127.0.0.0/8", "169.254.0.0/16", "224.0.0.0/4",
        "240.0.0.0/4", "0.0.0.0/8", "100.64.0.0/10",
        "192.0.2.0/24", "198.51.100.0/24", "203.0.113.0/24",
        "192.0.0.0/24", "198.18.0.0/15",
    ]
]

# ── ASN cloud connus (voir sources dans docstring) ─────────────────────────
CLOUD_ASNS = {
    16509, 14618,        # AWS
    15169, 396982,       # Google / GCP
    8075, 3598, 8068,    # Microsoft / Azure
    13335, 209242,       # Cloudflare
    20940, 16625,        # Akamai
    54113,               # Fastly
    16276,               # OVH
    24940,               # Hetzner
    14061,               # DigitalOcean
    63949,               # Linode / Akamai
    20473,               # Vultr
}

# ── Regex PTR -> categorie ─────────────────────────────────────────────────
PTR_PATTERNS = [
    (re.compile(r"amazonaws|\.aws\.|ec2-", re.I),               "cloud_aws"),
    (re.compile(r"googleusercontent|\.gcp\.|compute\.internal", re.I), "cloud_gcp"),
    (re.compile(r"\.azure\.|microsoft\.com|\.msn\.com", re.I),  "cloud_azure"),
    (re.compile(r"cloudflare", re.I),                           "cloud_cf"),
    (re.compile(r"akamai|akam\.net|akamaiedge", re.I),          "cloud_akamai"),
    (re.compile(r"fastly", re.I),                               "cloud_fastly"),
    (re.compile(r"ovh\.|hetzner|digitalocean|linode|vultr", re.I), "hosting"),
    (re.compile(r"static|fixed|dedicated|\.server\.|vps", re.I), "hosting"),
    (re.compile(r"dsl|cable|adsl|ftth|fiber|broadband|residential|\.home\.|cpe|dynamic", re.I), "isp_residential"),
    (re.compile(r"edu\.|university|univ\.|\.ac\.", re.I),       "edu"),
    (re.compile(r"\b\d{1,3}[.\-]\d{1,3}[.\-]\d{1,3}[.\-]\d{1,3}\b"), "generic_ip_in_ptr"),
]

# ── Regex asn_description -> categorie ────────────────────────────────────
ASN_TYPE_RULES = [
    (re.compile(r"amazon|aws|google|microsoft|azure|cloudflare|akamai|fastly|"
                r"digitalocean|linode|vultr|hetzner|ovh|scaleway|gandi", re.I), "cloud_hosting"),
    (re.compile(r"university|univ\b|college|school\b|edu\b|research|cnrs|inria|cern", re.I), "edu"),
    (re.compile(r"government|gouv\.|gov\b", re.I), "gov"),
    (re.compile(r"telecom|telekom|t-mobile|at&t|verizon|comcast|orange\b|sfr\b|"
                r"bouygues|vodafone|deutsche telekom|ntt\b|kddi|telia|swisscom|"
                r"proximus|bt group|charter|cox\b|rogers|bell\b", re.I), "isp_tier1"),
    (re.compile(r"\bisp\b|internet service|broadband|cable\b|fiber\b|"
                r"access\b|provider", re.I), "isp"),
]


def is_private(ip_str: str) -> bool:
    try:
        ip = ipaddress.ip_address(ip_str)
        return any(ip in net for net in PRIVATE_NETS)
    except ValueError:
        return False


def classify_ptr(ptr: str) -> str:
    if not ptr:
        return "none"
    for pat, lbl in PTR_PATTERNS:
        if pat.search(ptr):
            return lbl
    return "generic"


def classify_asn_type(asn_desc: str, asn_num: int) -> str:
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


def lookup_maxmind(ip: str, asn_reader, country_reader) -> dict:
    """
    Lookup GeoLite2 offline.
    Retourne les champs tels que retournes par la base — aucune valeur inventee.
    prefix_length : non disponible dans GeoLite2-ASN -> toujours None.
    """
    result = {
        "asn"            : None,
        "asn_description": None,
        "prefix_length"  : None,   # GeoLite2 ne fournit pas le CIDR du bloc
        "country"        : None,
    }
    try:
        r = asn_reader.asn(ip)
        result["asn"]             = r.autonomous_system_number
        result["asn_description"] = r.autonomous_system_organization
    except Exception:
        pass
    try:
        r = country_reader.country(ip)
        result["country"] = r.country.iso_code
    except Exception:
        pass
    return result


# ── Entree principale ──────────────────────────────────────────────────────
if __name__ == "__main__":
    import geoip2.database
    import pandas as pd

    print("=" * 64)
    print("BUILD IP ML FEATURES  v5  (GeoLite2 offline)")
    print("=" * 64)

    # Verification des bases
    for p in [MMDB_ASN, MMDB_COUNTRY]:
        size_mb = p.stat().st_size / 1024 / 1024
        print(f"  {p.name:<30} : {size_mb:.2f} MB  OK")

    with open(IN_IPS, encoding="utf-8") as f:
        ips_rows = list(csv.DictReader(f))

    ips    = [r["target"].strip() for r in ips_rows]
    labels = {r["target"].strip(): r["label"] for r in ips_rows}
    print(f"  IPs a traiter : {len(ips)}")

    t_start = time.time()

    # ── Phase 1 : rDNS parallele (avec cache persistant) ─────────────────
    # Chargement cache existant
    rdns_cache = {}
    if RDNS_CACHE.exists():
        with open(RDNS_CACHE, encoding="utf-8") as f:
            try:
                rdns_cache = json.load(f)
            except Exception:
                rdns_cache = {}
    cached_rdns = sum(1 for ip in ips if ip in rdns_cache)
    ips_to_resolve = [ip for ip in ips if ip not in rdns_cache]

    print(f"\n  Phase 1 — rDNS (64 workers, timeout 1.5s)...")
    print(f"    En cache : {cached_rdns}  |  A resoudre : {len(ips_to_resolve)}")

    rdns_map = dict(rdns_cache)  # partir du cache

    if ips_to_resolve:
        with ThreadPoolExecutor(max_workers=64) as ex:
            futures = {ex.submit(get_rdns, ip): ip for ip in ips_to_resolve}
            done = 0
            for fut in as_completed(futures):
                ip = futures[fut]
                result = fut.result()
                rdns_map[ip] = result
                rdns_cache[ip] = result
                done += 1
                if done % 2000 == 0:
                    print(f"    {done}/{len(ips_to_resolve)}")
                    # Sauvegarde intermediaire du cache
                    with open(RDNS_CACHE, "w", encoding="utf-8") as f:
                        json.dump(rdns_cache, f)

        # Sauvegarde finale
        with open(RDNS_CACHE, "w", encoding="utf-8") as f:
            json.dump(rdns_cache, f)

    rdns_ok  = sum(1 for ip in ips if rdns_map.get(ip))
    rdns_nok = len(ips) - rdns_ok
    t1 = time.time() - t_start
    print(f"    resolus={rdns_ok}  echecs={rdns_nok}  ({t1:.0f}s)")

    # ── Phase 2 : GeoLite2 offline (tres rapide) ──────────────────────────
    print(f"\n  Phase 2 — GeoLite2 lookup (offline, instantane)...")
    t2 = time.time()
    geo_map = {}
    with geoip2.database.Reader(str(MMDB_ASN)) as asn_r, \
         geoip2.database.Reader(str(MMDB_COUNTRY)) as ctry_r:
        for ip in ips:
            geo_map[ip] = lookup_maxmind(ip, asn_r, ctry_r)

    t2_elapsed = time.time() - t2
    asn_found  = sum(1 for v in geo_map.values() if v["asn"])
    ctry_found = sum(1 for v in geo_map.values() if v["country"])
    print(f"    ASN resolus     : {asn_found}/{len(ips)}")
    print(f"    Country resolus : {ctry_found}/{len(ips)}")
    print(f"    Temps           : {t2_elapsed:.1f}s")

    # ── Phase 3 : Assemblage ──────────────────────────────────────────────
    print(f"\n  Phase 3 — Assemblage des features...")
    rows_out = []
    for ip in ips:
        try:
            ip_ver = ipaddress.ip_address(ip).version
        except ValueError:
            ip_ver = None

        priv   = int(is_private(ip))
        ptr    = rdns_map.get(ip)
        has_r  = int(ptr is not None)
        rdns_p = classify_ptr(ptr)

        geo    = geo_map.get(ip, {})
        asn    = geo.get("asn")
        asn_d  = geo.get("asn_description")
        plen   = geo.get("prefix_length")   # None — GeoLite2 ne le fournit pas
        ctry   = geo.get("country")
        a_type = classify_asn_type(asn_d, asn)
        is_cld = int(bool(asn and int(asn) in CLOUD_ASNS))

        rows_out.append({
            "target"              : ip,
            "label"               : labels[ip],
            "ip_version"          : ip_ver,
            "is_private_reserved" : priv,
            "has_reverse_dns"     : has_r,
            "reverse_dns_pattern" : rdns_p,
            "asn"                 : asn,
            "asn_description"     : asn_d,
            "asn_type"            : a_type,
            "prefix_length"       : plen,
            "country"             : ctry,
            "is_cloud_provider"   : is_cld,
        })

    # ── Ecriture + colonne group ───────────────────────────────────────────
    FIELDNAMES = [
        "target", "label", "ip_version", "is_private_reserved",
        "has_reverse_dns", "reverse_dns_pattern",
        "asn", "asn_description", "asn_type",
        "prefix_length", "country", "is_cloud_provider",
    ]

    OUT_FEAT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_FEAT, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDNAMES)
        w.writeheader()
        w.writerows(rows_out)

    df = pd.read_csv(OUT_FEAT)

    def make_group(row):
        if pd.notna(row["asn"]) and str(row["asn"]).strip() not in ("", "nan"):
            return f"ASN{int(float(row['asn']))}"
        parts = str(row["target"]).split(".")
        return ".".join(parts[:3]) + ".0/24"

    df["group"] = df.apply(make_group, axis=1)
    df.to_csv(OUT_FEAT, index=False)

    # ── Rapport diagnostique ───────────────────────────────────────────────
    t_total = time.time() - t_start
    print()
    print("=" * 64)
    print("RAPPORT FINAL")
    print("=" * 64)

    lc = df["label"].value_counts().to_dict()
    print(f"  IPs traitees             : {len(df)}")
    print(f"  label=0 benignes         : {lc.get(0, 0)}")
    print(f"  label=1 malveillantes    : {lc.get(1, 0)}")
    print()

    rdns_ok2 = int(df["has_reverse_dns"].sum())
    print(f"  rDNS resolus             : {rdns_ok2}  ({rdns_ok2/len(df)*100:.1f}%)")
    print(f"  rDNS echecs              : {len(df)-rdns_ok2}  ({(len(df)-rdns_ok2)/len(df)*100:.1f}%)")

    asn_ok   = int(df["asn"].notna().sum())
    plen_ok  = int(df["prefix_length"].notna().sum())
    ctry_ok  = int(df["country"].notna().sum())
    cloud_ok = int((df["is_cloud_provider"] == 1).sum())
    print(f"  ASN obtenus (GeoLite2)   : {asn_ok}  ({asn_ok/len(df)*100:.1f}%)")
    print(f"  Prefixes reels           : {plen_ok}  (non dispo dans GeoLite2-ASN)")
    print(f"  Country obtenus          : {ctry_ok}  ({ctry_ok/len(df)*100:.1f}%)")
    print(f"  Cloud identifies         : {cloud_ok}  ({cloud_ok/len(df)*100:.1f}%)")
    print()

    print("  NaN par feature :")
    feat_cols = [
        "ip_version", "is_private_reserved", "has_reverse_dns",
        "reverse_dns_pattern", "asn", "asn_type", "prefix_length",
        "country", "is_cloud_provider",
    ]
    for col in feat_cols:
        n   = int(df[col].isna().sum())
        pct = n / len(df) * 100
        print(f"    {col:<25} : {n:>5} ({pct:.1f}%)")

    print()
    n_g   = df["group"].nunique()
    mixed = int(df.groupby("group")["label"].apply(lambda x: x.nunique() > 1).sum())
    print(f"  Groupes ASN/prefixe      : {n_g}")
    print(f"  Groupes multi-classes    : {mixed}")

    print()
    print("  country top 15 :")
    for c, n in df["country"].value_counts().head(15).items():
        print(f"    {str(c):<6} : {n}")

    print()
    print("  asn_type :")
    for t, n in df["asn_type"].value_counts().items():
        print(f"    {str(t):<22} : {n}")

    print()
    print("  reverse_dns_pattern :")
    for p, n in df["reverse_dns_pattern"].value_counts().items():
        print(f"    {str(p):<26} : {n}")

    print()
    print(f"  Temps total              : {t_total:.0f}s ({t_total/60:.1f} min)")
    print()
    print("Fichiers produits :")
    print(f"  {OUT_FEAT}")
    print()
    print("Fichiers NON modifies :")
    print("  data/datasets/dataset_osint.csv")
    print("  data/datasets/dataset_osint_raw.csv")
    print("  data/models/*")
    print()
    print("NOTE : prefix_length = None pour toutes les IPs.")
    print("       GeoLite2-ASN ne fournit pas le CIDR du bloc annonce.")
    print("       Pour l'obtenir, il faudrait une base BGP (ex: RouteViews MRT).")
