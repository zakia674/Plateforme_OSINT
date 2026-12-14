"""
build_ip_dataset.py
-------------------
Phase 1 : IP malveillantes depuis Feodo Aggressive  -> data/processed/ips_malicious.csv
Phase 2 : IP benignes candidates depuis Tranco DNS  -> data/processed/ips_benign_candidates.csv
Phase 3 : Fusion avec stats                         -> data/processed/ips.csv

Regles :
- Deduplication Feodo par dst_ip, conserver first_seen_utc le plus ancien.
- Resolution DNS top-5000 Tranco (IPv4 uniquement).
- Exclure toute IP presente dans Feodo Aggressive.
- Les IP Tranco sont appelees "candidates benignes par proxy" (absence de Feodo
  n'est pas une preuve absolue de benignitee).
- Aucun enrichissement VT/Shodan/AbuseIPDB.
- dataset_osint.csv et modeles existants : non touches.
"""

import csv
import io
import re
import socket
import collections
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
RAW_FEODO      = ROOT / "data/raw/feodo/ipblocklist_aggressive (2).csv"
RAW_TRANCO     = ROOT / "data/raw/tranco.csv"
OUT_MALICIOUS  = ROOT / "data/processed/ips_malicious.csv"
OUT_BENIGN     = ROOT / "data/processed/ips_benign_candidates.csv"
OUT_FINAL      = ROOT / "data/processed/ips.csv"

IP_RE   = re.compile(r"^\d{1,3}(\.\d{1,3}){3}$")
TOP_N   = 5000
TIMEOUT = 3  # secondes par resolution DNS

# ---------------------------------------------------------------------------
# PHASE 1 — IP malveillantes Feodo
# ---------------------------------------------------------------------------
print("=" * 60)
print("PHASE 1 — Feodo Aggressive  (label=1)")
print("=" * 60)

with open(RAW_FEODO, encoding="utf-8") as f:
    content = f.read()

data_lines = [l for l in content.splitlines()
              if not l.startswith("#") and l.strip()]
reader = csv.DictReader(io.StringIO("\n".join(data_lines)))
feodo_rows = list(reader)

print(f"  Lignes brutes lues        : {len(feodo_rows)}")

# Deduplication par dst_ip -> conserver first_seen_utc le plus ancien
seen = {}
for r in feodo_rows:
    ip  = r.get("dst_ip", "").strip().strip('"')
    fsu = r.get("first_seen_utc", "").strip().strip('"')
    if not IP_RE.match(ip):
        continue
    if ip not in seen or fsu < seen[ip]["first_seen_utc"]:
        seen[ip] = {
            "target"         : ip,
            "label"          : 1,
            "source"         : "feodo_aggressive",
            "first_seen_utc" : fsu,
            "malware"        : r.get("malware", "").strip().strip('"'),
            "c2_status"      : r.get("c2_status", "").strip().strip('"'),
            "dst_port"       : r.get("dst_port", "").strip().strip('"'),
            "domain_source"  : "",
        }

malicious_rows = list(seen.values())
feodo_ip_set   = set(seen.keys())

n_valid = sum(1 for r in feodo_rows if IP_RE.match(r.get("dst_ip","").strip().strip('"')))
print(f"  IP valides                : {n_valid}")
print(f"  IP uniques (apres dedup)  : {len(malicious_rows)}")
print(f"  Doublons supprimes        : {len(feodo_rows) - len(malicious_rows)}")

OUT_MALICIOUS.parent.mkdir(parents=True, exist_ok=True)
fieldnames_mal = ["target","label","source","first_seen_utc","malware","c2_status","dst_port","domain_source"]
with open(OUT_MALICIOUS, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=fieldnames_mal)
    w.writeheader()
    w.writerows(malicious_rows)

print(f"  -> {OUT_MALICIOUS}")

# ---------------------------------------------------------------------------
# PHASE 2 — IP benignes candidates via Tranco DNS
# ---------------------------------------------------------------------------
print()
print("=" * 60)
print(f"PHASE 2 — Tranco DNS top-{TOP_N}  (label=0, candidates par proxy)")
print("=" * 60)

with open(RAW_TRANCO, encoding="utf-8") as f:
    tranco_reader = csv.reader(f)
    tranco_domains = []
    for row in tranco_reader:
        if len(row) >= 2:
            domain = row[1].strip().lower().rstrip(".")
            if domain:
                tranco_domains.append(domain)
        if len(tranco_domains) >= TOP_N:
            break

print(f"  Domaines a resoudre       : {len(tranco_domains)}")

socket.setdefaulttimeout(TIMEOUT)

resolved_map   = {}   # ip -> domain (premier domaine qui l'a donnee)
failed_count   = 0
success_count  = 0

from concurrent.futures import ThreadPoolExecutor, as_completed

def resolve_domain(domain):
    try:
        results = socket.getaddrinfo(domain, None, socket.AF_INET)
        ips = set()
        for res in results:
            ip = res[4][0]
            if IP_RE.match(ip):
                ips.add(ip)
        return domain, list(ips), None
    except Exception as e:
        return domain, [], str(e)

print("  Resolution DNS en cours (parallele, 64 workers)...")
with ThreadPoolExecutor(max_workers=64) as executor:
    futures = {executor.submit(resolve_domain, d): d for d in tranco_domains}
    done = 0
    for future in as_completed(futures):
        domain, ips, err = future.result()
        done += 1
        if done % 500 == 0:
            print(f"    ... {done}/{TOP_N} ({success_count} resolus, {failed_count} echecs)")
        if ips:
            success_count += 1
            for ip in ips:
                if ip not in resolved_map:
                    resolved_map[ip] = domain
        else:
            failed_count += 1

print(f"  Domaines resolus          : {success_count}")
print(f"  Domaines echecs DNS       : {failed_count}")
print(f"  IP brutes obtenues        : {len(resolved_map)}")

# Exclure les IP presentes dans Feodo
excluded     = {ip for ip in resolved_map if ip in feodo_ip_set}
benign_ips   = {ip: dom for ip, dom in resolved_map.items() if ip not in feodo_ip_set}

print(f"  IP exclues (dans Feodo)   : {len(excluded)}")
print(f"  IP benignes candidates    : {len(benign_ips)}")

benign_rows = [
    {
        "target"         : ip,
        "label"          : 0,
        "source"         : "tranco_dns",
        "first_seen_utc" : "",
        "malware"        : "",
        "c2_status"      : "",
        "dst_port"       : "",
        "domain_source"  : dom,
    }
    for ip, dom in benign_ips.items()
]

with open(OUT_BENIGN, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=fieldnames_mal)
    w.writeheader()
    w.writerows(benign_rows)

print(f"  -> {OUT_BENIGN}")

# ---------------------------------------------------------------------------
# PHASE 3 — Fusion
# ---------------------------------------------------------------------------
print()
print("=" * 60)
print("PHASE 3 — Fusion  ->  ips.csv")
print("=" * 60)

all_rows = malicious_rows + benign_rows

with open(OUT_FINAL, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=fieldnames_mal)
    w.writeheader()
    w.writerows(all_rows)

label_dist = collections.Counter(r["label"] for r in all_rows)
print(f"  Total lignes              : {len(all_rows)}")
print(f"  label=1 (malveillantes)   : {label_dist[1]}")
print(f"  label=0 (benignes proxy)  : {label_dist[0]}")
ratio = label_dist[0] / label_dist[1] if label_dist[1] else 0
print(f"  Ratio label0/label1       : {ratio:.2f}")
print(f"  -> {OUT_FINAL}")
print()
print("Terminé. Aucun fichier existant modifie.")
