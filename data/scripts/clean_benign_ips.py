"""
clean_benign_ips.py
-------------------
Nettoyage des IP benignes candidates (Tranco DNS) :
  1. Charger ips_benign_candidates.csv (6 743 IP)
  2. Exclure les IP non-routables Internet-facing :
       - RFC 1918 : 10.x, 172.16-31.x, 192.168.x
       - Loopback  : 127.x
       - Link-local: 169.254.x
       - Multicast : 224.x - 239.x
       - Reserved  : 240.x - 255.x
       - Bogon     : 0.x
  3. Verifier l'absence d'overlap avec Feodo Aggressive
  4. Mettre a jour ips_benign_candidates.csv (version propre)
  5. Regenerer ips.csv (fusion malicious + benign propres)
  6. Produire le rapport

Ne modifie pas : dataset_osint.csv, dataset_osint_raw.csv, data/models/
"""

import csv
import io
import re
import ipaddress
import collections
from pathlib import Path

ROOT          = Path(__file__).resolve().parent.parent.parent
IN_BENIGN     = ROOT / "data/processed/ips_benign_candidates.csv"
IN_MALICIOUS  = ROOT / "data/processed/ips_malicious.csv"
RAW_FEODO     = ROOT / "data/raw/feodo/ipblocklist_aggressive (2).csv"
OUT_BENIGN    = ROOT / "data/processed/ips_benign_candidates.csv"
OUT_FINAL     = ROOT / "data/processed/ips.csv"

IP_RE = re.compile(r"^\d{1,3}(\.\d{1,3}){3}$")

# ---------------------------------------------------------------------------
# Reseaux a exclure (non-routables Internet-facing)
# ---------------------------------------------------------------------------
EXCLUDED_NETS = [
    # RFC 1918 — private
    ipaddress.ip_network("10.0.0.0/8"),
    ipaddress.ip_network("172.16.0.0/12"),
    ipaddress.ip_network("192.168.0.0/16"),
    # Loopback
    ipaddress.ip_network("127.0.0.0/8"),
    # Link-local
    ipaddress.ip_network("169.254.0.0/16"),
    # Multicast
    ipaddress.ip_network("224.0.0.0/4"),
    # Reserved / bogon
    ipaddress.ip_network("240.0.0.0/4"),
    # This-network (bogon)
    ipaddress.ip_network("0.0.0.0/8"),
    # Shared address space (RFC 6598)
    ipaddress.ip_network("100.64.0.0/10"),
    # Documentation (RFC 5737)
    ipaddress.ip_network("192.0.2.0/24"),
    ipaddress.ip_network("198.51.100.0/24"),
    ipaddress.ip_network("203.0.113.0/24"),
    # IETF Protocol Assignments
    ipaddress.ip_network("192.0.0.0/24"),
    # Benchmark testing (RFC 2544)
    ipaddress.ip_network("198.18.0.0/15"),
]


def is_non_routable(ip_str: str) -> str | None:
    """Retourne la raison d'exclusion ou None si IP publique routable."""
    try:
        ip = ipaddress.ip_address(ip_str)
    except ValueError:
        return "invalid"

    for net in EXCLUDED_NETS:
        if ip in net:
            return str(net)
    return None


# ---------------------------------------------------------------------------
# Charger Feodo pour controle overlap
# ---------------------------------------------------------------------------
with open(RAW_FEODO, encoding="utf-8") as f:
    content = f.read()

data_lines = [l for l in content.splitlines()
              if not l.startswith("#") and l.strip()]
reader = csv.DictReader(io.StringIO("\n".join(data_lines)))
feodo_ip_set = {
    r.get("dst_ip", "").strip().strip('"')
    for r in reader
    if IP_RE.match(r.get("dst_ip", "").strip().strip('"'))
}

# ---------------------------------------------------------------------------
# Charger les IP benignes candidates
# ---------------------------------------------------------------------------
with open(IN_BENIGN, encoding="utf-8") as f:
    benign_rows = list(csv.DictReader(f))

n_initial = len(benign_rows)

# ---------------------------------------------------------------------------
# Appliquer les filtres
# ---------------------------------------------------------------------------
kept        = []
excluded_nr = []   # non-routables
excluded_fo = []   # overlap Feodo
excluded_inv= []   # invalides format

for row in benign_rows:
    ip = row["target"].strip()

    if not IP_RE.match(ip):
        excluded_inv.append(ip)
        continue

    reason = is_non_routable(ip)
    if reason:
        excluded_nr.append((ip, reason))
        continue

    if ip in feodo_ip_set:
        excluded_fo.append(ip)
        continue

    kept.append(row)

# ---------------------------------------------------------------------------
# Stats de nettoyage
# ---------------------------------------------------------------------------
print("=" * 60)
print("RAPPORT DE NETTOYAGE — IP benignes candidates")
print("=" * 60)
print(f"  IP Tranco initiales            : {n_initial}")
print(f"  IP invalides (format)          : {len(excluded_inv)}")
print()

# Breakdown des exclusions non-routables
nr_counter = collections.Counter(reason for _, reason in excluded_nr)
print(f"  IP non-routables supprimees    : {len(excluded_nr)}")
for net, count in sorted(nr_counter.items(), key=lambda x: -x[1]):
    print(f"    {net:<25} : {count}")
print()

print(f"  IP overlap Feodo supprimees    : {len(excluded_fo)}")
if excluded_fo:
    print(f"    Exemples : {excluded_fo[:3]}")
print()
print(f"  IP benignes finales (propres)  : {len(kept)}")

# ---------------------------------------------------------------------------
# Ecrire ips_benign_candidates.csv propre
# ---------------------------------------------------------------------------
fieldnames = ["target","label","source","first_seen_utc","malware","c2_status","dst_port","domain_source"]
with open(OUT_BENIGN, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=fieldnames)
    w.writeheader()
    w.writerows(kept)

print(f"\n  -> {OUT_BENIGN} mis a jour")

# ---------------------------------------------------------------------------
# Charger malicious + fusionner
# ---------------------------------------------------------------------------
with open(IN_MALICIOUS, encoding="utf-8") as f:
    malicious_rows = list(csv.DictReader(f))

n_malicious = len(malicious_rows)
all_rows    = malicious_rows + kept

with open(OUT_FINAL, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=fieldnames)
    w.writeheader()
    w.writerows(all_rows)

label_dist = collections.Counter(int(r["label"]) for r in all_rows)

print()
print("=" * 60)
print("DATASET IP FINAL")
print("=" * 60)
print(f"  label=1 (malveillantes Feodo)  : {n_malicious}")
print(f"  label=0 (benignes candidates)  : {len(kept)}")
print(f"  Total                          : {len(all_rows)}")
ratio = len(kept) / n_malicious if n_malicious else 0
print(f"  Ratio label0 / label1          : {ratio:.3f}")
print(f"\n  -> {OUT_FINAL}")
print("\nAucun fichier existant modifie (dataset_osint, modeles).")
