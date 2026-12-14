"""
scripts/build_domain_dataset.py
================================
Construction du dataset Domain (~40k) pour l'entraînement du modèle ML Domain.

Objectif : ~20 000 bénins + ~20 000 malveillants = ~40 000 uniques
Priorité : représentativité et qualité, pas le chiffre 40k à tout prix.

Sources malveillantes (priorité de déduplication) :
  1. ThreatFox    : C2 / malware
  2. URLhaus      : malware distribution (CSV public)
  3. OpenPhish    : phishing (feed GitHub public)
  4. EdgePhish    : phishing local

Sources bénignes :
  Tranco top-1M, échantillonné en 5 tranches pour diversité de profils :
    A : rang 1–10 000        (4 000 domaines)
    B : rang 10 001–50 000   (4 000 domaines)
    C : rang 50 001–200 000  (4 000 domaines)
    D : rang 200 001–500 000 (4 000 domaines)
    E : rang 500 001–1 000 000 (4 000 domaines)

Règles fondamentales :
  - source, threat_type, malware_family, first_seen = métadonnées uniquement
  - jamais features ML
  - 0 données synthétiques / générées artificiellement
  - normalisation stricte du domaine
  - déduplication + détection collisions bénin/malveillant
"""

import asyncio
import csv
import io
import json
import logging
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple
from urllib.parse import urlparse

import httpx

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)

# ── Chemins ──────────────────────────────────────────────────────────────────
ROOT           = Path(__file__).resolve().parents[1]
TRANCO_PATH    = ROOT / "data" / "raw" / "tranco.csv"
EDGEPHISH_PATH = ROOT / "data" / "raw" / "edgephish" / "balanced_urls.csv"
OUT_CSV        = ROOT / "data" / "datasets" / "dataset_domain_raw.csv"
OUT_REPORT     = ROOT / "data" / "processed" / "domain_dataset_report.json"

# ── Endpoints publics ─────────────────────────────────────────────────────────
THREATFOX_RECENT = "https://threatfox.abuse.ch/export/csv/recent/"
URLHAUS_CSV      = "https://urlhaus.abuse.ch/downloads/csv_recent/"
OPENPHISH_FEED   = "https://raw.githubusercontent.com/openphish/public_feed/refs/heads/main/feed.txt"

# ── Tranches Tranco ───────────────────────────────────────────────────────────
TRANCO_SLICES = [
    ("A_top10k",     1,       10_000,  4_000),
    ("B_10k_50k",    10_001,  50_000,  4_000),
    ("C_50k_200k",   50_001,  200_000, 4_000),
    ("D_200k_500k",  200_001, 500_000, 4_000),
    ("E_500k_1M",    500_001, 1_000_000, 4_000),
]

# ── Catégories ThreatFox ──────────────────────────────────────────────────────
THREATFOX_CATEGORY = {
    "botnet_cc": "c2_malware",
    "malware_download": "malware_distribution",
    "malware_distribution": "malware_distribution",
    "payload_delivery": "malware_distribution",
    "phishing": "phishing",
    "spam": "other",
    "exploit": "other",
}

# ── Priorité source (déduplication inter-sources malveillants) ────────────────
SOURCE_PRIORITY = {"threatfox": 0, "urlhaus": 1, "openphish": 2, "edgephish": 3}

# ── Exclusions statiques ──────────────────────────────────────────────────────
EXCLUSION_SUFFIXES = {
    "amazonaws.com", "googleusercontent.com", "cloudfront.net",
    "github.io", "ngrok.io", "ngrok-free.app", "githubusercontent.com",
}
EXCLUSION_EXACT = {"localhost", "example.com", "test.com", "invalid"}

# ── Regex ─────────────────────────────────────────────────────────────────────
_IP_RE     = re.compile(r"^\d{1,3}(\.\d{1,3}){3}$")
_DOMAIN_RE = re.compile(
    r"^(?!-)(?:[a-zA-Z0-9\-]{1,63}\.)+[a-zA-Z]{2,}$"
)


# ─────────────────────────────────────────────────────────────────────────────
# Normalisation
# ─────────────────────────────────────────────────────────────────────────────

def extract_domain(raw: str) -> Optional[str]:
    """Extrait et normalise le domaine depuis une URL ou un hostname brut."""
    if not raw or not isinstance(raw, str):
        return None
    raw = raw.strip().lower()
    if "://" in raw:
        try:
            host = urlparse(raw).hostname or ""
        except Exception:
            return None
    else:
        host = raw.split("/")[0].split(":")[0].strip()

    if not host or _IP_RE.match(host):
        return None
    if not _DOMAIN_RE.match(host):
        return None
    parts = host.split(".")
    if len(parts) < 2 or max(len(p) for p in parts) < 2:
        return None
    if host in EXCLUSION_EXACT:
        return None
    for suf in EXCLUSION_SUFFIXES:
        if host == suf or host.endswith("." + suf):
            return None
    return host


# ─────────────────────────────────────────────────────────────────────────────
# Sources malveillantes
# ─────────────────────────────────────────────────────────────────────────────

async def fetch_threatfox(limit: int = 10_000) -> List[Dict]:
    logger.info("ThreatFox : téléchargement CSV recent…")
    try:
        async with httpx.AsyncClient(timeout=25, follow_redirects=True) as c:
            r = await c.get(THREATFOX_RECENT, headers={"User-Agent": "osint-research/1.0"})
        r.raise_for_status()
    except Exception as exc:
        logger.warning("ThreatFox échoué : %s", exc)
        return []

    records: List[Dict] = []
    seen: Set[str] = set()
    date_re = re.compile(r"^\d{4}-\d{2}-\d{2}")

    for row in csv.reader(io.StringIO(r.text)):
        if not row or row[0].strip().startswith("#"):
            continue
        row = [c.strip().strip('"') for c in row]
        if len(row) < 4:
            continue
        ioc_type = row[3] if len(row) > 3 else ""
        if ioc_type not in ("domain", "url", "hostname"):
            continue
        domain = extract_domain(row[2] if len(row) > 2 else "")
        if not domain or domain in seen:
            continue
        seen.add(domain)

        threat_raw = row[4] if len(row) > 4 else ""
        mal_p      = row[7] if len(row) > 7 else ""
        mal_a      = row[6] if len(row) > 6 else ""
        conf_raw   = row[9] if len(row) > 9 else ""
        tags_raw   = row[12] if len(row) > 12 else ""

        malware = mal_p or mal_a
        if malware and (malware.isdigit() or date_re.match(malware)):
            malware = mal_a or ""
        try:
            conf = int(float(conf_raw)) if conf_raw.strip() else None
            if conf is not None and not (0 <= conf <= 100):
                conf = None
        except (ValueError, TypeError):
            conf = None

        records.append({
            "target": domain, "label": 1, "source": "threatfox",
            "threat_category": THREATFOX_CATEGORY.get(threat_raw.lower(), "c2_malware"),
            "threat_type": threat_raw,
            "malware_family": malware,
            "confidence_level": conf,
            "first_seen": row[0] if row else "",
            "tags": tags_raw,
            "tranco_slice": "",
        })
        if len(records) >= limit:
            break

    logger.info("ThreatFox : %d domaines", len(records))
    return records


async def fetch_urlhaus(limit: int = 10_000) -> List[Dict]:
    logger.info("URLhaus : téléchargement CSV public…")
    try:
        async with httpx.AsyncClient(timeout=25, follow_redirects=True) as c:
            r = await c.get(URLHAUS_CSV, headers={"User-Agent": "osint-research/1.0"})
        r.raise_for_status()
    except Exception as exc:
        logger.warning("URLhaus échoué : %s", exc)
        return []

    records: List[Dict] = []
    seen: Set[str] = set()
    for row in csv.reader(io.StringIO(r.text)):
        if not row or row[0].strip().startswith("#"):
            continue
        row = [c.strip().strip('"') for c in row]
        if len(row) < 3:
            continue
        domain = extract_domain(row[2] if len(row) > 2 else "")
        if not domain or domain in seen:
            continue
        seen.add(domain)
        tags_raw = row[6] if len(row) > 6 else ""
        tags = [t.strip() for t in tags_raw.split(",") if t.strip()]
        records.append({
            "target": domain, "label": 1, "source": "urlhaus",
            "threat_category": "malware_distribution",
            "threat_type": row[5] if len(row) > 5 else "malware_download",
            "malware_family": tags[0] if tags else "",
            "confidence_level": None,
            "first_seen": row[1] if len(row) > 1 else "",
            "tags": ",".join(tags[:5]),
            "tranco_slice": "",
        })
        if len(records) >= limit:
            break

    logger.info("URLhaus : %d domaines", len(records))
    return records


async def fetch_openphish(limit: int = 5_000) -> List[Dict]:
    logger.info("OpenPhish : téléchargement feed…")
    try:
        async with httpx.AsyncClient(timeout=15, follow_redirects=True) as c:
            r = await c.get(OPENPHISH_FEED, headers={"User-Agent": "osint-research/1.0"})
        r.raise_for_status()
        lines = r.text.strip().splitlines()
    except Exception as exc:
        logger.warning("OpenPhish échoué : %s", exc)
        return []

    records: List[Dict] = []
    seen: Set[str] = set()
    for line in lines:
        url = line.strip()
        if not url or not url.startswith("http"):
            continue
        domain = extract_domain(url)
        if not domain or domain in seen:
            continue
        seen.add(domain)
        records.append({
            "target": domain, "label": 1, "source": "openphish",
            "threat_category": "phishing",
            "threat_type": "phishing",
            "malware_family": "",
            "confidence_level": None,
            "first_seen": "",
            "tags": "phishing",
            "tranco_slice": "",
        })
        if len(records) >= limit:
            break

    logger.info("OpenPhish : %d domaines", len(records))
    return records


def load_edgephish(limit: int = 5_000) -> List[Dict]:
    if not EDGEPHISH_PATH.exists():
        logger.warning("EdgePhish non trouvé : %s", EDGEPHISH_PATH)
        return []
    records: List[Dict] = []
    seen: Set[str] = set()
    with open(EDGEPHISH_PATH, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            lbl = (row.get("label") or "").strip().lower()
            if lbl not in ("phishing", "1"):
                continue
            domain = extract_domain(row.get("url") or "")
            if not domain or domain in seen:
                continue
            seen.add(domain)
            records.append({
                "target": domain, "label": 1, "source": "edgephish",
                "threat_category": "phishing",
                "threat_type": "phishing",
                "malware_family": "",
                "confidence_level": None,
                "first_seen": "",
                "tags": "phishing",
                "tranco_slice": "",
            })
            if len(records) >= limit:
                break

    logger.info("EdgePhish : %d domaines", len(records))
    return records


# ─────────────────────────────────────────────────────────────────────────────
# Source bénigne — Tranco stratifié
# ─────────────────────────────────────────────────────────────────────────────

def load_tranco_stratified(mal_set: Set[str]) -> Tuple[List[Dict], Dict]:
    """
    Charge les domaines bénins Tranco en 5 tranches.
    Retourne (records, stats_par_tranche).
    """
    if not TRANCO_PATH.exists():
        raise FileNotFoundError(f"Tranco introuvable : {TRANCO_PATH}")

    # Indexer le fichier par rang
    logger.info("Tranco : lecture du fichier (1M lignes)…")
    rank_to_domain: Dict[int, str] = {}
    with open(TRANCO_PATH, encoding="utf-8") as f:
        for row in csv.reader(f):
            if len(row) < 2:
                continue
            try:
                rank = int(row[0].strip())
            except ValueError:
                continue
            domain = row[1].strip().lower()
            rank_to_domain[rank] = domain

    logger.info("Tranco : %d entrées chargées", len(rank_to_domain))

    records: List[Dict] = []
    seen: Set[str] = set()
    slice_stats: Dict[str, Dict] = {}

    for slice_name, rank_min, rank_max, target_n in TRANCO_SLICES:
        added = 0; collisions = 0; invalid = 0; candidates = 0

        for rank in range(rank_min, rank_max + 1):
            dom = rank_to_domain.get(rank)
            if not dom:
                continue
            candidates += 1

            if not _DOMAIN_RE.match(dom):
                invalid += 1
                continue
            # Exclusions
            skip = False
            if dom in EXCLUSION_EXACT:
                invalid += 1; skip = True
            if not skip:
                for suf in EXCLUSION_SUFFIXES:
                    if dom == suf or dom.endswith("." + suf):
                        invalid += 1; skip = True; break
            if skip:
                continue
            if dom in seen:
                continue
            seen.add(dom)
            if dom in mal_set:
                collisions += 1
                continue

            records.append({
                "target": dom, "label": 0, "source": "tranco",
                "threat_category": "",
                "threat_type": "",
                "malware_family": "",
                "confidence_level": None,
                "first_seen": "",
                "tags": "",
                "tranco_slice": slice_name,
            })
            added += 1
            if added >= target_n:
                break

        slice_stats[slice_name] = {
            "range": f"{rank_min}–{rank_max}",
            "target": target_n,
            "added": added,
            "collisions": collisions,
            "invalid": invalid,
            "candidates_checked": candidates,
        }
        logger.info(
            "Tranco [%s] : %d ajoutés / %d collisions / %d invalides",
            slice_name, added, collisions, invalid
        )

    logger.info("Tranco total : %d domaines bénins", len(records))
    return records, slice_stats


# ─────────────────────────────────────────────────────────────────────────────
# Assemblage
# ─────────────────────────────────────────────────────────────────────────────

def assemble(mal_records: List[Dict], ben_records: List[Dict]) -> Tuple[List[Dict], Dict]:
    # Dédupliquer malveillants (priorité source)
    mal_dedup: Dict[str, Dict] = {}
    dupes = 0
    for r in mal_records:
        d = r["target"]
        if d not in mal_dedup:
            mal_dedup[d] = r
        else:
            ep = SOURCE_PRIORITY.get(mal_dedup[d]["source"], 9)
            np = SOURCE_PRIORITY.get(r["source"], 9)
            if np < ep:
                mal_dedup[d] = r
            dupes += 1

    mal_final = list(mal_dedup.values())
    mal_set   = set(mal_dedup.keys())

    # Re-filtrer bénins (sécurité)
    ben_filtered = [r for r in ben_records if r["target"] not in mal_set]
    ben_collision = len(ben_records) - len(ben_filtered)

    all_records = mal_final + ben_filtered

    by_source: Dict[str, Dict] = defaultdict(lambda: {"label0": 0, "label1": 0})
    by_category: Dict[str, int] = defaultdict(int)
    for r in all_records:
        k = "label0" if r["label"] == 0 else "label1"
        by_source[r["source"] or "unknown"][k] += 1
        if r["label"] == 1:
            by_category[r["threat_category"] or "other"] += 1

    stats = {
        "total":                     len(all_records),
        "label_0":                   len(ben_filtered),
        "label_1":                   len(mal_final),
        "ratio_ben_mal":             round(len(ben_filtered) / max(len(mal_final), 1), 3),
        "mal_duplicates_removed":    dupes,
        "ben_collision_removed":     ben_collision,
        "by_source":                 dict(by_source),
        "by_threat_category":        dict(by_category),
    }
    return all_records, stats


# ─────────────────────────────────────────────────────────────────────────────
# Écriture
# ─────────────────────────────────────────────────────────────────────────────

FIELDNAMES = [
    "target", "label", "source", "threat_category",
    "threat_type", "malware_family", "confidence_level",
    "first_seen", "tags", "tranco_slice",
]

def write_csv(records: List[Dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDNAMES, extrasaction="ignore")
        w.writeheader()
        w.writerows(records)
    logger.info("Dataset écrit : %s (%d lignes)", path, len(records))


def write_report(stats: Dict, src_counts: Dict, slice_stats: Dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    report = {**stats, "source_counts_raw": src_counts, "tranco_slices": slice_stats}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)


def print_report(stats: Dict, src_counts: Dict, slice_stats: Dict) -> None:
    S = "=" * 62
    print(f"\n{S}\nRAPPORT — Dataset Domain (~40k)\n{S}")

    rows = [
        ("Bénins (label=0)",             stats["label_0"]),
        ("Malveillants (label=1)",        stats["label_1"]),
        ("Total unique",                  stats["total"]),
        ("Ratio bénin/malveillant",       stats["ratio_ben_mal"]),
        ("Doublons malv. supprimés",      stats["mal_duplicates_removed"]),
        ("Collisions bénin/malv.",        stats["ben_collision_removed"]),
        ("—", "—"),
        ("ThreatFox",                     src_counts.get("threatfox", 0)),
        ("URLhaus",                       src_counts.get("urlhaus", 0)),
        ("OpenPhish",                     src_counts.get("openphish", 0)),
        ("EdgePhish",                     src_counts.get("edgephish", 0)),
        ("Tranco",                        stats["label_0"]),
    ]
    print(f"\n  {'Élément':<38} {'Résultat':>10}")
    print("  " + "-" * 50)
    for k, v in rows:
        print(f"  {k:<38} {str(v):>10}")

    print(f"\n  Malveillants par catégorie :")
    print(f"  {'Catégorie':<32} {'N':>6} {'%':>6}")
    print("  " + "-" * 46)
    total1 = stats["label_1"]
    for cat, cnt in sorted(stats["by_threat_category"].items(), key=lambda x: -x[1]):
        pct = round(cnt / total1 * 100, 1) if total1 else 0
        print(f"  {cat:<32} {cnt:>6} {pct:>5.1f}%")

    print(f"\n  Répartition source × label :")
    print(f"  {'Source':<15} {'label=0':>8} {'label=1':>8}")
    print("  " + "-" * 33)
    for src, d in sorted(stats["by_source"].items()):
        print(f"  {src:<15} {d.get('label0',0):>8} {d.get('label1',0):>8}")

    print(f"\n  Distribution Tranco par tranche (bénins) :")
    print(f"  {'Tranche':<20} {'Range':<20} {'Ajoutés':>8} {'Cibles':>8}")
    print("  " + "-" * 58)
    for sname, sd in slice_stats.items():
        print(
            f"  {sname:<20} {sd['range']:<20} "
            f"{sd['added']:>8} {sd['target']:>8}"
        )

    print(f"\n  ✅ Données réelles uniquement — 0 exemples synthétiques.\n")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

async def main():
    logger.info("=== Construction dataset Domain ~40k ===")

    # 1. Malveillants en parallèle
    results = await asyncio.gather(
        fetch_threatfox(limit=10_000),
        fetch_urlhaus(limit=10_000),
        fetch_openphish(limit=5_000),
        return_exceptions=True,
    )
    tf = results[0] if not isinstance(results[0], Exception) else []
    uh = results[1] if not isinstance(results[1], Exception) else []
    op = results[2] if not isinstance(results[2], Exception) else []
    if isinstance(results[0], Exception): logger.warning("ThreatFox : %s", results[0])
    if isinstance(results[1], Exception): logger.warning("URLhaus : %s",   results[1])
    if isinstance(results[2], Exception): logger.warning("OpenPhish : %s", results[2])

    ep = load_edgephish(limit=5_000)

    src_counts = {
        "threatfox": len(tf),
        "urlhaus":   len(uh),
        "openphish": len(op),
        "edgephish": len(ep),
    }
    all_mal = tf + uh + op + ep

    # Ensemble malveillant pré-dédupliqué pour filtrer Tranco
    mal_set_pre = {r["target"] for r in all_mal}
    logger.info("Malveillants bruts uniques : %d", len(mal_set_pre))

    # 2. Bénins Tranco stratifiés
    ben_records, slice_stats = load_tranco_stratified(mal_set=mal_set_pre)

    # 3. Assemblage
    dataset, stats = assemble(all_mal, ben_records)

    # 4. Écriture
    write_csv(dataset, OUT_CSV)
    write_report(stats, src_counts, slice_stats, OUT_REPORT)
    print_report(stats, src_counts, slice_stats)

    logger.info("=== Terminé : %d entrées → %s ===", len(dataset), OUT_CSV)


if __name__ == "__main__":
    asyncio.run(main())
