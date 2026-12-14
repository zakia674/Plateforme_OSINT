"""
enrich_nvd_post.py — Post-traitement NVD pour les lignes avec CVEs

Ce script enrichit les colonnes NVD (critical_count, high_count, max_cvss,
average_cvss) APRÈS la collecte principale, sans bloquer le pipeline.

A lancer séparément, une fois la collecte generate_dataset.py terminée.
Requiert NVD_API_KEY dans .env pour une vitesse raisonnable.
Sans clé : ~6 min pour 33 IPs avec CVEs.
Avec clé  : ~30s  pour 33 IPs avec CVEs.

Usage :
  python enrich_nvd_post.py
  python enrich_nvd_post.py --max-cves-per-ip 20
"""
import asyncio, os, sys, math, argparse
import pandas as pd
from dotenv import load_dotenv

load_dotenv()
sys.path.insert(0, ".")

import logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

FILES = [
    "data/datasets/dataset_osint.csv",
    "data/datasets/dataset_osint_raw.csv",
]


def is_null(v):
    if v is None: return True
    try:
        if math.isnan(float(str(v))): return True
    except: pass
    return str(v).strip() in ("", "nan", "None", "NaN")


def parse_cves(vulns_str, max_n=20):
    return [v.strip() for v in str(vulns_str or "").split("|")
            if v.strip().upper().startswith("CVE-")][:max_n]


async def run(max_cves_per_ip: int = 20):
    from backend.scrapers.nvd_scraper import NvdScraper
    nvd = NvdScraper()

    has_key = bool(os.getenv("NVD_API_KEY"))
    if not has_key:
        logger.warning("NVD_API_KEY absente — mode public (5 req/30s). Lent mais fonctionnel.")

    for filepath in FILES:
        if not os.path.exists(filepath):
            logger.info(f"Skip : {filepath} introuvable")
            continue

        df = pd.read_csv(filepath, dtype=str)
        # Lignes avec CVEs mais sans scores NVD (max_cvss vide)
        needs = df[
            df["vulnerabilities"].fillna("").str.contains("CVE-", na=False) &
            df["max_cvss"].apply(is_null)
        ]
        logger.info(f"{filepath} : {len(needs)} lignes à enrichir avec NVD")

        if len(needs) == 0:
            logger.info("  Rien à faire.")
            continue

        enriched = 0
        for idx, row in needs.iterrows():
            cve_list = parse_cves(row.get("vulnerabilities"), max_cves_per_ip)
            if not cve_list:
                continue
            try:
                nvd_data = await nvd.enrich_cves(cve_list)
                df.at[idx, "vulnerability_count"]          = str(nvd_data.get("vulnerability_count") or "")
                df.at[idx, "critical_vulnerability_count"] = str(nvd_data.get("critical_vulnerability_count") or "")
                df.at[idx, "high_vulnerability_count"]     = str(nvd_data.get("high_vulnerability_count") or "")
                df.at[idx, "max_cvss"]                     = str(nvd_data.get("max_cvss") or "")
                df.at[idx, "average_cvss"]                 = str(nvd_data.get("average_cvss") or "")
                enriched += 1
                if enriched % 5 == 0:
                    logger.info(f"  {enriched}/{len(needs)} traités...")
            except Exception as e:
                logger.warning(f"NVD erreur {row.get('target')}: {type(e).__name__}")

        df.to_csv(filepath, index=False, encoding="utf-8")
        logger.info(f"Sauvegarde : {enriched} lignes enrichies -> {filepath}")

    # Rapport final
    df_f = pd.read_csv(FILES[0])
    notnull_cvss = df_f[~df_f["max_cvss"].apply(is_null)]
    logger.info(f"Dataset final : {len(df_f)} lignes, {len(notnull_cvss)} avec max_cvss renseigné")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Post-traitement NVD CVSS")
    parser.add_argument("--max-cves-per-ip", type=int, default=20)
    args = parser.parse_args()
    asyncio.run(run(args.max_cves_per_ip))
