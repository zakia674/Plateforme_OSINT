"""
Tranco Scraper — domaines bénins depuis la liste Tranco
https://tranco-list.eu/

Télécharge automatiquement le top 1M de Tranco (ZIP) et l'extrait dans :
  data/raw/tranco.csv

Format CSV : rank,domain  (ex: 1,google.com)
"""
import csv
import io
import os
import zipfile
import httpx
import logging
from typing import List

logger = logging.getLogger(__name__)

TRANCO_CSV_PATH     = "data/raw/tranco.csv"
TRANCO_DOWNLOAD_URL = "https://tranco-list.eu/top-1m.csv.zip"


class TrancoScraper:
    """Charge et retourne des domaines bénins depuis la liste Tranco."""

    def __init__(self, csv_path: str = TRANCO_CSV_PATH):
        self.csv_path = csv_path

    async def ensure_downloaded(self) -> None:
        """Télécharge et extrait le fichier Tranco s'il n'existe pas encore."""
        if os.path.exists(self.csv_path):
            logger.info(f"Tranco : fichier déjà présent ({self.csv_path})")
            return

        logger.info("Téléchargement de la liste Tranco (top 1M, ZIP)...")
        os.makedirs(os.path.dirname(self.csv_path), exist_ok=True)

        async with httpx.AsyncClient(timeout=120, follow_redirects=True) as client:
            resp = await client.get(TRANCO_DOWNLOAD_URL)
            resp.raise_for_status()

        # Extraire le CSV depuis le ZIP en mémoire
        with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
            csv_name = next((n for n in zf.namelist() if n.endswith(".csv")), None)
            if not csv_name:
                raise ValueError(f"Aucun fichier CSV trouvé dans le ZIP Tranco : {zf.namelist()}")
            with zf.open(csv_name) as src, open(self.csv_path, "wb") as dst:
                dst.write(src.read())

        logger.info(f"Tranco : liste extraite → {self.csv_path}")

    def load_domains(self, limit: int = 500) -> List[str]:
        """
        Lit le CSV Tranco et retourne les `limit` premiers domaines.
        Format : rank,domain
        """
        if not os.path.exists(self.csv_path):
            raise FileNotFoundError(
                f"Fichier Tranco introuvable : {self.csv_path}\n"
                "Lance d'abord : await TrancoScraper().ensure_downloaded()"
            )
        domains = []
        with open(self.csv_path, encoding="utf-8") as f:
            reader = csv.reader(f)
            for row in reader:
                if len(row) < 2:
                    continue
                domain = row[1].strip().lower()
                if domain and "." in domain:
                    domains.append(domain)
                if len(domains) >= limit:
                    break

        logger.info(f"Tranco : {len(domains)} domaines chargés (limit={limit})")
        return domains

    async def get_domains(self, limit: int = 500) -> List[str]:
        """Télécharge si nécessaire puis retourne les domaines."""
        await self.ensure_downloaded()
        return self.load_domains(limit=limit)
