"""
collect_bgp_prefixes.py
=======================
Collecte les préfixes BGP annoncés pour les 31 129 IPs du dataset ML.
Source : RIPE stat API network-info (gratuit, pas de clé requise)

Stratégie :
  - Déduplique par /24 → 16 844 requêtes au lieu de 31 129
  - 20 workers parallèles → ~15-25 min en pratique
  - Cache persistant dans data/processed/bgp_prefix_cache.json
  - Reprend là où ça s'est arrêté si interrompu

Output : data/processed/bgp_prefix_cache.json
  { "192.168.1.0/24": {"prefix": "192.168.0.0/22", "prefix_length": 22, "asn": 1234} }

RÈGLES :
  ✅ Couverture symétrique bénignes ET malveillantes
  ✅ Aucune information de label utilisée
  ✅ Données comportementales réseau (BGP = infrastructure publique)
  ❌ Pas de modification du dataset
  ❌ Pas de réentraînement
"""

import json
import time
import pandas as pd
import httpx
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT       = Path(__file__).resolve().parent.parent.parent
FEAT_CSV   = ROOT / "data/processed/ip_ml_features.csv"
CACHE_PATH = ROOT / "data/processed/bgp_prefix_cache.json"

RIPE_URL   = "https://stat.ripe.net/data/network-info/data.json?resource={ip}"
MAX_WORKERS = 20
TIMEOUT     = 8.0
SLEEP_ON_ERR = 2.0   # pause si erreur réseau


def lookup_bgp(prefix_24: str) -> dict:
    """
    Interroge RIPE network-info pour une IP représentative du /24.
    Retourne le préfixe BGP annoncé (plus spécifique que le /24).
    """
    # Prendre la .1 du /24 comme IP représentative
    ip = prefix_24.replace(".0/24", ".1")
    try:
        r = httpx.get(RIPE_URL.format(ip=ip), timeout=TIMEOUT)
        if r.status_code == 200:
            data = r.json().get("data", {})
            prefix = data.get("prefix")        # ex: "185.220.101.0/24"
            asns   = data.get("asns", [])
            asn    = int(asns[0]) if asns else None
            pl = None
            if prefix and "/" in str(prefix):
                pl = int(str(prefix).split("/")[1])
            return {
                "prefix"        : prefix,
                "prefix_length" : pl,
                "asn_bgp"       : asn,
                "ok"            : True,
            }
        else:
            return {"ok": False, "status": r.status_code}
    except Exception as e:
        return {"ok": False, "error": str(e)[:80]}


def main():
    print("=" * 62)
    print("COLLECTE PRÉFIXES BGP — RIPE stat network-info")
    print("=" * 62)

    # Charger le dataset et extraire les /24 uniques
    df = pd.read_csv(FEAT_CSV)
    df["prefix_24"] = df["target"].apply(
        lambda ip: ".".join(str(ip).split(".")[:3]) + ".0/24"
    )
    all_prefix_24 = df["prefix_24"].unique().tolist()
    print(f"IPs totales             : {len(df)}")
    print(f"Préfixes /24 uniques    : {len(all_prefix_24)}")

    # Charger le cache existant
    cache = {}
    if CACHE_PATH.exists():
        with open(CACHE_PATH, encoding="utf-8") as f:
            try:
                cache = json.load(f)
            except Exception:
                cache = {}
    print(f"En cache déjà           : {len(cache)}")

    # Déterminer les /24 restants
    todo = [p for p in all_prefix_24 if p not in cache]
    print(f"À collecter             : {len(todo)}")
    print()

    if not todo:
        print("Cache complet. Rien à collecter.")
        _print_stats(cache, df)
        return

    # Collecte parallèle avec sauvegarde toutes les 500 requêtes
    t0 = time.time()
    done = 0
    errors = 0

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        futures = {ex.submit(lookup_bgp, p24): p24 for p24 in todo}
        for fut in as_completed(futures):
            p24 = futures[fut]
            result = fut.result()
            cache[p24] = result
            done += 1
            if not result.get("ok"):
                errors += 1

            if done % 500 == 0:
                elapsed = time.time() - t0
                remaining = (len(todo) - done) * (elapsed / done)
                print(f"  {done}/{len(todo)}  erreurs={errors}  "
                      f"écoulé={elapsed/60:.1f}min  "
                      f"restant={remaining/60:.1f}min")
                # Sauvegarde intermédiaire
                with open(CACHE_PATH, "w", encoding="utf-8") as f:
                    json.dump(cache, f)

    # Sauvegarde finale
    with open(CACHE_PATH, "w", encoding="utf-8") as f:
        json.dump(cache, f)

    elapsed_total = time.time() - t0
    print(f"\n  Collecte terminée : {done} /24  "
          f"erreurs={errors}  temps={elapsed_total/60:.1f}min")
    print(f"  Cache sauvegardé  : {CACHE_PATH}")

    _print_stats(cache, df)


def _print_stats(cache: dict, df: pd.DataFrame):
    """Affiche les statistiques de couverture et distribution."""
    df["prefix_24"] = df["target"].apply(
        lambda ip: ".".join(str(ip).split(".")[:3]) + ".0/24"
    )

    def get_pl(ip):
        p24 = ".".join(str(ip).split(".")[:3]) + ".0/24"
        entry = cache.get(p24, {})
        if entry.get("ok") and entry.get("prefix_length") is not None:
            return entry["prefix_length"]
        return None

    df["prefix_length_bgp"] = df["target"].apply(get_pl)

    total   = len(df)
    covered = df["prefix_length_bgp"].notna().sum()
    mal_cov = df[df["label"]==1]["prefix_length_bgp"].notna().sum()
    ben_cov = df[df["label"]==0]["prefix_length_bgp"].notna().sum()
    NM = (df["label"]==1).sum()
    NB = (df["label"]==0).sum()

    print()
    print("=" * 62)
    print("STATISTIQUES DE COUVERTURE")
    print("=" * 62)
    print(f"  Couverture totale   : {covered}/{total} ({covered/total*100:.1f}%)")
    print(f"  Malveillantes       : {mal_cov}/{NM} ({mal_cov/NM*100:.1f}%)")
    print(f"  Bénignes            : {ben_cov}/{NB} ({ben_cov/NB*100:.1f}%)")

    mal = df[df["label"]==1]["prefix_length_bgp"].dropna()
    ben = df[df["label"]==0]["prefix_length_bgp"].dropna()
    if len(mal) > 0 and len(ben) > 0:
        print(f"\n  Moy prefix_length malv  : {mal.mean():.2f}  (std={mal.std():.2f})")
        print(f"  Moy prefix_length benin : {ben.mean():.2f}  (std={ben.std():.2f})")
        print(f"  Delta                   : {mal.mean()-ben.mean():.2f}")

        print("\n  Distribution par plage :")
        print(f"  {'Plage':<12} {'Bénin':>8} {'Ben%':>6}  {'Malv':>8} {'Mal%':>6}")
        print("  " + "-"*45)
        for label, low, high in [("/8-/12",8,12), ("/13-/16",13,16),
                                   ("/17-/20",17,20), ("/21-/22",21,22),
                                   ("/23-/24",23,24)]:
            nb = int(((ben >= low) & (ben <= high)).sum())
            nm = int(((mal >= low) & (mal <= high)).sum())
            print(f"  {label:<12} {nb:>8} {nb/len(ben)*100:>5.1f}%  "
                  f"{nm:>8} {nm/len(mal)*100:>5.1f}%")


if __name__ == "__main__":
    main()
