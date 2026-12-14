"""
prepare_splits.py — Split train/val/test sans data leakage

PRINCIPE ANTI-LEAKAGE :
  - Le split se fait par GROUPE de cibles (target_type + target).
  - Toutes les observations d'une même cible restent dans le même split.
  - Un IOC qui apparaît dans train ne peut jamais apparaître dans val ou test.

FICHIERS PRODUITS :
  data/datasets/splits/train.csv   — 70% des cibles
  data/datasets/splits/val.csv     — 15% des cibles
  data/datasets/splits/test.csv    — 15% des cibles (simulation réelle)

SOURCE :
  Par défaut : data/datasets/dataset_osint.csv (vue courante, 1 ligne/cible)
  Option --raw : data/datasets/dataset_osint_raw.csv (historique complet)
    → dans ce cas, toutes les observations d'une cible restent dans le même split.

USAGE :
  python prepare_splits.py
  python prepare_splits.py --train 0.70 --val 0.15 --test 0.15
  python prepare_splits.py --raw
  python prepare_splits.py --seed 42
"""

import argparse
import os
import logging
import hashlib
import pandas as pd
import numpy as np
from typing import Tuple

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)

DEFAULT_INPUT   = "data/datasets/dataset_osint.csv"
RAW_INPUT       = "data/datasets/dataset_osint_raw.csv"
SPLITS_DIR      = "data/datasets/splits"
TRAIN_PATH      = os.path.join(SPLITS_DIR, "train.csv")
VAL_PATH        = os.path.join(SPLITS_DIR, "val.csv")
TEST_PATH       = os.path.join(SPLITS_DIR, "test.csv")


# =============================================================================
# Split par groupe (anti-leakage)
# =============================================================================

def _target_key(row) -> str:
    """Clé unique pour identifier une cible indépendamment de l'observation."""
    return f"{row['target_type']}::{row['target']}"


def group_split(
    df: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float   = 0.15,
    test_ratio: float  = 0.15,
    seed: int          = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split stratifié par groupe de cibles.

    Algorithme :
    1. Extraire les groupes uniques (target_type + target) avec leur label dominant.
    2. Shuffler les groupes (seed fixé pour reproductibilité).
    3. Stratifier sur le label : maintenir la proportion label=0/1 dans chaque split.
    4. Assigner chaque groupe à train/val/test.
    5. Toutes les observations d'un groupe vont dans le même split.
    """
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-9, \
        "Les ratios doivent sommer à 1.0"

    # Créer la clé de groupe
    df = df.copy()
    df["_group_key"] = df.apply(_target_key, axis=1)

    # Groupes uniques avec label dominant
    groups = (
        df.groupby("_group_key")["label"]
        .agg(lambda x: x.mode().iloc[0])
        .reset_index()
        .rename(columns={"label": "_label"})
    )

    # Normaliser le label pour la stratification
    groups["_label"] = groups["_label"].astype(str).map({"0": 0, "1": 1, "0.0": 0, "1.0": 1})
    groups = groups.dropna(subset=["_label"])
    groups["_label"] = groups["_label"].astype(int)

    # Shuffle reproductible
    rng = np.random.RandomState(seed)
    groups = groups.sample(frac=1, random_state=rng).reset_index(drop=True)

    # Split stratifié par label
    train_keys, val_keys, test_keys = set(), set(), set()

    for label_val in [0, 1]:
        g = groups[groups["_label"] == label_val]["_group_key"].tolist()
        n = len(g)
        n_train = int(round(n * train_ratio))
        n_val   = int(round(n * val_ratio))
        # test = le reste
        train_keys.update(g[:n_train])
        val_keys.update(g[n_train:n_train + n_val])
        test_keys.update(g[n_train + n_val:])

    # Assigner les observations
    df_train = df[df["_group_key"].isin(train_keys)].drop(columns=["_group_key"])
    df_val   = df[df["_group_key"].isin(val_keys)].drop(columns=["_group_key"])
    df_test  = df[df["_group_key"].isin(test_keys)].drop(columns=["_group_key"])

    return df_train, df_val, df_test


# =============================================================================
# Vérification anti-leakage
# =============================================================================

def verify_no_leakage(
    df_train: pd.DataFrame,
    df_val: pd.DataFrame,
    df_test: pd.DataFrame,
) -> bool:
    """
    Vérifie qu'aucune cible ne traverse plusieurs splits.
    Retourne True si tout est propre, False sinon.
    """
    def keys(df):
        return set(zip(df["target_type"].astype(str), df["target"].astype(str)))

    train_keys = keys(df_train)
    val_keys   = keys(df_val)
    test_keys  = keys(df_test)

    tv = train_keys & val_keys
    tt = train_keys & test_keys
    vt = val_keys   & test_keys

    ok = True
    if tv:
        logger.error(f"LEAKAGE train/val : {len(tv)} cibles communes")
        ok = False
    else:
        logger.info("train ∩ val = vide")

    if tt:
        logger.error(f"LEAKAGE train/test : {len(tt)} cibles communes")
        ok = False
    else:
        logger.info("train ∩ test = vide")

    if vt:
        logger.error(f"LEAKAGE val/test : {len(vt)} cibles communes")
        ok = False
    else:
        logger.info("val ∩ test = vide")

    total_in  = len(train_keys) + len(val_keys) + len(test_keys)
    total_all = len(train_keys | val_keys | test_keys)
    if total_in != total_all:
        logger.error(f"Cibles manquantes ou dupliquées : {total_in} != {total_all}")
        ok = False

    return ok


# =============================================================================
# Stats
# =============================================================================

def print_split_stats(
    df_train: pd.DataFrame,
    df_val: pd.DataFrame,
    df_test: pd.DataFrame,
    source_df: pd.DataFrame,
) -> None:
    total_targets = source_df[["target_type", "target"]].drop_duplicates()
    print("\n" + "=" * 60)
    print("SPLITS ML (anti-leakage)")
    print("=" * 60)
    print(f"  Cibles uniques source  : {len(total_targets)}")
    print(f"  Observations source    : {len(source_df)}")

    for name, df in [("train", df_train), ("val", df_val), ("test", df_test)]:
        n_targets = df[["target_type", "target"]].drop_duplicates()
        n0 = (df["label"].isin([0, "0"])).sum()
        n1 = (df["label"].isin([1, "1"])).sum()
        pct = len(df) / len(source_df) * 100
        print(f"\n  {name:<6} : {len(df):>4} obs / {len(n_targets):>4} cibles "
              f"({pct:.1f}%)  label=0:{n0}  label=1:{n1}")

    print("=" * 60 + "\n")


# =============================================================================
# Pipeline principal
# =============================================================================

def prepare(
    input_path: str  = DEFAULT_INPUT,
    train_ratio: float = 0.70,
    val_ratio: float   = 0.15,
    test_ratio: float  = 0.15,
    seed: int          = 42,
) -> None:
    if not os.path.exists(input_path):
        logger.error(f"Fichier source introuvable : {input_path}")
        return

    df = pd.read_csv(input_path)
    logger.info(f"Source chargée : {input_path} ({len(df)} lignes)")

    # Vérification préalable : pas de lignes label=0 avec TI
    import math
    def is_null(v):
        if v is None: return True
        try:
            if math.isnan(float(str(v))): return True
        except Exception: pass
        return str(v).strip() in ("", "nan", "None", "NaN")

    benign = df[df["label"].isin([0, "0"])]
    ti_cols = ["malware_family", "threat_type", "confidence_level", "tags"]
    contaminated = benign[~benign[ti_cols].apply(lambda col: col.map(is_null)).all(axis=1)]
    if len(contaminated) > 0:
        logger.warning(
            f"{len(contaminated)} lignes label=0 avec champs TI non-nuls — "
            f"elles seront nettoyées avant le split"
        )
        df.loc[df["label"].isin([0, "0"]), ti_cols] = None

    # Split
    df_train, df_val, df_test = group_split(df, train_ratio, val_ratio, test_ratio, seed)

    # Vérification anti-leakage
    ok = verify_no_leakage(df_train, df_val, df_test)
    if not ok:
        logger.error("Split annulé : leakage détecté")
        return

    # Sauvegarde
    os.makedirs(SPLITS_DIR, exist_ok=True)
    df_train.to_csv(TRAIN_PATH, index=False, encoding="utf-8")
    df_val.to_csv(VAL_PATH,   index=False, encoding="utf-8")
    df_test.to_csv(TEST_PATH,  index=False, encoding="utf-8")

    logger.info(f"train -> {TRAIN_PATH}")
    logger.info(f"val   -> {VAL_PATH}")
    logger.info(f"test  -> {TEST_PATH}")

    print_split_stats(df_train, df_val, df_test, df)


# =============================================================================
# CLI
# =============================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Split train/val/test sans data leakage",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--input",  type=str,   default=DEFAULT_INPUT)
    parser.add_argument("--raw",    action="store_true",
                        help="Utiliser le fichier historique raw (toutes observations)")
    parser.add_argument("--train",  type=float, default=0.70)
    parser.add_argument("--val",    type=float, default=0.15)
    parser.add_argument("--test",   type=float, default=0.15)
    parser.add_argument("--seed",   type=int,   default=42)
    args = parser.parse_args()

    input_path = RAW_INPUT if args.raw else args.input
    prepare(
        input_path  = input_path,
        train_ratio = args.train,
        val_ratio   = args.val,
        test_ratio  = args.test,
        seed        = args.seed,
    )
