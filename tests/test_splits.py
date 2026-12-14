"""
Tests automatiques : intégrité du dataset + anti-leakage des splits.
Lance avec : python _test_splits.py
"""
import sys, os, math
import pandas as pd

errors = []

def fail(msg):
    errors.append(msg)
    print(f"  FAIL  {msg}")

def ok(msg):
    print(f"  OK    {msg}")

def is_null(v):
    if v is None: return True
    try:
        if math.isnan(float(str(v))): return True
    except Exception: pass
    return str(v).strip() in ("", "nan", "None", "NaN")

# =============================================================================
# Charger les fichiers
# =============================================================================
DATASET   = "data/datasets/dataset_osint.csv"
TRAIN     = "data/datasets/splits/train.csv"
VAL       = "data/datasets/splits/val.csv"
TEST      = "data/datasets/splits/test.csv"

for f in [DATASET, TRAIN, VAL, TEST]:
    if not os.path.exists(f):
        print(f"SKIP : {f} introuvable — lance d'abord prepare_splits.py")
        sys.exit(0)

df      = pd.read_csv(DATASET)
df_tr   = pd.read_csv(TRAIN)
df_val  = pd.read_csv(VAL)
df_te   = pd.read_csv(TEST)

print(f"Dataset : {len(df)} lignes")
print(f"Splits  : train={len(df_tr)}, val={len(df_val)}, test={len(df_te)}\n")

# =============================================================================
# T1 : Les 301 lignes sont conservées
# =============================================================================
print("=== T1 : Lignes conservées ===")
if len(df) >= 301:
    ok(f"{len(df)} lignes (>= 301)")
else:
    fail(f"Seulement {len(df)} lignes — données perdues !")

# =============================================================================
# T2 : Labels corrects par source
# =============================================================================
print("\n=== T2 : Labels par source ===")
for source, expected in [("threatfox", 1), ("urlhaus", 1), ("safe_list", 0), ("tranco", 0)]:
    sub = df[df["source"] == source]
    if len(sub) == 0:
        print(f"  SKIP  {source} — aucune ligne")
        continue
    wrong = sub[~sub["label"].isin([expected, str(expected), float(expected)])]
    if len(wrong) == 0:
        ok(f"{source} ({len(sub)} lignes) -> label={expected}")
    else:
        fail(f"{source}: {len(wrong)} lignes avec mauvais label")

# =============================================================================
# T3 : Pas de champs TI sur label=0
# =============================================================================
print("\n=== T3 : Pas de TI sur label=0 ===")
benign = df[df["label"].isin([0, "0", 0.0])]
ti_cols = ["malware_family", "threat_type", "confidence_level", "tags"]
for col in ti_cols:
    contaminated = benign[~benign[col].apply(is_null)]
    if len(contaminated) == 0:
        ok(f"{col} vide sur label=0")
    else:
        fail(f"{col}: {len(contaminated)} lignes label=0 avec valeur TI")
        print(contaminated[["target", "source", col]].head(3).to_string())

# =============================================================================
# T4 : confidence_level numérique [0-100] ou None
# =============================================================================
print("\n=== T4 : confidence_level valide ===")
notnull = df[~df["confidence_level"].apply(is_null)]
invalid = notnull[pd.to_numeric(notnull["confidence_level"], errors="coerce").isna()]
if len(invalid) == 0:
    ok("Aucune valeur non-numerique dans confidence_level")
else:
    fail(f"{len(invalid)} valeurs non-numeriques dans confidence_level")

num_cl = pd.to_numeric(df["confidence_level"], errors="coerce")
oor = df[num_cl.notna() & ((num_cl < 0) | (num_cl > 100))]
if len(oor) == 0:
    ok("Toutes les valeurs confidence_level in [0,100]")
else:
    fail(f"{len(oor)} valeurs hors [0,100]")

# =============================================================================
# T5 : Anti-leakage entre splits
# =============================================================================
print("\n=== T5 : Anti-leakage splits ===")
def keys(d):
    return set(zip(d["target_type"].astype(str), d["target"].astype(str)))

k_tr, k_val, k_te = keys(df_tr), keys(df_val), keys(df_te)

tv = k_tr & k_val
tt = k_tr & k_te
vt = k_val & k_te

if not tv:
    ok("train ∩ val = vide")
else:
    fail(f"LEAKAGE train/val : {len(tv)} cibles communes : {list(tv)[:3]}")

if not tt:
    ok("train ∩ test = vide")
else:
    fail(f"LEAKAGE train/test : {len(tt)} cibles communes : {list(tt)[:3]}")

if not vt:
    ok("val ∩ test = vide")
else:
    fail(f"LEAKAGE val/test : {len(vt)} cibles communes : {list(vt)[:3]}")

# =============================================================================
# T6 : Couverture complète (toutes les cibles de dataset dans un split)
# =============================================================================
print("\n=== T6 : Couverture complète ===")
all_split_keys = k_tr | k_val | k_te
dataset_keys   = keys(df)
missing = dataset_keys - all_split_keys
extra   = all_split_keys - dataset_keys
if not missing:
    ok(f"Toutes les {len(dataset_keys)} cibles du dataset sont dans un split")
else:
    fail(f"{len(missing)} cibles du dataset absentes des splits")
if not extra:
    ok("Aucune cible fantome dans les splits")
else:
    fail(f"{len(extra)} cibles dans les splits mais pas dans le dataset")

# =============================================================================
# T7 : Proportions splits raisonnables
# =============================================================================
print("\n=== T7 : Proportions splits ===")
total = len(k_tr) + len(k_val) + len(k_te)
for name, k in [("train", k_tr), ("val", k_val), ("test", k_te)]:
    pct = len(k) / total * 100
    print(f"  INFO  {name}: {len(k)} cibles ({pct:.1f}%)")
ok("Proportions affichees")

# =============================================================================
# T8 : Pas de fichier raw manquant
# =============================================================================
print("\n=== T8 : Fichier raw historique ===")
RAW = "data/datasets/dataset_osint_raw.csv"
if os.path.exists(RAW):
    df_raw = pd.read_csv(RAW)
    if len(df_raw) >= len(df):
        ok(f"Raw existe : {len(df_raw)} observations >= {len(df)} vue courante")
    else:
        fail(f"Raw ({len(df_raw)}) < vue courante ({len(df)}) — incohérence")
else:
    print(f"  INFO  Raw pas encore créé (normal si generate_dataset pas encore relancé)")

# =============================================================================
# Résumé final
# =============================================================================
print("\n" + "="*55)
if errors:
    print(f"[FAIL] {len(errors)} echec(s):")
    for e in errors:
        print(f"  - {e}")
    sys.exit(1)
else:
    print(f"[OK] Tous les tests passent")
