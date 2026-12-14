"""
Référentiel unique des features autorisées pour le modèle Domain.
Ce fichier est la source de vérité. train.py l'importe — il ne sélectionne
jamais de colonnes par lui-même (pas de select_dtypes, pas de drop label only).
"""

# ── Features numériques envoyées au modèle ────────────────────────────────────
DOMAIN_ML_NUMERIC = [
    "len_total",
    "len_hostname",
    "num_dots",
    "num_subdomains",
    "num_hyphens",
    "num_digits",
    "entropy_total",
    "entropy_hostname",
    "max_digit_sequence",
    "max_subdomain_length",
    "suspicious_keyword_count",
    "has_suspicious_keyword",
    "longest_random_like_seq",
]

# ── Feature catégorielle à encoder avant passage au modèle ───────────────────
DOMAIN_ML_CATEGORICAL = [
    "tld_encoded",   # one-hot encodé dans le pipeline
]

# Liste complète features ML (avant one-hot de tld_encoded)
DOMAIN_ML_FEATURES = DOMAIN_ML_NUMERIC + DOMAIN_ML_CATEGORICAL

# ── Colonnes exclues avec justification ──────────────────────────────────────
DOMAIN_EXCLUDED = {
    # Variable cible
    "label":                    "variable cible",
    # Métadonnées source / leakage direct
    "target":                   "identifiant brut — source des features uniquement",
    "source":                   "leakage direct — encode l'origine du label",
    "threat_category":          "dérivé du label",
    "threat_type":              "dérivé du label",
    "malware_family":           "dérivé du label + 83.5 % manquant",
    "confidence_level":         "score réputation externe + 96.7 % manquant",
    "first_seen":               "date de détection = verdict externe",
    "tags":                     "classification source = leakage",
    "tranco_slice":             "corrélé 100 % label=0 — leakage direct",
    # Features trop source-dépendantes (test de sensibilité OISD)
    "ratio_digits_hostname":    "fortement source-dépendante — Cohen d chute −81 % sans OISD",
    "ratio_vowels_hostname":    "fortement source-dépendante — Cohen d chute −91 % sans OISD",
    "ratio_consonants_hostname":"fortement source-dépendante — Cohen d chute −75 % sans OISD",
    "max_alpha_sequence":       "fortement source-dépendante — Cohen d instable inter-configs",
    "has_ip_pattern":           "signal quasi-nul (11 positifs sur 22 548 malveillants)",
}

# Toutes les colonnes attendues dans dataset_domain_features.csv
ALL_DATASET_COLUMNS = (
    list(DOMAIN_EXCLUDED.keys()) + DOMAIN_ML_FEATURES
)
