"""
Domain Feature Engineering Pipeline
- Corrige la catégorisation OISD
- Calcule les features lexicales
- Encode le TLD
- Produit un rapport d'audit complet
"""

import pandas as pd
import numpy as np
import math
import re
import json
from pathlib import Path

# ─────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────
INPUT_PATH  = "data/datasets/dataset_domain_raw.csv"
OUTPUT_PATH = "data/datasets/dataset_domain_features.csv"
REPORT_PATH = "data/processed/domain_feature_engineering_report.md"

# Liste explicite de mots-clés suspects (construite indépendamment des labels/sources)
# Source: patterns observés dans la littérature phishing/malware (OWASP, Google SafeBrowsing docs)
SUSPICIOUS_KEYWORDS = [
    "login", "signin", "sign-in", "secure", "security", "update", "verify",
    "verification", "account", "banking", "bank", "paypal", "apple", "google",
    "microsoft", "amazon", "support", "helpdesk", "alert", "confirm", "password",
    "recover", "reset", "unlock", "suspend", "validate", "wallet", "crypto",
    "payment", "invoice", "billing", "free", "offer", "prize", "winner",
    "click", "download", "install", "setup", "redirect", "track", "bit",
]

# Seuil pour regrouper les TLD rares en "other"
TLD_MIN_COUNT = 100

# ─────────────────────────────────────────────
# FONCTIONS UTILITAIRES
# ─────────────────────────────────────────────

def shannon_entropy(s: str) -> float:
    if not s:
        return 0.0
    freq = {}
    for c in s:
        freq[c] = freq.get(c, 0) + 1
    n = len(s)
    return round(-sum((v / n) * math.log2(v / n) for v in freq.values()), 4)


def max_consecutive_run(s: str, char_type: str) -> int:
    """Longueur maximale d'une séquence consécutive de chiffres ou lettres."""
    pattern = r'\d+' if char_type == 'digit' else r'[a-zA-Z]+'
    runs = re.findall(pattern, s)
    return max((len(r) for r in runs), default=0)


def looks_random(s: str, min_len: int = 6) -> bool:
    """Heuristique : la séquence alpha la plus longue ressemble-t-elle à une chaîne aléatoire ?
    Critères : longueur >= min_len ET entropie >= 3.0 ET ratio consonnes/voyelles anormal."""
    alpha_runs = re.findall(r'[a-zA-Z]+', s.lower())
    for run in alpha_runs:
        if len(run) >= min_len and shannon_entropy(run) >= 3.0:
            vowels = sum(c in 'aeiou' for c in run)
            ratio = vowels / len(run)
            if ratio < 0.2 or ratio > 0.8:
                return True
    return False


def extract_features(target: str) -> dict:
    t = str(target).lower().strip()
    parts = t.split('.')
    tld = parts[-1] if len(parts) > 1 else ''
    hostname = parts[-2] if len(parts) >= 2 else t
    num_subdomains = max(0, len(parts) - 2)

    # Comptages de base
    digits_in_hostname  = sum(c.isdigit() for c in hostname)
    letters_in_hostname = sum(c.isalpha() for c in hostname)
    vowels_in_hostname  = sum(c in 'aeiou' for c in hostname)
    consonants_in_hostname = letters_in_hostname - vowels_in_hostname

    hostname_len = len(hostname)

    # Mots-clés suspects
    keyword_hits = sum(1 for kw in SUSPICIOUS_KEYWORDS if kw in t)

    # Motif IP dans le FQDN
    has_ip = int(bool(re.search(r'\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}', t)))

    return {
        # ── Baseline ──────────────────────────────────
        "len_total":                len(t),
        "len_hostname":             hostname_len,
        "num_dots":                 t.count('.'),
        "num_subdomains":           num_subdomains,
        "num_hyphens":              t.count('-'),
        "num_digits":               sum(c.isdigit() for c in t),
        "ratio_digits_hostname":    round(digits_in_hostname / max(hostname_len, 1), 4),
        "entropy_total":            shannon_entropy(t),
        "entropy_hostname":         shannon_entropy(hostname),
        # ── Nouvelles candidates ──────────────────────
        "ratio_vowels_hostname":    round(vowels_in_hostname / max(hostname_len, 1), 4),
        "ratio_consonants_hostname":round(consonants_in_hostname / max(hostname_len, 1), 4),
        "max_digit_sequence":       max_consecutive_run(t, 'digit'),
        "max_alpha_sequence":       max_consecutive_run(t, 'alpha'),
        "max_subdomain_length":     max((len(p) for p in parts[:-1]), default=0),
        "has_ip_pattern":           has_ip,
        "suspicious_keyword_count": keyword_hits,
        "has_suspicious_keyword":   int(keyword_hits > 0),
        "longest_random_like_seq":  int(looks_random(t)),
        # ── TLD brut (pour encodage ultérieur, exclu du ML directement) ──
        "_tld_raw":                 tld,
    }


# ─────────────────────────────────────────────
# ÉTAPE 1 : Chargement et correction OISD
# ─────────────────────────────────────────────

print("=" * 60)
print("CHARGEMENT DU DATASET")
print("=" * 60)

df = pd.read_csv(INPUT_PATH)
print(f"Lignes chargées : {len(df)}")
print(f"Colonnes        : {df.columns.tolist()}")

# Sauvegarde de sécurité du dataset original
BACKUP_PATH = "data/datasets/dataset_domain_raw_backup.csv"
if not Path(BACKUP_PATH).exists():
    df.to_csv(BACKUP_PATH, index=False)
    print(f"Backup sauvegardé → {BACKUP_PATH}")
else:
    print(f"Backup déjà existant → {BACKUP_PATH} (non écrasé)")

print()
print("=" * 60)
print("ÉTAPE 1 : CORRECTION OISD")
print("=" * 60)

n_before = len(df)
oisd_mask = df['source'] == 'oisd'
n_oisd = oisd_mask.sum()
print(f"Lignes OISD trouvées : {n_oisd}")

# Vérification avant correction
print(f"  threat_category OISD avant : {df[oisd_mask]['threat_category'].value_counts().to_dict()}")

# Correction ciblée
df.loc[oisd_mask, 'threat_category'] = 'unknown'

# Vérification après correction
print(f"  threat_category OISD après : {df[oisd_mask]['threat_category'].value_counts().to_dict()}")
print(f"  label OISD (doit être 100% = 1) : {df[oisd_mask]['label'].value_counts().to_dict()}")
print(f"  threat_type OISD (inchangé) : {df[oisd_mask]['threat_type'].value_counts(dropna=False).to_dict()}")

assert n_oisd == 7965, f"Nombre OISD inattendu : {n_oisd}"
assert df[oisd_mask]['threat_category'].eq('unknown').all(), "Correction OISD incomplète"
assert df[oisd_mask]['label'].eq(1).all(), "Label OISD doit être 1"
print("  ✓ Correction OISD validée")

print()
print("=" * 60)
print("ÉTAPE 2 : CONTRÔLES D'INTÉGRITÉ")
print("=" * 60)

n_after = len(df)
print(f"Lignes avant : {n_before} | après : {n_after} | delta : {n_after - n_before}")
assert n_after == 42548, f"Nombre de lignes inattendu : {n_after}"

# Doublons
df['_target_norm'] = df['target'].str.lower().str.strip().str.rstrip('.')
exact_dups = df.duplicated(subset=['target']).sum()
norm_dups  = df.duplicated(subset=['_target_norm']).sum()
print(f"Doublons exacts        : {exact_dups}")
print(f"Doublons normalisés    : {norm_dups}")
assert exact_dups == 0
assert norm_dups  == 0

# Collisions label
label_per_target = df.groupby('_target_norm')['label'].nunique()
collisions = (label_per_target > 1).sum()
print(f"Collisions label 0/1   : {collisions}")
assert collisions == 0

# Valeurs manquantes critiques
missing_target = df['target'].isna().sum()
missing_label  = df['label'].isna().sum()
print(f"Manquants target       : {missing_target}")
print(f"Manquants label        : {missing_label}")
assert missing_target == 0
assert missing_label  == 0

# Domaines invalides
invalid_short = (df['target'].str.len() < 4).sum()
invalid_nodot = (~df['target'].str.contains(r'\.', na=False)).sum()
print(f"Domaines < 4 chars     : {invalid_short}")
print(f"Domaines sans point    : {invalid_nodot}")

df.drop(columns=['_target_norm'], inplace=True)
print("  ✓ Intégrité validée")

print()
print("=" * 60)
print("ÉTAPE 3 : FEATURE ENGINEERING LEXICAL")
print("=" * 60)

feats_df = df['target'].apply(extract_features).apply(pd.Series)
tld_raw  = feats_df.pop('_tld_raw')
print(f"Features calculées : {feats_df.columns.tolist()}")

print()
print("=" * 60)
print("ÉTAPE 4 : ENCODAGE TLD")
print("=" * 60)

# Distribution TLD pour décision du seuil
tld_dist = pd.DataFrame({
    'tld': tld_raw,
    'label': df['label'],
    'source': df['source'],
})

tld_stats = tld_dist.groupby('tld').agg(
    total=('label', 'count'),
    label_0=('label', lambda x: (x == 0).sum()),
    label_1=('label', lambda x: (x == 1).sum()),
).reset_index()

# Source dominante par TLD
tld_src = tld_dist.groupby(['tld', 'source']).size().reset_index(name='n_src')
tld_src_dom = tld_src.sort_values('n_src', ascending=False).drop_duplicates('tld')[['tld', 'source', 'n_src']]
tld_src_dom.columns = ['tld', 'dominant_source', 'n_dominant']
tld_stats = tld_stats.merge(tld_src_dom, on='tld')
tld_stats['pct_dominant'] = (tld_stats['n_dominant'] / tld_stats['total'] * 100).round(1)
tld_stats = tld_stats.sort_values('total', ascending=False)

print(f"TLD uniques : {len(tld_stats)}")
print(f"TLD avec total >= {TLD_MIN_COUNT} : {(tld_stats['total'] >= TLD_MIN_COUNT).sum()}")
print(f"TLD regroupés en 'other' : {(tld_stats['total'] < TLD_MIN_COUNT).sum()}")

# Encodage
kept_tlds = set(tld_stats[tld_stats['total'] >= TLD_MIN_COUNT]['tld'])
feats_df['tld_encoded'] = tld_raw.apply(lambda t: t if t in kept_tlds else 'other')
print(f"  tld_encoded valeurs uniques : {feats_df['tld_encoded'].nunique()}")

print()
print("=" * 60)
print("ÉTAPE 5 : STATISTIQUES PAR FEATURE")
print("=" * 60)

numeric_features = [c for c in feats_df.columns if c != 'tld_encoded']
label = df['label']
source = df['source']

stats_rows = []
for col in numeric_features:
    m0 = feats_df[label == 0][col].mean()
    m1 = feats_df[label == 1][col].mean()
    delta = m1 - m0
    src_means = feats_df.groupby(source)[col].mean()
    src_std   = src_means.std()
    stats_rows.append({
        'feature': col,
        'mean_label0': round(m0, 4),
        'mean_label1': round(m1, 4),
        'delta': round(delta, 4),
        'src_std': round(src_std, 4),
    })
    print(f"  {col}: L0={m0:.3f} L1={m1:.3f} Δ={delta:+.3f} src_std={src_std:.3f}")

stats_df = pd.DataFrame(stats_rows)

# Source mean par feature
print()
print("--- Moyennes par source (features à fort src_std) ---")
high_src = stats_df[stats_df['src_std'] > 0.3]['feature'].tolist()
for col in high_src:
    print(f"  {col}:")
    print(feats_df.groupby(source)[col].mean().round(3).to_string())

print()
print("=" * 60)
print("ASSEMBLAGE DATASET FINAL")
print("=" * 60)

# On inclut les métadonnées + toutes les features calculées
meta_cols = ['target', 'label', 'source', 'threat_category', 'threat_type',
             'malware_family', 'confidence_level', 'first_seen', 'tags', 'tranco_slice']
df_out = pd.concat([df[meta_cols].reset_index(drop=True), feats_df.reset_index(drop=True)], axis=1)
df_out.to_csv(OUTPUT_PATH, index=False)
print(f"Dataset sauvegardé → {OUTPUT_PATH}")
print(f"Shape : {df_out.shape}")

# ─────────────────────────────────────────────
# RAPPORT FINAL
# ─────────────────────────────────────────────

print()
print("=" * 60)
print("GÉNÉRATION DU RAPPORT")
print("=" * 60)

# Matrice source x threat_category après correction
mal = df_out[df_out['label'] == 1].copy()
mal['threat_category'] = mal['threat_category'].fillna('unknown')
matrix = mal.pivot_table(index='source', columns='threat_category', values='target',
                          aggfunc='count', fill_value=0)

# TLD table (top 40 + agrégat other)
top_tld = tld_stats.head(40)

# Classification des features
FEATURES_RETAINED = [
    "len_total", "len_hostname", "num_dots", "num_subdomains",
    "num_hyphens", "num_digits", "ratio_digits_hostname",
    "entropy_total", "entropy_hostname",
    "ratio_vowels_hostname", "ratio_consonants_hostname",
    "max_digit_sequence", "max_alpha_sequence",
    "max_subdomain_length", "has_ip_pattern",
    "suspicious_keyword_count", "has_suspicious_keyword",
    "tld_encoded",
]

FEATURES_SUSPECT = [
    "longest_random_like_seq",   # heuristique — à valider empiriquement
    "entropy_total",             # src_std élevé (urlhaus_full tire vers le haut)
    "num_subdomains",            # src_std élevé (edgephish tire vers le haut)
    "max_subdomain_length",      # corrélé à num_subdomains
    "tld_encoded",               # TLD rare regroupé mais signal partiel source-dépendant
]

FEATURES_EXCLUDED = {
    "label":             "Variable cible",
    "source":            "Leakage direct",
    "threat_category":   "Dérivé du label",
    "threat_type":       "Dérivé du label",
    "malware_family":    "Dérivé du label + 83.5% manquant",
    "confidence_level":  "Score réputation externe + 96.7% manquant",
    "first_seen":        "Date de détection = verdict externe",
    "tags":              "Classification source = leakage",
    "tranco_slice":      "Corrélé 100% label=0, leakage direct",
}

with open(REPORT_PATH, 'w', encoding='utf-8') as f:
    f.write("# Domain Feature Engineering — Rapport\n\n")
    f.write(f"**Date** : 2026-08-26  \n")
    f.write(f"**Input** : `{INPUT_PATH}`  \n")
    f.write(f"**Output** : `{OUTPUT_PATH}`  \n\n")
    f.write("---\n\n")

    f.write("## 1. Correction OISD\n\n")
    f.write(f"| Contrôle | Résultat |\n|---|---|\n")
    f.write(f"| Lignes OISD modifiées | {n_oisd} |\n")
    f.write(f"| threat_category OISD après | `unknown` (100 %) |\n")
    f.write(f"| label OISD (inchangé) | `1` (100 %) |\n")
    f.write(f"| threat_type OISD (inchangé) | `malware_c2_adware` (100 %) |\n\n")

    f.write("## 2. Intégrité post-correction\n\n")
    f.write(f"| Contrôle | Résultat |\n|---|---|\n")
    f.write(f"| Lignes totales | {n_after} |\n")
    f.write(f"| Delta avant/après | 0 |\n")
    f.write(f"| Doublons exacts | {exact_dups} |\n")
    f.write(f"| Doublons normalisés | {norm_dups} |\n")
    f.write(f"| Collisions label | {collisions} |\n")
    f.write(f"| Manquants target | {missing_target} |\n")
    f.write(f"| Manquants label | {missing_label} |\n")
    f.write(f"| Domaines invalides (<4 chars) | {invalid_short} |\n")
    f.write(f"| Domaines sans point | {invalid_nodot} |\n\n")

    f.write("## 3. Distribution finale\n\n")
    f.write("### Labels\n\n")
    lc = df_out['label'].value_counts()
    f.write(f"| Label | N | % |\n|---|---|---|\n")
    for lbl, cnt in lc.items():
        f.write(f"| {lbl} | {cnt} | {cnt/len(df_out)*100:.1f}% |\n")
    f.write(f"\nRatio bénin/malveillant : {lc[0]/lc[1]:.3f}\n\n")

    f.write("### threat_category après correction OISD\n\n")
    f.write("| Catégorie | N | % des malveillants |\n|---|---|---|\n")
    tc = df_out[df_out['label']==1]['threat_category'].value_counts(dropna=False)
    total_mal = df_out['label'].sum()
    for cat, cnt in tc.items():
        f.write(f"| {cat} | {cnt} | {cnt/total_mal*100:.1f}% |\n")
    f.write("\n")

    f.write("### Matrice source × threat_category\n\n")
    f.write(matrix.to_markdown() + "\n\n")

    f.write("## 4. Mots-clés suspects utilisés\n\n")
    f.write("Liste construite indépendamment des labels et sources (littérature OWASP / SafeBrowsing) :\n\n")
    f.write("`" + "`, `".join(SUSPICIOUS_KEYWORDS) + "`\n\n")

    f.write("## 5. Encodage TLD (seuil = 100)\n\n")
    f.write("| TLD | Total | Label 0 | Label 1 | Source dominante | % source dom. |\n")
    f.write("|---|---|---|---|---|---|\n")
    for _, row in top_tld.iterrows():
        f.write(f"| {row['tld']} | {row['total']} | {row['label_0']} | {row['label_1']} "
                f"| {row['dominant_source']} | {row['pct_dominant']}% |\n")
    other_n = tld_stats[tld_stats['total'] < TLD_MIN_COUNT]['total'].sum()
    other_l0 = tld_stats[tld_stats['total'] < TLD_MIN_COUNT]['label_0'].sum()
    other_l1 = tld_stats[tld_stats['total'] < TLD_MIN_COUNT]['label_1'].sum()
    f.write(f"| *other* (regroupés) | {other_n} | {other_l0} | {other_l1} | — | — |\n\n")

    f.write("## 6. Statistiques features par label\n\n")
    f.write("| Feature | Mean L=0 | Mean L=1 | Δ | src_std | Suspect |\n")
    f.write("|---|---|---|---|---|---|\n")
    for _, row in stats_df.iterrows():
        suspect = "⚠️" if row['feature'] in FEATURES_SUSPECT else ""
        f.write(f"| {row['feature']} | {row['mean_label0']} | {row['mean_label1']} "
                f"| {row['delta']:+.4f} | {row['src_std']} | {suspect} |\n")
    f.write("\n")

    f.write("## 7. Dépendance aux sources\n\n")
    f.write("Features avec src_std > 0.3 (signal potentiellement source-dépendant) :\n\n")
    for col in high_src:
        f.write(f"### {col}\n\n")
        src_m = feats_df.groupby(source)[col].mean().round(3)
        f.write("| Source | Moyenne |\n|---|---|\n")
        for src_name, val in src_m.items():
            f.write(f"| {src_name} | {val} |\n")
        f.write("\n")

    f.write("## 8. Listes finales\n\n")
    f.write("### FEATURES RETENUES POUR TEST ML\n\n")
    for feat in FEATURES_RETAINED:
        if feat not in FEATURES_SUSPECT:
            f.write(f"- `{feat}`\n")
    f.write("\n")

    f.write("### FEATURES SUSPECTES À TESTER\n\n")
    for feat in FEATURES_SUSPECT:
        f.write(f"- `{feat}` — à valider avec SHAP / permutation importance\n")
    f.write("\n")

    f.write("### FEATURES EXCLUES ET POURQUOI\n\n")
    f.write("| Feature | Raison |\n|---|---|\n")
    for feat, reason in FEATURES_EXCLUDED.items():
        f.write(f"| `{feat}` | {reason} |\n")
    f.write("\n")

    f.write("## 9. Confirmation d'intégrité\n\n")
    f.write(f"- Dataset original conservé intact → `{BACKUP_PATH}`\n")
    f.write(f"- Aucune donnée synthétique ajoutée (n={n_after} = n_original)\n")
    f.write(f"- Modèle IP (`ip_best_model_tuned.joblib`) non touché\n")
    f.write(f"- Pipeline IP non modifiée\n")

print(f"Rapport sauvegardé → {REPORT_PATH}")
print()
print("✓ Pipeline terminée avec succès")
