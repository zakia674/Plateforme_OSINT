# Domain ML — Rapport Training Phase 1 : Benchmark

**Date** : 2026-08-26  
**Dataset** : `data/datasets/dataset_domain_features.csv`  
**Random seed** : 42  

---

## 1. Configuration

| Paramètre | Valeur |
|---|---|
| Lignes totales | 42548 |
| Label=0 (bénins) | 20000 |
| Label=1 (malveillants) | 22548 |
| Features numériques | 13 |
| TLD one-hot | 52 |
| Total features X | 65 |
| Split test size | 0.2 |
| CV folds | 5 |

### Features numériques utilisées

- `len_total`
- `len_hostname`
- `num_dots`
- `num_subdomains`
- `num_hyphens`
- `num_digits`
- `entropy_total`
- `entropy_hostname`
- `max_digit_sequence`
- `max_subdomain_length`
- `suspicious_keyword_count`
- `has_suspicious_keyword`
- `longest_random_like_seq`

### Feature catégorielle

- `tld_encoded` → 52 colonnes one-hot

### Features exclues

| Feature | Raison |
|---|---|
| `label` | variable cible |
| `target` | identifiant brut — source des features uniquement |
| `source` | leakage direct — encode l'origine du label |
| `threat_category` | dérivé du label |
| `threat_type` | dérivé du label |
| `malware_family` | dérivé du label + 83.5 % manquant |
| `confidence_level` | score réputation externe + 96.7 % manquant |
| `first_seen` | date de détection = verdict externe |
| `tags` | classification source = leakage |
| `tranco_slice` | corrélé 100 % label=0 — leakage direct |
| `ratio_digits_hostname` | fortement source-dépendante — Cohen d chute −81 % sans OISD |
| `ratio_vowels_hostname` | fortement source-dépendante — Cohen d chute −91 % sans OISD |
| `ratio_consonants_hostname` | fortement source-dépendante — Cohen d chute −75 % sans OISD |
| `max_alpha_sequence` | fortement source-dépendante — Cohen d instable inter-configs |
| `has_ip_pattern` | signal quasi-nul (11 positifs sur 22 548 malveillants) |

## 2. Split

| | Total | Label=0 | Label=1 |
|---|---|---|---|
| Train | 34038 | 16000 | 18038 |
| Test  | 8510  | 4000 | 4510 |

## 3. Benchmark (test set)

| Modèle | Accuracy | Precision | Recall | F1 | ROC-AUC | Bal. Acc |
|---|---|---|---|---|---|---|
| LogisticRegression | 0.8267 | 0.9022 | 0.7548 | 0.8219 | 0.902 | 0.8313 |
| RandomForest | 0.8563 | 0.9057 | 0.8135 | 0.8571 | 0.9232 | 0.859 |
| ExtraTrees | 0.8589 | 0.9111 | 0.8131 | 0.8593 | 0.9239 | 0.8618 |
| HistGradientBoosting | 0.8551 | 0.9069 | 0.8098 | 0.8556 | 0.924 | 0.858 |

## 4. Cross-Validation 5-fold (train)

| Modèle | AUC ± std | F1 ± std | Bal. Acc ± std | Recall ± std |
|---|---|---|---|---|
| LogisticRegression | 0.9009±0.0044 | 0.8187±0.0078 | 0.8296±0.006 | 0.7474±0.0123 |
| RandomForest | 0.9179±0.0036 | 0.8475±0.005 | 0.8505±0.0049 | 0.7998±0.0059 |
| ExtraTrees | 0.9199±0.0037 | 0.8495±0.0052 | 0.8531±0.0049 | 0.7996±0.0065 |
| HistGradientBoosting | 0.922±0.0034 | 0.8486±0.0055 | 0.852±0.0054 | 0.7992±0.0057 |

## 5. Scores composites

Formule : 0.30×AUC + 0.25×F1 + 0.25×Recall + 0.15×BalAcc + 0.05×(1−AUC_std)

| Modèle | Score composite |
|---|---|
| ExtraTrees | 0.87436 ← **RETENU** |
| RandomForest | 0.87328 |
| HistGradientBoosting | 0.87208 |
| LogisticRegression | 0.83925 |

## 6. Modèle recommandé

**ExtraTrees**

Critères de sélection :
- Score composite le plus élevé (priorité recall + AUC + F1)
- Stabilité cross-validation (faible std)
- Adapté au serving (predict_proba disponible)
- Robuste aux features catégorielles one-hot

*Phase 2 (optimisation hyperparamètres + évaluation finale) à lancer après validation.*
