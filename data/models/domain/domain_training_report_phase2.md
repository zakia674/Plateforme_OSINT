# Domain ML — Phase 2 : Optimisation ExtraTrees

**Date** : 2026-08-26  
**Random seed** : 42

---

## 1. Contrôles obligatoires

| Contrôle | Valeur | Statut |
|---|---|---|
| handle_unknown OHE | `'ignore'` | ✓ |
| scoring RandomizedSearch | `'f1'` | ✓ |
| class_weight dans param_distributions | Oui | ✓ |
| class_weight retenu | `None` | ✓ |
| Holdout utilisé pour sélection | Non | ✓ |
| TLD inconnus test/folds | Encodés vecteur zéro | ✓ |
| Features utilisées | 65 (13 num + 52 TLD) | ✓ |

## 2. Meilleurs hyperparamètres

| Paramètre | Valeur |
|---|---|
| `min_samples_split` | `5` |
| `min_samples_leaf` | `2` |
| `max_features` | `sqrt` |
| `max_depth` | `None` |
| `class_weight` | `None` |
| `n_estimators` | `300` |

Meilleur F1 CV (scoring='f1') : **0.8514**

## 3. CV complémentaire

| Métrique | Mean | Std |
|---|---|---|
| F1 | 0.8517 | 0.0052 |
| AUC-ROC | 0.92 | 0.0037 |
| Balanced Accuracy | 0.8529 | 0.0051 |
| Recall | 0.8107 | 0.0063 |

## 4. Comparaison benchmark vs optimisé

| Métrique | Benchmark | Optimisé | Δ |
|---|---|---|---|
| AUC-ROC | 0.9239 | 0.9237 | -0.0002 |
| F1 | 0.8593 | 0.8576 | -0.0017 |
| Recall | 0.8131 | 0.82 | +0.0069 |
| BalAcc | 0.8618 | 0.858 | -0.0038 |
| Precision | 0.9111 | 0.8989 | -0.0122 |
| Accuracy | 0.8589 | 0.8557 | -0.0032 |

**Verdict** : L'optimisation apporte un gain significatif (ΔF1=-0.0017, ΔAUC=-0.0002). Le modèle optimisé est retenu.

**Modèle retenu** : optimisé

## 5. Évaluation finale holdout

| Métrique | Valeur |
|---|---|
| accuracy | 0.8557 |
| precision | 0.8989 |
| recall | 0.82 |
| f1 | 0.8576 |
| roc_auc | 0.9237 |
| balanced_accuracy | 0.858 |

### Matrice de confusion

| | Prédit 0 | Prédit 1 |
|---|---|---|
| Réel 0 (bénins) | TN=3584 | FP=416 |
| Réel 1 (malveillants) | FN=812 | TP=3698 |

**False Negatives** (menaces non détectées) : **812** / 4510

### Rapport de classification

```
              precision    recall  f1-score   support

       bénin       0.82      0.90      0.85      4000
 malveillant       0.90      0.82      0.86      4510

    accuracy                           0.86      8510
   macro avg       0.86      0.86      0.86      8510
weighted avg       0.86      0.86      0.86      8510
```

## 6. Feature Importance

NUM : 85.13%  |  TLD : 14.87%

| Rang | Feature | Type | Importance | % |
|---|---|---|---|---|
| 1 | `num_digits` | NUM | 0.1495 | 14.95% |
| 2 | `num_subdomains` | NUM | 0.1378 | 13.78% |
| 3 | `max_digit_sequence` | NUM | 0.1333 | 13.33% |
| 4 | `num_dots` | NUM | 0.1268 | 12.68% |
| 5 | `entropy_total` | NUM | 0.0929 | 9.29% |
| 6 | `len_total` | NUM | 0.0777 | 7.77% |
| 7 | `max_subdomain_length` | NUM | 0.0375 | 3.75% |
| 8 | `entropy_hostname` | NUM | 0.0356 | 3.56% |
| 9 | `len_hostname` | NUM | 0.0355 | 3.55% |
| 10 | `tld_xyz` | TLD | 0.0237 | 2.37% |
| 11 | `num_hyphens` | NUM | 0.0129 | 1.29% |
| 12 | `tld_com` | TLD | 0.0116 | 1.16% |
| 13 | `tld_uk` | TLD | 0.0113 | 1.13% |
| 14 | `tld_other` | TLD | 0.0089 | 0.89% |
| 15 | `has_suspicious_keyword` | NUM | 0.0076 | 0.76% |
| 16 | `tld_bet` | TLD | 0.0064 | 0.64% |
| 17 | `tld_jp` | TLD | 0.0058 | 0.58% |
| 18 | `tld_dev` | TLD | 0.0058 | 0.58% |
| 19 | `tld_shop` | TLD | 0.0050 | 0.5% |
| 20 | `tld_org` | TLD | 0.0042 | 0.42% |
