# Domain Model — Analyse de Seuil

**Date** : 2026-08-26  
**Méthode OOF** : `cross_val_predict(predict_proba, StratifiedKFold(5, shuffle=True, random_state=42))`  
**Train** : 34038 lignes  |  **Holdout** : 8510 lignes  

---

## 1. Résultats OOF par seuil

| Seuil | Precision | Recall | F1 | BalAcc | TP | TN | FP | FN |
|---|---|---|---|---|---|---|---|---|
| 0.2 | 0.6846 | 0.9432 | 0.7934 | 0.7267 | 17013 | 8162 | 7838 | 1025 |
| 0.25 | 0.7341 | 0.918 | 0.8158 | 0.7716 | 16559 | 10002 | 5998 | 1479 |
| 0.3 | 0.782 | 0.8923 | 0.8335 | 0.8059 | 16096 | 11512 | 4488 | 1942 |
| 0.35 | 0.82 | 0.8708 | 0.8446 | 0.8277 | 15707 | 12553 | 3447 | 2331 |
| 0.4 | 0.8507 | 0.8524 | 0.8516 | 0.8419 | 15376 | 13302 | 2698 | 2662 |
| 0.45 ← | 0.8757 | 0.8301 | 0.8523 | 0.8486 | 14973 | 13874 | 2126 | 3065 |
| 0.5 | 0.897 | 0.8107 | 0.8517 | 0.8529 | 14624 | 14320 | 1680 | 3414 |
| 0.55 | 0.9132 | 0.7887 | 0.8464 | 0.8521 | 14226 | 14648 | 1352 | 3812 |
| 0.6 | 0.9308 | 0.7632 | 0.8387 | 0.8496 | 13767 | 14977 | 1023 | 4271 |

## 2. Seuil sélectionné

**Seuil F1-optimal OOF** : `0.45`  
**Seuil retenu** : `0.45`  

**Raison** : Seuil F1-optimal sur OOF (0.45). Aucun seuil inférieur ne satisfait le critère (gain recall >= 0.010 ET perte precision <= 0.020 ET perte F1 <= 0.005).

**Holdout utilisé pour la sélection** : Non ✓

## 3. Évaluation finale holdout

| Métrique | Valeur |
|---|---|
| threshold | 0.45 |
| precision | 0.8766 |
| recall | 0.8381 |
| f1 | 0.8569 |
| roc_auc | 0.9237 |
| balanced_accuracy | 0.8526 |
| TP | 3780 |
| TN | 3468 |
| FP | 532 |
| FN | 730 |

### Matrice de confusion

| | Prédit 0 | Prédit 1 |
|---|---|---|
| Réel 0 (bénins) | TN=3468 | FP=532 |
| Réel 1 (malveillants) | FN=730 | TP=3780 |

Faux négatifs (menaces non détectées) : **730** / 4510

## 4. Comparaison seuil 0.50 vs seuil retenu (holdout)

| Métrique | Seuil 0.50 | Seuil 0.45 | Δ |
|---|---|---|---|
| Precision | 0.8989 | 0.8766 | -0.0223 |
| Recall | 0.82 | 0.8381 | +0.0181 |
| F1 | 0.8576 | 0.8569 | -0.0007 |
| BalAcc | 0.858 | 0.8526 | -0.0054 |
| FN | 812 | 730 | -82.0000 |
| FP | 416 | 532 | +116.0000 |
