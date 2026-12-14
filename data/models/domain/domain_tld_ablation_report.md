# Test d'Ablation tld_encoded — ExtraTrees Domain

**Objectif** : mesurer si tld_encoded apporte un signal utile ou ajoute surtout de la complexité.

---

## 1. Comparaison des performances

| Configuration | Feats | AUC | F1 | Recall | Bal. Acc | Precision | Accuracy |
|---|---|---|---|---|---|---|---|
| A — ExtraTrees + TLD | 65 | 0.9239 | 0.8593 | 0.8131 | 0.8618 | 0.9111 | 0.8589 |
| B — ExtraTrees sans TLD | 13 | 0.9108 | 0.8446 | 0.7863 | 0.8505 | 0.9123 | 0.8467 |
| **Δ (B − A)** | — | -0.0131 | -0.0147 | -0.0268 | -0.0113 | +0.0012 | -0.0122 |

## 2. Cross-Validation 5-fold (train)

| Config | AUC ± std | F1 ± std | BalAcc ± std |
|---|---|---|---|
| A_avec_TLD | 0.9199±0.0037 | 0.8495±0.0052 | 0.8531±0.0049 |
| B_sans_TLD | 0.9046±0.0034 | 0.8316±0.0063 | 0.8389±0.0047 |

## 3. Feature Importance — Config A

| Groupe | Importance cumulée | % total |
|---|---|---|
| 13 features numériques | 0.8548 | 85.48% |
| 52 colonnes TLD | 0.1452 | 14.52% |

### Top 15 features

| Rang | Feature | Type | Importance | % total |
|---|---|---|---|---|
| 1 | `num_digits` | NUM | 0.1558 | 15.58% |
| 2 | `num_subdomains` | NUM | 0.1296 | 12.96% |
| 3 | `num_dots` | NUM | 0.1284 | 12.84% |
| 4 | `max_digit_sequence` | NUM | 0.1258 | 12.58% |
| 5 | `entropy_total` | NUM | 0.0994 | 9.94% |
| 6 | `len_total` | NUM | 0.0797 | 7.97% |
| 7 | `entropy_hostname` | NUM | 0.0382 | 3.82% |
| 8 | `max_subdomain_length` | NUM | 0.0376 | 3.76% |
| 9 | `len_hostname` | NUM | 0.0349 | 3.49% |
| 10 | `tld_xyz` | TLD | 0.0238 | 2.38% |
| 11 | `num_hyphens` | NUM | 0.0136 | 1.36% |
| 12 | `tld_com` | TLD | 0.0120 | 1.2% |
| 13 | `tld_uk` | TLD | 0.0101 | 1.01% |
| 14 | `tld_other` | TLD | 0.0085 | 0.85% |
| 15 | `has_suspicious_keyword` | NUM | 0.0077 | 0.77% |

### Top 10 TLD individuels

| TLD | Importance |
|---|---|
| `tld_xyz` | 0.0238 |
| `tld_com` | 0.0120 |
| `tld_uk` | 0.0101 |
| `tld_other` | 0.0085 |
| `tld_bet` | 0.0069 |
| `tld_dev` | 0.0061 |
| `tld_jp` | 0.0053 |
| `tld_shop` | 0.0052 |
| `tld_org` | 0.0041 |
| `tld_net` | 0.0038 |

## 4. Décision

**TLD KEEP**

La suppression du TLD entraîne une baisse significative : ΔAUC=-0.0131, ΔF1=-0.0147. Le TLD apporte 14.52% de l'importance totale. Il doit être conservé dans la configuration finale.
