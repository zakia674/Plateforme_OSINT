"""
final_holdout_eval.py
=====================
Evaluation finale du modele IP A0/XGBoost/seuil=0.50 sur le holdout.
Cette evaluation est effectuee UNE SEULE FOIS — le modele est fige.
Aucune modification du modele apres cette etape.

Sorties :
  data/processed/ip_final_report.md
  data/models/plots/ip_final_roc.png
  data/models/plots/ip_final_confusion.png
"""

import warnings
warnings.filterwarnings("ignore")

import joblib, json
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import (
    roc_auc_score, f1_score, precision_score, recall_score,
    balanced_accuracy_score, confusion_matrix,
    classification_report, roc_curve,
)

ROOT      = Path(__file__).resolve().parent.parent.parent
IN_FEAT   = ROOT / "data/processed/ip_ml_features.csv"
MODEL_PATH= ROOT / "data/models/ip_best_model_tuned.joblib"
OUT_MD    = ROOT / "data/processed/ip_final_report.md"
PLOTS_DIR = ROOT / "data/models/plots"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

FEATURES_A = ["ip_version","has_reverse_dns","reverse_dns_pattern",
              "asn_type","is_cloud_provider"]

# ── Charger le modele fige ─────────────────────────────────────────────────
obj       = joblib.load(MODEL_PATH)
pipeline  = obj["pipeline"]
threshold = obj["threshold"]
print(f"Modele charge : {MODEL_PATH}")
print(f"Seuil         : {threshold}")

# ── Dataset initial (14351 — celui sur lequel le modele a ete entraine) ───
df = pd.read_csv(IN_FEAT).iloc[:14351].copy()
df["country"] = df["country"].fillna("UNKNOWN")
N  = len(df)
y  = df["label"].values
groups = df["group"].fillna(
    df["target"].apply(lambda ip: ".".join(ip.split(".")[:3]) + ".0/24")
).values

# ── Holdout fixe rs=42 — JAMAIS consulte avant ce moment ─────────────────
gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
train_idx, test_idx = next(gss.split(df[FEATURES_A], y, groups))

X_test = df[FEATURES_A].iloc[test_idx].copy()
y_test = y[test_idx]

assert len(set(groups[train_idx]) & set(groups[test_idx])) == 0, "OVERLAP!"
print(f"\nHoldout : {len(test_idx)} IPs")
print(f"  label=0 (benignes)    : {(y_test==0).sum()}")
print(f"  label=1 (malveillants): {(y_test==1).sum()}")
print(f"  pct_label1            : {y_test.mean()*100:.1f}%")

# ── Evaluation finale — une seule passe ───────────────────────────────────
y_proba = pipeline.predict_proba(X_test)[:, 1]
y_pred  = (y_proba >= threshold).astype(int)

auc   = roc_auc_score(y_test, y_proba)
f1w   = f1_score(y_test, y_pred, average="weighted", zero_division=0)
prec1 = precision_score(y_test, y_pred, pos_label=1, zero_division=0)
rec0  = recall_score(y_test, y_pred, pos_label=0, zero_division=0)
rec1  = recall_score(y_test, y_pred, pos_label=1, zero_division=0)
bacc  = balanced_accuracy_score(y_test, y_pred)
cm    = confusion_matrix(y_test, y_pred)
cr    = classification_report(y_test, y_pred,
                               target_names=["benin","malveillant"])

print(f"\n=== RESULTATS HOLDOUT FINAUX ===")
print(f"  AUC-ROC          : {auc:.4f}")
print(f"  F1 weighted      : {f1w:.4f}")
print(f"  Recall benin (0) : {rec0:.4f}")
print(f"  Recall malv  (1) : {rec1:.4f}")
print(f"  Precision malv   : {prec1:.4f}")
print(f"  Balanced Acc     : {bacc:.4f}")
print(f"\n  Confusion matrix :\n{cm}")
print(f"\n{cr}")

# ── Graphique ROC ──────────────────────────────────────────────────────────
fpr, tpr, _ = roc_curve(y_test, y_proba)
fig, ax = plt.subplots(figsize=(6, 5))
ax.plot(fpr, tpr, color="#2ecc71", lw=2, label=f"XGBoost IP (AUC={auc:.3f})")
ax.plot([0,1],[0,1],"--", color="gray", lw=1)
ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
ax.set_title("Courbe ROC — Modèle IP final (holdout)")
ax.legend(fontsize=10); ax.grid(alpha=0.3)
plt.tight_layout()
p_roc = PLOTS_DIR / "ip_final_roc.png"
plt.savefig(p_roc, dpi=120); plt.close()

# ── Graphique confusion ───────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(5, 4))
im = ax.imshow(cm, cmap="Blues")
ax.set_xticks([0,1]); ax.set_yticks([0,1])
ax.set_xticklabels(["benin","malveillant"])
ax.set_yticklabels(["benin","malveillant"])
ax.set_xlabel("Prédit"); ax.set_ylabel("Réel")
ax.set_title(f"Confusion — XGBoost IP (seuil={threshold})")
for i in range(2):
    for j in range(2):
        ax.text(j, i, str(cm[i,j]), ha="center", va="center", fontsize=13,
                color="white" if cm[i,j] > cm.max()/2 else "black")
plt.colorbar(im, ax=ax)
plt.tight_layout()
p_cm = PLOTS_DIR / "ip_final_confusion.png"
plt.savefig(p_cm, dpi=120); plt.close()

print(f"\nGraphiques : {p_roc.name}  {p_cm.name}")

# ── Rapport final ─────────────────────────────────────────────────────────
lines = []
def h(lv, t): lines.append(f"\n{'#'*lv} {t}\n")
def para(t):  lines.append(t + "\n")

h(1, "Rapport final — Modèle IP A0/XGBoost")
para(f"Modèle figé : `data/models/ip_best_model_tuned.joblib`  |  Seuil : {threshold}")
para(f"Évaluation finale sur holdout `GroupShuffleSplit(rs=42)` — **une seule passe**.")

h(2, "Résultats holdout finaux")
para(f"""
| Métrique | Valeur |
|---|---|
| **AUC-ROC** | **{auc:.4f}** |
| F1 pondéré | {f1w:.4f} |
| **Recall bénin (0)** | **{rec0:.4f}** |
| **Recall malveillant (1)** | **{rec1:.4f}** |
| Precision malveillant | {prec1:.4f} |
| **Balanced Accuracy** | **{bacc:.4f}** |

**Matrice de confusion :**

| | Prédit bénin | Prédit malveillant |
|---|---|---|
| Vrai bénin ({(y_test==0).sum()}) | {cm[0,0]} | {cm[0,1]} |
| Vrai malveillant ({(y_test==1).sum()}) | {cm[1,0]} | {cm[1,1]} |

Faux positifs (bénins mal classés) : **{cm[0,1]}** / {(y_test==0).sum()}  
Faux négatifs (malveillants manqués) : **{cm[1,0]}** / {(y_test==1).sum()}
""")
para(f"![ROC]({p_roc.name})")
para(f"![Confusion]({p_cm.name})")

h(2, "Comparaison CV vs Holdout")
para(f"""
| Métrique | CV (train, 5 folds) | Holdout (test) | Commentaire |
|---|---|---|---|
| AUC-ROC | 0.875 ± 0.083 | {auc:.4f} | {'✅ cohérent' if abs(auc - 0.875) < 0.05 else '⚠️ ecart > 0.05'} |
| Recall bénin | 0.689 | {rec0:.4f} | {'✅' if abs(rec0 - 0.689) < 0.10 else '⚠️ ecart notable'} |
| Recall malveillant | 0.919 | {rec1:.4f} | {'✅' if abs(rec1 - 0.919) < 0.10 else '⚠️ ecart notable'} |
| Balanced Accuracy | 0.804 | {bacc:.4f} | {'✅' if abs(bacc - 0.804) < 0.10 else '⚠️ ecart notable'} |
""")

h(2, "Features utilisées")
para(f"""
| Feature | Type | Source |
|---|---|---|
| `ip_version` | Numérique | ipaddress stdlib |
| `has_reverse_dns` | Binaire | socket PTR lookup |
| `reverse_dns_pattern` | Catégorielle (9 cat.) | Regex sur PTR hostname |
| `asn_type` | Catégorielle (5 cat.) | GeoLite2-ASN + règles internes |
| `is_cloud_provider` | Binaire | Liste ASN cloud documentée |

**Features exclues (leakage ou inutilisables) :**
`asn` brut, `asn_description`, `country`, `prefix_length`, `source`, `malware`,
`c2_status`, `dst_port`, `first_seen_utc`, VT, AbuseIPDB, OTX, Shodan.
""")

h(2, "Limites documentées")
para(f"""
1. **Recall bénin = {rec0:.2f}** : les IP bénignes avec `asn_type=unknown` et sans PTR
   sont structurellement similaires aux C2 Feodo. Non améliorable avec des features
   comportementales locales seules (confirmé par tests rdns_density_24, log_asn_ip_count,
   enrichissement dataset ×3).

2. **Biais géographique** : `country` exclu car V de Cramér=0.655 lié aux sources
   (Feodo = DE/US/RU, Tranco = global).

3. **Généralisation** : modèle entraîné sur Feodo Aggressive (C2 botnet).
   Peut ne pas généraliser à d'autres familles de malware ou à des C2 dans des gros ASN.

4. **`prefix_length` absent** : GeoLite2-ASN ne fournit pas le CIDR. Feature désactivée.

5. **Parking/expired non filtré** : les domaines Tranco résolus incluent potentiellement
   des domaines expirés ou en parking (vérification HTTP non disponible).
""")

h(2, "Intégration plateforme")
para(f"""
```python
import joblib

obj      = joblib.load("data/models/ip_best_model_tuned.joblib")
pipeline = obj["pipeline"]
threshold = obj["threshold"]  # 0.50

# Prédiction
features = {{
    "ip_version"          : 4,
    "has_reverse_dns"     : 0,
    "reverse_dns_pattern" : "none",
    "asn_type"            : "unknown",
    "is_cloud_provider"   : 0,
}}
X = pd.DataFrame([features])
proba    = pipeline.predict_proba(X)[0, 1]
is_malv  = proba >= threshold
risk_level = "CRITICAL" if proba >= 0.75 else "HIGH" if proba >= 0.50 else "MEDIUM" if proba >= 0.25 else "LOW"
```

Le score ML est indépendant des scores VT/AbuseIPDB.
Ces sources OSINT sont utilisées séparément pour contextualiser la décision
au niveau de la plateforme (alertes, dashboard, rapports).
""")

h(2, "Décision finale")
para(f"""
✅ **Modèle figé définitivement.**

- Fichier : `data/models/ip_best_model_tuned.joblib`
- Algorithme : XGBoost Config-A
- Features : 5 features comportementales locales
- Seuil : {threshold}
- AUC holdout : {auc:.4f}
- Recall malveillant : {rec1:.4f} (objectif >= 0.90 : {'✅' if rec1 >= 0.90 else '❌'})
- Recall bénin : {rec0:.4f} (limite structurelle documentée)

Aucune modification ultérieure du modèle sans nouveau protocole de validation complet.
""")

with open(OUT_MD, "w", encoding="utf-8") as f:
    f.write("\n".join(lines))

print(f"\nRapport final : {OUT_MD}")
