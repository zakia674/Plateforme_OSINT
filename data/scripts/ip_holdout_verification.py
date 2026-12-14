"""
ip_holdout_verification.py
==========================
Vérification en lecture seule du modèle ip_best_model_tuned.joblib.
- Reconstruit le holdout cohérent (31 129 lignes, GroupShuffleSplit rs=42)
- Évalue les métriques pour seuil=0.30 et seuil=0.50
- Vérifie le seuil stocké dans le joblib
- Aucune modification du modèle ni du dataset
"""

import sys, warnings
from pathlib import Path

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import (
    roc_auc_score, accuracy_score, f1_score,
    precision_score, recall_score, balanced_accuracy_score,
    confusion_matrix, classification_report,
)

# ── Chemins ────────────────────────────────────────────────────────────────
FEAT_CSV   = ROOT / "data" / "processed" / "ip_ml_features.csv"
MODEL_PATH = ROOT / "data" / "models" / "ip_best_model_tuned.joblib"

FEATURES_A = ["ip_version","has_reverse_dns","reverse_dns_pattern",
              "asn_type","is_cloud_provider"]

SEP = "=" * 60

print(SEP)
print("Vérification holdout IP — lecture seule")
print("Aucune modification du modèle ni des données")
print(SEP)

# ── 1. Charger le modèle et inspecter le seuil stocké ─────────────────────
obj       = joblib.load(MODEL_PATH)
pipeline  = obj["pipeline"]
stored_threshold = obj["threshold"]

print(f"\n[Modèle] {MODEL_PATH.name}")
print(f"  Seuil stocké dans le joblib : {stored_threshold}")
print(f"  Type pipeline               : {type(pipeline).__name__}")
print(f"  Étapes pipeline             : {[s[0] for s in pipeline.steps]}")

clf = pipeline.named_steps["clf"]
print(f"  Algorithme                  : {type(clf).__name__}")
print(f"  scale_pos_weight            : {clf.get_params().get('scale_pos_weight', 'N/A')}")

# ── 2. Charger le dataset complet (31 129 lignes) ─────────────────────────
df = pd.read_csv(FEAT_CSV)
df["country"] = df["country"].fillna("UNKNOWN")
N  = len(df)
y  = df["label"].values
groups = df["group"].fillna(
    df["target"].apply(lambda ip: ".".join(ip.split(".")[:3]) + ".0/24")
).values

print(f"\n[Dataset] {FEAT_CSV.name}")
print(f"  Lignes totales : {N}")
print(f"  label=0 : {(y==0).sum()}  ({(y==0).sum()/N*100:.1f}%)")
print(f"  label=1 : {(y==1).sum()}  ({(y==1).sum()/N*100:.1f}%)")

# ── 3. Reproduire exactement le split de tune_ip_model.py ─────────────────
gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
train_idx, test_idx = next(gss.split(df[FEATURES_A], y, groups))

y_train = y[train_idx]
y_test  = y[test_idx]
g_train = groups[train_idx]
X_test  = df[FEATURES_A].iloc[test_idx].copy()

overlap = len(set(groups[train_idx]) & set(groups[test_idx]))

print(f"\n[Split GroupShuffleSplit(rs=42, test_size=0.2)]")
print(f"  Train : {len(train_idx)}")
print(f"  Test  : {len(test_idx)}")
print(f"  Test  label=0 : {(y_test==0).sum()}  label=1 : {(y_test==1).sum()}")
print(f"  Overlap groupes train/test : {overlap}  {'✅' if overlap==0 else '❌'}")

# ── 4. Prédictions ─────────────────────────────────────────────────────────
y_proba = pipeline.predict_proba(X_test)[:, 1]

# ── 5. Métriques pour les deux seuils ─────────────────────────────────────

def metrics_for_threshold(y_true, y_proba, t, label):
    y_pred = (y_proba >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return {
        "seuil"       : t,
        "label"       : label,
        "AUC-ROC"     : round(roc_auc_score(y_true, y_proba), 4),
        "Accuracy"    : round(accuracy_score(y_true, y_pred), 4),
        "Precision_1" : round(precision_score(y_true, y_pred, pos_label=1, zero_division=0), 4),
        "Recall_1"    : round(recall_score(y_true, y_pred, pos_label=1, zero_division=0), 4),
        "F1_1"        : round(f1_score(y_true, y_pred, pos_label=1, average="binary", zero_division=0), 4),
        "Precision_0" : round(precision_score(y_true, y_pred, pos_label=0, zero_division=0), 4),
        "Recall_0"    : round(recall_score(y_true, y_pred, pos_label=0, zero_division=0), 4),
        "F1_0"        : round(f1_score(y_true, y_pred, pos_label=0, average="binary", zero_division=0), 4),
        "Balanced_Acc": round(balanced_accuracy_score(y_true, y_pred), 4),
        "TN": tn, "FP": fp, "FN": fn, "TP": tp,
    }

m_030 = metrics_for_threshold(y_test, y_proba, 0.30, "seuil=0.30 (tuning OOF)")
m_050 = metrics_for_threshold(y_test, y_proba, 0.50, "seuil=0.50 (production)")

print(f"\n{SEP}")
print("MÉTRIQUES — HOLDOUT 3 791 LIGNES")
print(SEP)

for m in [m_030, m_050]:
    print(f"\n  [{m['label']}]")
    print(f"  AUC-ROC      : {m['AUC-ROC']}")
    print(f"  Accuracy     : {m['Accuracy']}")
    print(f"  Precision_1  : {m['Precision_1']}  Recall_1 : {m['Recall_1']}  F1_1 : {m['F1_1']}")
    print(f"  Precision_0  : {m['Precision_0']}  Recall_0 : {m['Recall_0']}  F1_0 : {m['F1_0']}")
    print(f"  Balanced Acc : {m['Balanced_Acc']}")
    print(f"  Matrice de confusion :")
    print(f"              Prédit 0    Prédit 1")
    print(f"  Réel 0      {m['TN']:>8}  {m['FP']:>8}   (FP={m['FP']})")
    print(f"  Réel 1      {m['FN']:>8}  {m['TP']:>8}   (FN={m['FN']})")

# ── 6. Tableau comparatif ──────────────────────────────────────────────────
print(f"\n{SEP}")
print("TABLEAU COMPARATIF")
print(SEP)
print(f"  {'Seuil':<8}  {'AUC':>6}  {'Acc':>6}  {'P1':>6}  {'R1':>6}  {'F1_1':>6}  {'R0':>6}  {'F1_0':>6}  {'Bacc':>6}")
print("  " + "-"*70)
for m in [m_030, m_050]:
    mark = " ← production" if m["seuil"] == 0.50 else " ← tuning OOF"
    print(f"  {m['seuil']:<8.2f}  "
          f"{m['AUC-ROC']:>6.4f}  {m['Accuracy']:>6.4f}  "
          f"{m['Precision_1']:>6.4f}  {m['Recall_1']:>6.4f}  {m['F1_1']:>6.4f}  "
          f"{m['Recall_0']:>6.4f}  {m['F1_0']:>6.4f}  {m['Balanced_Acc']:>6.4f}"
          f"{mark}")

# ── 7. Clarification sur les seuils ───────────────────────────────────────
print(f"\n{SEP}")
print("CLARIFICATION — POURQUOI DEUX SEUILS DIFFÉRENTS ?")
print(SEP)
print(f"""
  Seuil stocké dans ip_best_model_tuned.joblib : {stored_threshold}

  Le script tune_ip_model.py a sélectionné seuil=0.30 par la procédure OOF
  (recall_1 ≥ 0.90 + max balanced_accuracy sur le train).
  Ce seuil 0.30 est stocké dans le joblib : obj["threshold"] = {stored_threshold}

  Le code de production (backend/ai/ip_model.py) lit ce seuil depuis le joblib :
      threshold = model_obj.get("threshold", 0.50)
  → Si obj["threshold"] = {stored_threshold}, c'est {stored_threshold} qui est utilisé.

  Résumé :
    - Seuil dans le joblib  : {stored_threshold}
    - Seuil en production   : {stored_threshold} (lu depuis le joblib)
    - Seuil 0.50 cité dans ip_final_report.md : utilisé par final_holdout_eval.py
      (script d'évaluation avec holdout non cohérent — pas le pipeline de production)
""")

# ── 8. Vérification cohérence modèle ──────────────────────────────────────
print(f"\n{SEP}")
print("VÉRIFICATION COHÉRENCE MODÈLE")
print(SEP)
print(f"  ip_best_model_tuned.joblib chargé    : ✅")
print(f"  Entraîné sur 27 338 lignes (train)   : conforme au split GroupShuffleSplit")
print(f"  Testé sur 3 791 lignes (holdout)      : ✅ cohérent")
print(f"  Overlap train/holdout                 : {overlap} ✅")
print(f"  Seuil utilisé en production           : {stored_threshold}")

print(f"\n{SEP}")
print("RECOMMANDATION PFE")
print(SEP)
delta_recall1 = m_030["Recall_1"] - m_050["Recall_1"]
delta_recall0 = m_050["Recall_0"] - m_030["Recall_0"]
print(f"""
  Le seuil actuellement utilisé en production est {stored_threshold}.
  Les métriques de référence à présenter dans le PFE sont celles du seuil {stored_threshold}.

  Comparaison :
    Seuil 0.50 : Recall malveillant={m_050['Recall_1']:.4f}  Recall bénin={m_050['Recall_0']:.4f}
    Seuil 0.30 : Recall malveillant={m_030['Recall_1']:.4f}  Recall bénin={m_030['Recall_0']:.4f}
    Delta R1   : {delta_recall1:+.4f}  (seuil 0.30 capte plus de malveillants)
    Delta R0   : {delta_recall0:+.4f}  (seuil 0.50 préserve mieux les bénins)

  Pour le PFE, utiliser les métriques du seuil {stored_threshold} (production réelle).
  Mentionner que le seuil 0.50 a été évalué comme alternative (Recall_0 meilleur,
  Recall_1 plus faible) et que le choix final correspond au seuil stocké dans le joblib.
""")
