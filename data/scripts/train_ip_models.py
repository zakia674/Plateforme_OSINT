"""
train_ip_models.py
==================
Entrainement et comparaison RF / XGBoost / LightGBM sur le dataset IP.

PROTOCOLE STRICT
----------------
1. Holdout fixe : GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
   - Cree une seule fois, jamais remis en question.
   - Les metriques holdout ne sont calculees QU'APRES selection du modele final.

2. Selection du modele : StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
   sur X_train uniquement.
   - C'est la seule base de decision pour choisir le meilleur modele.

3. Evaluation finale : une seule passe sur X_test apres selection definitive.

MODELES TESTES
--------------
  Modele A (principal) : 5 features, sans country
  Modele B (comparaison) : + country

  Algorithmes (parametres baseline) :
    Random Forest   : n_estimators=200, max_depth=10, class_weight="balanced"
    XGBoost         : n_estimators=200, max_depth=6, scale_pos_weight=ratio
    LightGBM        : n_estimators=200, max_depth=6, is_unbalance=True

SORTIES
-------
  data/processed/ip_model_comparison.md
  data/models/plots/ip_cv_*.png
  data/models/ip_best_model.joblib  (modele final serialise)
"""

import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold, cross_validate
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (roc_auc_score, f1_score, precision_score,
                              recall_score, confusion_matrix,
                              classification_report)
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

# ── Chemins ────────────────────────────────────────────────────────────────
ROOT      = Path(__file__).resolve().parent.parent.parent
IN_FEAT   = ROOT / "data/processed/ip_ml_features.csv"
OUT_MD    = ROOT / "data/processed/ip_model_comparison.md"
PLOTS_DIR = ROOT / "data/models/plots"
MODELS_DIR= ROOT / "data/models"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

# ── Features ───────────────────────────────────────────────────────────────
FEATURES_A = ["ip_version","has_reverse_dns","reverse_dns_pattern",
              "asn_type","is_cloud_provider"]
FEATURES_B = FEATURES_A + ["country"]

CAT_A  = ["reverse_dns_pattern","asn_type"]
NUM_A  = ["ip_version","has_reverse_dns","is_cloud_provider"]
CAT_B  = CAT_A + ["country"]
NUM_B  = NUM_A

# ── Chargement ─────────────────────────────────────────────────────────────
df = pd.read_csv(IN_FEAT)
df["country"] = df["country"].fillna("UNKNOWN")
N  = len(df)
y  = df["label"].values

# Groupes pour split/CV
groups = df["group"].fillna(
    df["target"].apply(lambda ip: ".".join(ip.split(".")[:3]) + ".0/24")
).values

print(f"Dataset : {N} IPs  label0={(y==0).sum()}  label1={(y==1).sum()}")
print(f"Groupes uniques : {len(set(groups))}")

# ── HOLDOUT FIXE — cree une seule fois, jamais remis en question ───────────
gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
train_idx, test_idx = next(gss.split(df[FEATURES_B], y, groups))

y_train = y[train_idx]
y_test  = y[test_idx]
g_train = groups[train_idx]

print(f"Train : {len(train_idx)}  (l0={(y_train==0).sum()} l1={(y_train==1).sum()}  "
      f"pct_l1={y_train.mean()*100:.1f}%)")
print(f"Test  : {len(test_idx)}  (l0={(y_test==0).sum()} l1={(y_test==1).sum()}  "
      f"pct_l1={y_test.mean()*100:.1f}%)")
assert len(set(groups[train_idx]) & set(groups[test_idx])) == 0, "OVERLAP DETECTE"
print("Overlap groupes train/test : 0 ✓")

# ── Preprocesseur ──────────────────────────────────────────────────────────
def make_preprocessor(cat_feats, num_feats):
    cat_pipe = Pipeline([
        ("imp", SimpleImputer(strategy="constant", fill_value="UNKNOWN")),
        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", "passthrough", num_feats),
        ("cat", cat_pipe, cat_feats),
    ], remainder="drop")

# ── Modeles baseline ───────────────────────────────────────────────────────
ratio = (y_train == 0).sum() / (y_train == 1).sum()  # pour scale_pos_weight XGB

ALGO_DEFS = {
    "RandomForest": RandomForestClassifier(
        n_estimators=200, max_depth=10, min_samples_leaf=5,
        class_weight="balanced", n_jobs=-1, random_state=42,
    ),
    "XGBoost": XGBClassifier(
        n_estimators=200, max_depth=6, learning_rate=0.1,
        scale_pos_weight=ratio, eval_metric="logloss",
        use_label_encoder=False, n_jobs=-1, random_state=42,
        verbosity=0,
    ),
    "LightGBM": LGBMClassifier(
        n_estimators=200, max_depth=6, learning_rate=0.1,
        is_unbalance=True, n_jobs=-1, random_state=42,
        verbose=-1,
    ),
}

CONFIGS = {
    "A": {"features": FEATURES_A, "cat": CAT_A, "num": NUM_A},
    "B": {"features": FEATURES_B, "cat": CAT_B, "num": NUM_B},
}

# ── CV ─────────────────────────────────────────────────────────────────────
sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)

SCORING = ["roc_auc", "f1_weighted", "precision_weighted", "recall_weighted"]

cv_results = {}   # (config, algo) -> dict de scores
pipelines  = {}   # (config, algo) -> pipeline sklearn

print("\n=== VALIDATION CROISEE (StratifiedGroupKFold n=5) ===")
for cfg_name, cfg in CONFIGS.items():
    X_cfg = df[cfg["features"]].iloc[train_idx].copy()
    for algo_name, algo in ALGO_DEFS.items():
        key = (cfg_name, algo_name)
        pipe = Pipeline([
            ("prep", make_preprocessor(cfg["cat"], cfg["num"])),
            ("clf",  algo),
        ])
        print(f"  CV  Config-{cfg_name}  {algo_name:<14}", end="", flush=True)
        cv = cross_validate(
            pipe, X_cfg, y_train,
            cv=sgkf.split(X_cfg, y_train, g_train),
            scoring=SCORING,
            n_jobs=1,   # eviter conflits avec parallelisme interne
            return_train_score=False,
        )
        scores = {
            "auc_mean"  : cv["test_roc_auc"].mean(),
            "auc_std"   : cv["test_roc_auc"].std(),
            "f1_mean"   : cv["test_f1_weighted"].mean(),
            "f1_std"    : cv["test_f1_weighted"].std(),
            "prec_mean" : cv["test_precision_weighted"].mean(),
            "rec_mean"  : cv["test_recall_weighted"].mean(),
        }
        cv_results[key] = scores
        pipelines[key]  = pipe
        print(f"  AUC={scores['auc_mean']:.4f}±{scores['auc_std']:.4f}  "
              f"F1={scores['f1_mean']:.4f}  "
              f"Rec={scores['rec_mean']:.4f}")

# ── Selection du modele final par CV (AUC-ROC principale) ──────────────────
print("\n=== SELECTION DU MODELE FINAL (par CV AUC-ROC) ===")
# On priorise AUC-ROC + F1. On compare Config-A seulement pour le modele principal.
# Config-B est secondaire : uniquement pour mesurer l'apport de country.

best_key_A = max(
    [(k, v) for k, v in cv_results.items() if k[0] == "A"],
    key=lambda x: x[1]["auc_mean"] + x[1]["f1_mean"]
)[0]
best_key_B = max(
    [(k, v) for k, v in cv_results.items() if k[0] == "B"],
    key=lambda x: x[1]["auc_mean"] + x[1]["f1_mean"]
)[0]

print(f"  Meilleur Config-A : {best_key_A[1]}  (AUC={cv_results[best_key_A]['auc_mean']:.4f})")
print(f"  Meilleur Config-B : {best_key_B[1]}  (AUC={cv_results[best_key_B]['auc_mean']:.4f})")

# Le modele final retenu est le meilleur de Config-A (sans country)
final_key = best_key_A
print(f"\n  MODELE FINAL RETENU : Config-{final_key[0]} / {final_key[1]}")
print("  (country exclu — selection basee uniquement sur CV sans holdout)")

# ── Entrainement final sur l'ensemble du train ─────────────────────────────
print("\n=== ENTRAINEMENT FINAL SUR TRAIN COMPLET ===")
cfg_final = CONFIGS[final_key[0]]
X_final_train = df[cfg_final["features"]].iloc[train_idx].copy()
X_final_test  = df[cfg_final["features"]].iloc[test_idx].copy()

final_pipe = pipelines[final_key]
final_pipe.fit(X_final_train, y_train)

# ── EVALUATION FINALE SUR HOLDOUT (une seule passe) ───────────────────────
print("\n=== EVALUATION FINALE SUR HOLDOUT (une seule passe) ===")
y_pred      = final_pipe.predict(X_final_test)
y_proba     = final_pipe.predict_proba(X_final_test)[:, 1]

test_auc  = roc_auc_score(y_test, y_proba)
test_f1   = f1_score(y_test, y_pred, average="weighted")
test_prec = precision_score(y_test, y_pred, average="weighted")
test_rec  = recall_score(y_test, y_pred, average="weighted")
test_f1_1 = f1_score(y_test, y_pred, pos_label=1)
test_rec_1= recall_score(y_test, y_pred, pos_label=1)
test_prec1= precision_score(y_test, y_pred, pos_label=1)
cm        = confusion_matrix(y_test, y_pred)
cr        = classification_report(y_test, y_pred, target_names=["benin","malveillant"])

print(f"  AUC-ROC  : {test_auc:.4f}")
print(f"  F1 (w)   : {test_f1:.4f}")
print(f"  Precision: {test_prec:.4f}")
print(f"  Recall   : {test_rec:.4f}")
print(f"  F1 label=1 : {test_f1_1:.4f}")
print(f"  Recall label=1 : {test_rec_1:.4f}")
print(f"\n  Confusion matrix :\n{cm}")
print(f"\n{cr}")

# Evaluer aussi le meilleur modele B sur le test (uniquement pour comparaison documentaire)
print("\n=== COMPARAISON AVEC CONFIG-B (documentaire seulement) ===")
cfg_B = CONFIGS[best_key_B[0]]
X_B_train = df[cfg_B["features"]].iloc[train_idx].copy()
X_B_test  = df[cfg_B["features"]].iloc[test_idx].copy()
pipe_B = pipelines[best_key_B]
pipe_B.fit(X_B_train, y_train)
y_proba_B = pipe_B.predict_proba(X_B_test)[:, 1]
y_pred_B  = pipe_B.predict(X_B_test)
b_auc = roc_auc_score(y_test, y_proba_B)
b_f1  = f1_score(y_test, y_pred_B, average="weighted")
b_rec = recall_score(y_test, y_pred_B, pos_label=1)
print(f"  Config-B {best_key_B[1]} : AUC={b_auc:.4f}  F1={b_f1:.4f}  Recall_l1={b_rec:.4f}")
gain_auc = b_auc - test_auc
print(f"  Gain AUC de country : {gain_auc:+.4f}")
if abs(gain_auc) < 0.01:
    print("  => Gain negligeable — country n'apporte pas de signal independant significatif.")
elif gain_auc > 0.01:
    print("  => Gain reel — country apporte un signal. Surveiller le biais geographique.")

# ── Sauvegarde du modele ───────────────────────────────────────────────────
model_path = MODELS_DIR / "ip_best_model.joblib"
joblib.dump(final_pipe, model_path)
print(f"\n  Modele sauvegarde : {model_path}")

# ── Graphiques ─────────────────────────────────────────────────────────────
# Plot 1 : AUC CV par algorithme et config
fig, ax = plt.subplots(figsize=(9, 4))
configs_list = ["A", "B"]
algos_list   = list(ALGO_DEFS.keys())
x = np.arange(len(algos_list))
width = 0.3
colors = {"A": "#2ecc71", "B": "#e67e22"}
for i, cfg_n in enumerate(configs_list):
    aucs = [cv_results[(cfg_n, a)]["auc_mean"] for a in algos_list]
    stds = [cv_results[(cfg_n, a)]["auc_std"]  for a in algos_list]
    offset = (i - 0.5) * width
    bars = ax.bar(x + offset, aucs, width, label=f"Config-{cfg_n}",
                  color=colors[cfg_n], alpha=0.85, yerr=stds, capsize=4)
ax.set_xticks(x)
ax.set_xticklabels(algos_list, fontsize=10)
ax.set_ylabel("AUC-ROC (CV moyenne)")
ax.set_title("AUC-ROC CV — Config A vs B × RF/XGB/LGBM")
ax.set_ylim(0.5, 1.02)
ax.axhline(0.5, color="gray", linestyle="--", linewidth=0.8)
ax.legend(fontsize=9)
ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
p1 = PLOTS_DIR / "ip_cv_auc_comparison.png"
plt.savefig(p1, dpi=120)
plt.close()

# Plot 2 : Matrice de confusion du modele final
fig, ax = plt.subplots(figsize=(5, 4))
im = ax.imshow(cm, cmap="Blues")
ax.set_xticks([0,1]); ax.set_yticks([0,1])
ax.set_xticklabels(["benin","malveillant"]); ax.set_yticklabels(["benin","malveillant"])
ax.set_xlabel("Predicted"); ax.set_ylabel("True")
ax.set_title(f"Confusion matrix — {final_key[1]} Config-{final_key[0]}")
for i in range(2):
    for j in range(2):
        ax.text(j, i, str(cm[i,j]), ha="center", va="center", fontsize=13,
                color="white" if cm[i,j] > cm.max()/2 else "black")
plt.colorbar(im, ax=ax)
plt.tight_layout()
p2 = PLOTS_DIR / "ip_confusion_final.png"
plt.savefig(p2, dpi=120)
plt.close()

# Plot 3 : F1 et Recall par config/algo
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax_i, (metric, label) in enumerate([("f1_mean","F1 weighted"),("rec_mean","Recall weighted")]):
    ax = axes[ax_i]
    for i, cfg_n in enumerate(configs_list):
        vals = [cv_results[(cfg_n, a)][metric] for a in algos_list]
        offset = (i - 0.5) * width
        ax.bar(x + offset, vals, width, label=f"Config-{cfg_n}",
               color=colors[cfg_n], alpha=0.85)
    ax.set_xticks(x); ax.set_xticklabels(algos_list, fontsize=9)
    ax.set_ylabel(label); ax.set_title(f"{label} CV")
    ax.set_ylim(0.5, 1.02); ax.legend(fontsize=9); ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
p3 = PLOTS_DIR / "ip_cv_f1_recall.png"
plt.savefig(p3, dpi=120)
plt.close()

print(f"\n  Graphiques : {PLOTS_DIR}/ip_cv_*.png  ip_confusion_final.png")

# ── Rapport Markdown ───────────────────────────────────────────────────────
lines = []
def h(lv, t): lines.append(f"\n{'#'*lv} {t}\n")
def para(t): lines.append(t + "\n")
def tbl(df_t): lines.append(df_t.to_markdown(index=False) + "\n")

h(1, "Rapport — Comparaison modèles ML IP")
para(f"Dataset : {N} IPs | label=0 : {(y==0).sum()} | label=1 : {(y==1).sum()}")
para(f"Groupes : {len(set(groups))} ASN/prefixes")

h(2, "Protocole")
para("""
- **Holdout** : `GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)` — fixe, jamais remis en question.
- **CV** : `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` sur train uniquement.
- **Sélection** : basée uniquement sur les scores CV (AUC-ROC + F1).
- **Évaluation finale** : une seule passe sur le holdout après sélection définitive.
- **random_state** : 42 uniquement, aucune recherche de seed selon les résultats.
""")

h(2, "Split holdout")
split_df = pd.DataFrame([
    {"Partie": "Train", "N": len(train_idx),
     "label=0": (y_train==0).sum(), "label=1": (y_train==1).sum(),
     "pct_label1": f"{y_train.mean()*100:.1f}%"},
    {"Partie": "Test",  "N": len(test_idx),
     "label=0": (y_test==0).sum(),  "label=1": (y_test==1).sum(),
     "pct_label1": f"{y_test.mean()*100:.1f}%"},
    {"Partie": "Global","N": N,
     "label=0": (y==0).sum(), "label=1": (y==1).sum(),
     "pct_label1": f"{y.mean()*100:.1f}%"},
])
tbl(split_df)
para(f"Overlap groupes train/test : **0** ✅")

h(2, "Résultats CV — tableau comparatif")
rows = []
for (cfg_n, algo_n), sc in cv_results.items():
    rows.append({
        "Config": f"Config-{cfg_n}",
        "Algorithme": algo_n,
        "AUC-ROC (mean)": round(sc["auc_mean"], 4),
        "AUC ±std": round(sc["auc_std"], 4),
        "F1 (w)": round(sc["f1_mean"], 4),
        "Precision": round(sc["prec_mean"], 4),
        "Recall": round(sc["rec_mean"], 4),
    })
cv_df = pd.DataFrame(rows).sort_values(["Config","AUC-ROC (mean)"], ascending=[True,False])
tbl(cv_df)
para(f"![AUC CV]({p1.name})")
para(f"![F1 Recall]({p3.name})")

h(2, "Modèle final sélectionné")
para(f"**Config-{final_key[0]} / {final_key[1]}**  "
     f"(sélection par CV AUC+F1, sans country, sans consultation du holdout)")
para(f"CV AUC : {cv_results[final_key]['auc_mean']:.4f} ± {cv_results[final_key]['auc_std']:.4f}")

h(2, "Évaluation finale sur holdout (une seule passe)")
para(f"""
| Métrique | Valeur |
|---|---|
| AUC-ROC | **{test_auc:.4f}** |
| F1 pondéré | **{test_f1:.4f}** |
| Precision pondérée | {test_prec:.4f} |
| Recall pondéré | {test_rec:.4f} |
| F1 label=1 (malveillant) | {test_f1_1:.4f} |
| Precision label=1 | {test_prec1:.4f} |
| Recall label=1 | **{test_rec_1:.4f}** |
""")

para(f"**Matrice de confusion :**\n")
para(f"| | Prédit bénin | Prédit malveillant |")
para(f"|---|---|---|")
para(f"| Vrai bénin | {cm[0,0]} | {cm[0,1]} |")
para(f"| Vrai malveillant | {cm[1,0]} | {cm[1,1]} |")
para(f"\n![Confusion Matrix]({p2.name})")

h(2, "Impact de country (Config-B documentaire)")
para(f"""
| | Config-A (sans country) | Config-B (avec country) | Gain |
|---|---|---|---|
| AUC holdout | {test_auc:.4f} | {b_auc:.4f} | {gain_auc:+.4f} |
| F1 pondéré | {test_f1:.4f} | {b_f1:.4f} | {b_f1-test_f1:+.4f} |
| Recall label=1 | {test_rec_1:.4f} | {b_rec:.4f} | {b_rec-test_rec_1:+.4f} |
""")

if abs(gain_auc) < 0.01:
    country_verdict = ("Le gain AUC de country est < 0.01 — négligeable. "
                       "**country est exclu du modèle final.** "
                       "Son V de Cramér élevé (0.655) reflète un biais géographique "
                       "lié aux sources (Feodo/Tranco), pas un signal comportemental généralisable.")
elif gain_auc > 0.01:
    country_verdict = (f"Country apporte +{gain_auc:.4f} AUC. "
                       "Ce gain peut être réel ou artificiel (biais géographique). "
                       "**Modèle A retenu malgré tout** : le risque de biais géographique "
                       "est documenté et jugé prioritaire sur le gain marginal.")
else:
    country_verdict = "Country dégrade les performances — exclu sans ambiguïté."

para(f"**Verdict** : {country_verdict}")

h(2, "Conclusion")
para(f"""
**Modèle final** : Config-A / {final_key[1]}  
**Features** : `ip_version`, `has_reverse_dns`, `reverse_dns_pattern`, `asn_type`, `is_cloud_provider`  
**Fichier** : `data/models/ip_best_model.joblib`

| Critère | Valeur | Interprétation |
|---|---|---|
| AUC-ROC holdout | {test_auc:.4f} | {'Excellent' if test_auc > 0.90 else 'Bon' if test_auc > 0.80 else 'Moyen'} |
| Recall malveillant | {test_rec_1:.4f} | {'Bon' if test_rec_1 > 0.80 else 'A ameliorer'} |
| country exclu | Oui | Biais géographique, V Cramér=0.655 |
| prefix_length exclu | Oui | 100% NaN |
| asn exclu | Oui | Mémorisation ASN-ID |

**Étapes suivantes** :
1. Analyse SHAP des features pour interpréter les décisions.
2. Tester sur un dataset IP externe (hors Feodo/Tranco) pour valider la généralisation.
3. Intégration dans le pipeline OSINT de la plateforme.
""")

with open(OUT_MD, "w", encoding="utf-8") as f:
    f.write("\n".join(lines))

print(f"\nRapport : {OUT_MD}")
print("ip_ml_features.csv : non modifie.")
