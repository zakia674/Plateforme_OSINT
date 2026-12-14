"""
Rapport ML complet pour le PFE — Random Forest + XGBoost
Features finales : vt_malicious, vt_suspicious, domain_age_days,
                   ports_open_count, abuse_score, abuse_reports

Sorties :
  data/models/feature_analysis/  — CSV/JSON
  data/models/plots/              — PNG
"""

import os, json, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

warnings.filterwarnings("ignore")

from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    f1_score, precision_score, recall_score, roc_auc_score, accuracy_score,
    confusion_matrix, roc_curve, precision_recall_curve, average_precision_score,
    classification_report
)
from sklearn.inspection import permutation_importance

TRAIN_PATH = "data/datasets/splits/train.csv"
VAL_PATH   = "data/datasets/splits/val.csv"
TEST_PATH  = "data/datasets/splits/test.csv"
FA_DIR     = "data/models/feature_analysis"
PLOTS_DIR  = "data/models/plots"
MODELS_DIR = "data/models"

for d in [FA_DIR, PLOTS_DIR, MODELS_DIR]:
    os.makedirs(d, exist_ok=True)

SEED = 42

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False
    print("[INFO] XGBoost non disponible")

# Palette rapport
COLORS = {"label0": "#2196F3", "label1": "#F44336",
          "rf": "#4CAF50", "xgb": "#FF9800"}

sns.set_style("whitegrid")
plt.rcParams.update({"font.size": 11, "figure.dpi": 150})

# ---------------------------------------------------------------------------
# Features confirmées
# ---------------------------------------------------------------------------
FINAL_FEATURES = [
    "vt_malicious", "vt_suspicious", "domain_age_days",
    "ports_open_count", "abuse_score", "abuse_reports",
]

FORBIDDEN = {
    "source","target_type","target","label","collected_at",
    "malware_family","threat_type","confidence_level","tags","first_seen",
    "vulnerability_count","critical_vulnerability_count","high_vulnerability_count",
    "max_cvss","average_cvss","kev_count","has_known_exploited_vulnerability",
    "country","isp","registrar","recently_created",
}

# ---------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------

def parse_ports_open(series):
    def count(val):
        if pd.isna(val) or str(val).strip() in ("","nan"):
            return np.nan
        return len(str(val).split("|"))
    return series.map(count)

def load_and_engineer(path):
    df = pd.read_csv(path, dtype=str, low_memory=False)
    out = {}
    for col in ["vt_malicious","vt_suspicious","abuse_score","abuse_reports","domain_age_days"]:
        out[col] = pd.to_numeric(df.get(col, pd.Series([None]*len(df))), errors="coerce")
    out["ports_open_count"] = parse_ports_open(df.get("ports_open", pd.Series([None]*len(df))))
    out["label"] = pd.to_numeric(df.get("label"), errors="coerce")
    return pd.DataFrame(out).dropna(subset=["label"])

def get_Xy(df):
    X = df[FINAL_FEATURES].values.astype(float)
    y = df["label"].values.astype(int)
    return X, y

# ---------------------------------------------------------------------------
# 1. Distribution des 6 features par label
# ---------------------------------------------------------------------------

def plot_feature_distributions(df_all):
    print("  [1] Distribution des features par label...")
    y = df_all["label"]
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    axes = axes.flatten()

    for i, feat in enumerate(FINAL_FEATURES):
        ax = axes[i]
        s = df_all[feat]
        s0 = s[y==0].dropna()
        s1 = s[y==1].dropna()

        ax.hist(s0, bins=30, alpha=0.6, color=COLORS["label0"],
                label=f"Bénin (n={len(s0)})", density=True)
        ax.hist(s1, bins=30, alpha=0.6, color=COLORS["label1"],
                label=f"Malveillant (n={len(s1)})", density=True)
        ax.set_title(feat, fontweight="bold")
        ax.set_xlabel("Valeur")
        ax.set_ylabel("Densité")
        ax.legend(fontsize=9)

        pct_null = s.isna().mean() * 100
        ax.text(0.97, 0.97, f"NaN: {pct_null:.1f}%",
                transform=ax.transAxes, ha="right", va="top",
                fontsize=8, color="gray")

    plt.suptitle("Distribution des 6 features par label", fontsize=14, fontweight="bold")
    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "feature_distributions.png")
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    print(f"    → {path}")

    # CSV stats par label
    rows = []
    for feat in FINAL_FEATURES:
        s = df_all[feat]
        for lbl in [0,1]:
            sv = s[y==lbl].dropna()
            rows.append({
                "feature": feat, "label": lbl,
                "n_available": len(sv), "n_null": s[y==lbl].isna().sum(),
                "pct_null_%": round(s[y==lbl].isna().mean()*100, 1),
                "mean": round(sv.mean(), 3) if len(sv) else "NaN",
                "median": round(sv.median(), 3) if len(sv) else "NaN",
                "std": round(sv.std(), 3) if len(sv) else "NaN",
                "min": round(sv.min(), 3) if len(sv) else "NaN",
                "max": round(sv.max(), 3) if len(sv) else "NaN",
            })
    df_dist = pd.DataFrame(rows)
    df_dist.to_csv(os.path.join(FA_DIR, "feature_distribution_stats.csv"), index=False)
    print(f"    → {FA_DIR}/feature_distribution_stats.csv")
    return df_dist

# ---------------------------------------------------------------------------
# 2. AUROC univarié
# ---------------------------------------------------------------------------

def compute_auroc_univarie(df_all):
    print("  [2] AUROC univarié...")
    y = df_all["label"]
    rows = []
    for feat in FINAL_FEATURES:
        s = pd.to_numeric(df_all[feat], errors="coerce")
        avail = s.notna()
        ya, sa = y[avail].values, s[avail].values
        if len(np.unique(ya)) < 2 or len(ya) < 10:
            auroc = 0.5
        else:
            auroc = roc_auc_score(ya, sa)
            auroc = max(auroc, 1-auroc)
        rows.append({"feature": feat, "n_available": int(avail.sum()),
                     "pct_available_%": round(avail.mean()*100,1),
                     "auroc_univarie": round(auroc, 4),
                     "signal": "fort" if auroc>=0.70 else "modéré" if auroc>=0.60 else "faible"})

    df_auroc = pd.DataFrame(rows).sort_values("auroc_univarie", ascending=False)

    # Bar chart
    fig, ax = plt.subplots(figsize=(8, 4))
    colors = [COLORS["label1"] if v>=0.70 else COLORS["label0"] if v>=0.60
              else "gray" for v in df_auroc["auroc_univarie"]]
    bars = ax.barh(df_auroc["feature"], df_auroc["auroc_univarie"], color=colors)
    ax.axvline(0.5, color="black", linestyle="--", linewidth=1, label="Aléatoire")
    ax.axvline(0.70, color="orange", linestyle=":", linewidth=1, label="Seuil fort")
    for bar, val in zip(bars, df_auroc["auroc_univarie"]):
        ax.text(val+0.005, bar.get_y()+bar.get_height()/2,
                f"{val:.4f}", va="center", fontsize=9)
    ax.set_xlabel("AUROC univarié")
    ax.set_title("Signal discriminant de chaque feature (AUROC univarié)", fontweight="bold")
    ax.legend(fontsize=9)
    ax.set_xlim(0.4, 1.05)
    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "auroc_univarie.png")
    plt.savefig(path, bbox_inches="tight")
    plt.close()

    df_auroc.to_csv(os.path.join(FA_DIR, "auroc_univarie.csv"), index=False)
    print(f"    → {path}")
    print(f"    → {FA_DIR}/auroc_univarie.csv")
    return df_auroc

# ---------------------------------------------------------------------------
# 3. Entraînement RF + XGBoost
# ---------------------------------------------------------------------------

def train_models(df_train, df_val, df_test):
    print("  [3] Entraînement RF + XGBoost...")
    X_train, y_train = get_Xy(df_train)
    X_val,   y_val   = get_Xy(df_val)
    X_test,  y_test  = get_Xy(df_test)

    scale = (y_train==0).sum() / max((y_train==1).sum(),1)

    imp = SimpleImputer(strategy="median")
    X_train_i = imp.fit_transform(X_train)
    X_val_i   = imp.transform(X_val)
    X_test_i  = imp.transform(X_test)

    # Random Forest
    rf = RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                 min_samples_leaf=2, n_jobs=-1, random_state=SEED)
    rf.fit(X_train_i, y_train)
    rf_pred = rf.predict(X_test_i)
    rf_prob = rf.predict_proba(X_test_i)[:,1]

    joblib.dump(rf,  os.path.join(MODELS_DIR, "rf_model_final.joblib"))
    joblib.dump(imp, os.path.join(MODELS_DIR, "rf_imputer_final.joblib"))

    results = {"rf": {"model": rf, "imp": imp,
                      "pred": rf_pred, "prob": rf_prob,
                      "X_test": X_test_i, "y_test": y_test}}

    if HAS_XGB:
        xgb = XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.05,
                             subsample=0.8, colsample_bytree=0.8,
                             scale_pos_weight=scale, eval_metric="logloss",
                             verbosity=0, random_state=SEED, n_jobs=-1)
        xgb.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
        xgb_pred = xgb.predict(X_test)
        xgb_prob = xgb.predict_proba(X_test)[:,1]
        joblib.dump(xgb, os.path.join(MODELS_DIR, "xgb_model_final.joblib"))
        results["xgb"] = {"model": xgb, "pred": xgb_pred, "prob": xgb_prob,
                          "X_test": X_test, "y_test": y_test}

    print(f"    → Modèles sauvegardés dans {MODELS_DIR}/")
    return results

# ---------------------------------------------------------------------------
# 4. Métriques complètes
# ---------------------------------------------------------------------------

def compute_metrics(results):
    print("  [4] Métriques complètes...")
    rows = []
    for name, r in results.items():
        y_true, y_pred, y_prob = r["y_test"], r["pred"], r["prob"]
        cm = confusion_matrix(y_true, y_pred)
        tn, fp, fn, tp = cm.ravel()
        row = {
            "model": name.upper(),
            "Accuracy":          round(accuracy_score(y_true, y_pred), 4),
            "Precision_macro":   round(precision_score(y_true, y_pred, average="macro", zero_division=0), 4),
            "Recall_macro":      round(recall_score(y_true, y_pred, average="macro", zero_division=0), 4),
            "F1_macro":          round(f1_score(y_true, y_pred, average="macro", zero_division=0), 4),
            "Precision_lbl1":    round(precision_score(y_true, y_pred, pos_label=1, zero_division=0), 4),
            "Recall_lbl1":       round(recall_score(y_true, y_pred, pos_label=1, zero_division=0), 4),
            "F1_lbl1":           round(f1_score(y_true, y_pred, pos_label=1, zero_division=0), 4),
            "Precision_lbl0":    round(precision_score(y_true, y_pred, pos_label=0, zero_division=0), 4),
            "Recall_lbl0":       round(recall_score(y_true, y_pred, pos_label=0, zero_division=0), 4),
            "F1_lbl0":           round(f1_score(y_true, y_pred, pos_label=0, zero_division=0), 4),
            "ROC_AUC":           round(roc_auc_score(y_true, y_prob), 4),
            "Avg_Precision":     round(average_precision_score(y_true, y_prob), 4),
            "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp),
        }
        rows.append(row)
        print(f"\n  {name.upper()}:")
        print(classification_report(y_true, y_pred, target_names=["benin","malicious"]))

    df_metrics = pd.DataFrame(rows)
    df_metrics.to_csv(os.path.join(FA_DIR, "metrics_final.csv"), index=False)
    print(f"    → {FA_DIR}/metrics_final.csv")

    # Sauvegarder prédictions
    for name, r in results.items():
        pd.DataFrame({
            "y_true": r["y_test"],
            "y_pred": r["pred"],
            "y_prob_malicious": r["prob"],
        }).to_csv(os.path.join(MODELS_DIR, f"{name}_predictions_test.csv"), index=False)

    return df_metrics

# ---------------------------------------------------------------------------
# 5. Matrices de confusion
# ---------------------------------------------------------------------------

def plot_confusion_matrices(results):
    print("  [5] Matrices de confusion...")
    n = len(results)
    fig, axes = plt.subplots(1, n, figsize=(6*n, 5))
    if n == 1:
        axes = [axes]

    for ax, (name, r) in zip(axes, results.items()):
        cm = confusion_matrix(r["y_test"], r["pred"])
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                    xticklabels=["Bénin","Malveillant"],
                    yticklabels=["Bénin","Malveillant"])
        ax.set_xlabel("Prédit", fontweight="bold")
        ax.set_ylabel("Réel", fontweight="bold")
        f1 = f1_score(r["y_test"], r["pred"], average="macro")
        auc = roc_auc_score(r["y_test"], r["prob"])
        ax.set_title(f"{name.upper()}\nF1-macro={f1:.4f}  AUC={auc:.4f}",
                     fontweight="bold")

        # Sauvegarder CSV
        pd.DataFrame(cm, index=["actual_benin","actual_malic"],
                     columns=["pred_benin","pred_malic"]).to_csv(
            os.path.join(FA_DIR, f"confusion_matrix_{name}.csv"))

    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "confusion_matrices.png")
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    print(f"    → {path}")

# ---------------------------------------------------------------------------
# 6. Courbes ROC
# ---------------------------------------------------------------------------

def plot_roc_curves(results):
    print("  [6] Courbes ROC...")
    fig, ax = plt.subplots(figsize=(7, 6))
    model_colors = {"rf": COLORS["rf"], "xgb": COLORS["xgb"]}

    for name, r in results.items():
        fpr, tpr, _ = roc_curve(r["y_test"], r["prob"])
        auc = roc_auc_score(r["y_test"], r["prob"])
        ax.plot(fpr, tpr, lw=2, color=model_colors.get(name, "purple"),
                label=f"{name.upper()} (AUC = {auc:.4f})")

    ax.plot([0,1],[0,1], "k--", lw=1, label="Aléatoire (AUC=0.50)")
    ax.fill_between([0,1],[0,1],[0,1], alpha=0.05, color="gray")
    ax.set_xlabel("Taux de Faux Positifs (FPR)", fontweight="bold")
    ax.set_ylabel("Taux de Vrais Positifs (TPR)", fontweight="bold")
    ax.set_title("Courbes ROC — RF vs XGBoost", fontweight="bold")
    ax.legend(loc="lower right", fontsize=10)
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(-0.01, 1.01)
    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "roc_curves.png")
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    print(f"    → {path}")

    # Sauvegarder les données ROC
    for name, r in results.items():
        fpr, tpr, thresholds = roc_curve(r["y_test"], r["prob"])
        pd.DataFrame({"fpr": fpr, "tpr": tpr, "threshold": thresholds}).to_csv(
            os.path.join(FA_DIR, f"roc_data_{name}.csv"), index=False)

# ---------------------------------------------------------------------------
# 7. Courbes Precision-Recall
# ---------------------------------------------------------------------------

def plot_pr_curves(results):
    print("  [7] Courbes Precision-Recall...")
    fig, ax = plt.subplots(figsize=(7, 6))
    model_colors = {"rf": COLORS["rf"], "xgb": COLORS["xgb"]}

    for name, r in results.items():
        prec, rec, _ = precision_recall_curve(r["y_test"], r["prob"])
        ap = average_precision_score(r["y_test"], r["prob"])
        ax.plot(rec, prec, lw=2, color=model_colors.get(name, "purple"),
                label=f"{name.upper()} (AP = {ap:.4f})")

    baseline = r["y_test"].mean()
    ax.axhline(baseline, color="gray", linestyle="--", lw=1,
               label=f"Baseline (AP={baseline:.2f})")
    ax.set_xlabel("Rappel (Recall)", fontweight="bold")
    ax.set_ylabel("Précision (Precision)", fontweight="bold")
    ax.set_title("Courbes Precision-Recall — RF vs XGBoost", fontweight="bold")
    ax.legend(loc="lower left", fontsize=10)
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(0, 1.05)
    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "precision_recall_curves.png")
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    print(f"    → {path}")

# ---------------------------------------------------------------------------
# 8. Importance des features
# ---------------------------------------------------------------------------

def plot_feature_importance(results, df_test_eng):
    print("  [8] Importance des features...")
    X_test_rf = results["rf"]["X_test"]
    y_test     = results["rf"]["y_test"]
    rf_model   = results["rf"]["model"]

    # Gini importance
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fi_rf = dict(zip(FINAL_FEATURES, rf_model.feature_importances_))

    # Plot RF gini
    ax = axes[0]
    sorted_fi = sorted(fi_rf.items(), key=lambda x: x[1], reverse=True)
    feats, vals = zip(*sorted_fi)
    bars = ax.barh(feats, vals, color=COLORS["rf"])
    for bar, v in zip(bars, vals):
        ax.text(v+0.002, bar.get_y()+bar.get_height()/2,
                f"{v:.4f}", va="center", fontsize=9)
    ax.set_title("RF — Importance Gini", fontweight="bold")
    ax.set_xlabel("Importance")

    # Permutation importance RF
    pi = permutation_importance(rf_model, X_test_rf, y_test, n_repeats=10,
                                 random_state=SEED, scoring="roc_auc")
    pi_means = dict(zip(FINAL_FEATURES, pi.importances_mean))
    pi_stds  = dict(zip(FINAL_FEATURES, pi.importances_std))

    ax = axes[1]
    sorted_pi = sorted(pi_means.items(), key=lambda x: x[1], reverse=True)
    feats_pi, vals_pi = zip(*sorted_pi)
    stds_pi = [pi_stds[f] for f in feats_pi]
    ax.barh(feats_pi, vals_pi, xerr=stds_pi, color=COLORS["rf"],
            capsize=4, alpha=0.85)
    ax.set_title("RF — Permutation Importance (AUC)", fontweight="bold")
    ax.set_xlabel("Diminution AUC (moyenne ± std)")
    ax.axvline(0, color="black", lw=0.8, linestyle="--")

    plt.suptitle("Importance des 6 features — Random Forest", fontsize=13, fontweight="bold")
    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "feature_importance_rf.png")
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    print(f"    → {path}")

    # XGBoost importance
    if HAS_XGB and "xgb" in results:
        xgb_model = results["xgb"]["model"]
        fi_xgb = dict(zip(FINAL_FEATURES, xgb_model.feature_importances_))
        fig, ax = plt.subplots(figsize=(8, 4))
        sorted_xgb = sorted(fi_xgb.items(), key=lambda x: x[1], reverse=True)
        feats_x, vals_x = zip(*sorted_xgb)
        bars = ax.barh(feats_x, vals_x, color=COLORS["xgb"])
        for bar, v in zip(bars, vals_x):
            ax.text(v+0.002, bar.get_y()+bar.get_height()/2,
                    f"{v:.4f}", va="center", fontsize=9)
        ax.set_title("XGBoost — Importance des features (gain)", fontweight="bold")
        ax.set_xlabel("Importance (gain normalisé)")
        plt.tight_layout()
        path_xgb = os.path.join(PLOTS_DIR, "feature_importance_xgb.png")
        plt.savefig(path_xgb, bbox_inches="tight")
        plt.close()
        print(f"    → {path_xgb}")

    # CSV importance
    rows = []
    for feat in FINAL_FEATURES:
        rows.append({
            "feature": feat,
            "RF_gini": round(fi_rf.get(feat, 0), 5),
            "RF_perm_mean": round(pi_means.get(feat, 0), 5),
            "RF_perm_std":  round(pi_stds.get(feat, 0), 5),
            "XGB_gain": round(fi_xgb.get(feat, 0), 5) if HAS_XGB else "N/A",
        })
    df_fi = pd.DataFrame(rows).sort_values("RF_perm_mean", ascending=False)
    df_fi.to_csv(os.path.join(FA_DIR, "feature_importance_final.csv"), index=False)
    print(f"    → {FA_DIR}/feature_importance_final.csv")
    return df_fi

# ---------------------------------------------------------------------------
# 9. Comparaison sets A/B/C/D (résultats déjà calculés dans feature_analysis.py)
# ---------------------------------------------------------------------------

def plot_sets_comparison():
    print("  [9] Comparaison ensembles A/B/C/D...")
    cmp_path = os.path.join(FA_DIR, "feature_sets_comparison.csv")
    if not os.path.exists(cmp_path):
        print("    Fichier comparison non trouvé — skipping")
        return

    df = pd.read_csv(cmp_path)
    metrics = ["RF_F1_macro","RF_ROC_AUC","XGB_F1_macro","XGB_ROC_AUC"]
    metrics = [m for m in metrics if m in df.columns]

    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(df))
    width = 0.2
    colors_m = [COLORS["rf"], COLORS["rf"], COLORS["xgb"], COLORS["xgb"]]
    hatches  = ["", "///", "", "///"]

    for i, (metric, color, hatch) in enumerate(zip(metrics, colors_m, hatches)):
        vals = pd.to_numeric(df[metric], errors="coerce")
        bars = ax.bar(x + i*width, vals, width, label=metric,
                      color=color, alpha=0.8, hatch=hatch, edgecolor="white")
        for bar, v in zip(bars, vals):
            if not np.isnan(v):
                ax.text(bar.get_x()+bar.get_width()/2, v+0.001,
                        f"{v:.4f}", ha="center", va="bottom", fontsize=7, rotation=45)

    ax.set_xticks(x + width*(len(metrics)-1)/2)
    ax.set_xticklabels(df["set"], fontweight="bold")
    ax.set_ylim(0.95, 1.005)
    ax.set_ylabel("Score")
    ax.set_title("Comparaison des ensembles de features — RF vs XGBoost", fontweight="bold")
    ax.legend(fontsize=9, ncol=2)
    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "feature_sets_comparison.png")
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    print(f"    → {path}")

# ---------------------------------------------------------------------------
# 10. Summary JSON final
# ---------------------------------------------------------------------------

def save_summary(df_metrics, df_fi, df_auroc):
    print("  [10] Résumé JSON...")
    summary = {
        "features_used": FINAL_FEATURES,
        "n_features": len(FINAL_FEATURES),
        "split": {"train": 1367, "val": 293, "test": 292},
        "auroc_univarie": df_auroc.set_index("feature")["auroc_univarie"].to_dict(),
        "metrics": df_metrics.to_dict(orient="records"),
        "feature_importance_rf_perm": df_fi.set_index("feature")["RF_perm_mean"].to_dict(),
    }
    path = os.path.join(FA_DIR, "ml_report_summary.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"    → {path}")

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("\n=== RAPPORT ML — CHARGEMENT ===")
    df_train = load_and_engineer(TRAIN_PATH)
    df_val   = load_and_engineer(VAL_PATH)
    df_test  = load_and_engineer(TEST_PATH)
    df_all   = pd.concat([df_train, df_val, df_test], ignore_index=True)

    print(f"Train={len(df_train)}  Val={len(df_val)}  Test={len(df_test)}")
    print(f"Features : {FINAL_FEATURES}\n")

    # Vérification anti-leakage
    assert not (set(FINAL_FEATURES) & FORBIDDEN), "FEATURE INTERDITE DANS X !"
    print("✅ Validation anti-leakage : OK\n")

    print("=== GÉNÉRATION DES FIGURES ET TABLEAUX ===")
    plot_feature_distributions(df_all)
    df_auroc = compute_auroc_univarie(df_all)
    results  = train_models(df_train, df_val, df_test)
    df_metr  = compute_metrics(results)
    plot_confusion_matrices(results)
    plot_roc_curves(results)
    plot_pr_curves(results)
    df_fi    = plot_feature_importance(results, df_test)
    plot_sets_comparison()
    save_summary(df_metr, df_fi, df_auroc)

    print("\n=== RÉSUMÉ FINAL ===")
    print(df_metr[["model","Accuracy","F1_macro","ROC_AUC",
                   "Precision_lbl1","Recall_lbl1"]].to_string(index=False))

    print(f"\nFichiers générés :")
    print(f"  CSV/JSON : {FA_DIR}/")
    print(f"  Figures  : {PLOTS_DIR}/")


if __name__ == "__main__":
    main()
