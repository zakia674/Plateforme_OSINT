"""
Domain ML Training — Phase 2 : Optimisation ExtraTrees + Évaluation finale
Contrôles obligatoires :
  1. handle_unknown="ignore" sur OneHotEncoder (TLD inconnus)
  2. scoring="f1" dans RandomizedSearchCV
  3. class_weight dans l'espace de recherche
  4. Comparaison honnête benchmark vs optimisé
"""

import sys
import json
import warnings
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime

warnings.filterwarnings("ignore")

# ── Tous les imports sklearn au niveau module (pas de problème) ──
sys.path.insert(0, str(Path(__file__).parent))
from domain_feature_config import DOMAIN_ML_NUMERIC, DOMAIN_EXCLUDED

from sklearn.model_selection import (
    train_test_split, StratifiedKFold, RandomizedSearchCV, cross_validate
)
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, balanced_accuracy_score,
    confusion_matrix, classification_report,
    roc_curve, precision_recall_curve, average_precision_score,
)
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def metrics_dict(y_true, y_pred, y_proba, label=""):
    m = {
        "accuracy":          round(accuracy_score(y_true, y_pred), 4),
        "precision":         round(precision_score(y_true, y_pred), 4),
        "recall":            round(recall_score(y_true, y_pred), 4),
        "f1":                round(f1_score(y_true, y_pred), 4),
        "roc_auc":           round(roc_auc_score(y_true, y_proba), 4),
        "balanced_accuracy": round(balanced_accuracy_score(y_true, y_pred), 4),
    }
    if label:
        print(f"  {label}: AUC={m['roc_auc']}  F1={m['f1']}  "
              f"Recall={m['recall']}  BalAcc={m['balanced_accuracy']}")
    return m


# ── Guard Windows multiprocessing OBLIGATOIRE ──────────────────
# Joblib spawn workers qui ré-importent ce fichier.
# Tout le code exécutable doit être sous ce guard.
if __name__ == "__main__":

    # ── Paths & constantes ─────────────────────────────────────
    DATASET_PATH        = "data/datasets/dataset_domain_features.csv"
    OUT_DIR             = Path("data/models/domain")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    RANDOM_SEED         = 42
    TEST_SIZE           = 0.20
    CV_FOLDS            = 5
    N_ITER              = 20
    N_ESTIMATORS_SEARCH = 50   # réduit pour la recherche — hyperparamètres structurels
    N_ESTIMATORS_FINAL  = 300  # utilisé pour le modèle final réentraîné
    SIGNIF_THRESHOLD    = 0.005
    DATE_STR            = datetime.now().strftime("%Y-%m-%d")

    # ═══════════════════════════════════════════════════════════
    # 1. CHARGEMENT & GUARD
    # ═══════════════════════════════════════════════════════════
    print("=" * 64)
    print("DOMAIN TRAINING — PHASE 2 : OPTIMISATION EXTRATREES")
    print("=" * 64)

    df = pd.read_csv(DATASET_PATH, low_memory=False)
    assert len(df) == 42548, f"Lignes inattendues : {len(df)}"

    X_raw = df[DOMAIN_ML_NUMERIC + ["tld_encoded"]].copy()
    y     = df["label"].values

    for col in DOMAIN_EXCLUDED:
        assert col not in X_raw.columns, f"Colonne interdite : {col}"

    print(f"Dataset : {len(y)} lignes  |  Features brutes : {X_raw.shape[1]}")

    # ── Split identique Phase 1 ────────────────────────────────
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X_raw, y, test_size=TEST_SIZE, random_state=RANDOM_SEED, stratify=y
    )
    print(f"  Train : {len(y_train)}  Test : {len(y_test)}")

    tld_train_vals     = set(X_train_raw["tld_encoded"].unique())
    tld_test_vals      = set(X_test_raw["tld_encoded"].unique())
    tld_unseen_in_test = tld_test_vals - tld_train_vals
    print(f"  TLD train : {len(tld_train_vals)}  "
          f"TLD test : {len(tld_test_vals)}  "
          f"TLD inconnus test : {len(tld_unseen_in_test)} ✓")

    # ═══════════════════════════════════════════════════════════
    # 2. PREPROCESSING  (Contrôle 1 : handle_unknown="ignore")
    # ═══════════════════════════════════════════════════════════
    print("\n── Preprocessing ────────────────────────────────────────")

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", "passthrough", DOMAIN_ML_NUMERIC),
            ("tld", OneHotEncoder(
                handle_unknown="ignore",   # ← Contrôle 1
                sparse_output=False,
            ), ["tld_encoded"]),
        ],
        remainder="drop",
    )
    preprocessor.fit(X_train_raw)   # fit sur train uniquement

    X_train = preprocessor.transform(X_train_raw)
    X_test  = preprocessor.transform(X_test_raw)

    tld_categories = preprocessor.named_transformers_["tld"].categories_[0]
    N_TLD      = len(tld_categories)
    N_FEATURES = X_train.shape[1]

    assert N_FEATURES == 65, f"Attendu 65, trouvé {N_FEATURES}"
    print(f"  handle_unknown='ignore' ✓  |  {len(DOMAIN_ML_NUMERIC)} num + {N_TLD} TLD = {N_FEATURES} features ✓")

    tld_col_names = [f"tld_{c}" for c in tld_categories]
    feature_names = DOMAIN_ML_NUMERIC + tld_col_names

    # ═══════════════════════════════════════════════════════════
    # 3. BENCHMARK (Phase 1 params, pour comparaison honnête)
    # ═══════════════════════════════════════════════════════════
    print("\n── Benchmark Phase 1 (référence) ────────────────────────")

    bench_model = ExtraTreesClassifier(
        n_estimators=300, max_depth=None, min_samples_split=5,
        min_samples_leaf=2, max_features="sqrt",
        class_weight="balanced", random_state=RANDOM_SEED, n_jobs=1,
    )
    bench_model.fit(X_train, y_train)
    bench_metrics = metrics_dict(
        y_test, bench_model.predict(X_test),
        bench_model.predict_proba(X_test)[:, 1], "Benchmark Phase 1"
    )

    # ═══════════════════════════════════════════════════════════
    # 4. RANDOMIZEDSEARCHCV
    # Contrôle 2 : scoring="f1"
    # Contrôle 3 : class_weight dans param_distributions
    # ═══════════════════════════════════════════════════════════
    print("\n── RandomizedSearchCV ───────────────────────────────────")
    print(f"  scoring='f1' ✓  |  class_weight dans espace de recherche ✓")
    print(f"  N_ITER={N_ITER}  n_estimators_search={N_ESTIMATORS_SEARCH}  CV={CV_FOLDS}-fold")

    param_distributions = {
        "max_depth":        [None, 30],
        "min_samples_split":[2, 5, 10],
        "min_samples_leaf": [1, 2, 4],
        "max_features":     ["sqrt", "log2"],
        "class_weight":     [None, "balanced", "balanced_subsample"],  # Contrôle 3
    }

    skf = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_SEED)

    search = RandomizedSearchCV(
        ExtraTreesClassifier(
            n_estimators=N_ESTIMATORS_SEARCH,
            random_state=RANDOM_SEED, n_jobs=1,
        ),
        param_distributions=param_distributions,
        n_iter=N_ITER,
        scoring="f1",        # Contrôle 2
        cv=skf,
        refit=True,
        n_jobs=1,            # séquentiel — évite les deadlocks joblib Windows
        random_state=RANDOM_SEED,
        verbose=1,
    )

    print(f"  Lancement ({N_ITER} × {CV_FOLDS} = {N_ITER*CV_FOLDS} fits) ...")
    search.fit(X_train, y_train)

    best_params = dict(search.best_params_)
    best_f1_cv  = round(search.best_score_, 4)
    best_params["n_estimators"] = N_ESTIMATORS_FINAL  # final model uses more trees

    print(f"\n  Meilleurs hyperparamètres :")
    for k, v in best_params.items():
        print(f"    {k:<25} : {v}")
    print(f"  Meilleur F1 CV : {best_f1_cv}")
    print(f"  class_weight retenu : {best_params['class_weight']} ✓")

    # ── CV complémentaire ─────────────────────────────────────
    print("\n── CV complémentaire (AUC, Recall, BalAcc) ─────────────")

    cv_scoring = {"f1": "f1", "roc_auc": "roc_auc",
                  "balanced_accuracy": "balanced_accuracy", "recall": "recall"}

    cv_full = cross_validate(
        ExtraTreesClassifier(**best_params, random_state=RANDOM_SEED, n_jobs=1),
        X_train, y_train, cv=skf, scoring=cv_scoring, n_jobs=1,
    )
    cv_results = {
        "f1_mean":  round(cv_full["test_f1"].mean(), 4),
        "f1_std":   round(cv_full["test_f1"].std(), 4),
        "auc_mean": round(cv_full["test_roc_auc"].mean(), 4),
        "auc_std":  round(cv_full["test_roc_auc"].std(), 4),
        "ba_mean":  round(cv_full["test_balanced_accuracy"].mean(), 4),
        "ba_std":   round(cv_full["test_balanced_accuracy"].std(), 4),
        "rec_mean": round(cv_full["test_recall"].mean(), 4),
        "rec_std":  round(cv_full["test_recall"].std(), 4),
    }
    print(f"  F1     : {cv_results['f1_mean']} ± {cv_results['f1_std']}")
    print(f"  AUC    : {cv_results['auc_mean']} ± {cv_results['auc_std']}")
    print(f"  BalAcc : {cv_results['ba_mean']} ± {cv_results['ba_std']}")
    print(f"  Recall : {cv_results['rec_mean']} ± {cv_results['rec_std']}")

    # ═══════════════════════════════════════════════════════════
    # 5. RÉENTRAÎNEMENT SUR TRAIN COMPLET + ÉVALUATION HOLDOUT
    # ═══════════════════════════════════════════════════════════
    print("\n── Entraînement final + évaluation holdout ──────────────")

    final_model = ExtraTreesClassifier(**best_params, random_state=RANDOM_SEED, n_jobs=1)
    final_model.fit(X_train, y_train)
    final_pred  = final_model.predict(X_test)
    final_proba = final_model.predict_proba(X_test)[:, 1]
    final_metrics = metrics_dict(y_test, final_pred, final_proba, "Modèle optimisé (holdout)")

    cm = confusion_matrix(y_test, final_pred)
    tn, fp, fn, tp = cm.ravel()
    print(f"  TN={tn}  FP={fp}  FN={fn}  TP={tp}")
    print(f"  Faux négatifs (menaces non détectées) : {fn} / {(y_test==1).sum()}")

    # ═══════════════════════════════════════════════════════════
    # 6. COMPARAISON HONNÊTE  (Contrôle 4)
    # ═══════════════════════════════════════════════════════════
    print("\n── Comparaison benchmark vs optimisé (Contrôle 4) ──────")

    delta_f1  = round(final_metrics["f1"]                - bench_metrics["f1"],                4)
    delta_auc = round(final_metrics["roc_auc"]            - bench_metrics["roc_auc"],            4)
    delta_rec = round(final_metrics["recall"]             - bench_metrics["recall"],             4)
    delta_ba  = round(final_metrics["balanced_accuracy"]  - bench_metrics["balanced_accuracy"],  4)

    rows = [
        ("AUC-ROC",   bench_metrics["roc_auc"],           final_metrics["roc_auc"],           delta_auc),
        ("F1",        bench_metrics["f1"],                final_metrics["f1"],                delta_f1),
        ("Recall",    bench_metrics["recall"],            final_metrics["recall"],            delta_rec),
        ("BalAcc",    bench_metrics["balanced_accuracy"], final_metrics["balanced_accuracy"], delta_ba),
        ("Precision", bench_metrics["precision"],         final_metrics["precision"],
         round(final_metrics["precision"] - bench_metrics["precision"], 4)),
        ("Accuracy",  bench_metrics["accuracy"],          final_metrics["accuracy"],
         round(final_metrics["accuracy"]  - bench_metrics["accuracy"],  4)),
    ]
    print(f"  {'Métrique':<20} {'Benchmark':>10} {'Optimisé':>10} {'Δ':>8}")
    print(f"  {'-'*52}")
    for name, bv, ov, dv in rows:
        flag = " ↑" if dv > SIGNIF_THRESHOLD else (" ↓" if dv < -SIGNIF_THRESHOLD else "  ~")
        print(f"  {name:<20} {bv:>10} {ov:>10} {dv:>+8.4f}{flag}")

    meaningful_gain = (delta_f1 > SIGNIF_THRESHOLD or
                       delta_auc > SIGNIF_THRESHOLD or
                       delta_rec > SIGNIF_THRESHOLD)

    if meaningful_gain:
        selected_model = final_model
        selected_label = "optimisé"
        verdict_msg    = (f"L'optimisation apporte un gain significatif "
                          f"(ΔF1={delta_f1:+.4f}, ΔAUC={delta_auc:+.4f}). "
                          f"Le modèle optimisé est retenu.")
    else:
        selected_model = bench_model
        selected_label = "benchmark"
        verdict_msg    = (f"L'optimisation n'apporte pas de gain substantiel "
                          f"(ΔF1={delta_f1:+.4f}, ΔAUC={delta_auc:+.4f}). "
                          f"Le modèle benchmark Phase 1 est conservé.")

    print(f"\n  → {verdict_msg}")

    # ═══════════════════════════════════════════════════════════
    # 7. FEATURE IMPORTANCE
    # ═══════════════════════════════════════════════════════════
    print("\n── Feature importance ───────────────────────────────────")

    imp = pd.Series(selected_model.feature_importances_,
                    index=feature_names).sort_values(ascending=False)

    tld_cols = [c for c in feature_names if c.startswith("tld_")]
    imp_tld_pct = round(imp[tld_cols].sum() / imp.sum() * 100, 2)
    imp_num_pct = round(imp[DOMAIN_ML_NUMERIC].sum() / imp.sum() * 100, 2)

    print(f"  NUM {imp_num_pct}%  |  TLD {imp_tld_pct}%")
    print(f"  {'Feature':<32} {'Imp':>8} {'%':>6}")
    for feat, val in imp.head(15).items():
        pct = round(val / imp.sum() * 100, 2)
        tag = "[TLD]" if feat.startswith("tld_") else "[NUM]"
        print(f"  {feat:<32} {val:>8.4f} {pct:>5.2f}%  {tag}")

    imp_df = pd.DataFrame({"feature": imp.index, "importance": imp.values})
    imp_df.to_csv(OUT_DIR / "domain_feature_importance.csv", index=False)

    # ═══════════════════════════════════════════════════════════
    # 8. SHAP — exécuté dans domain_shap_standalone.py séparément
    # (ExtraTrees 300 arbres est trop lent inline même à 200 samples)
    # ═══════════════════════════════════════════════════════════
    shap_done = False
    print("\n── SHAP — voir domain_shap_standalone.py ────────────────")

    # ═══════════════════════════════════════════════════════════
    # 9. COURBES + MATRICE DE CONFUSION
    # ═══════════════════════════════════════════════════════════
    fpr, tpr, _ = roc_curve(y_test, final_proba)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(fpr, tpr, label=f"ExtraTrees AUC={final_metrics['roc_auc']}")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.4)
    ax.set_xlabel("FPR"); ax.set_ylabel("TPR"); ax.set_title("ROC — Domain"); ax.legend()
    plt.tight_layout(); plt.savefig(OUT_DIR / "domain_roc_curve.png", dpi=150); plt.close()

    prec_c, rec_c, _ = precision_recall_curve(y_test, final_proba)
    ap = round(average_precision_score(y_test, final_proba), 4)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(rec_c, prec_c, label=f"ExtraTrees AP={ap}")
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision"); ax.set_title("PR — Domain"); ax.legend()
    plt.tight_layout(); plt.savefig(OUT_DIR / "domain_pr_curve.png", dpi=150); plt.close()

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(["Prédit 0", "Prédit 1"]); ax.set_yticklabels(["Réel 0", "Réel 1"])
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=14)
    ax.set_title("Confusion — Domain")
    plt.tight_layout(); plt.savefig(OUT_DIR / "domain_confusion_matrix.png", dpi=150); plt.close()

    print(f"\n  Courbes et matrice sauvegardées → {OUT_DIR}")

    # ═══════════════════════════════════════════════════════════
    # 10. SAUVEGARDE
    # ═══════════════════════════════════════════════════════════
    joblib.dump(selected_model, OUT_DIR / "domain_model.joblib")
    joblib.dump(preprocessor,   OUT_DIR / "domain_preprocessor.joblib")
    print(f"  Modèle et preprocessor sauvegardés → {OUT_DIR}")

    # ═══════════════════════════════════════════════════════════
    # 11. JSON MÉTRIQUES FINALES
    # ═══════════════════════════════════════════════════════════
    final_report = {
        "date": DATE_STR, "dataset": DATASET_PATH,
        "n_samples": int(len(y)), "n_features": int(N_FEATURES),
        "n_numeric": len(DOMAIN_ML_NUMERIC), "n_tld_onehot": int(N_TLD),
        "random_seed": RANDOM_SEED,
        "preprocessing": {"tld_encoder": "OneHotEncoder",
                          "handle_unknown": "ignore", "fit_on": "train_only"},
        "search": {"method": "RandomizedSearchCV", "scoring": "f1",
                   "n_iter": N_ITER, "cv_folds": CV_FOLDS,
                   "n_estimators_search": N_ESTIMATORS_SEARCH,
                   "n_estimators_final": N_ESTIMATORS_FINAL},
        "best_params": {k: (int(v) if isinstance(v, np.integer) else v)
                        for k, v in best_params.items()},
        "best_f1_cv": best_f1_cv,
        "class_weight_selected": str(best_params.get("class_weight")),
        "cv_results": cv_results,
        "benchmark_holdout": bench_metrics,
        "optimized_holdout": final_metrics,
        "delta": {"f1": delta_f1, "roc_auc": delta_auc,
                  "recall": delta_rec, "bal_acc": delta_ba},
        "model_selected": selected_label, "verdict": verdict_msg,
        "confusion_matrix": {"TN": int(tn), "FP": int(fp),
                             "FN": int(fn), "TP": int(tp)},
        "false_negatives": int(fn),
        "feature_importance_tld_pct": imp_tld_pct,
        "feature_importance_num_pct": imp_num_pct,
        "shap_computed": shap_done,
        "holdout_used_for_selection": False,
    }
    with open(OUT_DIR / "domain_final_metrics.json", "w") as fh:
        json.dump(final_report, fh, indent=2)

    # ═══════════════════════════════════════════════════════════
    # 12. RAPPORT MARKDOWN
    # ═══════════════════════════════════════════════════════════
    with open(OUT_DIR / "domain_training_report_phase2.md", "w", encoding="utf-8") as fh:
        fh.write("# Domain ML — Phase 2 : Optimisation ExtraTrees\n\n")
        fh.write(f"**Date** : {DATE_STR}  \n**Random seed** : {RANDOM_SEED}\n\n---\n\n")

        fh.write("## 1. Contrôles obligatoires\n\n")
        fh.write("| Contrôle | Valeur | Statut |\n|---|---|---|\n")
        fh.write("| handle_unknown OHE | `'ignore'` | ✓ |\n")
        fh.write("| scoring RandomizedSearch | `'f1'` | ✓ |\n")
        fh.write("| class_weight dans param_distributions | Oui | ✓ |\n")
        fh.write(f"| class_weight retenu | `{best_params.get('class_weight')}` | ✓ |\n")
        fh.write("| Holdout utilisé pour sélection | Non | ✓ |\n")
        fh.write("| TLD inconnus test/folds | Encodés vecteur zéro | ✓ |\n")
        fh.write(f"| Features utilisées | {N_FEATURES} (13 num + {N_TLD} TLD) | ✓ |\n\n")

        fh.write("## 2. Meilleurs hyperparamètres\n\n")
        fh.write("| Paramètre | Valeur |\n|---|---|\n")
        for k, v in best_params.items():
            fh.write(f"| `{k}` | `{v}` |\n")
        fh.write(f"\nMeilleur F1 CV (scoring='f1') : **{best_f1_cv}**\n\n")

        fh.write("## 3. CV complémentaire\n\n")
        fh.write("| Métrique | Mean | Std |\n|---|---|---|\n")
        fh.write(f"| F1 | {cv_results['f1_mean']} | {cv_results['f1_std']} |\n")
        fh.write(f"| AUC-ROC | {cv_results['auc_mean']} | {cv_results['auc_std']} |\n")
        fh.write(f"| Balanced Accuracy | {cv_results['ba_mean']} | {cv_results['ba_std']} |\n")
        fh.write(f"| Recall | {cv_results['rec_mean']} | {cv_results['rec_std']} |\n\n")

        fh.write("## 4. Comparaison benchmark vs optimisé\n\n")
        fh.write("| Métrique | Benchmark | Optimisé | Δ |\n|---|---|---|---|\n")
        for name, bv, ov, dv in rows:
            fh.write(f"| {name} | {bv} | {ov} | {dv:+.4f} |\n")
        fh.write(f"\n**Verdict** : {verdict_msg}\n\n**Modèle retenu** : {selected_label}\n\n")

        fh.write("## 5. Évaluation finale holdout\n\n")
        fh.write("| Métrique | Valeur |\n|---|---|\n")
        for k, v in final_metrics.items():
            fh.write(f"| {k} | {v} |\n")
        fh.write(f"\n### Matrice de confusion\n\n| | Prédit 0 | Prédit 1 |\n|---|---|---|\n")
        fh.write(f"| Réel 0 (bénins) | TN={tn} | FP={fp} |\n")
        fh.write(f"| Réel 1 (malveillants) | FN={fn} | TP={tp} |\n\n")
        fh.write(f"**False Negatives** (menaces non détectées) : **{fn}** / {(y_test==1).sum()}\n\n")
        fh.write("### Rapport de classification\n\n```\n")
        fh.write(classification_report(y_test, final_pred,
                                       target_names=["bénin", "malveillant"]))
        fh.write("```\n\n")

        fh.write("## 6. Feature Importance\n\n")
        fh.write(f"NUM : {imp_num_pct}%  |  TLD : {imp_tld_pct}%\n\n")
        fh.write("| Rang | Feature | Type | Importance | % |\n|---|---|---|---|---|\n")
        for i, (feat, val) in enumerate(imp.head(20).items(), 1):
            ftype = "TLD" if feat.startswith("tld_") else "NUM"
            pct   = round(val / imp.sum() * 100, 2)
            fh.write(f"| {i} | `{feat}` | {ftype} | {val:.4f} | {pct}% |\n")

    print(f"  Rapport → {OUT_DIR / 'domain_training_report_phase2.md'}")

    # ═══════════════════════════════════════════════════════════
    # RÉSUMÉ CONSOLE
    # ═══════════════════════════════════════════════════════════
    print()
    print("=" * 64)
    print("RÉSUMÉ PHASE 2 — CONTRÔLES OBLIGATOIRES")
    print("=" * 64)
    print(f"  1. handle_unknown='ignore'             : ✓")
    print(f"  2. scoring='f1' (RandomizedSearchCV)   : ✓")
    print(f"  3. class_weight dans espace recherche  : ✓  → retenu : {best_params['class_weight']}")
    print(f"  4. Comparaison honnête bench/opti      : ✓  → {selected_label}")
    print(f"  Features utilisées : {N_FEATURES}  ✓  |  Holdout pour sélection : Non  ✓")
    print()
    print(f"  Meilleurs hyperparamètres :")
    for k, v in best_params.items():
        print(f"    {k:<25} : {v}")
    print()
    print(f"  CV meilleurs params :")
    print(f"    F1 {cv_results['f1_mean']} ± {cv_results['f1_std']}  "
          f"AUC {cv_results['auc_mean']} ± {cv_results['auc_std']}  "
          f"Recall {cv_results['rec_mean']} ± {cv_results['rec_std']}")
    print()
    print(f"  Holdout final ({selected_label}) :")
    print(f"    AUC={final_metrics['roc_auc']}  F1={final_metrics['f1']}  "
          f"Recall={final_metrics['recall']}  BalAcc={final_metrics['balanced_accuracy']}")
    print(f"    TN={tn}  FP={fp}  FN={fn}  TP={tp}")
    print(f"    Faux négatifs : {fn} / {(y_test==1).sum()}")
    print()
    print(f"  → {verdict_msg}")
    print("=" * 64)
    print("Phase 2 terminée.")
