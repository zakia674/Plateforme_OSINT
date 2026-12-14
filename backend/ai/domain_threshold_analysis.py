"""
Analyse de seuil — Modèle Domain
Protocole strict :
  1. cross_val_predict OOF sur train uniquement (une seule passe)
  2. Test des seuils sur probabilités OOF
  3. Sélection du seuil
  4. Évaluation finale holdout UNE SEULE FOIS
  Le holdout ne participe jamais à la sélection du seuil.
"""

import sys
import json
import warnings
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime

warnings.filterwarnings("ignore")

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).parent))
    from domain_feature_config import DOMAIN_ML_NUMERIC, DOMAIN_EXCLUDED

    from sklearn.model_selection import (
        train_test_split, StratifiedKFold, cross_val_predict
    )
    from sklearn.ensemble import ExtraTreesClassifier
    from sklearn.metrics import (
        precision_score, recall_score, f1_score,
        balanced_accuracy_score, confusion_matrix,
        roc_auc_score, classification_report,
    )
    import joblib
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    DATASET_PATH = "data/datasets/dataset_domain_features.csv"
    OUT_DIR      = Path("data/models/domain")
    RANDOM_SEED  = 42
    TEST_SIZE    = 0.20
    DATE_STR     = datetime.now().strftime("%Y-%m-%d")

    THRESHOLDS   = [0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60]

    # Hyperparamètres Phase 2 validés
    BEST_PARAMS = dict(
        n_estimators=300,
        max_depth=None,
        min_samples_split=5,
        min_samples_leaf=2,
        max_features="sqrt",
        class_weight=None,
        random_state=RANDOM_SEED,
        n_jobs=1,
    )

    # ═══════════════════════════════════════════════════════════
    # 1. CHARGEMENT + PREPROCESSING
    # ═══════════════════════════════════════════════════════════
    print("=" * 64)
    print("DOMAIN — ANALYSE DE SEUIL (OOF sur train)")
    print("=" * 64)

    preprocessor = joblib.load(OUT_DIR / "domain_preprocessor.joblib")

    df    = pd.read_csv(DATASET_PATH, low_memory=False)
    X_raw = df[DOMAIN_ML_NUMERIC + ["tld_encoded"]].copy()
    y     = df["label"].values

    # Guard colonnes interdites
    for col in DOMAIN_EXCLUDED:
        assert col not in X_raw.columns, f"Colonne interdite : {col}"

    # Split identique Phase 2
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X_raw, y, test_size=TEST_SIZE, random_state=RANDOM_SEED, stratify=y
    )

    X_train = preprocessor.transform(X_train_raw)
    X_test  = preprocessor.transform(X_test_raw)

    # Reconstruction noms features pour affichage
    tld_cats      = preprocessor.named_transformers_["tld"].categories_[0]
    feature_names = DOMAIN_ML_NUMERIC + [f"tld_{c}" for c in tld_cats]
    N_FEATURES    = X_train.shape[1]

    assert N_FEATURES == 65, f"Attendu 65 features, trouvé {N_FEATURES}"

    print(f"Train : {len(y_train)} lignes  |  Test (holdout) : {len(y_test)} lignes")
    print(f"Features : {N_FEATURES}  |  Preprocessor : handle_unknown=ignore  ✓")
    print(f"\nLe holdout reste verrouillé jusqu'à l'évaluation finale.")

    # ═══════════════════════════════════════════════════════════
    # 2. PRÉDICTIONS OOF — UNE SEULE PASSE
    # cross_val_predict retourne la proba pour chaque ligne
    # prédite par un modèle qui ne l'a pas vue en train.
    # ═══════════════════════════════════════════════════════════
    print("\n── Génération des probabilités OOF ──────────────────────")
    print("  cross_val_predict(..., method='predict_proba', cv=StratifiedKFold(5))")

    skf   = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    model = ExtraTreesClassifier(**BEST_PARAMS)

    oof_proba = cross_val_predict(
        model, X_train, y_train,
        cv=skf,
        method="predict_proba",
        n_jobs=1,
    )[:, 1]  # probabilité classe 1 (malveillant)

    print(f"  OOF probas générées : {len(oof_proba)} lignes  ✓")
    print(f"  Proba min={oof_proba.min():.4f}  max={oof_proba.max():.4f}  "
          f"mean={oof_proba.mean():.4f}  median={np.median(oof_proba):.4f}")

    # ═══════════════════════════════════════════════════════════
    # 3. TEST DES SEUILS SUR OOF
    # ═══════════════════════════════════════════════════════════
    print("\n── Analyse des seuils (OOF) ─────────────────────────────")
    print(f"\n  {'Seuil':>6} {'Prec':>7} {'Recall':>7} {'F1':>7} "
          f"{'BalAcc':>8} {'TP':>6} {'TN':>6} {'FP':>6} {'FN':>6}")
    print(f"  {'-'*68}")

    threshold_rows = []
    for thr in THRESHOLDS:
        preds = (oof_proba >= thr).astype(int)
        cm    = confusion_matrix(y_train, preds)
        tn, fp, fn, tp = cm.ravel()
        row = {
            "threshold":         thr,
            "precision":         round(precision_score(y_train, preds, zero_division=0), 4),
            "recall":            round(recall_score(y_train, preds), 4),
            "f1":                round(f1_score(y_train, preds), 4),
            "balanced_accuracy": round(balanced_accuracy_score(y_train, preds), 4),
            "TP": int(tp), "TN": int(tn), "FP": int(fp), "FN": int(fn),
        }
        threshold_rows.append(row)
        print(f"  {thr:>6.2f} {row['precision']:>7.4f} {row['recall']:>7.4f} "
              f"{row['f1']:>7.4f} {row['balanced_accuracy']:>8.4f} "
              f"{tp:>6} {tn:>6} {fp:>6} {fn:>6}")

    thr_df = pd.DataFrame(threshold_rows)
    thr_df.to_csv(OUT_DIR / "domain_threshold_analysis.csv", index=False)

    # ═══════════════════════════════════════════════════════════
    # 4. ANALYSE DU COMPROMIS
    # ═══════════════════════════════════════════════════════════
    print("\n── Analyse du compromis Recall / Precision / FN ─────────")

    # Calculer les deltas entre seuils consécutifs
    print(f"\n  {'Seuil':>6} {'dRecall':>9} {'dPrec':>9} {'dF1':>7} {'dFN':>7}  Commentaire")
    print(f"  {'-'*75}")

    for i in range(1, len(threshold_rows)):
        prev = threshold_rows[i]
        curr = threshold_rows[i - 1]  # seuil plus bas = plus de recall
        d_rec  = round(curr["recall"]    - prev["recall"],    4)
        d_prec = round(curr["precision"] - prev["precision"], 4)
        d_f1   = round(curr["f1"]        - prev["f1"],        4)
        d_fn   = prev["FN"] - curr["FN"]

        # Heuristique : gain de recall par unité de perte de precision
        ratio = abs(d_rec / d_prec) if d_prec != 0 else float("inf")
        if d_rec > 0.015 and ratio > 1.5:
            comment = "gain recall significatif"
        elif d_rec > 0 and ratio < 0.5:
            comment = "perte precision >> gain recall"
        elif d_fn > 50 and abs(d_prec) < 0.01:
            comment = "reduction FN sans cout"
        else:
            comment = ""

        print(f"  {curr['threshold']:>6.2f} {d_rec:>+9.4f} {d_prec:>+9.4f} "
              f"{d_f1:>+7.4f} {d_fn:>+7}  {comment}")

    # ═══════════════════════════════════════════════════════════
    # 5. SÉLECTION DU SEUIL
    # Règle : maximiser le F1 OOF, arbitrage manuel si gain Recall
    # significatif sans perte excessive de Precision.
    # ═══════════════════════════════════════════════════════════
    print("\n── Sélection du seuil ───────────────────────────────────")

    # Seuil F1-optimal sur OOF
    best_f1_row  = max(threshold_rows, key=lambda r: r["f1"])
    f1_opt_thr   = best_f1_row["threshold"]

    # Chercher si un seuil légèrement inférieur donne +recall sans trop perdre
    # Critère : gain recall >= 0.010 ET perte precision <= 0.020 ET perte F1 <= 0.005
    candidate_thr = f1_opt_thr
    for row in threshold_rows:
        if row["threshold"] < f1_opt_thr:
            d_rec  = row["recall"]    - best_f1_row["recall"]
            d_prec = row["precision"] - best_f1_row["precision"]
            d_f1   = row["f1"]        - best_f1_row["f1"]
            if d_rec >= 0.010 and d_prec >= -0.020 and d_f1 >= -0.005:
                candidate_thr = row["threshold"]
                break   # prendre le premier seuil plus bas qui passe le filtre

    selected_row = next(r for r in threshold_rows if r["threshold"] == candidate_thr)

    if candidate_thr == f1_opt_thr:
        selection_reason = (
            f"Seuil F1-optimal sur OOF ({f1_opt_thr}). "
            f"Aucun seuil inférieur ne satisfait le critère "
            f"(gain recall >= 0.010 ET perte precision <= 0.020 ET perte F1 <= 0.005)."
        )
    else:
        d_rec  = selected_row["recall"]    - best_f1_row["recall"]
        d_prec = selected_row["precision"] - best_f1_row["precision"]
        d_f1   = selected_row["f1"]        - best_f1_row["f1"]
        selection_reason = (
            f"Seuil {candidate_thr} retenu à la place du F1-optimal ({f1_opt_thr}) "
            f"car il apporte +{d_rec:.4f} recall ({selected_row['FN']} vs "
            f"{best_f1_row['FN']} FN) avec une perte de precision "
            f"acceptable ({d_prec:+.4f}) et perte F1 limitée ({d_f1:+.4f})."
        )

    FINAL_THRESHOLD = candidate_thr

    print(f"\n  Seuil F1-optimal OOF   : {f1_opt_thr}  "
          f"(F1={best_f1_row['f1']}, Recall={best_f1_row['recall']}, "
          f"FN={best_f1_row['FN']})")
    print(f"  Seuil retenu           : {FINAL_THRESHOLD}")
    print(f"  Raison                 : {selection_reason}")
    print(f"\n  → SEUIL VERROUILLÉ : {FINAL_THRESHOLD}")
    print(f"    Aucune modification autorisée après évaluation holdout.")

    # ═══════════════════════════════════════════════════════════
    # 6. ÉVALUATION FINALE HOLDOUT — UNE SEULE FOIS
    # ═══════════════════════════════════════════════════════════
    print("\n" + "=" * 64)
    print(f"ÉVALUATION FINALE HOLDOUT  (seuil={FINAL_THRESHOLD})")
    print("=" * 64)
    print("  Le holdout n'a participé à aucune sélection précédente.")

    # Réentraîner le modèle final sur le train complet
    final_model = ExtraTreesClassifier(**BEST_PARAMS)
    final_model.fit(X_train, y_train)

    holdout_proba = final_model.predict_proba(X_test)[:, 1]
    holdout_pred  = (holdout_proba >= FINAL_THRESHOLD).astype(int)

    cm_h   = confusion_matrix(y_test, holdout_pred)
    tn_h, fp_h, fn_h, tp_h = cm_h.ravel()

    holdout_metrics = {
        "threshold":         FINAL_THRESHOLD,
        "precision":         round(precision_score(y_test, holdout_pred, zero_division=0), 4),
        "recall":            round(recall_score(y_test, holdout_pred), 4),
        "f1":                round(f1_score(y_test, holdout_pred), 4),
        "roc_auc":           round(roc_auc_score(y_test, holdout_proba), 4),
        "balanced_accuracy": round(balanced_accuracy_score(y_test, holdout_pred), 4),
        "TP": int(tp_h), "TN": int(tn_h), "FP": int(fp_h), "FN": int(fn_h),
    }

    print(f"\n  Precision : {holdout_metrics['precision']}")
    print(f"  Recall    : {holdout_metrics['recall']}")
    print(f"  F1        : {holdout_metrics['f1']}")
    print(f"  AUC-ROC   : {holdout_metrics['roc_auc']}")
    print(f"  BalAcc    : {holdout_metrics['balanced_accuracy']}")
    print(f"\n  TN={tn_h}  FP={fp_h}")
    print(f"  FN={fn_h}  TP={tp_h}")
    print(f"  Faux négatifs (menaces non détectées) : {fn_h} / {(y_test==1).sum()}")
    print(f"  Faux positifs (alertes incorrectes)   : {fp_h} / {(y_test==0).sum()}")

    print("\n  Rapport de classification :")
    print(classification_report(y_test, holdout_pred,
                                target_names=["bénin", "malveillant"]))

    # ═══════════════════════════════════════════════════════════
    # 7. COMPARAISON seuil 0.5 vs seuil retenu sur holdout
    # ═══════════════════════════════════════════════════════════
    pred_05  = (holdout_proba >= 0.50).astype(int)
    cm_05    = confusion_matrix(y_test, pred_05)
    tn5, fp5, fn5, tp5 = cm_05.ravel()

    print("\n── Comparaison seuil 0.50 vs seuil retenu (holdout) ────")
    print(f"  {'Métrique':<22} {'Seuil 0.50':>12} {'Seuil '+str(FINAL_THRESHOLD):>12} {'Δ':>8}")
    print(f"  {'-'*58}")
    rows_cmp = [
        ("Precision",   round(precision_score(y_test, pred_05, zero_division=0), 4), holdout_metrics["precision"]),
        ("Recall",      round(recall_score(y_test, pred_05), 4),                     holdout_metrics["recall"]),
        ("F1",          round(f1_score(y_test, pred_05), 4),                         holdout_metrics["f1"]),
        ("BalAcc",      round(balanced_accuracy_score(y_test, pred_05), 4),          holdout_metrics["balanced_accuracy"]),
        ("FN",          int(fn5),                                                    int(fn_h)),
        ("FP",          int(fp5),                                                    int(fp_h)),
    ]
    for name, v05, vopt in rows_cmp:
        delta = vopt - v05
        print(f"  {name:<22} {v05:>12} {vopt:>12} {delta:>+8.4f}")

    # ═══════════════════════════════════════════════════════════
    # 8. COURBE THRESHOLD vs MÉTRIQUES (OOF)
    # ═══════════════════════════════════════════════════════════
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    ax = axes[0]
    ax.plot([r["threshold"] for r in threshold_rows],
            [r["recall"]    for r in threshold_rows], "o-", label="Recall")
    ax.plot([r["threshold"] for r in threshold_rows],
            [r["precision"] for r in threshold_rows], "s-", label="Precision")
    ax.plot([r["threshold"] for r in threshold_rows],
            [r["f1"]        for r in threshold_rows], "^-", label="F1")
    ax.axvline(FINAL_THRESHOLD, color="red", linestyle="--",
               label=f"Seuil retenu={FINAL_THRESHOLD}")
    ax.set_xlabel("Seuil"); ax.set_ylabel("Score")
    ax.set_title("Recall / Precision / F1 vs Seuil (OOF)"); ax.legend(); ax.grid(True)

    ax = axes[1]
    ax.plot([r["threshold"] for r in threshold_rows],
            [r["FN"] for r in threshold_rows], "o-r", label="FN (menaces ratées)")
    ax.plot([r["threshold"] for r in threshold_rows],
            [r["FP"] for r in threshold_rows], "s-b", label="FP (fausses alertes)")
    ax.axvline(FINAL_THRESHOLD, color="green", linestyle="--",
               label=f"Seuil retenu={FINAL_THRESHOLD}")
    ax.set_xlabel("Seuil"); ax.set_ylabel("Nombre")
    ax.set_title("FN / FP vs Seuil (OOF)"); ax.legend(); ax.grid(True)

    plt.tight_layout()
    plt.savefig(OUT_DIR / "domain_threshold_curve.png", dpi=150)
    plt.close()
    print(f"\n  Courbe → {OUT_DIR / 'domain_threshold_curve.png'}")

    # ═══════════════════════════════════════════════════════════
    # 9. SAUVEGARDE JSON
    # ═══════════════════════════════════════════════════════════
    output = {
        "date":              DATE_STR,
        "dataset":           DATASET_PATH,
        "n_train":           int(len(y_train)),
        "n_test":            int(len(y_test)),
        "n_features":        N_FEATURES,
        "oof_method":        "cross_val_predict(predict_proba, StratifiedKFold(5))",
        "thresholds_tested": THRESHOLDS,
        "oof_results":       threshold_rows,
        "f1_optimal_threshold": f1_opt_thr,
        "selected_threshold":   FINAL_THRESHOLD,
        "selection_reason":     selection_reason,
        "holdout_metrics":      holdout_metrics,
        "holdout_at_050": {
            "precision": round(precision_score(y_test, pred_05, zero_division=0), 4),
            "recall":    round(recall_score(y_test, pred_05), 4),
            "f1":        round(f1_score(y_test, pred_05), 4),
            "FN":        int(fn5), "FP": int(fp5),
            "TP":        int(tp5), "TN": int(tn5),
        },
        "holdout_used_for_threshold_selection": False,
    }
    with open(OUT_DIR / "domain_threshold_results.json", "w") as fh:
        json.dump(output, fh, indent=2)

    # ═══════════════════════════════════════════════════════════
    # 10. RAPPORT MARKDOWN
    # ═══════════════════════════════════════════════════════════
    with open(OUT_DIR / "domain_threshold_report.md", "w", encoding="utf-8") as fh:
        fh.write("# Domain Model — Analyse de Seuil\n\n")
        fh.write(f"**Date** : {DATE_STR}  \n")
        fh.write(f"**Méthode OOF** : `cross_val_predict(predict_proba, StratifiedKFold(5, shuffle=True, random_state=42))`  \n")
        fh.write(f"**Train** : {len(y_train)} lignes  |  **Holdout** : {len(y_test)} lignes  \n\n---\n\n")

        fh.write("## 1. Résultats OOF par seuil\n\n")
        fh.write("| Seuil | Precision | Recall | F1 | BalAcc | TP | TN | FP | FN |\n")
        fh.write("|---|---|---|---|---|---|---|---|---|\n")
        for r in threshold_rows:
            marker = " ←" if r["threshold"] == FINAL_THRESHOLD else ""
            fh.write(f"| {r['threshold']}{marker} | {r['precision']} | {r['recall']} "
                     f"| {r['f1']} | {r['balanced_accuracy']} "
                     f"| {r['TP']} | {r['TN']} | {r['FP']} | {r['FN']} |\n")

        fh.write(f"\n## 2. Seuil sélectionné\n\n")
        fh.write(f"**Seuil F1-optimal OOF** : `{f1_opt_thr}`  \n")
        fh.write(f"**Seuil retenu** : `{FINAL_THRESHOLD}`  \n\n")
        fh.write(f"**Raison** : {selection_reason}\n\n")
        fh.write(f"**Holdout utilisé pour la sélection** : Non ✓\n\n")

        fh.write("## 3. Évaluation finale holdout\n\n")
        fh.write(f"| Métrique | Valeur |\n|---|---|\n")
        for k, v in holdout_metrics.items():
            fh.write(f"| {k} | {v} |\n")
        fh.write(f"\n### Matrice de confusion\n\n")
        fh.write(f"| | Prédit 0 | Prédit 1 |\n|---|---|---|\n")
        fh.write(f"| Réel 0 (bénins) | TN={tn_h} | FP={fp_h} |\n")
        fh.write(f"| Réel 1 (malveillants) | FN={fn_h} | TP={tp_h} |\n\n")
        fh.write(f"Faux négatifs (menaces non détectées) : **{fn_h}** / {(y_test==1).sum()}\n\n")

        fh.write("## 4. Comparaison seuil 0.50 vs seuil retenu (holdout)\n\n")
        fh.write(f"| Métrique | Seuil 0.50 | Seuil {FINAL_THRESHOLD} | Δ |\n|---|---|---|---|\n")
        for name, v05, vopt in rows_cmp:
            fh.write(f"| {name} | {v05} | {vopt} | {vopt-v05:+.4f} |\n")

    # ═══════════════════════════════════════════════════════════
    # RÉSUMÉ CONSOLE
    # ═══════════════════════════════════════════════════════════
    print()
    print("=" * 64)
    print("RÉSUMÉ FINAL")
    print("=" * 64)
    print(f"  OOF method : cross_val_predict(predict_proba, StratifiedKFold(5))  ✓")
    print(f"  Holdout utilisé pour sélection seuil : Non  ✓")
    print(f"  Seuil F1-optimal OOF   : {f1_opt_thr}")
    print(f"  Seuil retenu (verrouillé) : {FINAL_THRESHOLD}")
    print(f"  Raison : {selection_reason}")
    print()
    print(f"  Holdout final (seuil={FINAL_THRESHOLD}) :")
    print(f"    Precision : {holdout_metrics['precision']}")
    print(f"    Recall    : {holdout_metrics['recall']}")
    print(f"    F1        : {holdout_metrics['f1']}")
    print(f"    AUC-ROC   : {holdout_metrics['roc_auc']}")
    print(f"    BalAcc    : {holdout_metrics['balanced_accuracy']}")
    print(f"    TN={tn_h}  FP={fp_h}  FN={fn_h}  TP={tp_h}")
    print(f"    FN (menaces ratées)  : {fn_h} / {(y_test==1).sum()}")
    print(f"    FP (fausses alertes) : {fp_h} / {(y_test==0).sum()}")
    print()
    print(f"  Fichiers → {OUT_DIR}")
    print("=" * 64)
    print("Analyse de seuil terminée.")
