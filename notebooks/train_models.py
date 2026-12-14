"""
Pipeline ML — Random Forest + XGBoost
Entraînement sur train.csv, tuning sur val.csv, évaluation finale sur test.csv.

Sorties dans data/models/ :
  rf_model.joblib          — modèle Random Forest
  xgb_model.joblib         — modèle XGBoost
  rf_predictions_test.csv  — y_true, y_pred, y_prob pour RF
  xgb_predictions_test.csv — y_true, y_pred, y_prob pour XGBoost
  metrics_summary.json     — Precision, Recall, F1, ROC-AUC pour les deux modèles
  rf_feature_importance.csv
  xgb_feature_importance.csv
  rf_confusion_matrix.csv
  xgb_confusion_matrix.csv

Méthode :
  - Split stratifié 70/15/15 (seed=42, cf. prepare_splits.py)
  - Features : vt_malicious, vt_suspicious, abuse_score, abuse_reports,
               domain_age_days, recently_created, ports_open_count, country_encoded
  - Imputation médiane pour RF, missing=NaN natif pour XGBoost
  - Évaluation : F1-macro, ROC-AUC, matrice de confusion
  - scale_pos_weight = n_neg/n_pos pour XGBoost
"""

import os, json, sys
import numpy as np
import pandas as pd
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    precision_score, recall_score, f1_score, roc_auc_score,
    confusion_matrix, classification_report
)
from xgboost import XGBClassifier

# ---------------------------------------------------------------------------
# Chemins
# ---------------------------------------------------------------------------
TRAIN_PATH  = "data/datasets/splits/train.csv"
VAL_PATH    = "data/datasets/splits/val.csv"
TEST_PATH   = "data/datasets/splits/test.csv"
MODELS_DIR  = "data/models"
os.makedirs(MODELS_DIR, exist_ok=True)

SEED = 42

# ---------------------------------------------------------------------------
# Séparation explicite des features
# ---------------------------------------------------------------------------

# Colonnes obligatoirement EXCLUES de X
FEATURES_EXCLUES = [
    "source",
    "target_type",
    "target",
    "label",
    "collected_at",
    "malware_family",
    "threat_type",
    "confidence_level",
    "tags",
    "first_seen",
    "vulnerability_count",
    "critical_vulnerability_count",
    "high_vulnerability_count",
    "max_cvss",
    "average_cvss",
    "kev_count",
    "has_known_exploited_vulnerability",
    # Colonnes brutes remplacées par des colonnes calculées
    "ports_open",
    "vulnerabilities",
    "registrar",
    "isp",
]

# Numériques brutes
NUM_FEATURES = [
    "vt_malicious",
    "vt_suspicious",
    "abuse_score",
    "abuse_reports",
    "domain_age_days",
]
# Binaire
BOOL_FEATURES = ["recently_created"]
# Encodée
CAT_FEATURES  = ["country"]
# Calculée depuis ports_open (string pipe-separated)
COMPUTED      = ["ports_open_count"]

ALL_FEATURES = NUM_FEATURES + BOOL_FEATURES + CAT_FEATURES + COMPUTED


# ---------------------------------------------------------------------------
# Validation obligatoire avant tout entraînement
# ---------------------------------------------------------------------------

def validate_features(df_columns: list) -> None:
    """
    Affiche les features utilisées et exclues.
    Arrête le programme si une feature interdite se retrouve dans X.
    """
    print("\n" + "=" * 65)
    print("  VALIDATION DES FEATURES AVANT ENTRAÎNEMENT")
    print("=" * 65)

    # Colonnes totales du dataset
    all_cols = set(df_columns)

    # Features X demandées
    requested_x = set(NUM_FEATURES + BOOL_FEATURES + CAT_FEATURES)
    # ports_open_count est calculée, pas une colonne du CSV
    raw_cols_used = set(["ports_open"])  # colonne source pour ports_open_count

    print("\n  FEATURES UTILISÉES DANS X :")
    for f in ALL_FEATURES:
        origin = "(calculée depuis ports_open)" if f == "ports_open_count" else ""
        print(f"    + {f}  {origin}")

    print("\n  FEATURES EXCLUES :")
    for f in sorted(FEATURES_EXCLUES):
        in_dataset = "✓ présente dans dataset" if f in all_cols else "(absente du dataset)"
        print(f"    - {f}  [{in_dataset}]")

    # Vérification : aucune feature interdite ne doit être dans ALL_FEATURES
    forbidden_in_x = set(ALL_FEATURES) & set(FEATURES_EXCLUES)
    if forbidden_in_x:
        print(f"\n  ❌ ERREUR : features interdites détectées dans X : {forbidden_in_x}")
        sys.exit(1)

    # Vérification : toutes les features numériques/bool/cat sont dans le dataset
    missing_from_dataset = (requested_x - all_cols) - {"country"}
    if missing_from_dataset:
        print(f"\n  ⚠  Features demandées absentes du dataset : {missing_from_dataset}")
        print("     Elles seront remplies avec NaN.")

    # Vérification : ports_open est bien dans le dataset pour le calcul
    if "ports_open" not in all_cols:
        print("\n  ⚠  'ports_open' absente — ports_open_count sera 100% NaN")

    print("\n  ✅ Séparation X / colonnes exclues : CONFORME")
    print("=" * 65 + "\n")


# ---------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------

def parse_ports_open(series: pd.Series) -> pd.Series:
    """Compte le nombre de ports dans la colonne pipe-separated."""
    def count(val):
        if pd.isna(val) or str(val).strip() in ("", "nan"):
            return np.nan
        return len(str(val).split("|"))
    return series.map(count)


def parse_bool(series: pd.Series) -> pd.Series:
    """Convertit True/False/NaN en 1/0/NaN."""
    mapping = {"True": 1.0, "False": 0.0, "true": 1.0, "false": 0.0,
               "1": 1.0, "0": 0.0, "1.0": 1.0, "0.0": 0.0}
    return series.astype(str).map(mapping)


def load_and_preprocess(path: str, country_encoder=None, fit_encoder=False):
    df = pd.read_csv(path, dtype=str, low_memory=False)
    df["label"] = pd.to_numeric(df["label"], errors="coerce")
    df = df.dropna(subset=["label"])
    y = df["label"].astype(int).values

    # Numériques
    for col in NUM_FEATURES:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        else:
            df[col] = np.nan

    # Bool
    for col in BOOL_FEATURES:
        if col in df.columns:
            df[col] = parse_bool(df[col])
        else:
            df[col] = np.nan

    # ports_open → count
    if "ports_open" in df.columns:
        df["ports_open_count"] = parse_ports_open(df["ports_open"])
    else:
        df["ports_open_count"] = np.nan

    # country → label encoding
    if "country" in df.columns:
        df["country"] = df["country"].fillna("UNKNOWN").astype(str).str.strip().str.upper()
    else:
        df["country"] = "UNKNOWN"

    if fit_encoder:
        country_encoder = LabelEncoder()
        country_encoder.fit(df["country"])
    # Encoder avec gestion des valeurs inconnues
    known = set(country_encoder.classes_)
    df["country"] = df["country"].apply(lambda x: x if x in known else "UNKNOWN")
    df["country"] = country_encoder.transform(df["country"]).astype(float)

    X = df[ALL_FEATURES].values.astype(float)
    return X, y, country_encoder


# ---------------------------------------------------------------------------
# Métriques
# ---------------------------------------------------------------------------

def compute_metrics(y_true, y_pred, y_prob, model_name: str) -> dict:
    p  = precision_score(y_true, y_pred, average="macro", zero_division=0)
    r  = recall_score(y_true, y_pred, average="macro", zero_division=0)
    f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    p1 = precision_score(y_true, y_pred, pos_label=1, zero_division=0)
    r1 = recall_score(y_true, y_pred, pos_label=1, zero_division=0)
    f1_1 = f1_score(y_true, y_pred, pos_label=1, zero_division=0)
    auc = roc_auc_score(y_true, y_prob)
    cm  = confusion_matrix(y_true, y_pred)

    print(f"\n{'='*55}")
    print(f"  {model_name}")
    print(f"{'='*55}")
    print(f"  Precision (macro) : {p:.4f}")
    print(f"  Recall    (macro) : {r:.4f}")
    print(f"  F1        (macro) : {f1:.4f}")
    print(f"  ROC-AUC          : {auc:.4f}")
    print(f"  --- label=1 ---")
    print(f"  Precision         : {p1:.4f}")
    print(f"  Recall            : {r1:.4f}")
    print(f"  F1                : {f1_1:.4f}")
    print(f"\n  Matrice de confusion :")
    print(f"    TN={cm[0,0]}  FP={cm[0,1]}")
    print(f"    FN={cm[1,0]}  TP={cm[1,1]}")
    print(f"\n{classification_report(y_true, y_pred, target_names=['benin','malicious'])}")

    return {
        "model": model_name,
        "precision_macro": round(p, 4),
        "recall_macro": round(r, 4),
        "f1_macro": round(f1, 4),
        "roc_auc": round(auc, 4),
        "precision_label1": round(p1, 4),
        "recall_label1": round(r1, 4),
        "f1_label1": round(f1_1, 4),
        "confusion_matrix": cm.tolist(),
    }


def save_predictions(y_true, y_pred, y_prob, path: str):
    pd.DataFrame({
        "y_true": y_true,
        "y_pred": y_pred,
        "y_prob_malicious": y_prob,
    }).to_csv(path, index=False)
    print(f"  Prédictions sauvegardées : {path}")


def save_feature_importance(importances, feature_names, path: str):
    pd.DataFrame({
        "feature": feature_names,
        "importance": importances,
    }).sort_values("importance", ascending=False).to_csv(path, index=False)
    print(f"  Feature importance sauvegardée : {path}")


def save_confusion_matrix(cm, path: str):
    pd.DataFrame(cm, index=["actual_0","actual_1"],
                 columns=["pred_0","pred_1"]).to_csv(path)
    print(f"  Matrice de confusion sauvegardée : {path}")


# ---------------------------------------------------------------------------
# Pipeline principal
# ---------------------------------------------------------------------------

def main():
    print("=== Chargement des données ===")
    X_train, y_train, enc = load_and_preprocess(TRAIN_PATH, fit_encoder=True)
    X_val,   y_val,   _   = load_and_preprocess(VAL_PATH,   country_encoder=enc)
    X_test,  y_test,  _   = load_and_preprocess(TEST_PATH,  country_encoder=enc)

    # --- Validation des features AVANT tout entraînement ---
    _df_cols = pd.read_csv(TRAIN_PATH, dtype=str, nrows=0).columns.tolist()
    validate_features(_df_cols)

    print(f"Train : {X_train.shape}  label=0:{(y_train==0).sum()}  label=1:{(y_train==1).sum()}")
    print(f"Val   : {X_val.shape}    label=0:{(y_val==0).sum()}    label=1:{(y_val==1).sum()}")
    print(f"Test  : {X_test.shape}   label=0:{(y_test==0).sum()}   label=1:{(y_test==1).sum()}")

    scale_pos = (y_train == 0).sum() / max((y_train == 1).sum(), 1)
    print(f"\nscale_pos_weight = {scale_pos:.3f}")

    # -----------------------------------------------------------------------
    # Random Forest (imputation médiane pour les NaN)
    # -----------------------------------------------------------------------
    print("\n=== Random Forest ===")
    imputer = SimpleImputer(strategy="median")
    X_train_rf = imputer.fit_transform(X_train)
    X_val_rf   = imputer.transform(X_val)
    X_test_rf  = imputer.transform(X_test)

    rf = RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        min_samples_leaf=2,
        class_weight="balanced",
        n_jobs=-1,
        random_state=SEED,
    )
    rf.fit(X_train_rf, y_train)

    # Validation
    val_pred_rf = rf.predict(X_val_rf)
    val_prob_rf = rf.predict_proba(X_val_rf)[:, 1]
    print("\n--- Validation ---")
    compute_metrics(y_val, val_pred_rf, val_prob_rf, "Random Forest — Validation")

    # Test final
    test_pred_rf = rf.predict(X_test_rf)
    test_prob_rf = rf.predict_proba(X_test_rf)[:, 1]
    print("\n--- Test final ---")
    rf_metrics = compute_metrics(y_test, test_pred_rf, test_prob_rf, "Random Forest — Test")

    # Sauvegardes
    joblib.dump(rf, os.path.join(MODELS_DIR, "rf_model.joblib"))
    joblib.dump(imputer, os.path.join(MODELS_DIR, "rf_imputer.joblib"))
    print(f"  Modèle sauvegardé : {MODELS_DIR}/rf_model.joblib")
    save_predictions(y_test, test_pred_rf, test_prob_rf,
                     os.path.join(MODELS_DIR, "rf_predictions_test.csv"))
    save_feature_importance(rf.feature_importances_, ALL_FEATURES,
                            os.path.join(MODELS_DIR, "rf_feature_importance.csv"))
    save_confusion_matrix(confusion_matrix(y_test, test_pred_rf),
                          os.path.join(MODELS_DIR, "rf_confusion_matrix.csv"))

    # -----------------------------------------------------------------------
    # XGBoost (NaN natif — pas d'imputation)
    # -----------------------------------------------------------------------
    print("\n=== XGBoost ===")
    xgb = XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos,
        use_label_encoder=False,
        eval_metric="logloss",
        random_state=SEED,
        n_jobs=-1,
        verbosity=0,
    )
    xgb.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        verbose=False,
    )

    # Validation
    val_pred_xgb = xgb.predict(X_val)
    val_prob_xgb = xgb.predict_proba(X_val)[:, 1]
    print("\n--- Validation ---")
    compute_metrics(y_val, val_pred_xgb, val_prob_xgb, "XGBoost — Validation")

    # Test final
    test_pred_xgb = xgb.predict(X_test)
    test_prob_xgb = xgb.predict_proba(X_test)[:, 1]
    print("\n--- Test final ---")
    xgb_metrics = compute_metrics(y_test, test_pred_xgb, test_prob_xgb, "XGBoost — Test")

    # Sauvegardes
    joblib.dump(xgb, os.path.join(MODELS_DIR, "xgb_model.joblib"))
    print(f"  Modèle sauvegardé : {MODELS_DIR}/xgb_model.joblib")
    save_predictions(y_test, test_pred_xgb, test_prob_xgb,
                     os.path.join(MODELS_DIR, "xgb_predictions_test.csv"))
    save_feature_importance(xgb.feature_importances_, ALL_FEATURES,
                            os.path.join(MODELS_DIR, "xgb_feature_importance.csv"))
    save_confusion_matrix(confusion_matrix(y_test, test_pred_xgb),
                          os.path.join(MODELS_DIR, "xgb_confusion_matrix.csv"))

    # -----------------------------------------------------------------------
    # Résumé JSON
    # -----------------------------------------------------------------------
    summary = {"seed": SEED, "features": ALL_FEATURES,
               "n_train": len(y_train), "n_val": len(y_val), "n_test": len(y_test),
               "models": [rf_metrics, xgb_metrics]}
    summary_path = os.path.join(MODELS_DIR, "metrics_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"\n  Résumé métriques : {summary_path}")

    print("\n=== Comparaison finale ===")
    print(f"{'Métrique':<25} {'RandomForest':>14} {'XGBoost':>14}")
    print(f"{'-'*55}")
    for key in ["precision_macro","recall_macro","f1_macro","roc_auc"]:
        print(f"  {key:<23} {rf_metrics[key]:>14.4f} {xgb_metrics[key]:>14.4f}")


if __name__ == "__main__":
    main()
