"""
SHAP standalone pour le modèle Domain final.
Charge domain_model.joblib + domain_preprocessor.joblib déjà entraînés.
100 samples — rapide, reproductible.
"""

import sys
import warnings
import numpy as np
import pandas as pd
from pathlib import Path

warnings.filterwarnings("ignore")

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).parent))
    from domain_feature_config import DOMAIN_ML_NUMERIC

    import joblib
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    DATASET_PATH = "data/datasets/dataset_domain_features.csv"
    OUT_DIR      = Path("data/models/domain")
    RANDOM_SEED  = 42
    N_SHAP       = 100

    # ── Chargement modèle + preprocessor ──────────────────────
    model        = joblib.load(OUT_DIR / "domain_model.joblib")
    preprocessor = joblib.load(OUT_DIR / "domain_preprocessor.joblib")
    print(f"Modèle chargé : {model.__class__.__name__}")

    # ── Reconstruction des noms de colonnes ────────────────────
    tld_categories = preprocessor.named_transformers_["tld"].categories_[0]
    tld_col_names  = [f"tld_{c}" for c in tld_categories]
    feature_names  = DOMAIN_ML_NUMERIC + tld_col_names
    print(f"Features : {len(feature_names)} ({len(DOMAIN_ML_NUMERIC)} num + {len(tld_col_names)} TLD)")

    # ── Données train ──────────────────────────────────────────
    from sklearn.model_selection import train_test_split
    df   = pd.read_csv(DATASET_PATH, low_memory=False)
    X_raw = df[DOMAIN_ML_NUMERIC + ["tld_encoded"]].copy()
    y    = df["label"].values

    X_train_raw, _, y_train, _ = train_test_split(
        X_raw, y, test_size=0.20, random_state=RANDOM_SEED, stratify=y
    )
    X_train = preprocessor.transform(X_train_raw)

    # ── SHAP ───────────────────────────────────────────────────
    try:
        import shap
        print(f"\nCalcul SHAP sur {N_SHAP} samples ...")
        rng       = np.random.RandomState(RANDOM_SEED)
        idx       = rng.choice(len(X_train), N_SHAP, replace=False)
        X_shap    = X_train[idx]

        explainer = shap.TreeExplainer(model)
        sv        = explainer.shap_values(X_shap)
        if isinstance(sv, list):
            sv = sv[1]

        shap_imp = pd.Series(
            np.abs(sv).mean(axis=0), index=feature_names
        ).sort_values(ascending=False)

        print("\nTop 15 SHAP :")
        print(f"  {'Feature':<32} {'SHAP mean|abs|':>14}")
        for feat, val in shap_imp.head(15).items():
            tag = "[TLD]" if feat.startswith("tld_") else "[NUM]"
            print(f"  {feat:<32} {val:>14.4f}  {tag}")

        # Summary plot
        shap.summary_plot(sv, X_shap, feature_names=feature_names,
                          max_display=20, show=False)
        plt.tight_layout()
        plt.savefig(OUT_DIR / "domain_shap_summary.png", dpi=150)
        plt.close()
        print(f"\nPlot → {OUT_DIR / 'domain_shap_summary.png'}")

        # Sauvegarder les importances SHAP
        shap_imp.reset_index().rename(
            columns={"index": "feature", 0: "shap_mean_abs"}
        ).to_csv(OUT_DIR / "domain_shap_importance.csv", index=False)
        print(f"CSV  → {OUT_DIR / 'domain_shap_importance.csv'}")

    except ImportError:
        print("shap non installé. Installer avec : pip install shap")
    except Exception as e:
        print(f"Erreur SHAP : {e}")
