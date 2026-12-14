"""
Analyse complète des features candidates pour le modèle ML OSINT.
Produit des tableaux CSV dans data/models/feature_analysis/ pour le rapport PFE.

Sans XGBoost si non disponible — utilise uniquement RF dans ce cas.
"""

import os, sys, json, warnings
import numpy as np
import pandas as pd
import joblib

warnings.filterwarnings("ignore")

from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    f1_score, precision_score, recall_score, roc_auc_score, confusion_matrix
)
from sklearn.inspection import permutation_importance

TRAIN_PATH = "data/datasets/splits/train.csv"
VAL_PATH   = "data/datasets/splits/val.csv"
TEST_PATH  = "data/datasets/splits/test.csv"
OUT_DIR    = "data/models/feature_analysis"
os.makedirs(OUT_DIR, exist_ok=True)

SEED = 42

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False
    print("[INFO] XGBoost non disponible — analyse RF uniquement")

# ---------------------------------------------------------------------------
# Features définies
# ---------------------------------------------------------------------------

FORBIDDEN = {
    "source", "target_type", "target", "label", "collected_at",
    "malware_family", "threat_type", "confidence_level", "tags", "first_seen",
}

# Toutes les features candidates (hors colonnes interdites)
ALL_CANDIDATE_COLS = [
    "vt_malicious", "vt_suspicious",
    "abuse_score", "abuse_reports",
    "ports_open",        # sera transformée en ports_open_count
    "domain_age_days", "recently_created",
    "country",           # sera encodée
    "isp",               # haute cardinalité — à évaluer
    "registrar",         # haute cardinalité — à évaluer
    "vulnerability_count",
    "critical_vulnerability_count",
    "high_vulnerability_count",
    "max_cvss",
    "average_cvss",
    "kev_count",
    "has_known_exploited_vulnerability",
    "vulnerabilities",   # texte brut CVE — non utilisable directement
]

# Ensemble de base (8 features)
SET_BASE = ["vt_malicious", "vt_suspicious", "abuse_score", "abuse_reports",
            "domain_age_days", "recently_created", "country", "ports_open_count"]

# Ensemble élargi : base + vulnérabilités sparse
SET_FULL = SET_BASE + [
    "vulnerability_count", "max_cvss", "kev_count",
    "has_known_exploited_vulnerability_bin",
]

# ---------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------

def parse_ports_open(series):
    def count(val):
        if pd.isna(val) or str(val).strip() in ("", "nan"):
            return np.nan
        return len(str(val).split("|"))
    return series.map(count)

def parse_bool(series):
    m = {"True":1.,"False":0.,"true":1.,"false":0.,"1":1.,"0":0.,"1.0":1.,"0.0":0.}
    return series.astype(str).map(m)

def load_raw(path):
    return pd.read_csv(path, dtype=str, low_memory=False)

def engineer(df):
    """Crée toutes les features calculées sur un DataFrame brut."""
    out = pd.DataFrame()
    # Numériques directs
    for col in ["vt_malicious","vt_suspicious","abuse_score","abuse_reports",
                "domain_age_days","vulnerability_count","critical_vulnerability_count",
                "high_vulnerability_count","max_cvss","average_cvss","kev_count"]:
        out[col] = pd.to_numeric(df.get(col, pd.Series([None]*len(df))), errors="coerce")

    # Boolean
    out["recently_created"] = parse_bool(df.get("recently_created", pd.Series([None]*len(df))))

    # has_known_exploited_vulnerability → binaire
    raw_kev = df.get("has_known_exploited_vulnerability", pd.Series([None]*len(df)))
    out["has_known_exploited_vulnerability_bin"] = parse_bool(raw_kev.astype(str).str.strip())

    # ports_open → count
    out["ports_open_count"] = parse_ports_open(df.get("ports_open", pd.Series([None]*len(df))))

    # country → label encoding (fit sur train uniquement, appliqué partout)
    out["country_raw"] = df.get("country", pd.Series(["UNKNOWN"]*len(df))).fillna("UNKNOWN").str.upper()

    # isp / registrar → high cardinality flag
    out["isp_raw"] = df.get("isp", pd.Series([None]*len(df)))
    out["registrar_raw"] = df.get("registrar", pd.Series([None]*len(df)))

    # label
    out["label"] = pd.to_numeric(df.get("label", pd.Series([None]*len(df))), errors="coerce")
    return out

# ---------------------------------------------------------------------------
# 1. Analyse des valeurs manquantes et corrélation absence → label
# ---------------------------------------------------------------------------

def section1_missing(df_train, df_test):
    print("\n" + "="*65)
    print("  1. ANALYSE VALEURS MANQUANTES + CORRÉLATION ABSENCE/LABEL")
    print("="*65)

    all_df = pd.concat([df_train, df_test], ignore_index=True)
    y = all_df["label"]
    n = len(all_df)
    n0, n1 = (y==0).sum(), (y==1).sum()

    rows = []
    feature_cols = [c for c in all_df.columns if c not in ("label","country_raw","isp_raw","registrar_raw")]
    for col in feature_cols:
        s = all_df[col]
        pct_null_global = s.isna().mean() * 100
        pct_null_l0 = all_df.loc[y==0, col].isna().mean() * 100
        pct_null_l1 = all_df.loc[y==1, col].isna().mean() * 100
        diff = abs(pct_null_l0 - pct_null_l1)

        if diff >= 40 and pct_null_global > 20:
            proxy_risk = "ÉLEVÉ"
        elif diff >= 20:
            proxy_risk = "MODÉRÉ"
        else:
            proxy_risk = "faible"

        rows.append({
            "feature": col,
            "null_global_%": round(pct_null_global, 1),
            "null_label0_%": round(pct_null_l0, 1),
            "null_label1_%": round(pct_null_l1, 1),
            "diff_abs_%": round(diff, 1),
            "proxy_risk_absence": proxy_risk,
        })

    df_missing = pd.DataFrame(rows).sort_values("diff_abs_%", ascending=False)
    print(df_missing.to_string(index=False))
    df_missing.to_csv(os.path.join(OUT_DIR, "missing_analysis.csv"), index=False)
    print(f"\n  → Sauvegardé : {OUT_DIR}/missing_analysis.csv")
    return df_missing

# ---------------------------------------------------------------------------
# 2. Corrélation feature/label (médiane, écart, AUROC univarié)
# ---------------------------------------------------------------------------

def section2_correlation(df_all):
    print("\n" + "="*65)
    print("  2. CORRÉLATION UNIVARIÉE FEATURE/LABEL")
    print("="*65)

    from sklearn.metrics import roc_auc_score as auc_score

    y = df_all["label"]
    rows = []
    num_cols = [c for c in df_all.columns
                if c not in ("label","country_raw","isp_raw","registrar_raw")]

    for col in num_cols:
        s = pd.to_numeric(df_all[col], errors="coerce")
        avail = s.notna()
        n_avail = avail.sum()
        if n_avail < 10:
            rows.append({"feature": col, "n_available": n_avail,
                         "median_lbl0": "N/A", "median_lbl1": "N/A",
                         "auroc_univarie": "N/A", "signal": "insufficient_data"})
            continue

        m0 = s[y==0].median()
        m1 = s[y==1].median()

        # AUROC univarié (mesure la séparabilité brute)
        try:
            y_sub = y[avail].values
            s_sub = s[avail].values
            if len(np.unique(y_sub)) < 2:
                auroc = 0.5
            else:
                auroc = auc_score(y_sub, s_sub)
                auroc = max(auroc, 1 - auroc)  # symétrie [0.5, 1]
        except Exception:
            auroc = 0.5

        signal = "fort" if auroc >= 0.70 else "modéré" if auroc >= 0.60 else "faible"

        rows.append({
            "feature": col,
            "n_available": int(n_avail),
            "median_lbl0": round(float(m0), 2) if not pd.isna(m0) else "NaN",
            "median_lbl1": round(float(m1), 2) if not pd.isna(m1) else "NaN",
            "auroc_univarie": round(auroc, 4),
            "signal": signal,
        })

    df_corr = pd.DataFrame(rows)
    # Trier par AUROC décroissant
    df_corr["_sort"] = pd.to_numeric(df_corr["auroc_univarie"], errors="coerce").fillna(0)
    df_corr = df_corr.sort_values("_sort", ascending=False).drop(columns="_sort")
    print(df_corr.to_string(index=False))
    df_corr.to_csv(os.path.join(OUT_DIR, "correlation_univariee.csv"), index=False)
    print(f"\n  → Sauvegardé : {OUT_DIR}/correlation_univariee.csv")
    return df_corr

# ---------------------------------------------------------------------------
# Helper : préparer X pour un ensemble de features donné
# ---------------------------------------------------------------------------

def prepare_X(df_eng, feature_set, country_enc=None, fit_enc=False):
    """Extrait et impute X pour un ensemble de features."""
    cols_needed = []
    for f in feature_set:
        if f == "country":
            cols_needed.append("country_raw")
        elif f in df_eng.columns:
            cols_needed.append(f)
        else:
            df_eng[f] = np.nan
            cols_needed.append(f)

    X_parts = []
    feat_names = []

    for f in feature_set:
        if f == "country":
            raw = df_eng["country_raw"].copy()
            if fit_enc:
                country_enc = LabelEncoder()
                country_enc.fit(raw)
            known = set(country_enc.classes_)
            raw = raw.apply(lambda x: x if x in known else "UNKNOWN")
            encoded = country_enc.transform(raw).astype(float)
            X_parts.append(encoded.reshape(-1,1))
            feat_names.append("country_enc")
        elif f in df_eng.columns:
            X_parts.append(df_eng[f].values.astype(float).reshape(-1,1))
            feat_names.append(f)
        else:
            X_parts.append(np.full((len(df_eng),1), np.nan))
            feat_names.append(f)

    X = np.hstack(X_parts)
    return X, feat_names, country_enc

# ---------------------------------------------------------------------------
# 3. Entraînement et évaluation pour un ensemble de features
# ---------------------------------------------------------------------------

def eval_set(name, feature_set, df_train, df_val, df_test,
             country_enc_in=None, return_enc=False):
    y_train = df_train["label"].values.astype(int)
    y_val   = df_val["label"].values.astype(int)
    y_test  = df_test["label"].values.astype(int)

    X_train, fnames, enc = prepare_X(df_train, feature_set, fit_enc=True)
    X_val,   _,      _   = prepare_X(df_val,   feature_set, country_enc=enc)
    X_test,  _,      _   = prepare_X(df_test,  feature_set, country_enc=enc)

    imp = SimpleImputer(strategy="median")
    X_train_i = imp.fit_transform(X_train)
    X_val_i   = imp.transform(X_val)
    X_test_i  = imp.transform(X_test)

    scale = (y_train==0).sum() / max((y_train==1).sum(), 1)

    # Random Forest
    rf = RandomForestClassifier(n_estimators=200, class_weight="balanced",
                                 n_jobs=-1, random_state=SEED, min_samples_leaf=2)
    rf.fit(X_train_i, y_train)
    rf_pred  = rf.predict(X_test_i)
    rf_prob  = rf.predict_proba(X_test_i)[:,1]
    rf_f1    = f1_score(y_test, rf_pred, average="macro")
    rf_prec  = precision_score(y_test, rf_pred, average="macro", zero_division=0)
    rf_rec   = recall_score(y_test, rf_pred, average="macro", zero_division=0)
    rf_auc   = roc_auc_score(y_test, rf_prob)
    rf_cm    = confusion_matrix(y_test, rf_pred)

    results = {
        "feature_set": name,
        "n_features": len(fnames),
        "features": fnames,
        "RF_F1_macro": round(rf_f1, 4),
        "RF_Precision_macro": round(rf_prec, 4),
        "RF_Recall_macro": round(rf_rec, 4),
        "RF_ROC_AUC": round(rf_auc, 4),
        "RF_CM": rf_cm.tolist(),
        "RF_fi": dict(zip(fnames, rf.feature_importances_.round(4).tolist())),
    }

    # XGBoost si disponible
    if HAS_XGB:
        xgb = XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.05,
                             subsample=0.8, colsample_bytree=0.8,
                             scale_pos_weight=scale, eval_metric="logloss",
                             verbosity=0, random_state=SEED, n_jobs=-1)
        xgb.fit(X_train, y_train,
                eval_set=[(X_val, y_val)], verbose=False)
        xgb_pred = xgb.predict(X_test)
        xgb_prob = xgb.predict_proba(X_test)[:,1]
        results.update({
            "XGB_F1_macro": round(f1_score(y_test, xgb_pred, average="macro"), 4),
            "XGB_Precision_macro": round(precision_score(y_test, xgb_pred, average="macro", zero_division=0), 4),
            "XGB_Recall_macro": round(recall_score(y_test, xgb_pred, average="macro", zero_division=0), 4),
            "XGB_ROC_AUC": round(roc_auc_score(y_test, xgb_prob), 4),
            "XGB_CM": confusion_matrix(y_test, xgb_pred).tolist(),
            "XGB_fi": dict(zip(fnames, xgb.feature_importances_.round(4).tolist())),
        })
        # permutation importance RF sur test
        pi_rf = permutation_importance(rf, X_test_i, y_test, n_repeats=5,
                                        random_state=SEED, scoring="roc_auc")
        results["RF_perm_importance"] = dict(zip(
            fnames, pi_rf.importances_mean.round(4).tolist()))

    if return_enc:
        return results, enc
    return results

# ---------------------------------------------------------------------------
# 4. Affichage comparatif
# ---------------------------------------------------------------------------

def print_comparison(all_results):
    print("\n" + "="*65)
    print("  4. COMPARAISON DES ENSEMBLES DE FEATURES")
    print("="*65)

    keys_rf  = ["RF_F1_macro","RF_Precision_macro","RF_Recall_macro","RF_ROC_AUC"]
    keys_xgb = ["XGB_F1_macro","XGB_Precision_macro","XGB_Recall_macro","XGB_ROC_AUC"]

    rows = []
    for r in all_results:
        row = {"set": r["feature_set"], "n_feat": r["n_features"]}
        for k in keys_rf + keys_xgb:
            row[k] = r.get(k, "N/A")
        # Confusion matrix RF : TP, FP, FN, TN
        cm = r.get("RF_CM")
        if cm:
            row["RF_TN"] = cm[0][0]
            row["RF_FP"] = cm[0][1]
            row["RF_FN"] = cm[1][0]
            row["RF_TP"] = cm[1][1]
        rows.append(row)

    df_cmp = pd.DataFrame(rows)
    print(df_cmp.to_string(index=False))
    df_cmp.to_csv(os.path.join(OUT_DIR, "feature_sets_comparison.csv"), index=False)
    print(f"\n  → Sauvegardé : {OUT_DIR}/feature_sets_comparison.csv")
    return df_cmp

def print_importance(results):
    print("\n" + "="*65)
    print("  5. IMPORTANCE DES FEATURES (RF — Gini + Permutation)")
    print("="*65)

    for r in results:
        print(f"\n  --- {r['feature_set']} ---")
        fi = r.get("RF_fi", {})
        pi = r.get("RF_perm_importance", {})
        rows = []
        for f, imp in sorted(fi.items(), key=lambda x: -x[1]):
            rows.append({"feature": f, "RF_gini": imp,
                         "RF_perm_auc": pi.get(f, "N/A")})
        df_fi = pd.DataFrame(rows)
        print(df_fi.to_string(index=False))
        name = r["feature_set"].replace(" ", "_").replace("/", "_")
        df_fi.to_csv(os.path.join(OUT_DIR, f"feature_importance_{name}.csv"), index=False)

# ---------------------------------------------------------------------------
# 5. Analyse des vulnérabilités sparse
# ---------------------------------------------------------------------------

def section5_vuln_sparse(df_all):
    print("\n" + "="*65)
    print("  3. FEATURES VULNÉRABILITÉS — ANALYSE QUALITÉ ET PROXY")
    print("="*65)

    vuln_feats = ["vulnerability_count","critical_vulnerability_count",
                  "high_vulnerability_count","max_cvss","average_cvss",
                  "kev_count","has_known_exploited_vulnerability_bin"]
    y = df_all["label"]
    rows = []

    for col in vuln_feats:
        if col not in df_all.columns:
            continue
        s = pd.to_numeric(df_all[col], errors="coerce")
        n_avail = s.notna().sum()
        pct_avail = n_avail / len(df_all) * 100
        n_avail_l0 = s[y==0].notna().sum()
        n_avail_l1 = s[y==1].notna().sum()
        pct_l0 = n_avail_l0 / max((y==0).sum(), 1) * 100
        pct_l1 = n_avail_l1 / max((y==1).sum(), 1) * 100

        # Si quasi absent pour label=0 et présent pour label=1 → proxy
        if pct_l0 < 5 and pct_l1 > 10:
            verdict = "PROXY — quasi absent pour label=0"
        elif pct_avail < 10:
            verdict = "INUTILISABLE — trop sparse"
        elif pct_avail < 30:
            verdict = "TRÈS SPARSE — utiliser avec NaN natif"
        else:
            verdict = "utilisable"

        rows.append({
            "feature": col,
            "n_available": int(n_avail),
            "pct_available_%": round(pct_avail, 1),
            "pct_avail_lbl0_%": round(pct_l0, 1),
            "pct_avail_lbl1_%": round(pct_l1, 1),
            "verdict": verdict,
        })

    df_vuln = pd.DataFrame(rows)
    print(df_vuln.to_string(index=False))
    df_vuln.to_csv(os.path.join(OUT_DIR, "vuln_features_quality.csv"), index=False)
    print(f"\n  → Sauvegardé : {OUT_DIR}/vuln_features_quality.csv")
    return df_vuln

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("=== Chargement ===")
    raw_train = load_raw(TRAIN_PATH)
    raw_val   = load_raw(VAL_PATH)
    raw_test  = load_raw(TEST_PATH)

    df_train = engineer(raw_train).dropna(subset=["label"])
    df_val   = engineer(raw_val).dropna(subset=["label"])
    df_test  = engineer(raw_test).dropna(subset=["label"])

    df_all = pd.concat([df_train, df_val, df_test], ignore_index=True)

    print(f"Train={len(df_train)}  Val={len(df_val)}  Test={len(df_test)}")

    # ---- Section 1 : manquantes ----
    section1_missing(df_train, df_test)

    # ---- Section 2 : corrélation univariée ----
    section2_correlation(df_all)

    # ---- Section 3 : vulnérabilités sparse ----
    section5_vuln_sparse(df_all)

    # ---- Section 4 : entraînement comparatif ----
    print("\n" + "="*65)
    print("  4. ENTRAÎNEMENT COMPARATIF")
    print("="*65)

    # Ensemble A : 8 features de base
    print("\n  [A] Ensemble base (8 features)...")
    res_a, enc_a = eval_set("A_base_8", SET_BASE, df_train, df_val, df_test, return_enc=True)

    # Ensemble B : base + vulnérabilités (XGBoost gère NaN nativement)
    print("  [B] Ensemble élargi (base + vuln sparse)...")
    res_b, enc_b = eval_set("B_full_vuln", SET_FULL, df_train, df_val, df_test, return_enc=True)

    # Ensemble C : base sans country (vérifier si country apporte quelque chose)
    SET_NO_COUNTRY = [f for f in SET_BASE if f != "country"]
    print("  [C] Sans country...")
    res_c, _ = eval_set("C_no_country", SET_NO_COUNTRY, df_train, df_val, df_test, return_enc=True)

    # Ensemble D : base + kev_count + max_cvss seulement (les plus utiles des vuln)
    SET_D = SET_BASE + ["kev_count", "max_cvss"]
    print("  [D] Base + kev + max_cvss...")
    res_d, _ = eval_set("D_base_kev_cvss", SET_D, df_train, df_val, df_test, return_enc=True)

    all_results = [res_a, res_b, res_c, res_d]

    # ---- Comparaison ----
    print_comparison(all_results)

    # ---- Importances ----
    print_importance(all_results)

    # ---- Recommandation finale ----
    print("\n" + "="*65)
    print("  6. RECOMMANDATION FEATURE SELECTION")
    print("="*65)

    best_rf  = max(all_results, key=lambda r: r.get("RF_F1_macro", 0))
    best_xgb = max(all_results, key=lambda r: r.get("XGB_F1_macro", 0)) if HAS_XGB else None

    print(f"\n  Meilleur ensemble RF  : {best_rf['feature_set']}  F1={best_rf['RF_F1_macro']}")
    if best_xgb:
        print(f"  Meilleur ensemble XGB : {best_xgb['feature_set']}  F1={best_xgb['XGB_F1_macro']}")

    # Sauvegarder le résumé JSON
    summary = {
        "sets": [
            {k: v for k, v in r.items() if k not in ("RF_CM","XGB_CM")}
            for r in all_results
        ],
        "best_RF":  best_rf["feature_set"],
        "best_XGB": best_xgb["feature_set"] if best_xgb else None,
    }
    with open(os.path.join(OUT_DIR, "feature_selection_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n  → Résumé JSON : {OUT_DIR}/feature_selection_summary.json")
    print(f"\n  Fichiers CSV produits dans {OUT_DIR}/")


if __name__ == "__main__":
    main()
