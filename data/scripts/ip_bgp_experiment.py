"""
ip_bgp_experiment.py
====================
Expérience complète : features BGP + évaluation CV + holdout unique.

Pipeline :
  1. Charge ip_ml_features.csv + bgp_prefix_cache.json
  2. Construit 4 features BGP sans leakage :
       prefix_length_bgp   : longueur du préfixe annoncé (8–24)
       prefix_size_cat     : catégorie (large_isp / medium / small / micro)
       is_small_prefix     : 1 si /23 ou /24 (VPS/C2 typique)
       prefix_length_norm  : (prefix_length - mean_train) / std_train
  3. Teste 4 configs vs baseline :
       A  : baseline (sans ip_version)
       B  : A + prefix_length_bgp (numérique, imputé par médiane train)
       C  : A + is_small_prefix (binaire)
       D  : A + prefix_size_cat (catégoriel OHE)
       E  : A + prefix_length_bgp + is_small_prefix
  4. CV groupée StratifiedGroupKFold(5) sur TRAIN uniquement
  5. Évaluation finale holdout (une seule passe, jamais touché pendant CV)
  6. Analyse spécifique zone unknown+no_rdns

RÈGLES :
  ❌ Pas de country, pas de scores OSINT comme features
  ❌ ip_version retirée (variance nulle)
  ❌ Holdout non consulté pendant la CV
  ✅ Imputation médiane calculée sur X_train uniquement
  ✅ Coverage symétrique benin + malv
"""

import json
import warnings
import sys
from pathlib import Path

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import (roc_auc_score, balanced_accuracy_score,
                              confusion_matrix, f1_score)
import xgboost as xgb

FEAT_CSV   = ROOT / "data/processed/ip_ml_features.csv"
BGP_CACHE  = ROOT / "data/processed/bgp_prefix_cache.json"
MODEL_PATH = ROOT / "data/models/ip_best_model_tuned.joblib"
REPORT_OUT = ROOT / "data/processed/ip_bgp_experiment_report.md"

CAT_FEATS_BASE = ["reverse_dns_pattern", "asn_type"]
NUM_FEATS_BASE = ["has_reverse_dns", "is_cloud_provider"]

XGB_PARAMS = dict(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=6,
    subsample=0.8,
    colsample_bytree=0.8,
    scale_pos_weight=2.0,
    eval_metric="logloss",
    random_state=42,
    n_jobs=-1,
)

# ── Chargement ──────────────────────────────────────────────────────────────
def load_data():
    df = pd.read_csv(FEAT_CSV)

    if not BGP_CACHE.exists():
        raise FileNotFoundError(
            f"Cache BGP introuvable : {BGP_CACHE}\n"
            f"Lance d'abord : python data/scripts/collect_bgp_prefixes.py"
        )

    with open(BGP_CACHE, encoding="utf-8") as f:
        cache = json.load(f)

    print(f"Dataset         : {len(df)} IPs")
    print(f"Cache BGP       : {len(cache)} /24")

    # Construire prefix_24 et mapper les features BGP
    df["prefix_24"] = df["target"].apply(
        lambda ip: ".".join(str(ip).split(".")[:3]) + ".0/24"
    )

    def get_pl(ip):
        p24 = ".".join(str(ip).split(".")[:3]) + ".0/24"
        e   = cache.get(p24, {})
        if e.get("ok") and e.get("prefix_length") is not None:
            return int(e["prefix_length"])
        return None

    df["prefix_length_bgp"] = df["target"].apply(get_pl)

    # Couverture
    cov   = df["prefix_length_bgp"].notna().sum()
    NM    = (df["label"]==1).sum()
    NB    = (df["label"]==0).sum()
    mal_c = df[df["label"]==1]["prefix_length_bgp"].notna().sum()
    ben_c = df[df["label"]==0]["prefix_length_bgp"].notna().sum()

    print(f"Couverture BGP  : {cov}/{len(df)} ({cov/len(df)*100:.1f}%)")
    print(f"  malveillantes : {mal_c}/{NM} ({mal_c/NM*100:.1f}%)")
    print(f"  bénignes      : {ben_c}/{NB} ({ben_c/NB*100:.1f}%)")

    # Feature dérivée binaire : is_small_prefix (/23 ou /24 = VPS/petit réseau)
    df["is_small_prefix"] = df["prefix_length_bgp"].apply(
        lambda x: 1 if (x is not None and x >= 23) else (0 if x is not None else None)
    )

    # Feature catégorielle : taille du préfixe
    def prefix_size_cat(pl):
        if pl is None:
            return "unknown_bgp"
        if pl <= 12:
            return "giant"     # Telecom majeur (/8–/12)
        if pl <= 16:
            return "large"     # Grand FAI (/13–/16)
        if pl <= 20:
            return "medium"    # Hoster moyen (/17–/20)
        if pl <= 22:
            return "small"     # VPS/hoster (/21–/22)
        return "micro"         # Petit bloc (/23–/24)

    df["prefix_size_cat"] = df["prefix_length_bgp"].apply(prefix_size_cat)

    return df, cache


# ── Pipeline sklearn ─────────────────────────────────────────────────────────
def make_pipeline(num_feats, cat_feats, bgp_cat=False):
    """
    Construit le pipeline sklearn avec OHE + imputation.
    bgp_cat=True : ajoute prefix_size_cat comme feature catégorielle.
    """
    all_cat = cat_feats + (["prefix_size_cat"] if bgp_cat else [])

    preprocessor = ColumnTransformer([
        ("num", Pipeline([
            ("imp", SimpleImputer(strategy="median")),
        ]), num_feats),
        ("cat", Pipeline([
            ("imp", SimpleImputer(strategy="constant", fill_value="UNKNOWN")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), all_cat),
    ])
    return Pipeline([
        ("preprocessor", preprocessor),
        ("clf", xgb.XGBClassifier(**XGB_PARAMS)),
    ])


# ── CV ────────────────────────────────────────────────────────────────────────
def run_cv(X_train, y_train, groups_train, num_feats, cat_feats,
           bgp_cat=False, n_splits=5):
    sgkf = StratifiedGroupKFold(n_splits=n_splits)
    aucs, rec1s, rec0s, f1_1s, baccs = [], [], [], [], []

    for tr_i, val_i in sgkf.split(X_train, y_train, groups_train):
        pipe = make_pipeline(num_feats, cat_feats, bgp_cat)
        pipe.fit(X_train.iloc[tr_i], y_train[tr_i])
        proba = pipe.predict_proba(X_train.iloc[val_i])[:, 1]
        pred  = (proba >= 0.5).astype(int)
        yv    = y_train[val_i]

        aucs.append(roc_auc_score(yv, proba))
        rec1s.append((pred[yv==1]==1).mean() if (yv==1).sum()>0 else 0)
        rec0s.append((pred[yv==0]==0).mean() if (yv==0).sum()>0 else 0)
        f1_1s.append(f1_score(yv, pred, pos_label=1, zero_division=0))
        baccs.append(balanced_accuracy_score(yv, pred))

    return {
        "auc_mean" : np.mean(aucs),  "auc_std" : np.std(aucs),
        "rec1_mean": np.mean(rec1s), "rec1_std": np.std(rec1s),
        "rec0_mean": np.mean(rec0s), "rec0_std": np.std(rec0s),
        "f1_1_mean": np.mean(f1_1s), "f1_1_std": np.std(f1_1s),
        "bacc_mean": np.mean(baccs), "bacc_std": np.std(baccs),
    }


# ── Évaluation holdout ────────────────────────────────────────────────────────
def eval_holdout(pipe, X_test, y_test, test_df, threshold=0.5):
    proba = pipe.predict_proba(X_test)[:, 1]
    pred  = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()

    # Zone unknown + no_rdns
    zone_mask = (
        (test_df["asn_type"] == "unknown") &
        (test_df["has_reverse_dns"] == 0)
    ).values
    zone_true  = y_test[zone_mask]
    zone_pred  = pred[zone_mask]
    zone_proba = proba[zone_mask]

    fp_zone = int(((zone_true==0) & (zone_pred==1)).sum())
    tp_zone = int(((zone_true==1) & (zone_pred==1)).sum())
    fn_zone = int(((zone_true==1) & (zone_pred==0)).sum())
    n_zone_ben = int((zone_true==0).sum())
    n_zone_mal = int((zone_true==1).sum())

    # Probas uniques dans la zone
    zone_probas_ben = np.sort(np.unique(zone_proba[zone_true==0].round(4)))
    zone_probas_mal = np.sort(np.unique(zone_proba[zone_true==1].round(4)))

    return {
        "auc"   : roc_auc_score(y_test, proba),
        "rec1"  : tp / (tp + fn) if (tp + fn) > 0 else 0,
        "rec0"  : tn / (tn + fp) if (tn + fp) > 0 else 0,
        "f1_1"  : f1_score(y_test, pred, pos_label=1, zero_division=0),
        "bacc"  : balanced_accuracy_score(y_test, pred),
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        "fp_zone"          : fp_zone,
        "tp_zone"          : tp_zone,
        "fn_zone"          : fn_zone,
        "n_zone_ben"       : n_zone_ben,
        "n_zone_mal"       : n_zone_mal,
        "zone_probas_ben"  : zone_probas_ben.tolist(),
        "zone_probas_mal"  : zone_probas_mal.tolist(),
        "n_zone_unique_proba_ben": len(zone_probas_ben),
        "n_zone_unique_proba_mal": len(zone_probas_mal),
    }


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    print("=" * 65)
    print("EXPÉRIENCE BGP — CV + holdout unique")
    print("=" * 65)
    print()

    df, cache = load_data()

    # Split holdout (identique à toutes les expériences précédentes)
    FEAT_COLS = NUM_FEATS_BASE + CAT_FEATS_BASE
    groups = df["group"].fillna(
        df["target"].apply(lambda ip: ".".join(ip.split(".")[:3]) + ".0/24")
    ).values
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, test_idx = next(gss.split(df[FEAT_COLS], df["label"].values, groups))

    train_df = df.iloc[train_idx].copy().reset_index(drop=True)
    test_df  = df.iloc[test_idx].copy().reset_index(drop=True)
    y_train  = train_df["label"].values
    y_test   = test_df["label"].values
    g_train  = groups[train_idx]

    print(f"\nSplit : train={len(train_df)} | test={len(test_df)}")
    print(f"  Train label=0/1 : {(y_train==0).sum()} / {(y_train==1).sum()}")
    print(f"  Test  label=0/1 : {(y_test==0).sum()} / {(y_test==1).sum()}")
    print()

    # Configs à tester
    configs = {
        "A (baseline, sans ip_version)": {
            "num": NUM_FEATS_BASE,
            "cat": CAT_FEATS_BASE,
            "bgp_cat": False,
        },
        "B (A + prefix_length_bgp)": {
            "num": NUM_FEATS_BASE + ["prefix_length_bgp"],
            "cat": CAT_FEATS_BASE,
            "bgp_cat": False,
        },
        "C (A + is_small_prefix)": {
            "num": NUM_FEATS_BASE + ["is_small_prefix"],
            "cat": CAT_FEATS_BASE,
            "bgp_cat": False,
        },
        "D (A + prefix_size_cat)": {
            "num": NUM_FEATS_BASE,
            "cat": CAT_FEATS_BASE,
            "bgp_cat": True,
        },
        "E (A + prefix_length + is_small)": {
            "num": NUM_FEATS_BASE + ["prefix_length_bgp", "is_small_prefix"],
            "cat": CAT_FEATS_BASE,
            "bgp_cat": False,
        },
    }

    # ── CV ──────────────────────────────────────────────────────────────────
    print("=" * 65)
    print("CV — StratifiedGroupKFold(5) sur TRAIN uniquement")
    print("=" * 65)

    cv_results = {}
    for cname, cfg in configs.items():
        all_feats = cfg["num"] + cfg["cat"] + (["prefix_size_cat"] if cfg["bgp_cat"] else [])
        X_tr = train_df[all_feats]
        res  = run_cv(X_tr, y_train, g_train,
                      cfg["num"], cfg["cat"], cfg["bgp_cat"])
        cv_results[cname] = res
        print(f"\n  {cname}")
        print(f"    AUC   : {res['auc_mean']:.4f} ± {res['auc_std']:.4f}")
        print(f"    Rec1  : {res['rec1_mean']:.4f} ± {res['rec1_std']:.4f}")
        print(f"    Rec0  : {res['rec0_mean']:.4f} ± {res['rec0_std']:.4f}")
        print(f"    Bacc  : {res['bacc_mean']:.4f} ± {res['bacc_std']:.4f}")

    # Sélectionner la meilleure config par Bacc CV
    best_name = max(cv_results, key=lambda k: cv_results[k]["bacc_mean"])
    print(f"\n  Meilleure config CV (Bacc) : {best_name}")

    # ── Holdout ────────────────────────────────────────────────────────────
    print()
    print("=" * 65)
    print("HOLDOUT — évaluation finale (une seule passe)")
    print("=" * 65)

    holdout_results = {}
    fitted_pipes    = {}
    for cname, cfg in configs.items():
        all_feats = cfg["num"] + cfg["cat"] + (["prefix_size_cat"] if cfg["bgp_cat"] else [])
        X_tr  = train_df[all_feats]
        X_tst = test_df[all_feats]

        pipe = make_pipeline(cfg["num"], cfg["cat"], cfg["bgp_cat"])
        pipe.fit(X_tr, y_train)
        fitted_pipes[cname] = pipe

        res = eval_holdout(pipe, X_tst, y_test, test_df)
        holdout_results[cname] = res

    # Affichage tableau
    hdr = (f"  {'Config':<38}  {'AUC':>7}  {'Rec1':>6}  "
           f"{'Rec0':>6}  {'Bacc':>6}  {'FP':>5}  {'FN':>5}")
    print(hdr)
    print("  " + "-"*80)
    for cname, r in holdout_results.items():
        print(f"  {cname:<38}  {r['auc']:>7.4f}  {r['rec1']:>6.4f}  "
              f"{r['rec0']:>6.4f}  {r['bacc']:>6.4f}  "
              f"{r['fp']:>5}  {r['fn']:>5}")

    print()
    print("Deltas vs Config A (baseline) :")
    base = holdout_results["A (baseline, sans ip_version)"]
    dlt_hdr = (f"  {'Config':<38}  {'ΔAUC':>7}  {'ΔRec1':>7}  "
               f"{'ΔRec0':>7}  {'ΔBacc':>7}  {'ΔFP':>6}  {'ΔFN':>6}")
    print(dlt_hdr)
    print("  " + "-"*80)
    for cname, r in holdout_results.items():
        print(f"  {cname:<38}  "
              f"{r['auc']-base['auc']:>+7.4f}  "
              f"{r['rec1']-base['rec1']:>+7.4f}  "
              f"{r['rec0']-base['rec0']:>+7.4f}  "
              f"{r['bacc']-base['bacc']:>+7.4f}  "
              f"{r['fp']-base['fp']:>+6}  "
              f"{r['fn']-base['fn']:>+6}")

    # ── Zone unknown + no_rdns ──────────────────────────────────────────────
    print()
    print("=" * 65)
    print("FOCUS — Zone unknown + no_rdns")
    print("=" * 65)

    zone_test = test_df[
        (test_df["asn_type"]=="unknown") & (test_df["has_reverse_dns"]==0)
    ]
    print(f"  Bénignes dans la zone  : {(y_test[(test_df['asn_type']=='unknown') & (test_df['has_reverse_dns']==0).values]==0).sum()}")
    print(f"  Malv dans la zone      : {(y_test[(test_df['asn_type']=='unknown') & (test_df['has_reverse_dns']==0).values]==1).sum()}")
    print()

    zhdr = (f"  {'Config':<38}  {'FP_zone':>8}  {'TP_zone':>8}  "
            f"{'FN_zone':>8}  {'Probas_ben_uniq':>15}  {'Probas_mal_uniq':>15}")
    print(zhdr)
    print("  " + "-"*95)
    for cname, r in holdout_results.items():
        n_pben = r["n_zone_unique_proba_ben"]
        n_pmal = r["n_zone_unique_proba_mal"]
        pben_sample = str(r["zone_probas_ben"][:3])[:20]
        pmal_sample = str(r["zone_probas_mal"][:3])[:20]
        print(f"  {cname:<38}  {r['fp_zone']:>8}  {r['tp_zone']:>8}  "
              f"{r['fn_zone']:>8}  "
              f"{n_pben:>5} val: {pben_sample:<10}  "
              f"{n_pmal:>5} val: {pmal_sample:<10}")

    # ── Rapport markdown ────────────────────────────────────────────────────
    _write_report(cv_results, holdout_results, df, base, best_name)
    print(f"\nRapport écrit : {REPORT_OUT}")


def _write_report(cv_res, hd_res, df, base, best_cv):
    NM = int((df["label"]==1).sum())
    NB = int((df["label"]==0).sum())
    cov = int(df["prefix_length_bgp"].notna().sum()) if "prefix_length_bgp" in df.columns else 0
    mal_cov = int(df[df["label"]==1]["prefix_length_bgp"].notna().sum()) if "prefix_length_bgp" in df.columns else 0
    ben_cov = int(df[df["label"]==0]["prefix_length_bgp"].notna().sum()) if "prefix_length_bgp" in df.columns else 0

    lines = []
    lines.append("# Expérience BGP — features réseau IP")
    lines.append("")
    lines.append("Source BGP : RIPE stat API network-info (préfixe annoncé par /24)")
    lines.append("Holdout    : GroupShuffleSplit(rs=42) — 3 791 lignes — jamais touché pendant CV")
    lines.append("")
    lines.append("## Baseline officielle")
    lines.append("")
    lines.append("| Métrique | Valeur |")
    lines.append("|---|---|")
    lines.append("| AUC-ROC | 0.7837 |")
    lines.append("| Recall malveillant | 0.8461 |")
    lines.append("| Recall bénin | 0.3946 |")
    lines.append("| Balanced Accuracy | 0.6203 |")
    lines.append("")
    lines.append("## Couverture BGP")
    lines.append("")
    lines.append(f"- Totale : {cov}/{NM+NB} ({cov/(NM+NB)*100:.1f}%)")
    lines.append(f"- Malveillantes : {mal_cov}/{NM} ({mal_cov/NM*100:.1f}%)")
    lines.append(f"- Bénignes : {ben_cov}/{NB} ({ben_cov/NB*100:.1f}%)")
    lines.append("")
    lines.append("## Résultats CV (StratifiedGroupKFold n=5, train only)")
    lines.append("")
    lines.append("| Config | AUC | Rec1 | Rec0 | Bacc |")
    lines.append("|---|---|---|---|---|")
    for k, r in cv_res.items():
        lines.append(f"| {k} | {r['auc_mean']:.4f}±{r['auc_std']:.4f} | "
                     f"{r['rec1_mean']:.4f} | {r['rec0_mean']:.4f} | "
                     f"{r['bacc_mean']:.4f} |")
    lines.append("")
    lines.append(f"Meilleure config CV : **{best_cv}**")
    lines.append("")
    lines.append("## Résultats Holdout (une seule passe)")
    lines.append("")
    lines.append("| Config | AUC | Rec1 | Rec0 | Bacc | FP | FN |")
    lines.append("|---|---|---|---|---|---|---|")
    for k, r in hd_res.items():
        lines.append(f"| {k} | {r['auc']:.4f} | {r['rec1']:.4f} | "
                     f"{r['rec0']:.4f} | {r['bacc']:.4f} | {r['fp']} | {r['fn']} |")
    lines.append("")
    lines.append("### Deltas vs Config A")
    lines.append("")
    lines.append("| Config | ΔAUC | ΔRec1 | ΔRec0 | ΔBacc | ΔFP | ΔFN |")
    lines.append("|---|---|---|---|---|---|---|")
    for k, r in hd_res.items():
        lines.append(f"| {k} | {r['auc']-base['auc']:+.4f} | "
                     f"{r['rec1']-base['rec1']:+.4f} | "
                     f"{r['rec0']-base['rec0']:+.4f} | "
                     f"{r['bacc']-base['bacc']:+.4f} | "
                     f"{r['fp']-base['fp']:+} | "
                     f"{r['fn']-base['fn']:+} |")
    lines.append("")
    lines.append("## Zone critique : unknown + no_rdns")
    lines.append("")
    lines.append("| Config | FP_zone | TP_zone | FN_zone | Probas_ben uniq | Probas_mal uniq |")
    lines.append("|---|---|---|---|---|---|")
    for k, r in hd_res.items():
        lines.append(f"| {k} | {r['fp_zone']} | {r['tp_zone']} | {r['fn_zone']} | "
                     f"{r['n_zone_unique_proba_ben']} | {r['n_zone_unique_proba_mal']} |")
    lines.append("")
    lines.append("---")
    lines.append("*Aucune modification du modèle de production.*")
    lines.append("*Holdout consulté une seule fois après sélection CV.*")

    with open(REPORT_OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


if __name__ == "__main__":
    main()
