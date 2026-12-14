"""
backend/ai/demo_ml_llm.py — Démonstration du pipeline complet ML + LLM

Flux démontré :
  Cibles dataset → Features OSINT → XGBoost → risk_probability → SHAP
  → risk_level → LLMRecommendationEngine (MockProvider) → Analyse 7 phases

IMPORTANT :
- Aucun appel réseau. Aucune modification du dataset.
- Le risk_score et risk_level proviennent EXCLUSIVEMENT du modèle XGBoost.
- MockLLMProvider est utilisé (pas de clé API nécessaire).
- Les 5 premières cibles du test set sont analysées.
"""

import json
import math
import sys
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from backend.ai.ml_pipeline import (
    FEATURE_NAMES, predict, build_threat_data, probability_to_risk_level
)
from backend.ai.llm_recommender import LLMRecommendationEngine, MockLLMProvider

# ---------------------------------------------------------------------------
# Constantes
# ---------------------------------------------------------------------------

TEST_CSV = ROOT / "data" / "datasets" / "splits" / "test.csv"

GREEN  = "\033[92m"
CYAN   = "\033[96m"
YELLOW = "\033[93m"
RED    = "\033[91m"
BOLD   = "\033[1m"
DIM    = "\033[2m"
RESET  = "\033[0m"

LEVEL_COLORS = {
    "CRITICAL": RED,
    "HIGH":     YELLOW,
    "MEDIUM":   CYAN,
    "LOW":      GREEN,
}

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _safe(val):
    if val is None:
        return None
    try:
        if isinstance(val, float) and math.isnan(val):
            return None
        if hasattr(val, "item"):
            return val.item()
        return val
    except Exception:
        return None


def row_to_features(row: pd.Series) -> dict:
    """Extrait les features ML d'une ligne du dataset."""
    def parse_ports(v):
        sv = _safe(v)
        if sv is None:
            return None
        if isinstance(sv, (int, float)):
            return float(sv)
        parts = [p for p in str(sv).split("|") if p.strip()]
        return float(len(parts)) if parts else None

    return {
        "vt_malicious":    _safe(row.get("vt_malicious")),
        "vt_suspicious":   _safe(row.get("vt_suspicious")),
        "domain_age_days": _safe(row.get("domain_age_days")),
        "ports_open_count": parse_ports(row.get("ports_open")),
        "abuse_score":     _safe(row.get("abuse_score")),
        "abuse_reports":   _safe(row.get("abuse_reports")),
    }


def row_to_osint_raw(row: pd.Series) -> dict:
    """Extrait toutes les données OSINT d'une ligne (contexte pour le LLM)."""
    return {k: _safe(v) for k, v in row.items()
            if k not in ("label", "collected_at")}


# ---------------------------------------------------------------------------
# Affichage
# ---------------------------------------------------------------------------

def print_separator(title: str = ""):
    w = 65
    if title:
        print(f"\n{BOLD}{CYAN}{'═'*w}{RESET}")
        print(f"{BOLD}{CYAN}  {title}{RESET}")
        print(f"{BOLD}{CYAN}{'═'*w}{RESET}")
    else:
        print(f"{DIM}{'─'*w}{RESET}")


def print_shap(shap_list: list):
    print(f"\n  {BOLD}Contributions SHAP (explications locales) :{RESET}")
    for c in shap_list[:3]:
        val_str = str(c["value"]) if c["value"] is not None else "N/A"
        sv = c["shap_value"]
        color = RED if sv > 0 else GREEN
        arrow = "↑" if sv > 0 else "↓"
        print(f"    {c['feature']:<25} val={val_str:<10}  "
              f"{color}{arrow} SHAP={sv:+.4f}{RESET}  {c['direction']}")


def print_7phases(phases: dict):
    phase_labels = {
        "identifier":  "IDENTIFIER",
        "investiguer": "INVESTIGUER",
        "evaluer":     "ÉVALUER",
        "prioriser":   "PRIORISER",
        "recommander": "RECOMMANDER",
        "remedier":    "REMÉDIER",
        "verifier":    "VÉRIFIER",
    }
    priority_colors = {"URGENT": RED, "HIGH": YELLOW, "MEDIUM": CYAN, "LOW": GREEN}

    for key, label in phase_labels.items():
        val = phases.get(key)
        if val is None:
            continue
        print(f"\n  {BOLD}[{label}]{RESET}")
        if isinstance(val, str):
            # Wrap long text
            words = val.split()
            line, lines = [], []
            for w in words:
                line.append(w)
                if len(" ".join(line)) > 90:
                    lines.append("    " + " ".join(line[:-1]))
                    line = [w]
            if line:
                lines.append("    " + " ".join(line))
            print("\n".join(lines))
        elif isinstance(val, list):
            for i, item in enumerate(val, 1):
                if isinstance(item, dict):
                    action   = item.get("action") or item.get("step", "")
                    priority = item.get("priority", "")
                    reason   = item.get("reason") or item.get("tool_or_method", "")
                    p_color  = priority_colors.get(priority, RESET) if priority else RESET
                    print(f"    {i}. {p_color}[{priority}]{RESET} {action}"
                          if priority else f"    {i}. {action}")
                    if reason:
                        print(f"       {DIM}↳ {reason}{RESET}")
                else:
                    print(f"    {i}. {item}")


def run_demo_target(
    row: pd.Series,
    idx: int,
    true_label: int,
    engine: LLMRecommendationEngine,
):
    target      = str(row.get("target", "unknown"))
    target_type = str(row.get("target_type", "unknown"))

    # --- Prédiction XGBoost + SHAP ---
    features = row_to_features(row)
    prediction = predict(features, compute_shap=True)

    level_color = LEVEL_COLORS.get(prediction["risk_level"], RESET)

    print_separator(f"CIBLE {idx} — {target_type.upper()} : {target}")
    print(f"\n  {BOLD}Label réel (dataset)  :{RESET} "
          f"{'MALVEILLANT' if true_label == 1 else 'BÉNIN'} ({true_label})")
    print(f"  {BOLD}XGBoost probability  :{RESET} {prediction['risk_probability']:.6f}")
    print(f"  {BOLD}XGBoost label prédit :{RESET} "
          f"{'MALVEILLANT' if prediction['risk_label'] == 1 else 'BÉNIN'} "
          f"({prediction['risk_label']})")
    print(f"  {BOLD}Risk Level           :{RESET} "
          f"{level_color}{BOLD}{prediction['risk_level']}{RESET}")

    print(f"\n  {BOLD}Features OSINT envoyées au modèle :{RESET}")
    for name in FEATURE_NAMES:
        val = prediction["features_used"].get(name)
        disp = f"{DIM}N/A{RESET}" if val is None else str(val)
        print(f"    {name:<25} {disp}")

    print_shap(prediction["shap_contributions"])

    # --- Appel LLM ---
    osint_raw  = row_to_osint_raw(row)
    threat_data = build_threat_data(target, target_type, osint_raw, prediction)
    result = engine.generate_recommendation(threat_data)

    if result.get("error"):
        print(f"\n  {RED}Erreur LLM : {result.get('error_message')}{RESET}")
        return

    print(f"\n  {BOLD}Résumé LLM :{RESET}")
    summary = result.get("summary", "")
    for line in summary.split(". "):
        if line.strip():
            print(f"    {line.strip()}.")

    # 7 phases
    phases = result.get("analysis_phases", {})
    if phases:
        print_7phases(phases)
    else:
        # Rétrocompatibilité ancien schéma
        recs = result.get("recommendations", [])
        print(f"\n  {BOLD}Recommandations :{RESET}")
        for r in recs:
            p = r.get("priority","?")
            print(f"    [{p}] {r.get('action','')}")

    lims = result.get("limitations", [])
    relevant = [l for l in lims if "not available" in l.lower()]
    if relevant:
        print(f"\n  {BOLD}{DIM}Limitations (données indisponibles) :{RESET}")
        for l in relevant:
            print(f"    {DIM}⚠ {l}{RESET}")

    # Vérification intégrité ML → LLM
    assert result["risk_score"] == prediction["risk_probability"], \
        f"INTEGRITY FAIL: risk_score modifié par le LLM !"
    assert result["risk_level"] == prediction["risk_level"], \
        f"INTEGRITY FAIL: risk_level modifié par le LLM !"
    assert result.get("risk_label") == prediction["risk_label"], \
        f"INTEGRITY FAIL: risk_label modifié par le LLM !"
    print(f"\n  {GREEN}✅ Intégrité ML → LLM : risk_score, risk_level, "
          f"risk_label inchangés{RESET}")


# ---------------------------------------------------------------------------
# Point d'entrée
# ---------------------------------------------------------------------------

def main():
    print(f"\n{BOLD}{'═'*65}{RESET}")
    print(f"{BOLD}  Pipeline complet : OSINT → XGBoost → SHAP → LLM (7 phases){RESET}")
    print(f"{BOLD}{'═'*65}{RESET}")
    print(f"  Provider : {YELLOW}MockLLMProvider{RESET} (aucun appel réseau)")
    print(f"  Modèle   : XGBoost ({ROOT}/data/models/xgb_model_final.joblib)")

    if not TEST_CSV.exists():
        print(f"{RED}Fichier test introuvable : {TEST_CSV}{RESET}")
        sys.exit(1)

    df = pd.read_csv(TEST_CSV, dtype=str)
    print(f"  Test set : {len(df)} cibles")

    engine = LLMRecommendationEngine(provider=MockLLMProvider())

    # Sélectionner 3 cibles représentatives : 1 CRITICAL/HIGH, 1 MEDIUM, 1 LOW
    df["_label_num"] = pd.to_numeric(df["label"], errors="coerce").fillna(0)
    df["_vt"] = pd.to_numeric(df.get("vt_malicious"), errors="coerce").fillna(0)
    df["_age"] = pd.to_numeric(df.get("domain_age_days"), errors="coerce")

    # Cible 1 : malveillante avec beaucoup de VT
    df1 = df[df["_label_num"]==1].sort_values("_vt", ascending=False)
    row1 = df1.iloc[0] if len(df1) > 0 else df.iloc[0]

    # Cible 2 : bénigne avec domain_age élevé
    df0 = df[df["_label_num"]==0].dropna(subset=["domain_age_days"])
    row2 = df0.sort_values("_age", ascending=False).iloc[0] if len(df0) > 0 else df.iloc[1]

    # Cible 3 : malveillante avec VT=None (test gestion données manquantes)
    df3 = df[(df["_label_num"]==1) & (df["vt_malicious"].isna())]
    row3 = df3.iloc[0] if len(df3) > 0 else df.iloc[2]

    targets = [
        (row1, int(row1["_label_num"])),
        (row2, int(row2["_label_num"])),
        (row3, int(row3["_label_num"])),
    ]

    for i, (row, true_label) in enumerate(targets, 1):
        run_demo_target(row, i, true_label, engine)

    print_separator()
    print(f"\n{BOLD}{GREEN}  Démonstration terminée.{RESET}")
    print(f"  Flux complet validé : XGBoost → SHAP → LLM (7 phases)")
    print(f"  Intégrité ML→LLM : risk_score, risk_level, risk_label préservés")
    print(f"{BOLD}{'═'*65}{RESET}\n")


if __name__ == "__main__":
    main()
