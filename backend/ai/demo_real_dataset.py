"""
Démonstration du LLM Recommendation Engine avec de vraies données OSINT.
Source : data/datasets/dataset_osint.csv

IMPORTANT :
- Aucun appel réseau. Aucune modification du dataset.
- Le risk_score et le risk_level utilisés ici sont des valeurs de démonstration
  explicites. Ils ne proviennent PAS d'un modèle ML (non encore entraîné).
- Le LLM Recommendation Engine validé est utilisé tel quel, via MockLLMProvider.
"""

import json
import math
import sys
import os
from pathlib import Path

import pandas as pd

# Résolution du chemin racine du projet
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from backend.ai.llm_recommender import LLMRecommendationEngine, MockLLMProvider

# ---------------------------------------------------------------------------
# Constantes
# ---------------------------------------------------------------------------

DATASET_PATH = ROOT / "data" / "datasets" / "dataset_osint.csv"

GREEN  = "\033[92m"
CYAN   = "\033[96m"
YELLOW = "\033[93m"
RED    = "\033[91m"
BOLD   = "\033[1m"
DIM    = "\033[2m"
RESET  = "\033[0m"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _safe(val):
    """Retourne None si la valeur est NaN/NaT, sinon la valeur native Python."""
    try:
        if val is None:
            return None
        if isinstance(val, float) and math.isnan(val):
            return None
        # Conversion des types numpy en types Python natifs
        if hasattr(val, 'item'):
            return val.item()
        return val
    except Exception:
        return None


def _ports_count(ports_val) -> int | None:
    """Compte le nombre de ports depuis une chaîne '80|443|22'."""
    v = _safe(ports_val)
    if v is None:
        return None
    return len(str(v).split("|"))


def row_to_threat_data(row: pd.Series, risk_score: float, risk_level: str) -> dict:
    """
    Construit le dictionnaire threat_data attendu par LLMRecommendationEngine
    à partir d'une ligne du dataset.
    """
    return {
        "target":      str(row["target"]),
        "target_type": str(row["target_type"]),
        "risk_score":  risk_score,
        "risk_level":  risk_level,
        "indicators": {
            "vt_malicious":                   _safe(row.get("vt_malicious")),
            "vt_suspicious":                  _safe(row.get("vt_suspicious")),
            "abuse_score":                    _safe(row.get("abuse_score")),
            "abuse_reports":                  _safe(row.get("abuse_reports")),
            "ports_open":                     _ports_count(row.get("ports_open")),
            "vulnerability_count":            _safe(row.get("vulnerability_count")),
            "critical_vulnerability_count":   _safe(row.get("critical_vulnerability_count")),
            "high_vulnerability_count":       _safe(row.get("high_vulnerability_count")),
            "max_cvss":                       _safe(row.get("max_cvss")),
            "average_cvss":                   _safe(row.get("average_cvss")),
            "kev_count":                      _safe(row.get("kev_count")),
            "has_known_exploited_vulnerability": _safe(row.get("has_known_exploited_vulnerability")),
            "recently_created":               _safe(row.get("recently_created")),
        },
    }


def select_best_label1(df: pd.DataFrame) -> pd.Series:
    """
    Sélectionne automatiquement la cible label=1 la plus intéressante :
    maximum d'indicateurs remplis, puis tri par abuse_score et vt_malicious.
    """
    key_cols = [
        "vt_malicious", "abuse_score", "max_cvss", "kev_count",
        "has_known_exploited_vulnerability", "vulnerability_count",
    ]
    df1 = df[df["label"] == 1].copy()
    df1["_filled"]    = df1[key_cols].notna().sum(axis=1)
    df1["_abuse"]     = df1["abuse_score"].fillna(0)
    df1["_vt"]        = df1["vt_malicious"].fillna(0)
    df1["_kev"]       = df1["kev_count"].fillna(0)
    best = df1.sort_values(["_filled", "_abuse", "_vt", "_kev"], ascending=False)
    return best.iloc[0]


def select_best_label0(df: pd.DataFrame) -> pd.Series:
    """
    Sélectionne automatiquement la cible label=0 avec le plus d'indicateurs
    remplis pour une démonstration représentative.
    """
    key_cols = ["vt_malicious", "abuse_score", "ports_open", "vt_suspicious"]
    df0 = df[df["label"] == 0].copy()
    df0["_filled"] = df0[key_cols].notna().sum(axis=1)
    best = df0.sort_values("_filled", ascending=False)
    return best.iloc[0]


def assign_demo_risk(row: pd.Series) -> tuple[float, str]:
    """
    Attribue un risk_score et risk_level de démonstration cohérents
    avec les indicateurs observés.
    Ces valeurs sont EXPLICITEMENT des valeurs de démonstration —
    elles ne proviennent pas d'un modèle ML.
    """
    vt    = _safe(row.get("vt_malicious")) or 0
    abuse = _safe(row.get("abuse_score")) or 0
    kev   = _safe(row.get("has_known_exploited_vulnerability"))
    cvss  = _safe(row.get("max_cvss")) or 0
    label = int(row.get("label", 0))

    if label == 0:
        score = round(min(0.05 + (vt * 0.01) + (abuse * 0.001), 0.30), 2)
        level = "LOW"
    elif kev and cvss >= 9.0:
        score, level = 0.95, "CRITICAL"
    elif kev or (vt >= 15 and abuse >= 80):
        score, level = 0.88, "HIGH"
    elif vt >= 10 or abuse >= 60:
        score, level = 0.72, "HIGH"
    else:
        score, level = 0.55, "MEDIUM"

    return score, level


# ---------------------------------------------------------------------------
# Affichage
# ---------------------------------------------------------------------------

def print_section(title: str):
    print(f"\n{BOLD}{CYAN}{'─'*60}{RESET}")
    print(f"{BOLD}{CYAN}  {title}{RESET}")
    print(f"{BOLD}{CYAN}{'─'*60}{RESET}")


def print_indicators(indicators: dict):
    label_map = {
        "vt_malicious":                   "VirusTotal malicious engines",
        "vt_suspicious":                  "VirusTotal suspicious engines",
        "abuse_score":                    "AbuseIPDB confidence score (/100)",
        "abuse_reports":                  "AbuseIPDB total reports",
        "ports_open":                     "Open ports (count)",
        "vulnerability_count":            "Total vulnerabilities",
        "critical_vulnerability_count":   "Critical vulnerabilities",
        "high_vulnerability_count":       "High vulnerabilities",
        "max_cvss":                       "Max CVSS score",
        "average_cvss":                   "Average CVSS score",
        "kev_count":                      "CISA KEV entries",
        "has_known_exploited_vulnerability": "Known exploited vuln (KEV)",
        "recently_created":               "Recently registered",
    }
    for key, label in label_map.items():
        val = indicators.get(key)
        display = f"{DIM}N/A (indisponible){RESET}" if val is None else f"{val}"
        print(f"    {label:<42} {display}")


def print_recommendations(recommendations: list):
    priority_colors = {
        "URGENT": RED,
        "HIGH":   YELLOW,
        "MEDIUM": CYAN,
        "LOW":    GREEN,
    }
    for i, rec in enumerate(recommendations, 1):
        p = rec.get("priority", "?")
        color = priority_colors.get(p, RESET)
        print(f"\n  [{i}] {color}{BOLD}[{p}]{RESET}")
        print(f"      Action  : {rec.get('action', '')}")
        print(f"      Raison  : {DIM}{rec.get('reason', '')}{RESET}")


def run_demo(df: pd.DataFrame, row: pd.Series, demo_num: int, label: int):
    risk_score, risk_level = assign_demo_risk(row)

    tag = f"DÉMO {demo_num} — label={label} | {row['target_type'].upper()}"
    print_section(tag)

    print(f"\n  {BOLD}Cible       :{RESET} {row['target']}")
    print(f"  {BOLD}Type        :{RESET} {row['target_type']}")
    print(f"  {BOLD}Dataset label:{RESET} {label}")
    print(f"\n  {BOLD}{YELLOW}⚠  Risk Score / Risk Level — valeurs de DÉMONSTRATION{RESET}")
    print(f"     (le modèle ML n'est pas encore entraîné)")
    print(f"  {BOLD}Risk Score  :{RESET} {risk_score}")
    print(f"  {BOLD}Risk Level  :{RESET} {risk_level}")

    print(f"\n  {BOLD}Indicateurs OSINT :{RESET}")
    threat_data = row_to_threat_data(row, risk_score, risk_level)
    print_indicators(threat_data["indicators"])

    # Génération des recommandations
    engine = LLMRecommendationEngine(provider=MockLLMProvider())
    result = engine.generate_recommendation(threat_data)

    if result.get("error"):
        print(f"\n  {RED}Erreur : {result.get('error_message')}{RESET}")
        return

    print(f"\n  {BOLD}Résumé :{RESET}")
    print(f"    {result.get('summary', '')}")

    print(f"\n  {BOLD}Key Findings :{RESET}")
    for finding in result.get("key_findings", []):
        print(f"    • {finding}")

    print(f"\n  {BOLD}Recommandations :{RESET}")
    print_recommendations(result.get("recommendations", []))

    limitations = result.get("limitations", [])
    relevant_lims = [l for l in limitations if "not available" in l.lower() or "indisponible" in l.lower()]
    if relevant_lims:
        print(f"\n  {BOLD}{DIM}Limitations (indicateurs indisponibles) :{RESET}")
        for lim in relevant_lims:
            print(f"    {DIM}⚠ {lim}{RESET}")

    print(f"\n  {DIM}JSON complet :{RESET}")
    print(json.dumps(result, ensure_ascii=False, indent=4))


# ---------------------------------------------------------------------------
# Point d'entrée
# ---------------------------------------------------------------------------

def main():
    print(f"\n{BOLD}{'='*60}{RESET}")
    print(f"{BOLD}  LLM Recommendation Engine — Démonstration Dataset Réel{RESET}")
    print(f"{BOLD}{'='*60}{RESET}")
    print(f"  Source : {DATASET_PATH.relative_to(ROOT)}")

    if not DATASET_PATH.exists():
        print(f"{RED}Fichier dataset introuvable : {DATASET_PATH}{RESET}")
        sys.exit(1)

    df = pd.read_csv(DATASET_PATH)
    print(f"  Lignes : {len(df)} | label=1 : {(df['label']==1).sum()} | label=0 : {(df['label']==0).sum()}")

    # --- DÉMO 1 : cible malveillante label=1 ---
    row1 = select_best_label1(df)
    run_demo(df, row1, demo_num=1, label=1)

    # --- DÉMO 2 : cible bénigne label=0 ---
    row0 = select_best_label0(df)
    run_demo(df, row0, demo_num=2, label=0)

    print(f"\n{BOLD}{'='*60}{RESET}")
    print(f"{GREEN}{BOLD}  Démonstration terminée.{RESET}")
    print(f"{DIM}  Prochaine étape : connecter le modèle ML pour remplacer")
    print(f"  les risk_score/risk_level de démonstration par les prédictions réelles.{RESET}")
    print(f"{BOLD}{'='*60}{RESET}\n")


if __name__ == "__main__":
    main()
