"""
backend/ai/demo_full_pipeline.py — Démonstration pipeline complet
Flux : OSINT scrapers simulés → XGBoost → SHAP → LLM (MockProvider) → ai_analysis

3 cibles testées :
  1. IP malveillante  (vt_malicious=12, abuse_score=85)
  2. Domaine récent   (domain_age_days=15, vt_malicious=3)
  3. URL bénigne      (vt_malicious=0, domain_age_days=2190)

Aucun appel réseau. Aucune modification du dataset.
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from backend.ai.ml_bridge import run_ml_llm_pipeline

# ---------------------------------------------------------------------------
# Couleurs console
# ---------------------------------------------------------------------------
G = "\033[92m"; C = "\033[96m"; Y = "\033[93m"; R = "\033[91m"
B = "\033[1m";  D = "\033[2m";  X = "\033[0m"

LEVEL_COLOR = {"CRITICAL": R, "HIGH": Y, "MEDIUM": C, "LOW": G}
PRIO_COLOR  = {"URGENT": R,   "HIGH": Y, "MEDIUM": C, "LOW": G}


def sep(title=""):
    w = 68
    if title:
        print(f"\n{B}{C}{'═'*w}{X}")
        print(f"{B}{C}  {title}{X}")
        print(f"{B}{C}{'═'*w}{X}")
    else:
        print(f"{D}{'─'*w}{X}")


def wrap(text: str, indent: int = 4, width: int = 88) -> str:
    words = text.split()
    lines, line = [], []
    for w in words:
        line.append(w)
        if len(" ".join(line)) > width:
            lines.append(" " * indent + " ".join(line[:-1]))
            line = [w]
    if line:
        lines.append(" " * indent + " ".join(line))
    return "\n".join(lines)


def print_ai_analysis(ai: dict):
    lc = LEVEL_COLOR.get(ai["risk_level"], X)
    print(f"\n  {B}Risk Probability :{X} {ai['risk_probability']:.6f}")
    print(f"  {B}Risk Label       :{X} {'MALVEILLANT' if ai['risk_label'] == 1 else 'BÉNIN'} ({ai['risk_label']})")
    print(f"  {B}Risk Level       :{X} {lc}{B}{ai['risk_level']}{X}")

    print(f"\n  {B}Features envoyées au modèle XGBoost :{X}")
    for k, v in ai["features_used"].items():
        disp = f"{D}N/A{X}" if v is None else str(v)
        print(f"    {k:<25} {disp}")

    if ai["missing_features"]:
        print(f"\n  {D}⚠ Features manquantes (NaN) : {', '.join(ai['missing_features'])}{X}")

    print(f"\n  {B}Contributions SHAP (top 3 — prédiction locale) :{X}")
    for c in ai["shap_contributions"]:
        val_s = str(c["value"]) if c["value"] is not None else "N/A"
        sv    = c["shap_value"]
        col   = R if sv > 0 else G
        arrow = "↑" if sv > 0 else "↓"
        print(f"    {c['feature']:<25} val={val_s:<10}  {col}{arrow} SHAP={sv:+.4f}{X}  {c['direction']}")

    llm = ai.get("llm_analysis")
    if not llm:
        err = ai.get("llm_error", "inconnu")
        print(f"\n  {R}LLM indisponible : {err}{X}")
        return

    print(f"\n  {B}Résumé LLM :{X}")
    for sentence in llm.get("summary", "").split(". "):
        s = sentence.strip().rstrip(".")
        if s:
            print(f"    {s}.")

    phases = llm.get("analysis_phases", {})
    phase_labels = [
        ("identifier",  "IDENTIFIER"),
        ("investiguer", "INVESTIGUER"),
        ("evaluer",     "ÉVALUER"),
        ("prioriser",   "PRIORISER"),
        ("recommander", "RECOMMANDER"),
        ("remedier",    "REMÉDIER"),
        ("verifier",    "VÉRIFIER"),
    ]

    for key, label in phase_labels:
        val = phases.get(key)
        if val is None:
            continue
        print(f"\n  {B}[{label}]{X}")
        if isinstance(val, str):
            print(wrap(val, indent=4))
        elif isinstance(val, list):
            for i, item in enumerate(val, 1):
                if isinstance(item, dict):
                    action   = item.get("action") or item.get("step", "")
                    priority = (item.get("priority") or "").strip().upper()
                    reason   = item.get("reason") or item.get("tool_or_method", "")
                    pc       = PRIO_COLOR.get(priority, X) if priority else X
                    prefix   = f"{pc}[{priority}]{X} " if priority else ""
                    print(f"    {i}. {prefix}{action}")
                    if reason:
                        print(f"       {D}↳ {reason}{X}")
                else:
                    print(f"    {i}. {item}")

    findings = llm.get("key_findings", [])
    if findings:
        print(f"\n  {B}Key Findings :{X}")
        for f in findings:
            print(f"    • {f}")

    lims = [l for l in llm.get("limitations", []) if "not available" in l.lower()]
    if lims:
        print(f"\n  {D}Limitations (données indisponibles) :{X}")
        for l in lims:
            print(f"    {D}⚠ {l}{X}")

    # Vérification intégrité ML → LLM
    assert llm["risk_score"]  == ai["risk_probability"], "INTEGRITY FAIL: risk_score modifié"
    assert llm["risk_level"]  == ai["risk_level"],       "INTEGRITY FAIL: risk_level modifié"
    assert llm.get("risk_label") == ai["risk_label"],    "INTEGRITY FAIL: risk_label modifié"
    print(f"\n  {G}✅ Intégrité ML→LLM : risk_probability, risk_level, risk_label inchangés{X}")


# ---------------------------------------------------------------------------
# Fixtures scrapers simulés
# ---------------------------------------------------------------------------

def make_vt(malicious, suspicious, country="US"):
    return {"source": "virustotal", "data_type": "ip_scan",
            "result": {"status": "success", "data": {
                "malicious": malicious, "suspicious": suspicious, "country": country}}}

def make_whois(age_days, registrar="NameCheap"):
    return {"source": "whois", "data_type": "domain_registration",
            "result": {"status": "success", "data": {
                "domain_age_days": age_days, "registrar": registrar,
                "recently_created": age_days < 30}}}

def make_shodan(ports, org="OVH SAS", vulns=0, max_cvss=None):
    return {"source": "shodan", "data_type": "ip_scan",
            "result": {"status": "success", "data": {
                "ports": ports, "org": org, "country": "FR",
                "vulnerability_count": vulns, "max_cvss": max_cvss}}}

def make_abuse(score, reports):
    return {"source": "abuseipdb", "data_type": "abuse_report",
            "result": {"status": "success", "data": {
                "abuse_confidence_score": score, "total_reports": reports}}}


# ---------------------------------------------------------------------------
# Point d'entrée
# ---------------------------------------------------------------------------

def main():
    sep("Pipeline OSINT → XGBoost → SHAP → LLM (7 phases) — Démonstration")
    print(f"  Provider : {Y}MockLLMProvider{X} (aucun appel réseau)")
    print(f"  Modèle   : XGBoost — xgb_model_final.joblib")

    cases = [
        # ── Cible 1 : IP malveillante ────────────────────────────────────────
        {
            "label":   "IP malveillante (vt=12, abuse=85, 7 ports)",
            "target":  "185.220.101.45",
            "t_type":  "ip",
            "scrapers": [
                make_vt(12, 5, country="RU"),
                make_shodan([22, 80, 443, 8080, 3389, 21, 23], org="Serverius", vulns=3, max_cvss=9.8),
                make_abuse(85.0, 120),
            ],
        },
        # ── Cible 2 : Domaine récemment créé ────────────────────────────────
        {
            "label":   "Domaine récent (age=15j, vt=3)",
            "target":  "secure-update-now.info",
            "t_type":  "domain",
            "scrapers": [
                make_vt(3, 2),
                make_whois(15.0, registrar="PDR Ltd."),
                make_abuse(30.0, 5),
            ],
        },
        # ── Cible 3 : URL bénigne ────────────────────────────────────────────
        {
            "label":   "URL bénigne (vt=0, domaine=2190j)",
            "target":  "https://www.google.com/search?q=osint",
            "t_type":  "url",
            "scrapers": [
                make_vt(0, 0, country="US"),
                make_whois(2190.0, registrar="MarkMonitor"),
                make_abuse(0.0, 0),
            ],
        },
    ]

    for i, case in enumerate(cases, 1):
        sep(f"CIBLE {i}/{len(cases)} — {case['t_type'].upper()} : {case['target']}")
        print(f"  {D}{case['label']}{X}")

        ai = run_ml_llm_pipeline(
            target=case["target"],
            target_type=case["t_type"],
            scraper_results=case["scrapers"],
        )

        if ai.get("error") and ai.get("risk_probability") == 0.0:
            print(f"  {R}Erreur pipeline : {ai.get('error_message')}{X}")
            continue

        print_ai_analysis(ai)

    sep()
    print(f"\n{B}{G}  Démonstration terminée.{X}")
    print(f"  3 cibles traitées : IP · Domaine · URL")
    print(f"  Flux validé : XGBoost → SHAP → LLM (7 phases) → ai_analysis")
    print(f"{B}{'═'*68}{X}\n")


if __name__ == "__main__":
    main()
