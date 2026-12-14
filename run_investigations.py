"""
Script de test des 7 investigations pour la démonstration PFE.
Lance le pipeline complet (scrapers + ML + LLM) sur chaque cible
et enregistre les résultats dans investigation_results.json.

Usage :
    python run_investigations.py
"""
import asyncio
import json
import sys
from pathlib import Path

# Ajouter le projet au path
sys.path.insert(0, str(Path(__file__).parent))

TARGETS = [
    {"value": "185.220.101.45",                          "type": "ip"},
    {"value": "paypal-secure-verify-account.com",        "type": "domain"},
    {"value": "github.com",                              "type": "domain"},
    {"value": "http://update-flashplayer.net/install.exe","type": "url"},
    {"value": "44d88612fea8a8f36de82e1278abb02f",        "type": "hash"},
    {"value": "johndoe",                                 "type": "username"},
    {"value": "test@mailinator.com",                     "type": "email"},
]

async def run_one(target_value: str, target_type: str) -> dict:
    from backend.api.main import run_scrapers
    from backend.ai.ml_bridge import run_ml_llm_pipeline

    print(f"\n{'='*60}")
    print(f"  Cible : {target_value}  ({target_type})")
    print(f"{'='*60}")

    try:
        print("  → Scraping OSINT...")
        scraper_results = await run_scrapers(target_type, target_value)
        print(f"  → {len(scraper_results)} source(s) collectée(s)")

        print("  → Pipeline ML + LLM...")
        ai = run_ml_llm_pipeline(
            target=target_value,
            target_type=target_type,
            scraper_results=scraper_results,
        )

        # Extraire les données clés
        risk_prob  = ai.get("risk_probability")
        risk_level = ai.get("risk_level", "UNKNOWN")
        risk_score = round(risk_prob * 100, 2) if risk_prob is not None else ai.get("osint_score")
        pipeline   = ai.get("pipeline_version", "?")

        # OSINT context
        ctx = ai.get("osint_context", {}) or {}
        vt_mal   = ctx.get("vt_malicious")
        abuse_sc = ctx.get("abuse_score")
        otx_p    = ctx.get("otx_pulse_count")
        otx_sc   = ctx.get("otx_risk_score")
        mal_fam  = ctx.get("malware_family")
        country  = ctx.get("country")
        isp      = ctx.get("isp")

        # LLM
        llm = ai.get("llm_analysis") or {}
        summary       = llm.get("user_explanation") or llm.get("summary") or ""
        action_phases = llm.get("analysis_phases") or {}
        recommander   = action_phases.get("recommander") or []
        key_findings  = llm.get("key_findings") or []

        # Score ML spécifique par type
        ip_ml     = ai.get("ip_ml") or {}
        domain_ml = ai.get("domain_ml") or {}
        url_ml    = ai.get("url_ml") or {}
        ml_score_raw = (
            ip_ml.get("ip_ml_score") or
            domain_ml.get("domain_ml_score") or
            url_ml.get("url_ml_score")
        )
        ml_score_pct = round(ml_score_raw * 100, 2) if ml_score_raw is not None else None

        # Fusion
        ip_dec    = ai.get("ip_decision") or {}
        final_level = ip_dec.get("final_level") or risk_level
        final_label = ip_dec.get("final_label", "")
        final_icon  = ip_dec.get("final_icon", "")
        osint_level = ip_dec.get("osint_level", "")
        divergence  = ip_dec.get("divergence", False)
        reason      = ip_dec.get("reason", "")

        result = {
            "target":        target_value,
            "type":          target_type,
            "pipeline":      pipeline,
            "risk_score":    risk_score,
            "risk_level":    risk_level,
            "final_level":   final_level,
            "final_label":   final_label,
            "final_icon":    final_icon,
            "osint_level":   osint_level,
            "ml_score_pct":  ml_score_pct,
            "divergence":    divergence,
            "reason":        reason,
            "osint": {
                "vt_malicious":     vt_mal,
                "abuse_score":      abuse_sc,
                "otx_pulse_count":  otx_p,
                "otx_risk_score":   otx_sc,
                "malware_family":   mal_fam,
                "country":          country,
                "isp":              isp,
            },
            "llm_summary":   summary[:500] if summary else "",
            "key_findings":  key_findings[:3],
            "nb_actions":    len(recommander),
            "sources_count": len(scraper_results),
            "error":         False,
        }

        print(f"  ✅ Score={risk_score}  Niveau={final_level}  ({final_label})")
        if vt_mal is not None: print(f"     VT malicious={vt_mal}")
        if abuse_sc is not None: print(f"     AbuseIPDB={abuse_sc}/100")
        if otx_p is not None: print(f"     OTX pulses={otx_p}")
        return result

    except Exception as e:
        print(f"  ❌ Erreur : {e}")
        import traceback; traceback.print_exc()
        return {
            "target": target_value,
            "type":   target_type,
            "error":  True,
            "error_message": str(e),
        }


async def main():
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass

    results = []
    for t in TARGETS:
        r = await run_one(t["value"], t["type"])
        results.append(r)

    # Sauvegarde JSON
    out = Path("investigation_results.json")
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n\n{'='*60}")
    print(f"  Résultats sauvegardés dans : {out.resolve()}")
    print(f"{'='*60}")

    # Résumé console
    print("\n  RÉCAPITULATIF\n")
    print(f"  {'Cible':<45} {'Type':<10} {'Score':>7} {'Niveau':<12} {'Verdict'}")
    print(f"  {'-'*45} {'-'*10} {'-'*7} {'-'*12} {'-'*20}")
    for r in results:
        if r.get("error"):
            print(f"  {r['target']:<45} {r['type']:<10} {'ERREUR':>7}")
        else:
            score = f"{r['risk_score']:.1f}" if r['risk_score'] is not None else "N/A"
            print(f"  {r['target']:<45} {r['type']:<10} {score:>7} {r['final_level']:<12} {r.get('final_label','')}")


if __name__ == "__main__":
    asyncio.run(main())
