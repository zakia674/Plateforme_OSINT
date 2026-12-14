"""
Test rapide des domaines candidats — mesure la richesse OSINT de chaque domaine.
Critère : max(vt_malicious + otx_pulses + urlhaus_count + whois_age_signal)
"""
import asyncio, sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

DOMAINS = [
    "bazarloader.com",
    "qakbot-malware.net",
    "secure-bnpparibas-account.com",
    "amazon-account-suspended-verify.com",
    "redline-stealer.ru",
    "dridex-c2-panel.com",
]

async def test_domain(domain: str) -> dict:
    from backend.ai.ml_bridge import run_ml_llm_pipeline
    import warnings
    warnings.filterwarnings("ignore", category=RuntimeWarning)

    try:
        # Appel direct des scrapers sans passer par run_scrapers (évite RuntimeWarning coroutines)
        from backend.services.osint_cache import get_or_fetch
        from backend.models.database import SessionLocal
        from backend.scrapers.virustotal_scraper import VirusTotalScraper
        from backend.scrapers.whois_scraper import WhoisScraper

        _db = SessionLocal()
        scrapers = []
        try:
            vt = VirusTotalScraper()
            result_vt, cs_vt = await get_or_fetch(_db, domain, "domain", "virustotal",
                                                   vt.process_domain(domain))
            if result_vt:
                scrapers.append({"source": "virustotal", "data_type": "domain_scan",
                                  "result": result_vt, "cache_status": cs_vt})

            whois = WhoisScraper()
            result_w, cs_w = await get_or_fetch(_db, domain, "domain", "whois",
                                                 whois.process(domain))
            if result_w:
                scrapers.append({"source": "whois", "data_type": "domain_registration",
                                  "result": result_w, "cache_status": cs_w})

            # OTX
            try:
                from backend.scrapers.otx_scraper import OTXScraper
                otx = OTXScraper()
                if otx.api_key:
                    result_o, cs_o = await get_or_fetch(_db, domain, "domain", "alienvault_otx",
                                                         otx.query_domain(domain))
                    if result_o:
                        scrapers.append({"source": "alienvault_otx",
                                          "data_type": "threat_intelligence",
                                          "result": result_o, "cache_status": cs_o})
            except Exception:
                pass

            # URLhaus
            try:
                from backend.scrapers.urlhaus_scraper import URLhausScraper
                urlhaus = URLhausScraper()
                result_u, cs_u = await get_or_fetch(_db, domain, "domain", "urlhaus",
                                                     urlhaus.query(domain))
                if result_u:
                    scrapers.append({"source": "urlhaus", "data_type": "malicious_urls",
                                      "result": result_u, "cache_status": cs_u})
            except Exception:
                pass

        finally:
            _db.close()
        ai = run_ml_llm_pipeline(target=domain, target_type="domain",
                                  scraper_results=scrapers, llm_provider=None)
        ctx = ai.get("osint_context", {}) or {}

        vt_mal   = ctx.get("vt_malicious") or 0
        vt_sus   = ctx.get("vt_suspicious") or 0
        otx_p    = ctx.get("otx_pulse_count") or 0
        otx_sc   = ctx.get("otx_risk_score") or 0
        mal_fam  = ctx.get("malware_family") or ""
        urlhaus  = ctx.get("urlhaus_url_count") or 0
        recent   = ctx.get("recently_created")
        registrar= ctx.get("registrar") or ""

        domain_ml = ai.get("domain_ml") or {}
        ml_score  = round((domain_ml.get("domain_ml_score") or 0) * 100, 2)
        ml_level  = domain_ml.get("domain_ml_level", "?")

        # Score de richesse OSINT (plus c'est élevé, plus les sources sont remplies)
        richness = (
            (1 if vt_mal > 0 else 0) +
            (1 if vt_sus > 0 else 0) +
            (1 if otx_p > 0 else 0) +
            (1 if mal_fam else 0) +
            (1 if urlhaus > 0 else 0) +
            (1 if registrar else 0)
        )

        r = {
            "domain":    domain,
            "ml_score":  ml_score,
            "ml_level":  ml_level,
            "vt_mal":    vt_mal,
            "vt_sus":    vt_sus,
            "otx_pulses": otx_p,
            "otx_score": otx_sc,
            "malware":   mal_fam,
            "urlhaus":   urlhaus,
            "registrar": registrar[:40] if registrar else "",
            "recently":  recent,
            "richness":  richness,
            "sources":   len(scrapers),
        }
        print(f"  ✅ {domain:<45} ML={ml_score:>6}/100 {ml_level:<9} "
              f"VT={vt_mal} OTX={otx_p} MAL={mal_fam[:20]:<20} "
              f"URLhaus={urlhaus}  richness={richness}/6")
        return r

    except Exception as e:
        print(f"  ❌ {domain:<45} ERREUR: {e}")
        return {"domain": domain, "error": str(e), "richness": -1}


async def main():
    try:
        from dotenv import load_dotenv; load_dotenv()
    except ImportError:
        pass

    print(f"\n{'='*80}")
    print("  TEST RICHESSE OSINT — DOMAINES")
    print(f"{'='*80}\n")

    results = []
    for d in DOMAINS:
        r = await test_domain(d)
        results.append(r)
        await asyncio.sleep(2)  # éviter rate limit

    # Trier par richesse décroissante
    results.sort(key=lambda x: (x.get("richness", -1), x.get("ml_score", 0)), reverse=True)

    print(f"\n{'='*80}")
    print("  CLASSEMENT PAR RICHESSE OSINT")
    print(f"{'='*80}")
    for i, r in enumerate(results, 1):
        if r.get("error"):
            print(f"  #{i} {r['domain']} — ERREUR")
            continue
        print(f"\n  #{i} ★ {r['domain']}")
        print(f"     ML Score   : {r['ml_score']}/100  ({r['ml_level']})")
        print(f"     VT         : malveillants={r['vt_mal']}  suspects={r['vt_sus']}")
        print(f"     OTX        : pulses={r['otx_pulses']}  score={r['otx_score']}/100")
        print(f"     Malware    : {r['malware'] or 'N/A'}")
        print(f"     URLhaus    : {r['urlhaus']} URL(s)")
        print(f"     Registrar  : {r['registrar'] or 'N/A'}")
        print(f"     Richesse   : {r['richness']}/6 sources remplies")

    best = results[0] if results else None
    if best and not best.get("error"):
        print(f"\n{'='*80}")
        print(f"  RECOMMANDATION : {best['domain']}")
        print(f"  → Richesse OSINT = {best['richness']}/6")
        print(f"  → ML Score = {best['ml_score']}/100 ({best['ml_level']})")
        print(f"{'='*80}\n")

    Path("domain_richness_results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

if __name__ == "__main__":
    asyncio.run(main())
