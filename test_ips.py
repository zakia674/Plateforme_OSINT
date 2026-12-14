"""
Test richesse OSINT sur plusieurs IPs candidates.
Mesure : VT + AbuseIPDB + OTX + Shodan remplis simultanement.
"""
import asyncio, sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

try:
    from dotenv import load_dotenv; load_dotenv()
except ImportError:
    pass

IPS = [
    "185.220.101.45",   # deja teste — baseline
    "91.92.109.196",
    "5.188.86.114",
    "194.165.16.11",
    "45.142.212.100",
    "23.106.215.118",
    "80.82.77.139",
]

async def test_ip(ip: str) -> dict:
    from backend.services.osint_cache import get_or_fetch
    from backend.models.database import SessionLocal
    from backend.scrapers.virustotal_scraper import VirusTotalScraper
    from backend.scrapers.abuseipdb_scraper import AbuseIPDBScraper
    from backend.scrapers.shodan_scraper import ShodanScraper
    from backend.scrapers.otx_scraper import OTXScraper
    from backend.ai.ip_model import predict_ip

    _db = SessionLocal()
    scrapers = []
    ctx = {}

    try:
        # VT
        try:
            vt = VirusTotalScraper()
            r, _ = await get_or_fetch(_db, ip, "ip", "virustotal", vt.process(ip))
            if r and r.get("status") == "success":
                scrapers.append(r)
                d = r.get("data", {})
                ctx["vt_malicious"]  = d.get("malicious", 0)
                ctx["vt_suspicious"] = d.get("suspicious", 0)
                ctx["country"]       = d.get("country")
        except Exception as e:
            ctx["vt_error"] = str(e)[:40]

        # AbuseIPDB
        try:
            abuse = AbuseIPDBScraper()
            r, _ = await get_or_fetch(_db, ip, "ip", "abuseipdb", abuse.process(ip))
            if r and r.get("status") == "success":
                scrapers.append(r)
                d = r.get("data", {})
                ctx["abuse_score"]    = d.get("abuse_confidence_score", 0)
                ctx["abuse_reports"]  = d.get("total_reports", 0)
                ctx["abuse_distinct"] = d.get("distinct_reporters", 0)
                ctx["is_tor"]         = d.get("is_tor", False)
                ctx["abuse_cats"]     = d.get("abuse_categories", [])
        except Exception as e:
            ctx["abuse_error"] = str(e)[:40]

        # Shodan
        try:
            shodan = ShodanScraper()
            r, _ = await get_or_fetch(_db, ip, "ip", "shodan", shodan.process(ip))
            if r and r.get("status") == "success":
                scrapers.append(r)
                d = r.get("data", {})
                ctx["ports"]       = d.get("ports", [])
                ctx["vulns"]       = d.get("vulnerabilities", [])
                ctx["org"]         = d.get("org", "")
                ctx["isp"]         = d.get("isp", "")
                ctx["shodan_country"] = d.get("country", "")
        except Exception as e:
            ctx["shodan_error"] = str(e)[:40]

        # OTX
        try:
            otx = OTXScraper()
            if otx.api_key:
                def _wrap(raw):
                    score = raw.get("otx_risk_score", 0) if isinstance(raw, dict) else 0
                    return {"status": "success", "target": ip, "source": "OTXScraper",
                            "data": {**(raw if isinstance(raw, dict) else {}),
                                     "risk_score": score}}
                r, _ = await get_or_fetch(_db, ip, "ip", "alienvault_otx", otx.query_ip(ip))
                if r and r.get("status") == "success":
                    scrapers.append(r)
                    d = r.get("data", {})
                    ctx["otx_pulses"]  = d.get("otx_pulse_count", 0)
                    ctx["otx_score"]   = d.get("otx_risk_score", 0)
                    ctx["malware_fam"] = d.get("malware_family", "")
        except Exception as e:
            ctx["otx_error"] = str(e)[:40]

    finally:
        _db.close()

    # ML
    try:
        ml = predict_ip(ip)
        ctx["ml_score"] = round((ml.get("ip_ml_score") or 0) * 100, 2)
        ctx["ml_level"] = ml.get("ip_ml_level", "?")
    except Exception as e:
        ctx["ml_error"] = str(e)[:40]

    # Score richesse
    richness = sum([
        1 if ctx.get("vt_malicious", 0) > 0 else 0,
        1 if ctx.get("abuse_score", 0) > 0 else 0,
        1 if ctx.get("abuse_reports", 0) > 0 else 0,
        1 if ctx.get("otx_pulses", 0) > 0 else 0,
        1 if ctx.get("ports") else 0,
        1 if ctx.get("malware_fam") else 0,
    ])

    result = {"ip": ip, "richness": richness, "sources": len(scrapers), **ctx}

    print(f"  {'['+str(richness)+'/6]':<8} {ip:<22} "
          f"ML={ctx.get('ml_score','?'):>6}/100 {ctx.get('ml_level','?'):<9} | "
          f"VT={ctx.get('vt_malicious','-')} "
          f"Abuse={ctx.get('abuse_score','-')}/100 ({ctx.get('abuse_reports',0)} rep) "
          f"OTX={ctx.get('otx_pulses','-')} "
          f"Ports={len(ctx.get('ports',[]))} "
          f"TOR={ctx.get('is_tor','-')} "
          f"Malware={ctx.get('malware_fam','-') or '-'}")
    return result


async def main():
    print(f"\n{'='*100}")
    print("  TEST RICHESSE OSINT — ADRESSES IP")
    print(f"{'='*100}")
    print(f"  {'Richesse':<8} {'IP':<22} {'ML':>6}      {'Level':<9} | VT  Abuse        OTX  Ports TOR  Malware")
    print(f"  {'-'*90}")

    results = []
    for ip in IPS:
        r = await test_ip(ip)
        results.append(r)
        await asyncio.sleep(1)

    results.sort(key=lambda x: (x.get("richness", 0),
                                 x.get("vt_malicious", 0) + x.get("abuse_score", 0)/100),
                 reverse=True)

    print(f"\n{'='*100}")
    print("  CLASSEMENT FINAL")
    print(f"{'='*100}")
    for i, r in enumerate(results, 1):
        print(f"\n  #{i} ★ {r['ip']}")
        print(f"     Richesse OSINT : {r['richness']}/6 sources actives")
        print(f"     ML Score       : {r.get('ml_score','?')}/100  ({r.get('ml_level','?')})")
        print(f"     VirusTotal     : {r.get('vt_malicious',0)} malveillants / {r.get('vt_suspicious',0)} suspects")
        print(f"     AbuseIPDB      : score={r.get('abuse_score',0)}/100  "
              f"signalements={r.get('abuse_reports',0)}  reporters={r.get('abuse_distinct',0)}")
        print(f"     Is TOR         : {r.get('is_tor', False)}")
        print(f"     Catégories     : {', '.join(r.get('abuse_cats',[])[:4]) or 'N/A'}")
        print(f"     OTX pulses     : {r.get('otx_pulses',0)}  score={r.get('otx_score',0)}/100")
        print(f"     Malware family : {r.get('malware_fam','N/A') or 'N/A'}")
        print(f"     Shodan ports   : {r.get('ports',[])[:8]}")
        print(f"     Org/ISP        : {r.get('org','N/A')} / {r.get('isp','N/A')}")
        print(f"     Pays           : {r.get('shodan_country') or r.get('country','N/A')}")

    best = results[0]
    print(f"\n{'='*100}")
    print(f"  MEILLEURE IP : {best['ip']}  (richesse={best['richness']}/6)")
    print(f"{'='*100}\n")

    Path("ip_richness_results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Résultats sauvegardés → ip_richness_results.json")


asyncio.run(main())
