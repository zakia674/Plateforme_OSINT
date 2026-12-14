import json
from pathlib import Path

data = json.loads(Path('domain_richness_results.json').read_text(encoding='utf-8'))
for r in sorted(data, key=lambda x: x.get('richness', -1), reverse=True):
    if r.get('error'):
        print(f"ERREUR: {r['domain']} - {r['error'][:80]}")
    else:
        print(f"DOMAINE: {r['domain']}")
        print(f"  ML score  = {r['ml_score']}/100  ({r['ml_level']})")
        print(f"  Richesse  = {r['richness']}/6 sources remplies")
        print(f"  VT_mal    = {r['vt_mal']}   VT_sus = {r['vt_sus']}")
        print(f"  OTX       = {r['otx_pulses']} pulses  score={r['otx_score']}/100")
        print(f"  URLhaus   = {r['urlhaus']} URL(s)")
        print(f"  Malware   = {r['malware'] or 'N/A'}")
        print(f"  Registrar = {r['registrar'] or 'N/A'}")
        print()
