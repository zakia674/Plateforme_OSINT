import csv, io, re, collections
from datetime import datetime

IP_RE = re.compile(r'^\d{1,3}(\.\d{1,3}){3}$')

def parse_feodo(filepath):
    with open(filepath, encoding='utf-8') as f:
        content = f.read()

    raw_lines = content.splitlines()
    comment_lines = [l for l in raw_lines if l.startswith('#')]
    data_lines    = [l for l in raw_lines if not l.startswith('#') and l.strip()]

    end_line = next((l for l in comment_lines if 'END' in l and 'entries' in l), None)

    reader = csv.DictReader(io.StringIO('\n'.join(data_lines)))
    rows = list(reader)

    ips = [r.get('dst_ip', '').strip().strip('"') for r in rows]
    valid_ips   = [ip for ip in ips if IP_RE.match(ip)]
    invalid_ips = [ip for ip in ips if not IP_RE.match(ip)]
    unique_ips  = list(set(valid_ips))
    dups        = len(valid_ips) - len(unique_ips)

    dates = []
    for r in rows:
        d = r.get('first_seen_utc', '').strip().strip('"')
        try:
            dates.append(datetime.strptime(d[:19], '%Y-%m-%d %H:%M:%S'))
        except Exception:
            pass

    date_min = min(dates).strftime('%Y-%m-%d') if dates else 'N/A'
    date_max = max(dates).strftime('%Y-%m-%d') if dates else 'N/A'

    status_dist  = collections.Counter(r.get('c2_status', '').strip().strip('"') for r in rows)
    malware_dist = collections.Counter(r.get('malware', '').strip().strip('"') for r in rows)
    port_dist    = collections.Counter(r.get('dst_port', '').strip().strip('"') for r in rows)

    missing = {}
    for k in ['dst_ip', 'dst_port', 'c2_status', 'last_online', 'malware']:
        missing[k] = sum(1 for r in rows if not r.get(k, '').strip())

    return {
        'end_line'    : end_line,
        'total_rows'  : len(rows),
        'valid_ips'   : len(valid_ips),
        'unique_ips'  : len(unique_ips),
        'dups'        : dups,
        'invalid_ips' : invalid_ips[:5],
        'date_min'    : date_min,
        'date_max'    : date_max,
        'status_dist' : dict(status_dist),
        'malware_dist': dict(sorted(malware_dist.items(), key=lambda x: -x[1])),
        'port_dist'   : dict(sorted(port_dist.items(), key=lambda x: -x[1])[:10]),
        'missing'     : missing,
        'ip_set'      : set(unique_ips),
    }


f1 = parse_feodo('data/raw/feodo/ipblocklist (2).csv')
f2 = parse_feodo('data/raw/feodo/ipblocklist_aggressive (2).csv')

common  = f1['ip_set'] & f2['ip_set']
only_f1 = f1['ip_set'] - f2['ip_set']
only_f2 = f2['ip_set'] - f1['ip_set']
union   = f1['ip_set'] | f2['ip_set']


def print_feed(name, d):
    print(f"=== {name} ===")
    print(f"  Annonce (commentaire END)  : {d['end_line']}")
    print(f"  Lignes de donnees reelles  : {d['total_rows']}")
    print(f"  IP valides (format)        : {d['valid_ips']}")
    print(f"  IP uniques                 : {d['unique_ips']}")
    print(f"  Doublons                   : {d['dups']}")
    print(f"  IP invalides               : {len(d['invalid_ips'])}  {d['invalid_ips']}")
    print(f"  Dates first_seen_utc       : {d['date_min']} -> {d['date_max']}")
    print(f"  c2_status                  : {d['status_dist']}")
    print(f"  Malware (tous)             : {d['malware_dist']}")
    print(f"  Ports (top 10)             : {d['port_dist']}")
    print(f"  Valeurs manquantes         : {d['missing']}")
    print()


print_feed("Feed NORMAL       ipblocklist (2).csv", f1)
print_feed("Feed AGGRESSIVE   ipblocklist_aggressive (2).csv", f2)

print("=== COMPARAISON ===")
print(f"  IP communes aux deux feeds    : {len(common)}")
print(f"  IP uniquement dans NORMAL     : {len(only_f1)}")
print(f"  IP uniquement dans AGGRESSIVE : {len(only_f2)}")
print(f"  Union totale IP uniques       : {len(union)}")
