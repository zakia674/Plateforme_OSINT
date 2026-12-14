import pandas as pd

raw = pd.read_csv('data/datasets/test_fix2_raw.csv', dtype=str)
cur = pd.read_csv('data/datasets/test_fix2.csv', dtype=str)

print('=== VERIFICATION DOUBLE WRITE ===')
print(f'Rows dans raw        : {len(raw)}')
print(f'Rows dans cur        : {len(cur)}')
print()

exact_dupes = raw.duplicated().sum()
key_dupes   = raw.duplicated(subset=['target_type','target']).sum()
print(f'Doublons exacts dans raw           : {exact_dupes}')
print(f'Doublons par (target_type,target)  : {key_dupes}')
print()

print('Contenu du raw :')
for _, r in raw[['target_type','target','source','label','collected_at']].iterrows():
    tt  = r['target_type']
    tgt = r['target']
    src = r['source']
    lbl = r['label']
    cat = r['collected_at']
    print(f'  {tt:<6}  {tgt:<38}  src={src}  lbl={lbl}  {cat}')

print()
print('Champs TI label=0 (doivent tous etre None/vide) :')
l0 = raw[raw['label'] == '0']
for col in ['malware_family', 'threat_type', 'confidence_level', 'tags', 'first_seen']:
    non_empty = (l0[col].astype(str).str.strip().str.len() > 0).sum()
    status = 'OK' if non_empty == 0 else 'PROBLEME'
    print(f'  {col:<25}  non-empty={non_empty}  [{status}]')

print()
print('Distribution target_type x label :')
print(cur.groupby(['target_type', 'label']).size().unstack(fill_value=0).to_string())

print()
print('None vs vide par target_type :')
for _, r in cur.iterrows():
    tt = r['target_type']
    if tt == 'ip':
        print(f'  ip   {r["target"]:<22}  ports_open={repr(r["ports_open"][:20] if isinstance(r["ports_open"],str) else r["ports_open"])}  abuse={repr(r["abuse_score"])}  vt_mal={repr(r["vt_malicious"])}')
    elif tt == 'url':
        tgt = r['target']
        print(f'  url  {tgt[:38]:<40}  domain_age={repr(r["domain_age_days"])}  vt_mal={repr(r["vt_malicious"])}')
