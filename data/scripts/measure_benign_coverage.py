import pandas as pd

df = pd.read_csv('data/processed/ip_ml_features.csv')
b  = df[df['label'] == 0].copy()
m  = df[df['label'] == 1].copy()

print('=== ETAT ACTUEL ===')
print(f'Total benignes     : {len(b)}')
print(f'Total malveillantes: {len(m)}')
print()

asn_unk   = int((b['asn_type'] == 'unknown').sum())
no_rdns   = int((b['has_reverse_dns'] == 0).sum())
rdns_none = int((b['reverse_dns_pattern'] == 'none').sum())
both      = int(((b['asn_type'] == 'unknown') & (b['has_reverse_dns'] == 0)).sum())

print(f'Benignes asn_type=unknown  : {asn_unk}  ({asn_unk/len(b)*100:.1f}%)')
print(f'Benignes has_reverse_dns=0 : {no_rdns}  ({no_rdns/len(b)*100:.1f}%)')
print(f'Benignes rdns_pattern=none : {rdns_none}  ({rdns_none/len(b)*100:.1f}%)')
print(f'Benignes (unk AND no_rdns) : {both}')
print()

print('asn_type benignes :')
print(b['asn_type'].value_counts().to_string())
print()
print('asn_type malveillantes :')
print(m['asn_type'].value_counts().to_string())
print()
print('reverse_dns_pattern benignes :')
print(b['reverse_dns_pattern'].value_counts().to_string())
print()

needed_unk  = int(asn_unk * 0.5)
needed_rdns = int(no_rdns * 0.5)
print(f'Critere +50% asn_unk  : besoin de >= {needed_unk} nouvelles IP benignes unknown')
print(f'Critere +50% no_rdns  : besoin de >= {needed_rdns} nouvelles IP benignes sans PTR')
print()

# Tranco actuellement utilise
if 'domain_source' in b.columns:
    n_tranco = b['domain_source'].notna().sum()
    print(f'IP benignes avec domain_source : {n_tranco}')
print(f'Tranco top-5000 deja utilise -> rangs 5001-20000 disponibles pour extension')
