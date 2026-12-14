import warnings
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap
import joblib
import os

OUT = 'data/figures/pfe'
os.makedirs(OUT, exist_ok=True)

# ═══════════════════════════════════════════════════════════
# DATA — IP feature importances from joblib
# ═══════════════════════════════════════════════════════════
obj_ip  = joblib.load('data/models/ip_best_model_tuned.joblib')
clf_ip  = obj_ip['pipeline'].named_steps['clf']
prep_ip = obj_ip['pipeline'].named_steps['prep']
feat_names_ip = prep_ip.get_feature_names_out()
imp_ip = clf_ip.feature_importances_

clean_ip = [n.replace('num__','').replace('cat__','') for n in feat_names_ip]

orig_groups = {
    'ip_version':           [n for n in clean_ip if n == 'ip_version'],
    'has_reverse_dns':      [n for n in clean_ip if n == 'has_reverse_dns'],
    'is_cloud_provider':    [n for n in clean_ip if n == 'is_cloud_provider'],
    'reverse_dns_pattern':  [n for n in clean_ip if 'reverse_dns_pattern' in n],
    'asn_type':             [n for n in clean_ip if 'asn_type' in n],
}
grp_imp = {}
for grp, members in orig_groups.items():
    grp_imp[grp] = sum(imp_ip[i] for i, n in enumerate(clean_ip) if n in members)

total_ip = sum(grp_imp.values())
print('IP grouped importances:')
for k, v in sorted(grp_imp.items(), key=lambda x: -x[1]):
    print(f'  {k}: {v:.4f} ({v/total_ip*100:.1f}%)')

# ═══════════════════════════════════════════════════════════
# DATA — Domain feature importances from CSV
# ═══════════════════════════════════════════════════════════
df_fi_dom = pd.read_csv('data/models/domain/domain_feature_importance.csv')
total_all = df_fi_dom['importance'].sum()
num_feats_dom = df_fi_dom[~df_fi_dom['feature'].str.startswith('tld_')].copy()

print('\nDomain top-8 numeric importances:')
for _, row in num_feats_dom.head(8).iterrows():
    feat = row['feature']
    imp  = row['importance']
    print(f'  {feat}: {imp:.4f} ({imp/total_all*100:.2f}%)')

# ═══════════════════════════════════════════════════════════
# DATA — URL feature importances from joblib
# ═══════════════════════════════════════════════════════════
clf_url = joblib.load('data/models/url/url_xgboost_final.joblib')
ohe_url = joblib.load('data/models/url/url_ohe_final.joblib')

LEX = [
    'len_url','len_hostname','len_path','len_query','num_dots','num_hyphens',
    'num_digits','ratio_digits','entropy_url','entropy_hostname','num_subdomains',
    'path_depth','num_params','max_digit_seq','has_at','has_ip_in_url',
    'num_special_chars','suspicious_kw_count','has_https'
]
tld_cats = ohe_url.categories_[0]
imp_url_raw = clf_url.feature_importances_
print(f'\nURL n_features from joblib: {len(imp_url_raw)}, expected {len(LEX)+len(tld_cats)}')

lex_imp = imp_url_raw[:len(LEX)]
tld_imp = imp_url_raw[len(LEX):]
lex_total = lex_imp.sum()
tld_total = tld_imp.sum()
print(f'Lexical total: {lex_total:.4f} ({lex_total*100:.1f}%)')
print(f'TLD total    : {tld_total:.4f} ({tld_total*100:.1f}%)')
print('Top-5 lexical:')
for i in np.argsort(lex_imp)[::-1][:5]:
    print(f'  {LEX[i]}: {lex_imp[i]:.4f} ({lex_imp[i]*100:.2f}%)')

# ═══════════════════════════════════════════════════════════
# FIG 6 — Feature importance (3 subplots)
# ═══════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 3, figsize=(16, 5.5))
fig.patch.set_facecolor('white')

# --- 6a : IP grouped ---
ax = axes[0]
ax.set_facecolor('#f8f9fa')
grp_items = sorted(grp_imp.items(), key=lambda x: x[1])
names_a = [k for k, v in grp_items]
vals_a  = [v for k, v in grp_items]
cols_a  = ['#ffccbc', '#ffccbc', '#ffccbc', '#ef9a9a', '#c0392b']
ax.barh(names_a, vals_a, color=cols_a, edgecolor='white', height=0.6)
for i, v in enumerate(vals_a):
    ax.text(v + 0.002, i, f'{v/total_ip*100:.1f}%',
            va='center', ha='left', fontsize=9, fontweight='bold')
ax.set_xlim(0, max(vals_a) * 1.3)
ax.set_title('IP — Importance XGBoost\n(5 features regroupées post-OHE)',
             fontsize=10.5, fontweight='bold')
ax.set_xlabel('Importance cumulée (one-hot summed)', fontsize=9)
ax.grid(axis='x', alpha=0.3, linestyle='--')
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

# --- 6b : Domain top-10 numeric ---
ax = axes[1]
ax.set_facecolor('#f8f9fa')
dom_top10 = num_feats_dom.nlargest(10, 'importance')
names_b = dom_top10['feature'].tolist()[::-1]
vals_b  = dom_top10['importance'].tolist()[::-1]
gradient_b = plt.cm.Blues(np.linspace(0.35, 0.9, len(names_b)))
ax.barh(names_b, vals_b, color=gradient_b, edgecolor='white', height=0.6)
for i, v in enumerate(vals_b):
    ax.text(v + 0.0008, i, f'{v/total_all*100:.2f}%',
            va='center', ha='left', fontsize=8.5, fontweight='bold')
ax.set_xlim(0, max(vals_b) * 1.35)
ax.set_title('Domain — Importance Gini (ExtraTrees)\n(top 10 features numériques / 65)',
             fontsize=10.5, fontweight='bold')
ax.set_xlabel('Importance Gini (normalisée)', fontsize=9)
ax.grid(axis='x', alpha=0.3, linestyle='--')
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

# --- 6c : URL top-10 lexical ---
ax = axes[2]
ax.set_facecolor('#f8f9fa')
top_idx = np.argsort(lex_imp)[::-1][:10]
names_c = [LEX[i] for i in top_idx][::-1]
vals_c  = [lex_imp[i] for i in top_idx][::-1]
gradient_c = plt.cm.Greens(np.linspace(0.35, 0.9, len(names_c)))
ax.barh(names_c, vals_c, color=gradient_c, edgecolor='white', height=0.6)
for i, v in enumerate(vals_c):
    ax.text(v + 0.001, i, f'{v*100:.1f}%',
            va='center', ha='left', fontsize=8.5, fontweight='bold')
ax.set_xlim(0, max(vals_c) * 1.3)
ax.set_title('URL — Importance XGBoost\n(top 10 features lexicales / 834)',
             fontsize=10.5, fontweight='bold')
ax.set_xlabel('Importance (gain)', fontsize=9)
ax.grid(axis='x', alpha=0.3, linestyle='--')
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

fig.suptitle("Importance des variables — Modèles IP, Domain, URL\n"
             "Sources : joblib (IP, URL), domain_feature_importance.csv (Domain)",
             fontsize=12, fontweight='bold', y=1.03)
plt.tight_layout()
plt.savefig(f'{OUT}/fig_feature_importance.png', dpi=150, bbox_inches='tight')
plt.savefig(f'{OUT}/fig_feature_importance.svg', bbox_inches='tight')
plt.close()
print('\nFig6 feature_importance OK')

# ═══════════════════════════════════════════════════════════
# FIG 7 — Dataset IP history (stacked bars + arrow)
# ═══════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(11, 5))
fig.patch.set_facecolor('white')
ax.set_facecolor('white')
ax.axis('off')

C_BEN = '#2196f3'
C_MAL = '#f44336'
C_NEW = '#4caf50'
BAR_W = 0.18
H_SCALE = 3.5 / 31129   # max bar height = 3.5 units for 31129 total
Y0 = 0.05
X_POSITIONS = [0.12, 0.50, 0.88]

stages = [
    ('Etape 1\nDataset initial\n(14 351 IPs)',  6744,  7607,  'initial'),
    ('Etape 2\nEnrichissement\n(+16 778 IPs)',  16778, 0,     'enrich'),
    ('Etape 3\nDataset final\n(31 129 IPs)',    23522, 7607,  'final'),
]

for (label, n_ben, n_mal, stage), x in zip(stages, X_POSITIONS):
    total = n_ben + n_mal

    if stage == 'enrich':
        h = n_ben * H_SCALE
        r = plt.Rectangle((x - BAR_W/2, Y0), BAR_W, h,
                           fc=C_NEW, ec='white', lw=2, zorder=3)
        ax.add_patch(r)
        ax.text(x, Y0 + h/2,
                f'+{n_ben:,}\nnouvelles\nbenignes\n(Tranco\n5001-20000)',
                ha='center', va='center', fontsize=7.5,
                color='white', fontweight='bold', multialignment='center')
    else:
        h_ben = n_ben * H_SCALE
        h_mal = n_mal * H_SCALE
        r_ben = plt.Rectangle((x - BAR_W/2, Y0), BAR_W, h_ben,
                               fc=C_BEN, ec='white', lw=2, zorder=3)
        r_mal = plt.Rectangle((x - BAR_W/2, Y0 + h_ben), BAR_W, h_mal,
                               fc=C_MAL, ec='white', lw=2, zorder=3)
        ax.add_patch(r_ben)
        ax.add_patch(r_mal)
        ax.text(x, Y0 + h_ben/2,
                f'{n_ben:,}\nbenignes',
                ha='center', va='center', fontsize=8,
                color='white', fontweight='bold')
        if n_mal > 0:
            ax.text(x, Y0 + h_ben + h_mal/2,
                    f'{n_mal:,}\nmalveillantes',
                    ha='center', va='center', fontsize=8,
                    color='white', fontweight='bold')

    # title below
    ax.text(x, Y0 - 0.07, label,
            ha='center', va='top', fontsize=9, fontweight='bold',
            color='#1a1a2e', multialignment='center')
    # total above
    h_total = (n_ben + n_mal) * H_SCALE
    ax.text(x, Y0 + h_total + 0.06,
            f'Total : {total:,}',
            ha='center', va='bottom', fontsize=9,
            color='#1a1a2e', style='italic')

    # ratio annotation for non-enrich
    if stage != 'enrich' and n_mal > 0:
        ratio_mal = n_mal / total * 100
        ratio_ben = n_ben / total * 100
        ax.text(x + BAR_W/2 + 0.02, Y0 + n_ben*H_SCALE/2,
                f'{ratio_ben:.0f}%', va='center', ha='left',
                fontsize=8, color=C_BEN)
        ax.text(x + BAR_W/2 + 0.02, Y0 + n_ben*H_SCALE + n_mal*H_SCALE/2,
                f'{ratio_mal:.0f}%', va='center', ha='left',
                fontsize=8, color=C_MAL)

# Arrows between stages
arrow_y = Y0 + 1.85
for x1, x2 in [(X_POSITIONS[0], X_POSITIONS[1]), (X_POSITIONS[1], X_POSITIONS[2])]:
    ax.annotate('',
                xy=(x2 - BAR_W/2 - 0.01, arrow_y),
                xytext=(x1 + BAR_W/2 + 0.01, arrow_y),
                arrowprops=dict(arrowstyle='->', color='#455a64', lw=2.5))

# Annotation on arrow 1
ax.text((X_POSITIONS[0]+X_POSITIONS[1])/2, arrow_y + 0.07,
        'Resolution DNS\nTranco 5001-20000\n(15000 domaines)',
        ha='center', va='bottom', fontsize=8, color='#2e7d32', fontweight='bold',
        multialignment='center')

# Annotation on arrow 2
ax.text((X_POSITIONS[1]+X_POSITIONS[2])/2, arrow_y + 0.07,
        'Concatenation\n+ feature engineering\n(ip_ml_features.csv)',
        ha='center', va='bottom', fontsize=8, color='#1565c0', fontweight='bold',
        multialignment='center')

# Desequilibre note
ax.text(X_POSITIONS[2], Y0 - 0.38,
        'Desequilibre : 75.6% benin / 24.4% malveillant\n'
        '→ compense par scale_pos_weight=2.0 (XGBoost)',
        ha='center', va='top', fontsize=8.5, color='#b71c1c',
        multialignment='center',
        bbox=dict(boxstyle='round,pad=0.3', fc='#ffebee', ec='#f44336', alpha=0.8))

ax.set_xlim(0, 1)
ax.set_ylim(-0.55, 2.6)
ax.set_title("Historique du dataset IP — de 14 351 a 31 129 IPs\n"
             "Sources : ips.csv (initial) + ip_enrichment_report.md + ip_ml_features.csv (final)",
             fontsize=11, fontweight='bold', pad=16)

legend_els = [
    mpatches.Patch(facecolor=C_BEN, label='IP benIgnes — Tranco DNS'),
    mpatches.Patch(facecolor=C_MAL, label='IP malveillantes — Feodo Tracker Aggressive'),
    mpatches.Patch(facecolor=C_NEW, label='Nouvelles benignes ajoutees (Tranco rangs 5001-20000)'),
]
ax.legend(handles=legend_els, loc='lower center', ncol=3, fontsize=9,
          framealpha=0.9, bbox_to_anchor=(0.5, -0.02))

plt.tight_layout()
plt.savefig(f'{OUT}/fig_dataset_ip_history.png', dpi=150, bbox_inches='tight')
plt.savefig(f'{OUT}/fig_dataset_ip_history.svg', bbox_inches='tight')
plt.close()
print('Fig7 dataset_ip_history OK')

# ═══════════════════════════════════════════════════════════
# VERIFICATION SUMMARY
# ═══════════════════════════════════════════════════════════
print()
print('=== VERIFICATION SUMMARY ===')
print(f'IP has_https importance (lexical top-1 URL): {lex_imp[LEX.index("has_https")]:.4f} ({lex_imp[LEX.index("has_https")]*100:.1f}%)')
print(f'Domain num_digits importance: {df_fi_dom[df_fi_dom.feature=="num_digits"]["importance"].values[0]:.4f} ({df_fi_dom[df_fi_dom.feature=="num_digits"]["importance"].values[0]/total_all*100:.2f}%)')
print(f'Domain num_subdomains: {df_fi_dom[df_fi_dom.feature=="num_subdomains"]["importance"].values[0]:.4f} ({df_fi_dom[df_fi_dom.feature=="num_subdomains"]["importance"].values[0]/total_all*100:.2f}%)')
print(f'Domain max_digit_sequence: {df_fi_dom[df_fi_dom.feature=="max_digit_sequence"]["importance"].values[0]:.4f} ({df_fi_dom[df_fi_dom.feature=="max_digit_sequence"]["importance"].values[0]/total_all*100:.2f}%)')
print()
files = [
    'fig_roc_3modeles.png',
    'fig_confusion_3modeles.png',
    'fig_benchmark_domain.png',
    'fig_benchmark_url.png',
    'fig_decision_ip.png',
    'fig_feature_importance.png',
    'fig_dataset_ip_history.png',
]
print('Files generated:')
for f in files:
    p = f'{OUT}/{f}'
    exists = os.path.exists(p)
    size   = os.path.getsize(p) if exists else 0
    print(f'  {"OK" if exists else "MISSING":6s}  {size:>9,} bytes  {p}')
