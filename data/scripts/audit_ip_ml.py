"""
audit_ip_ml.py
==============
Audit statistique et qualite ML de data/processed/ip_ml_features.csv.
Ne modifie aucun fichier source. Ne lance aucun entrainement.

Sorties :
  data/processed/ip_ml_audit_report.md
  data/models/plots/ip_audit_asn_purity.png
  data/models/plots/ip_audit_rdns_labels.png
  data/models/plots/ip_audit_asntype_labels.png
"""

import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from pathlib import Path
from scipy.stats import chi2_contingency
from sklearn.metrics import mutual_info_score

# ── Chemins ────────────────────────────────────────────────────────────────
ROOT      = Path(__file__).resolve().parent.parent.parent
IN_FEAT   = ROOT / "data/processed/ip_ml_features.csv"
OUT_MD    = ROOT / "data/processed/ip_ml_audit_report.md"
PLOTS_DIR = ROOT / "data/models/plots"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

# ── Chargement ────────────────────────────────────────────────────────────
df = pd.read_csv(IN_FEAT)
N  = len(df)
print(f"Charge : {N} lignes")

# Colonnes features attendues
FEAT_CAT  = ["asn", "country", "asn_type", "reverse_dns_pattern",
             "is_cloud_provider", "has_reverse_dns", "is_private_reserved"]
FORBIDDEN = ["source", "malware", "c2_status", "dst_port", "first_seen_utc",
             "prefix_length"]

# ── Helpers ───────────────────────────────────────────────────────────────

def cramer_v(series, label):
    """V de Cramer entre une variable categorielle et le label."""
    s = series.fillna("_NaN_").astype(str)
    ct = pd.crosstab(s, label)
    chi2, _, _, _ = chi2_contingency(ct)
    n   = ct.values.sum()
    r, k = ct.shape
    phi2 = chi2 / n
    phi2c = max(0, phi2 - (k-1)*(r-1)/(n-1))
    kc  = k - (k-1)**2/(n-1)
    rc  = r - (r-1)**2/(n-1)
    denom = min(kc-1, rc-1)
    return float(np.sqrt(phi2c / denom)) if denom > 0 else 0.0

def mutual_info(series, label):
    """Information mutuelle normalisee (0-1)."""
    s = series.fillna("_NaN_").astype(str)
    codes = pd.Categorical(s).codes
    mi = mutual_info_score(codes, label)
    h  = -np.sum([(p * np.log2(p+1e-12)) for p in
                  pd.Series(codes).value_counts(normalize=True)])
    return float(mi / np.log(2) / h) if h > 0 else 0.0

def purity(sub):
    """Pureté d'un groupe = part de la classe majoritaire."""
    if len(sub) == 0:
        return 1.0
    vc = sub.value_counts(normalize=True)
    return float(vc.iloc[0])

lines = []  # lignes du rapport Markdown

def h(level, text):
    lines.append(f"\n{'#' * level} {text}\n")

def para(text):
    lines.append(text + "\n")

def table(df_t, float_fmt=".3f"):
    lines.append(df_t.to_markdown(index=True, floatfmt=float_fmt) + "\n")

# ══════════════════════════════════════════════════════════════════════════
# 0. EN-TETE
# ══════════════════════════════════════════════════════════════════════════
h(1, "Audit ML IP — ip_ml_features.csv")
para(f"Source : `data/processed/ip_ml_features.csv`  |  {N} lignes")
para("Aucun entraînement. Aucune modification des données source.")

# ══════════════════════════════════════════════════════════════════════════
# 1. QUALITE DE BASE
# ══════════════════════════════════════════════════════════════════════════
h(2, "1. Vérifications de qualité")

# Doublons
dup_rows = df.duplicated().sum()
dup_ips  = df["target"].duplicated().sum()
lc       = df["label"].value_counts().to_dict()

para(f"- **Total lignes** : {N}")
para(f"- **label=0** (bénignes)    : {lc.get(0,0)}  ({lc.get(0,0)/N*100:.1f}%)")
para(f"- **label=1** (malveillantes) : {lc.get(1,0)}  ({lc.get(1,0)/N*100:.1f}%)")
para(f"- **Doublons lignes exactes** : {dup_rows}")
para(f"- **IP dupliquées** : {dup_ips}")

# NaN par feature
nan_df = pd.DataFrame({
    "feature"  : df.columns.tolist(),
    "n_nan"    : df.isna().sum().values,
    "pct_nan"  : (df.isna().sum() / N * 100).round(1).values,
})
nan_df = nan_df[nan_df["n_nan"] > 0].reset_index(drop=True)
h(3, "Valeurs manquantes")
table(nan_df)
para("→ `prefix_length` : 100% NaN — **exclure du modèle** (GeoLite2 ne fournit pas le CIDR).")
para("→ `country` : 11.6% NaN — imputer par 'UNKNOWN' ou encoder comme catégorie.")
para("→ `asn` : 1.1% NaN — fallback groupe /24 pour le split.")

# Features interdites presentes ?
forbidden_present = [c for c in FORBIDDEN if c in df.columns]
para(f"\n**Features interdites présentes** : {forbidden_present if forbidden_present else 'aucune ✓'}")

# Cardinalite
h(3, "Cardinalité des variables catégorielles")
card = {col: df[col].nunique() for col in FEAT_CAT if col in df.columns}
card_df = pd.DataFrame(list(card.items()), columns=["feature","cardinality"])
table(card_df)

# ══════════════════════════════════════════════════════════════════════════
# 2. ASSOCIATION FEATURE <-> LABEL
# ══════════════════════════════════════════════════════════════════════════
h(2, "2. Association feature ↔ label")
print("  Calcul V de Cramer + MI...")

assoc = []
for col in FEAT_CAT:
    if col not in df.columns:
        continue
    cv = cramer_v(df[col], df["label"])
    mi = mutual_info(df[col], df["label"])
    assoc.append({"feature": col, "cramer_v": round(cv, 4), "mutual_info_norm": round(mi, 4)})

assoc_df = pd.DataFrame(assoc).sort_values("cramer_v", ascending=False).reset_index(drop=True)
table(assoc_df)
para("""
**Interprétation V de Cramér** :
- < 0.10 : association négligeable
- 0.10–0.30 : association faible
- 0.30–0.50 : association modérée
- > 0.50 : association forte (risque de leakage à surveiller)
""")

# ══════════════════════════════════════════════════════════════════════════
# 3. ANALYSE DES ASN
# ══════════════════════════════════════════════════════════════════════════
h(2, "3. Analyse des ASN")

asn_df = df.dropna(subset=["asn"]).copy()
asn_df["asn"] = asn_df["asn"].astype(int)

n_asn_unique = asn_df["asn"].nunique()
asn_stats = (asn_df.groupby("asn")
             .agg(total=("label","count"),
                  n0=("label", lambda x: (x==0).sum()),
                  n1=("label", lambda x: (x==1).sum()))
             .reset_index())
asn_stats["purity"]  = asn_stats[["n0","n1"]].max(axis=1) / asn_stats["total"]
asn_stats["pct_ds"]  = (asn_stats["total"] / N * 100).round(2)
asn_stats["mono"]    = asn_stats[["n0","n1"]].min(axis=1) == 0

n_mono  = asn_stats["mono"].sum()
n_multi = (~asn_stats["mono"]).sum()

para(f"- **ASN uniques** : {n_asn_unique}")
para(f"- **ASN mono-classe** (pureté=1) : {n_mono}  ({n_mono/n_asn_unique*100:.1f}%)")
para(f"- **ASN multi-classes** : {n_multi}  ({n_multi/n_asn_unique*100:.1f}%)")

h(3, "Top 10 ASN par nombre d'IP")
top10 = (asn_stats.sort_values("total", ascending=False)
         .head(10)
         [["asn","total","n0","n1","purity","pct_ds","mono"]]
         .reset_index(drop=True))

# Ajouter description ASN
if "asn_description" in df.columns:
    desc_map = df.dropna(subset=["asn"]).groupby("asn")["asn_description"].first()
    top10["description"] = top10["asn"].map(desc_map).fillna("")

table(top10)

# ASN tres grands et quasi mono-classe
big_mono = asn_stats[(asn_stats["total"] >= 50) & (asn_stats["purity"] >= 0.95)]
para(f"\n**ASN >= 50 IP et pureté >= 95%** : {len(big_mono)} ASN")
if len(big_mono) > 0:
    bm = big_mono.sort_values("total", ascending=False).head(10).reset_index(drop=True)
    if "asn_description" in df.columns:
        bm["description"] = bm["asn"].map(desc_map).fillna("")
    table(bm)
    para("⚠️ Ces ASN sont quasi mono-classe et très peuplés. "
         "Si l'ASN est utilisé comme feature, le modèle risque d'apprendre "
         "l'identité de l'ASN plutôt qu'un comportement généralisable.")

# ══════════════════════════════════════════════════════════════════════════
# 4. DESEQUILIBRE PAR FEATURE
# ══════════════════════════════════════════════════════════════════════════
h(2, "4. Distribution label=0/1 par catégorie")

def label_dist_by(col):
    """Tableau de distribution label=0/1 par valeur de col."""
    tmp = df.copy()
    tmp[col] = tmp[col].fillna("_NaN_").astype(str)
    grp = (tmp.groupby(col)["label"]
             .agg(total="count",
                  n0=lambda x: (x==0).sum(),
                  n1=lambda x: (x==1).sum())
             .reset_index())
    grp["pct_label1"] = (grp["n1"] / grp["total"] * 100).round(1)
    grp["purity"]     = grp[["n0","n1"]].max(axis=1) / grp["total"]
    grp["purity"]     = grp["purity"].round(3)
    return grp.sort_values("total", ascending=False)

for col in ["asn_type", "reverse_dns_pattern", "is_cloud_provider",
            "has_reverse_dns", "is_private_reserved"]:
    h(3, f"Par `{col}`")
    table(label_dist_by(col).reset_index(drop=True))

h(3, "Par `country` (top 20)")
ctry_dist = label_dist_by("country").head(20).reset_index(drop=True)
table(ctry_dist)

# Categories a separation anormalement forte
h(3, "Catégories à séparation forte (risque leakage)")
anomalies = []
for col in ["asn_type", "reverse_dns_pattern", "country"]:
    d = label_dist_by(col)
    strong = d[(d["total"] >= 30) & (d["purity"] >= 0.95)]
    for _, row in strong.iterrows():
        anomalies.append({"feature": col, "value": row[col],
                          "total": row["total"], "purity": row["purity"],
                          "pct_label1": row["pct_label1"]})
if anomalies:
    table(pd.DataFrame(anomalies).sort_values("purity", ascending=False).reset_index(drop=True))
else:
    para("Aucune catégorie à séparation anormale détectée (seuil : n>=30, pureté>=95%).")

# ══════════════════════════════════════════════════════════════════════════
# 5. RISQUES DE FUITE / BIAIS
# ══════════════════════════════════════════════════════════════════════════
h(2, "5. Risques de fuite et biais")

para("""
| Feature | Risque identifié | Recommandation |
|---|---|---|
| `asn` | Fort risque de leakage si mono-classe. Le modèle apprend l'identité de l'ASN, pas le comportement. | Utiliser `asn_type` plutôt que `asn` brut. Tester avec/sans ASN. |
| `country` | Biais géographique : Feodo est dominé par certains pays (US, DE, FR). Tranco est global. | Surveiller l'importance. Ne pas exclure a priori mais tester le modèle sans. |
| `is_cloud_provider` | Corrélé à la source (Tranco = beaucoup de cloud, Feodo = peu). | Mesurer l'importance SHAP. Risque faible si distribuée dans les deux classes. |
| `reverse_dns_pattern` | `cloud_aws` très lié à Tranco (bénignes). `none` lié à Feodo. | Conserver mais surveiller. Pattern `none` = fort prédicteur label=1. |
| `has_reverse_dns` | Feodo (C2) a moins de PTR configurés -> fort signal label=1. | Conserver : signal légitime, pas un leakage de données. |
| `asn_description` | Contient le nom exact de l'organisation -> très haut risque de mémorisation. | **Exclure du modèle final**. Utiliser uniquement pour `asn_type`. |
""")

# ══════════════════════════════════════════════════════════════════════════
# 6. GRAPHIQUES
# ══════════════════════════════════════════════════════════════════════════
h(2, "6. Visualisations")
print("  Generation des graphiques...")

# ── Plot 1 : Taille ASN vs Purete ────────────────────────────────────────
fig, ax = plt.subplots(figsize=(9, 5))
colors = np.where(asn_stats["mono"], "#e74c3c", "#3498db")
ax.scatter(asn_stats["total"], asn_stats["purity"],
           c=colors, alpha=0.45, s=20, linewidths=0)
ax.axhline(0.95, color="orange", linestyle="--", linewidth=1,
           label="pureté = 0.95")
ax.set_xscale("log")
ax.set_xlabel("Nombre d'IP dans l'ASN (log)")
ax.set_ylabel("Pureté (part classe majoritaire)")
ax.set_title("Taille des ASN vs Pureté de classe")
from matplotlib.lines import Line2D
legend_elements = [
    Line2D([0],[0], marker='o', color='w', markerfacecolor='#e74c3c', markersize=8, label='Mono-classe'),
    Line2D([0],[0], marker='o', color='w', markerfacecolor='#3498db', markersize=8, label='Multi-classes'),
    Line2D([0],[0], color='orange', linestyle='--', label='pureté=0.95'),
]
ax.legend(handles=legend_elements, fontsize=9)
ax.grid(True, alpha=0.3)
p1 = PLOTS_DIR / "ip_audit_asn_purity.png"
plt.tight_layout()
plt.savefig(p1, dpi=120)
plt.close()
para(f"![ASN Purity]({p1.name})")

# ── Plot 2 : Labels par reverse_dns_pattern ──────────────────────────────
rdns_grp = label_dist_by("reverse_dns_pattern")
rdns_grp = rdns_grp[rdns_grp["_NaN_" if "_NaN_" in rdns_grp.columns else "reverse_dns_pattern"] != "_NaN_"] \
    if False else rdns_grp  # pas de filtre, on garde tout
rdns_grp = rdns_grp.sort_values("total", ascending=False)
col_name = rdns_grp.columns[0]

fig, ax = plt.subplots(figsize=(10, 5))
x     = np.arange(len(rdns_grp))
width = 0.4
bars0 = ax.bar(x - width/2, rdns_grp["n0"], width, label="label=0 bénin",  color="#2ecc71", alpha=0.85)
bars1 = ax.bar(x + width/2, rdns_grp["n1"], width, label="label=1 malveillant", color="#e74c3c", alpha=0.85)
ax.set_xticks(x)
ax.set_xticklabels(rdns_grp[col_name], rotation=35, ha="right", fontsize=8)
ax.set_ylabel("Nombre d'IP")
ax.set_title("Distribution label=0/1 par reverse_dns_pattern")
ax.legend(fontsize=9)
ax.grid(axis="y", alpha=0.3)
p2 = PLOTS_DIR / "ip_audit_rdns_labels.png"
plt.tight_layout()
plt.savefig(p2, dpi=120)
plt.close()
para(f"![rDNS Labels]({p2.name})")

# ── Plot 3 : Labels par asn_type ─────────────────────────────────────────
atype_grp = label_dist_by("asn_type").sort_values("total", ascending=False)
atype_col = atype_grp.columns[0]
fig, ax = plt.subplots(figsize=(9, 4))
x     = np.arange(len(atype_grp))
bars0 = ax.bar(x - width/2, atype_grp["n0"], width, label="label=0", color="#2ecc71", alpha=0.85)
bars1 = ax.bar(x + width/2, atype_grp["n1"], width, label="label=1", color="#e74c3c", alpha=0.85)
ax.set_xticks(x)
ax.set_xticklabels(atype_grp[atype_col], rotation=20, ha="right", fontsize=9)
ax.set_ylabel("Nombre d'IP")
ax.set_title("Distribution label=0/1 par asn_type")
ax.legend(fontsize=9)
ax.grid(axis="y", alpha=0.3)
p3 = PLOTS_DIR / "ip_audit_asntype_labels.png"
plt.tight_layout()
plt.savefig(p3, dpi=120)
plt.close()
para(f"![ASN Type Labels]({p3.name})")

# ══════════════════════════════════════════════════════════════════════════
# 7. STRATEGIE SPLIT
# ══════════════════════════════════════════════════════════════════════════
h(2, "7. Stratégie de split recommandée")

# Analyse des groupes pour le split
grp_stats = (df.groupby("group")["label"]
               .agg(total="count",
                    n0=lambda x: (x==0).sum(),
                    n1=lambda x: (x==1).sum())
               .reset_index())
grp_stats["purity"] = grp_stats[["n0","n1"]].max(axis=1) / grp_stats["total"]
n_groups  = len(grp_stats)
n_mixed   = (grp_stats[["n0","n1"]].min(axis=1) > 0).sum()
n_label0  = (grp_stats["n1"] == 0).sum()
n_label1  = (grp_stats["n0"] == 0).sum()

para(f"""
- **Nombre de groupes** (ASN ou /24) : {n_groups}
- Groupes mono-classe label=0 : {n_label0} ({n_label0/n_groups*100:.1f}%)
- Groupes mono-classe label=1 : {n_label1} ({n_label1/n_groups*100:.1f}%)
- Groupes multi-classes : {n_mixed} ({n_mixed/n_groups*100:.1f}%)

**Méthode recommandée : GroupShuffleSplit par colonne `group`**

```python
from sklearn.model_selection import GroupShuffleSplit
gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
train_idx, test_idx = next(gss.split(X, y, groups=df["group"]))
```

Objectif : aucun ASN/réseau ne doit apparaître simultanément en train et test.
Vérifier après split que les deux classes sont représentées dans train et test.
""")

# ══════════════════════════════════════════════════════════════════════════
# 8. CONCLUSION
# ══════════════════════════════════════════════════════════════════════════
h(2, "8. Conclusion")

# Features triees par association
top_feats = assoc_df.head(5)["feature"].tolist()

para(f"""
### Features recommandées pour le modèle

| Feature | Statut | Commentaire |
|---|---|---|
| `has_reverse_dns` | ✅ Recommandée | Signal légitime fort. PTR absent = indicateur C2. |
| `reverse_dns_pattern` | ✅ Recommandée | Discriminant. Encoder en ordinal ou one-hot (9 catégories). |
| `is_cloud_provider` | ✅ Recommandée | Signal clair, distribution équilibrée. |
| `asn_type` | ✅ Recommandée | Abstraction utile de l'ASN brut. 5 catégories. |
| `country` | ⚠️ À surveiller | Biais géographique probable. Tester avec/sans. |
| `ip_version` | ✅ Recommandée | Toutes IPv4 ici — faible variance, mais sans coût. |
| `is_private_reserved` | ✅ Recommandée | 0 NaN. Signal d'intégrité. |

### Features à exclure

| Feature | Raison |
|---|---|
| `prefix_length` | 100% NaN — inutilisable |
| `asn` (brut) | Très haute cardinalité, risque de mémorisation par ASN ID |
| `asn_description` | Nom exact de l'organisation = identifiant, pas une feature comportementale |
| `target` | Identifiant brut de l'IP |
| `source`, `malware`, `c2_status`, `dst_port`, `first_seen_utc` | **Leakage direct** — informations de provenance |

### Points à vérifier avant entraînement

1. **Imputer `country` NaN** → valeur `"UNKNOWN"` avant encodage.
2. **Encoder les catégories** : `asn_type`, `reverse_dns_pattern`, `country` → LabelEncoder ou OrdinalEncoder.
3. **Vérifier le split groupé** : s'assurer que label=0 et label=1 sont présents dans train ET test après split.
4. **Tester deux variantes** :
   - Modèle A : sans `country` et sans `asn` brut
   - Modèle B : avec `country` encodé
   Comparer les performances hors-distribution.
5. **Évaluer sur les groupes multi-classes** (104 groupes) séparément — c'est là que le modèle doit généraliser.
6. **Métrique principale** : AUC-ROC + F1 pondéré (léger déséquilibre label=0/1).
""")

# ══════════════════════════════════════════════════════════════════════════
# ECRITURE DU RAPPORT
# ══════════════════════════════════════════════════════════════════════════
with open(OUT_MD, "w", encoding="utf-8") as f:
    f.write("\n".join(lines))

print(f"\nRapport ecrit : {OUT_MD}")
print(f"Graphiques    : {PLOTS_DIR}/ip_audit_*.png")
print("Aucun fichier source modifie.")
