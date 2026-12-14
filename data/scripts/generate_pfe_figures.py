"""
generate_pfe_figures.py
=======================
Génère les figures du chapitre "Préparation des données" pour le rapport PFE.

Figures produites :
  1. fig1_repartition_labels.png/svg  — Répartition bénin/malveillant (3 datasets)
  2. fig2_sources_malevaillantes.png/svg — Répartition des sources malveillantes
  3. fig3_pipeline_preparation.png/svg  — Schéma du pipeline de préparation

Sortie : data/figures/pfe/
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.patheffects as pe
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Configuration globale
# ---------------------------------------------------------------------------

OUTPUT_DIR = Path("data/figures/pfe")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Palette cohérente avec les matrices de confusion existantes
C_BENIN     = "#4C9BE8"   # bleu
C_MALVEIL   = "#E8534C"   # rouge
C_ACCENT    = "#F5A623"   # orange
C_BG        = "white"
C_GRID      = "#E8E8E8"
C_TEXT      = "#2C2C2C"

FONT_TITLE  = {"fontweight": "bold", "color": C_TEXT}   # fontsize passé séparément
FONT_LABEL  = {"fontsize": 11, "color": C_TEXT}
FONT_ANNOT  = {"fontsize": 10, "color": C_TEXT}

plt.rcParams.update({
    "font.family"       : "DejaVu Sans",
    "axes.facecolor"    : C_BG,
    "figure.facecolor"  : C_BG,
    "axes.edgecolor"    : "#CCCCCC",
    "axes.grid"         : True,
    "grid.color"        : C_GRID,
    "grid.linestyle"    : "--",
    "grid.alpha"        : 0.7,
    "xtick.color"       : C_TEXT,
    "ytick.color"       : C_TEXT,
})


def save_fig(fig: plt.Figure, name: str) -> None:
    """Sauvegarde PNG (300 dpi) et SVG."""
    png_path = OUTPUT_DIR / f"{name}.png"
    svg_path = OUTPUT_DIR / f"{name}.svg"
    fig.savefig(png_path, dpi=300, bbox_inches="tight", facecolor=C_BG)
    fig.savefig(svg_path, format="svg", bbox_inches="tight", facecolor=C_BG)
    print(f"  ✔  {png_path}")
    print(f"  ✔  {svg_path}")
    plt.close(fig)


# ===========================================================================
# Figure 1 — Répartition bénin / malveillant
# ===========================================================================

def fig1_repartition_labels() -> None:
    print("\n[Fig 1] Répartition bénin/malveillant…")

    # Données réelles vérifiées
    datasets = {
        "Adresses IP\n(Feodo / Tranco)": {
            "Bénin":       6_744,
            "Malveillant": 7_607,
            "total":       14_351,
        },
        "Domaines\n(OISD / URLhaus\n/ ThreatFox…)": {
            "Bénin":       20_000,
            "Malveillant": 22_548,
            "total":       42_548,
        },
        "URLs\n(Edgephish\n/ URLhaus…)": {
            "Bénin":       170_000,
            "Malveillant": 169_723,
            "total":       339_723,
        },
    }

    labels  = list(datasets.keys())
    benins  = [d["Bénin"]       for d in datasets.values()]
    malvs   = [d["Malveillant"] for d in datasets.values()]
    totals  = [d["total"]       for d in datasets.values()]

    fig, axes = plt.subplots(1, 3, figsize=(16, 6))
    fig.suptitle(
        "Répartition Bénin / Malveillant des Trois Datasets",
        fontsize=16, fontweight="bold", color=C_TEXT, y=1.02,
    )

    for ax, label, benin, malv, total in zip(axes, labels, benins, malvs, totals):
        pct_b = 100 * benin / total
        pct_m = 100 * malv  / total

        sizes  = [benin, malv]
        colors = [C_BENIN, C_MALVEIL]
        explode = (0.03, 0.03)

        wedges, texts, autotexts = ax.pie(
            sizes,
            explode=explode,
            colors=colors,
            autopct="%1.1f%%",
            startangle=90,
            pctdistance=0.72,
            wedgeprops={"edgecolor": "white", "linewidth": 2},
            textprops={"fontsize": 12, "fontweight": "bold"},
        )

        for autotext in autotexts:
            autotext.set_color("white")
            autotext.set_fontsize(12)
            autotext.set_fontweight("bold")

        # Titre et effectifs dans le centre
        ax.text(
            0, 0,
            f"{total:,}".replace(",", "\u202f"),
            ha="center", va="center",
            fontsize=13, fontweight="bold", color=C_TEXT,
        )

        ax.set_title(label, **FONT_TITLE, fontsize=12, pad=14)

        # Annotations effectifs sur les parts
        for wedge, n, pct in zip(wedges, sizes, [pct_b, pct_m]):
            angle    = (wedge.theta1 + wedge.theta2) / 2
            x = 1.25 * np.cos(np.radians(angle))
            y = 1.25 * np.sin(np.radians(angle))
            ax.annotate(
                f"{n:,}".replace(",", "\u202f"),
                xy=(x * 0.82, y * 0.82),
                xytext=(x, y),
                ha="center", va="center",
                fontsize=9.5, color=C_TEXT,
                arrowprops=dict(arrowstyle="-", color="#AAAAAA", lw=0.8),
            )

    # Légende commune
    legend_handles = [
        mpatches.Patch(facecolor=C_BENIN,   edgecolor="white", label="Bénin (légitime)"),
        mpatches.Patch(facecolor=C_MALVEIL, edgecolor="white", label="Malveillant"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=2,
        fontsize=11,
        frameon=True,
        framealpha=0.9,
        edgecolor="#CCCCCC",
        bbox_to_anchor=(0.5, -0.05),
    )

    fig.tight_layout()
    save_fig(fig, "fig1_repartition_labels")


# ===========================================================================
# Figure 2 — Répartition des sources malveillantes
# ===========================================================================

def fig2_sources_malveillantes() -> None:
    print("\n[Fig 2] Répartition des sources malveillantes…")

    # Sources réelles depuis les datasets
    sources_ip = {
        "Feodo Tracker\n(Aggressive)": 7_607,
    }

    sources_domain = {
        "Tranco\n(légitimes)":        20_000,   # bénins — pour contexte
        "OISD":                         7_965,
        "Edgephish":                    4_999,
        "URLhaus (full)":               4_799,
        "ThreatFox":                    2_084,
        "Cybercrime Tracker":           1_994,
        "URLhaus":                        493,
        "OpenPhish":                      214,
    }
    # On ne garde que les sources malveillantes pour le domaine
    sources_domain_mal = {k: v for k, v in sources_domain.items() if k != "Tranco\n(légitimes)"}

    sources_url = {
        "Edgephish\n(phishing)":  170_000,
        "Edgephish\n(légitimes)": 170_000,
    }
    # Pour les URL, source unique Edgephish (dataset Edgephish équilibré)
    # On montre la composition du dataset URL
    sources_url_detail = {
        "Edgephish — Phishing":  170_000,
        "Edgephish — Légitimes": 170_000,
    }

    # Palette étendue
    palette_mal = [
        "#E8534C", "#F5A623", "#9B59B6", "#2ECC71",
        "#1ABC9C", "#3498DB", "#E67E22", "#E74C3C",
    ]
    palette_url = [C_MALVEIL, C_BENIN]

    fig, axes = plt.subplots(1, 3, figsize=(18, 7))
    fig.suptitle(
        "Répartition des Sources par Dataset",
        fontsize=16, fontweight="bold", color=C_TEXT, y=1.02,
    )

    # --- IP ---
    ax = axes[0]
    ax.axis("off")

    # IP n'a qu'une source malveillante → bar chart simple avec contexte
    categories  = ["Feodo Tracker\n(malveillant)", "Tranco DNS\n(bénin)"]
    values      = [7_607, 6_744]
    colors_ip   = [C_MALVEIL, C_BENIN]
    bars = ax.barh(categories, values, color=colors_ip, edgecolor="white",
                   linewidth=1.5, height=0.5)
    for bar, val in zip(bars, values):
        ax.text(
            bar.get_width() + 100, bar.get_y() + bar.get_height() / 2,
            f"{val:,}".replace(",", "\u202f"),
            va="center", ha="left", **FONT_ANNOT, fontweight="bold",
        )
    ax.set_xlim(0, max(values) * 1.25)
    ax.set_title("Dataset IP\n(14 351 adresses)", **FONT_TITLE, fontsize=12)
    ax.set_xlabel("Nombre d'adresses IP", **FONT_LABEL)
    ax.tick_params(axis="y", labelsize=10)
    ax.grid(axis="x", color=C_GRID, linestyle="--", alpha=0.7)
    ax.grid(axis="y", visible=False)
    ax.spines[["top", "right"]].set_visible(False)

    # Re-créer l'axe correctement
    axes[0].remove()
    ax0 = fig.add_subplot(1, 3, 1)
    bars = ax0.barh(categories, values, color=colors_ip, edgecolor="white",
                    linewidth=1.5, height=0.5)
    for bar, val in zip(bars, values):
        ax0.text(
            bar.get_width() + 50, bar.get_y() + bar.get_height() / 2,
            f"{val:,}".replace(",", "\u202f"),
            va="center", ha="left", fontsize=10, fontweight="bold", color=C_TEXT,
        )
    ax0.set_xlim(0, max(values) * 1.3)
    ax0.set_title("Dataset IP\n(14 351 adresses)", **FONT_TITLE, fontsize=12)
    ax0.set_xlabel("Nombre d'adresses IP", **FONT_LABEL)
    ax0.tick_params(axis="y", labelsize=10)
    ax0.grid(axis="x", color=C_GRID, linestyle="--", alpha=0.7)
    ax0.grid(axis="y", visible=False)
    ax0.spines[["top", "right"]].set_visible(False)

    # --- Domaine ---
    ax1 = axes[1]
    dom_labels = list(sources_domain_mal.keys())
    dom_vals   = list(sources_domain_mal.values())
    colors_dom = palette_mal[:len(dom_labels)]

    wedges, texts, autotexts = ax1.pie(
        dom_vals,
        labels=None,
        colors=colors_dom,
        autopct="%1.1f%%",
        startangle=140,
        pctdistance=0.78,
        wedgeprops={"edgecolor": "white", "linewidth": 1.5},
        textprops={"fontsize": 9},
    )
    for at in autotexts:
        at.set_fontsize(8.5)
        at.set_fontweight("bold")

    ax1.set_title(
        "Dataset Domaine — Sources malveillantes\n(22 548 domaines)",
        **FONT_TITLE, fontsize=12,
    )
    legend1 = ax1.legend(
        wedges,
        [f"{l}  ({v:,})".replace(",", "\u202f") for l, v in zip(dom_labels, dom_vals)],
        loc="lower center",
        bbox_to_anchor=(0.5, -0.22),
        fontsize=8.5,
        frameon=True,
        framealpha=0.9,
        ncol=2,
    )

    # --- URL ---
    ax2 = axes[2]
    url_labels = ["Phishing\n(malveillant)", "Légitimes\n(bénin)"]
    url_vals   = [170_000, 170_000]
    url_colors = [C_MALVEIL, C_BENIN]

    wedges2, _, autotexts2 = ax2.pie(
        url_vals,
        labels=None,
        colors=url_colors,
        autopct="%1.1f%%",
        startangle=90,
        pctdistance=0.65,
        explode=(0.03, 0.03),
        wedgeprops={"edgecolor": "white", "linewidth": 2},
        textprops={"fontsize": 12},
    )
    for at in autotexts2:
        at.set_color("white")
        at.set_fontsize(13)
        at.set_fontweight("bold")

    ax2.text(0, 0, "Edgephish", ha="center", va="center",
             fontsize=10, fontstyle="italic", color="#666666")

    ax2.set_title(
        "Dataset URL — Source\n(339 723 URLs)",
        **FONT_TITLE, fontsize=12,
    )
    ax2.legend(
        wedges2,
        [f"{l}  ({v:,})".replace(",", "\u202f") for l, v in zip(url_labels, url_vals)],
        loc="lower center",
        bbox_to_anchor=(0.5, -0.15),
        fontsize=9.5,
        frameon=True,
        framealpha=0.9,
        ncol=1,
    )

    fig.tight_layout(pad=2.5)
    save_fig(fig, "fig2_sources_malveillantes")


# ===========================================================================
# Figure 3 — Schéma du pipeline de préparation
# ===========================================================================

def fig3_pipeline_preparation() -> None:
    print("\n[Fig 3] Schéma du pipeline de préparation…")

    fig, ax = plt.subplots(figsize=(18, 9))
    ax.set_xlim(0, 18)
    ax.set_ylim(0, 9)
    ax.axis("off")
    ax.set_facecolor(C_BG)
    fig.patch.set_facecolor(C_BG)

    ax.set_title(
        "Pipeline de Préparation des Données",
        fontsize=16, fontweight="bold", color=C_TEXT,
        pad=18,
    )

    # Palette étapes
    COLORS_STEP = {
        "collecte"   : "#4C9BE8",
        "nettoyage"  : "#5CB85C",
        "manquantes" : "#F0AD4E",
        "features"   : "#9B59B6",
        "encodage"   : "#1ABC9C",
        "split"      : "#E67E22",
        "train"      : "#E8534C",
    }

    steps = [
        # (x_centre, y_centre, label_titre, label_sous, couleur, icon)
        (1.6,  4.5, "Collecte\ndes données",
         "Feodo · Tranco\nURLhaus · ThreatFox\nOISD · Edgephish",
         COLORS_STEP["collecte"]),
        (4.2,  4.5, "Nettoyage\n& Déduplication",
         "Suppression doublons\nNormalisation cibles\nValidation format",
         COLORS_STEP["nettoyage"]),
        (6.8,  4.5, "Gestion valeurs\nmanquantes",
         "None = info absente\n(jamais substitué par 0)\nMissing features → NaN",
         COLORS_STEP["manquantes"]),
        (9.4,  4.5, "Extraction\ndes features",
         "IP : 5 features\nDomaine : 13 num + TLD\nURL : 19 lex + TLD",
         COLORS_STEP["features"]),
        (12.0, 4.5, "Encodage",
         "TLD → One-Hot\nOHE handle_unknown\n= ignore",
         COLORS_STEP["encodage"]),
        (14.6, 4.5, "Séparation\nTrain / Test",
         "IP/Dom : 80/20\nURL : 80/20 stratifié\nSplit temporel absent",
         COLORS_STEP["split"]),
        (17.2, 4.5, "Entraînement\ndu modèle",
         "XGBoost / ExtraTrees\nCross-validation (5-fold)\nSeuil OOF",
         COLORS_STEP["train"]),
    ]

    BOX_W  = 2.2
    BOX_H  = 3.8
    RADIUS = 0.18

    for idx, (xc, yc, titre, sous, color) in enumerate(steps):
        x0 = xc - BOX_W / 2
        y0 = yc - BOX_H / 2

        # Ombre légère
        shadow = FancyBboxPatch(
            (x0 + 0.06, y0 - 0.06), BOX_W, BOX_H,
            boxstyle=f"round,pad=0,rounding_size={RADIUS}",
            linewidth=0,
            facecolor="#CCCCCC",
            alpha=0.4,
            zorder=1,
        )
        ax.add_patch(shadow)

        # Fond de la boîte
        box = FancyBboxPatch(
            (x0, y0), BOX_W, BOX_H,
            boxstyle=f"round,pad=0,rounding_size={RADIUS}",
            linewidth=1.5,
            edgecolor=color,
            facecolor="white",
            zorder=2,
        )
        ax.add_patch(box)

        # En-tête colorée
        header = FancyBboxPatch(
            (x0, yc + 0.3), BOX_W, BOX_H / 2 - 0.3,
            boxstyle=f"round,pad=0,rounding_size={RADIUS}",
            linewidth=0,
            facecolor=color,
            alpha=0.88,
            zorder=3,
        )
        ax.add_patch(header)

        # Numéro étape
        ax.text(
            xc, yc + BOX_H / 2 - 0.35,
            str(idx + 1),
            ha="center", va="center",
            fontsize=13, fontweight="bold",
            color="white", zorder=5,
        )

        # Titre
        ax.text(
            xc, yc + 0.55,
            titre,
            ha="center", va="center",
            fontsize=9.5, fontweight="bold",
            color="white", zorder=5,
            multialignment="center",
        )

        # Sous-titre (détails)
        ax.text(
            xc, yc - 0.6,
            sous,
            ha="center", va="center",
            fontsize=8.2,
            color="#444444",
            zorder=5,
            multialignment="center",
            linespacing=1.5,
        )

        # Flèche vers la prochaine étape
        if idx < len(steps) - 1:
            x_next = steps[idx + 1][0]
            ax.annotate(
                "",
                xy=(x_next - BOX_W / 2 - 0.03, yc),
                xytext=(xc + BOX_W / 2 + 0.03, yc),
                arrowprops=dict(
                    arrowstyle="-|>",
                    color="#888888",
                    lw=1.8,
                    mutation_scale=16,
                ),
                zorder=6,
            )

    # Légende datasets en bas
    ds_info = [
        ("IP",      "14 351",  "5 features\ncomportementales",  COLORS_STEP["collecte"]),
        ("Domaine", "42 548",  "13 num + 52 TLD\n= 65 features", COLORS_STEP["features"]),
        ("URL",     "339 723", "19 lex + 815 TLD\n= 834 features", COLORS_STEP["train"]),
    ]
    y_leg = 1.05
    for i, (name, n, feat, col) in enumerate(ds_info):
        xc = 3.0 + i * 6.0
        rect = FancyBboxPatch(
            (xc - 2.4, y_leg - 0.55), 4.8, 1.25,
            boxstyle="round,pad=0,rounding_size=0.12",
            linewidth=1.2, edgecolor=col,
            facecolor=col, alpha=0.10, zorder=2,
        )
        ax.add_patch(rect)
        ax.text(xc, y_leg + 0.45, f"Dataset {name}",
                ha="center", va="center",
                fontsize=9, fontweight="bold", color=col, zorder=3)
        ax.text(xc, y_leg - 0.0, f"{n} échantillons  ·  {feat}",
                ha="center", va="center",
                fontsize=8, color="#444444", zorder=3, multialignment="center")

    ax.text(9.0, 0.22,
            "Stratégie : aucune imputation par zéro — "
            "les valeurs manquantes restent None/NaN et sont signalées au LLM.",
            ha="center", va="center",
            fontsize=8, fontstyle="italic", color="#777777")

    fig.tight_layout()
    save_fig(fig, "fig3_pipeline_preparation")


# ===========================================================================
# Figure 4 — Distribution des features numériques (bonus)
# ===========================================================================

def fig4_feature_distributions() -> None:
    print("\n[Fig 4] Distribution features numériques URL (top 6)…")

    df = pd.read_csv("data/datasets/url_features.csv", low_memory=False)
    features_to_plot = [
        ("len_url",          "Longueur de l'URL"),
        ("entropy_url",      "Entropie de l'URL"),
        ("num_dots",         "Nombre de points"),
        ("num_subdomains",   "Nombre de sous-domaines"),
        ("suspicious_kw_count", "Mots-clés suspects"),
        ("path_depth",       "Profondeur du chemin"),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    fig.suptitle(
        "Distribution des Features Lexicales — Dataset URL\n"
        "(Bénin vs Malveillant, 340 000 URLs)",
        fontsize=14, fontweight="bold", color=C_TEXT, y=1.01,
    )

    df_b = df[df["label"] == 0]
    df_m = df[df["label"] == 1]

    for ax, (feat, label) in zip(axes.flat, features_to_plot):
        vals_b = df_b[feat].dropna()
        vals_m = df_m[feat].dropna()

        cap = vals_b.quantile(0.99)
        vals_b = vals_b.clip(upper=cap)
        vals_m = vals_m.clip(upper=cap)

        bins = min(60, int(cap) + 1) if cap < 200 else 60

        ax.hist(vals_b, bins=bins, color=C_BENIN,   alpha=0.65,
                label="Bénin",       density=True, edgecolor="none")
        ax.hist(vals_m, bins=bins, color=C_MALVEIL, alpha=0.65,
                label="Malveillant", density=True, edgecolor="none")

        ax.set_title(label, fontsize=11, fontweight="bold", color=C_TEXT, pad=8)
        ax.set_xlabel("Valeur", **FONT_ANNOT)
        ax.set_ylabel("Densité", **FONT_ANNOT)
        ax.legend(fontsize=9, frameon=True, framealpha=0.85)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=9)

    fig.tight_layout()
    save_fig(fig, "fig4_feature_distributions_url")


# ===========================================================================
# Main
# ===========================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("Génération des figures PFE — Préparation des données")
    print(f"Sortie : {OUTPUT_DIR.resolve()}")
    print("=" * 60)

    fig1_repartition_labels()
    fig2_sources_malveillantes()
    fig3_pipeline_preparation()
    fig4_feature_distributions()

    print("\n" + "=" * 60)
    print("Toutes les figures ont été générées avec succès.")
    print(f"Emplacement : {OUTPUT_DIR.resolve()}")
    print("=" * 60)
