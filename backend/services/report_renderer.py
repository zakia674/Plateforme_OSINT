"""
backend/services/report_renderer.py

Rendu dashboard Cyber Risk / SOC — style professionnel PFE.

Deux fonctions publiques :
  render_individual_html(report_data: dict) -> str
  render_monitoring_html(report_data: dict) -> str
  html_to_pdf(html: str) -> bytes | None

Aucune logique métier ici — uniquement présentation.
Les données viennent de report_generator.py (déjà validé).
"""
from __future__ import annotations

import io
import base64
import logging
from datetime import datetime
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

# ── Palette ──────────────────────────────────────────────────────────────────
C = {
    "CRITICAL": "#c0392b", "HIGH": "#e67e22",
    "MEDIUM":   "#f39c12", "LOW":  "#27ae60", "UNKNOWN": "#7f8c8d",
    "CRITICAL_bg": "#fdf2f2", "HIGH_bg": "#fef6ec",
    "MEDIUM_bg":   "#fefcec", "LOW_bg":  "#edfaf3", "UNKNOWN_bg": "#f4f6f7",
    "CRITICAL_bd": "#f5b7b1", "HIGH_bd": "#fad7a0",
    "MEDIUM_bd":   "#fde8a0", "LOW_bd":  "#a9dfbf", "UNKNOWN_bd": "#ccd1d1",
    "primary": "#1a237e",   # bleu marine profond
    "secondary": "#283593",
    "accent":  "#1565c0",   # bleu SOC
    "accent2": "#0097a7",   # cyan
    "header_bg": "#0d1b4b",
    "card_bg":   "#ffffff",
    "page_bg":   "#f0f2f8",
    "text":      "#1a1a2e",
    "muted":     "#607d8b",
    "border":    "#cfd8dc",
    "table_head":"#eceff1",
    "table_alt": "#f8fafb",
}

LBL = {
    "CRITICAL": "CRITIQUE", "HIGH": "ÉLEVÉ",
    "MEDIUM": "MODÉRÉ",     "LOW":  "FAIBLE", "UNKNOWN": "INCONNU",
}

SOURCE_FR = {
    "virustotal": "VirusTotal",   "shodan": "Shodan",
    "abuseipdb":  "AbuseIPDB",    "alienvault_otx": "AlienVault OTX",
    "whois":      "WHOIS",        "urlhaus": "URLhaus",
    "email_osint":"Email OSINT",  "username_osint": "Sherlock",
    "phone_osint":"Phone OSINT",
}

FEAT_FR = {
    "vt_malicious":     "Moteurs VT malveillants",
    "vt_suspicious":    "Moteurs VT suspects",
    "abuse_score":      "Score AbuseIPDB (/100)",
    "abuse_reports":    "Signalements AbuseIPDB",
    "domain_age_days":  "Âge du domaine (jours)",
    "ports_open_count": "Ports réseau ouverts",
    "otx_pulse_count":  "Flux OTX (pulses)",
    "otx_risk_score":   "Score OTX (/100)",
    "urlhaus_url_count":"URLs malveillantes URLhaus",
}


# ── Graphiques matplotlib ────────────────────────────────────────────────────

def _b64png(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    buf.seek(0)
    return base64.b64encode(buf.read()).decode()


def _img(b64: str, alt: str = "", w: str = "100%") -> str:
    return (f"<img src='data:image/png;base64,{b64}' "
            f"alt='{alt}' style='width:{w};border-radius:6px;display:block'>")


def _chart_osint_bars(osint_sources: list) -> Optional[str]:
    """Barres horizontales des indicateurs numériques disponibles."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        rows = []
        for src in osint_sources:
            d = src.get("data") or {}
            label_prefix = SOURCE_FR.get(src.get("source", ""), src.get("source", ""))
            for key, label in FEAT_FR.items():
                v = d.get(key)
                if v is not None and isinstance(v, (int, float)) and v >= 0:
                    rows.append((f"{label_prefix} — {label}", float(v)))

        if not rows:
            return None

        rows = sorted(rows, key=lambda x: x[1], reverse=True)[:8]
        labels = [r[0] for r in rows]
        values = [r[1] for r in rows]

        # Couleurs selon valeur relative
        max_v = max(values) or 1
        bar_colors = []
        for v in values:
            ratio = v / max_v
            if ratio >= 0.75:
                bar_colors.append(C["CRITICAL"])
            elif ratio >= 0.4:
                bar_colors.append(C["HIGH"])
            elif ratio >= 0.15:
                bar_colors.append(C["MEDIUM"])
            else:
                bar_colors.append(C["accent2"])

        fig, ax = plt.subplots(figsize=(6.5, max(2.2, len(rows) * 0.52)))
        fig.patch.set_facecolor("white")
        ax.set_facecolor("#f8faff")

        bars = ax.barh(labels, values, color=bar_colors, height=0.52,
                       edgecolor="none")
        for bar, val in zip(bars, values):
            ax.text(bar.get_width() + max_v * 0.015,
                    bar.get_y() + bar.get_height() / 2,
                    f"{val:.0f}", va="center", ha="left", fontsize=8,
                    color="#37474f", fontweight="600")

        ax.set_xlim(0, max_v * 1.20)
        ax.invert_yaxis()
        ax.tick_params(axis="y", labelsize=8, colors="#455a64")
        ax.tick_params(axis="x", labelsize=7.5, colors="#78909c")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_visible(False)
        ax.spines["bottom"].set_color("#eceff1")
        ax.grid(axis="x", linestyle="--", alpha=0.4, color="#cfd8dc")
        ax.set_title("OSINT Indicators", fontsize=10, fontweight="bold",
                     color=C["primary"], pad=8, loc="left")
        plt.tight_layout(pad=0.4)
        b64 = _b64png(fig)
        plt.close(fig)
        return b64
    except Exception as exc:
        logger.warning("[Renderer] chart_osint_bars: %s", exc)
        return None


def _chart_shap(shap: list) -> Optional[str]:
    """SHAP bar chart : rouge = risque up, vert = risque down."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        if not shap:
            return None
        top = sorted(shap, key=lambda x: abs(x.get("shap_value", 0)), reverse=True)[:5]
        labels = [FEAT_FR.get(c["feature"], c["feature"]) for c in top]
        values = [c["shap_value"] for c in top]

        fig, ax = plt.subplots(figsize=(6.5, max(2.0, len(top) * 0.52)))
        fig.patch.set_facecolor("white")
        ax.set_facecolor("#f8faff")

        colors = [C["CRITICAL"] if v > 0 else C["LOW"] for v in values]
        ax.barh(labels, values, color=colors, height=0.48, edgecolor="none")
        ax.axvline(0, color="#b0bec5", linewidth=0.8)
        ax.invert_yaxis()
        ax.tick_params(axis="y", labelsize=8, colors="#455a64")
        ax.tick_params(axis="x", labelsize=7.5, colors="#78909c")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_visible(False)
        ax.grid(axis="x", linestyle="--", alpha=0.4, color="#cfd8dc")
        ax.set_title("Top SHAP Features (ML)", fontsize=10, fontweight="bold",
                     color=C["primary"], pad=8, loc="left")
        plt.tight_layout(pad=0.4)
        b64 = _b64png(fig)
        plt.close(fig)
        return b64
    except Exception as exc:
        logger.warning("[Renderer] chart_shap: %s", exc)
        return None


def _chart_level_bars(level_counts: dict) -> Optional[str]:
    """Bar chart vertical : répartition par niveau de risque."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        order  = ["CRITICAL", "HIGH", "MEDIUM", "LOW", "UNKNOWN"]
        lbls   = [LBL.get(l, l) for l in order if level_counts.get(l, 0) > 0]
        vals   = [level_counts[l] for l in order if level_counts.get(l, 0) > 0]
        cols   = [C[l] for l in order if level_counts.get(l, 0) > 0]

        if not vals:
            return None

        fig, ax = plt.subplots(figsize=(4.5, 3.0))
        fig.patch.set_facecolor("white")
        ax.set_facecolor("#f8faff")

        bars = ax.bar(lbls, vals, color=cols, edgecolor="none", width=0.52)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.04,
                    str(val), ha="center", va="bottom",
                    fontsize=11, fontweight="800", color="#263238")

        ax.set_ylim(0, max(vals) * 1.35)
        ax.tick_params(axis="x", labelsize=8.5, colors="#455a64")
        ax.tick_params(axis="y", labelsize=7.5, colors="#78909c")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_visible(False)
        ax.grid(axis="y", linestyle="--", alpha=0.35, color="#cfd8dc")
        ax.set_title("Threats by Risk Level", fontsize=10, fontweight="bold",
                     color=C["primary"], pad=8, loc="left")
        plt.tight_layout(pad=0.4)
        b64 = _b64png(fig)
        plt.close(fig)
        return b64
    except Exception as exc:
        logger.warning("[Renderer] chart_level_bars: %s", exc)
        return None


def _chart_trend(snapshot_history: list) -> Optional[str]:
    """
    Graphique en courbes d'évolution inter-rapports (4 séries : CRITIQUE/ÉLEVÉ/MODÉRÉ/FAIBLE).
    snapshot_history = liste chronologique de snapshots persistés.
    Si < 2 points : retourne None (message affiché à la place).
    """
    try:
        if len(snapshot_history) < 2:
            return None

        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.dates as mdates
        from datetime import datetime

        dates = []
        crit, high, med, low = [], [], [], []
        for s in snapshot_history:
            try:
                dt = datetime.fromisoformat(s["generated_at"].replace("Z", ""))
                dates.append(dt)
                crit.append(s.get("count_critical", 0))
                high.append(s.get("count_high", 0))
                med.append(s.get("count_medium", 0))
                low.append(s.get("count_low", 0))
            except Exception:
                pass

        if len(dates) < 2:
            return None

        fig, ax = plt.subplots(figsize=(7.5, 3.5))
        fig.patch.set_facecolor("white")
        ax.set_facecolor("#f8faff")

        series_data = [
            (crit, C["CRITICAL"], "CRITIQUE"),
            (high, C["HIGH"],     "ÉLEVÉ"),
            (med,  C["MEDIUM"],   "MODÉRÉ"),
            (low,  C["LOW"],      "FAIBLE"),
        ]
        for vals, color, label in series_data:
            if any(v > 0 for v in vals):
                ax.plot(dates, vals, "o-", color=color, linewidth=2.0,
                        markersize=5, markerfacecolor="white",
                        markeredgewidth=2, markeredgecolor=color,
                        label=label, zorder=3)

        span = (max(dates) - min(dates)).days
        if span <= 3:
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%d/%m %Hh"))
        elif span <= 30:
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%d/%m"))
        else:
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%m/%Y"))
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=25, ha="right")

        ax.set_ylabel("Nombre de cibles", fontsize=8, color=C["muted"])
        ax.set_ylim(bottom=0)
        ax.yaxis.set_major_locator(plt.MaxNLocator(integer=True))
        ax.tick_params(labelsize=7.5, colors="#78909c")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#eceff1")
        ax.spines["bottom"].set_color("#eceff1")
        ax.grid(axis="y", linestyle="--", alpha=0.35, color="#cfd8dc")
        ax.legend(fontsize=7.5, loc="upper right",
                  framealpha=0.85, edgecolor="#cfd8dc", ncol=2)
        ax.set_title("Évolution du risque par niveau — historique rapports",
                     fontsize=10, fontweight="bold",
                     color=C["primary"], pad=8, loc="left")
        plt.tight_layout(pad=0.5)
        b64 = _b64png(fig)
        plt.close(fig)
        return b64
    except Exception as exc:
        logger.warning("[Renderer] chart_trend: %s", exc)
        return None
    """
    Courbe d'évolution réelle des scores de risque sur la période.
    Utilise les points d'historique (timeline) de chaque cible.
    Chaque cible = une ligne distincte. Marqueurs sur les changements de niveau.
    """
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.dates as mdates
        import matplotlib.patches as mpatches
        from datetime import datetime

        # Construire les séries par cible
        series = []
        for td in target_details:
            pts = td.get("timeline") or []
            if len(pts) < 1:
                continue
            dates, scores, levels = [], [], []
            for p in pts:
                try:
                    dt = datetime.fromisoformat(p["date"].replace("Z", ""))
                    dates.append(dt)
                    scores.append(float(p["score"]))
                    levels.append((p.get("level") or "LOW").upper())
                except Exception:
                    pass
            if dates:
                series.append({
                    "label":  td.get("target_value", "")[:20],
                    "dates":  dates,
                    "scores": scores,
                    "levels": levels,
                })

        if not series:
            return None

        # Palette de lignes distincte par cible
        LINE_COLORS = ["#1565c0", "#c0392b", "#27ae60", "#8e44ad",
                       "#d35400", "#0097a7", "#795548", "#e91e63"]

        fig, ax = plt.subplots(figsize=(7.5, 3.8))
        fig.patch.set_facecolor("white")
        ax.set_facecolor("#f8faff")

        # Zones de fond par niveau
        ax.axhspan(75, 100, alpha=0.06, color=C["CRITICAL"])
        ax.axhspan(50, 75,  alpha=0.06, color=C["HIGH"])
        ax.axhspan(25, 50,  alpha=0.06, color=C["MEDIUM"])
        ax.axhspan(0,  25,  alpha=0.06, color=C["LOW"])
        for y, col in [(75, C["CRITICAL"]), (50, C["HIGH"]), (25, C["MEDIUM"])]:
            ax.axhline(y, color=col, linewidth=0.5, linestyle="--", alpha=0.45)

        for idx, s in enumerate(series):
            col = LINE_COLORS[idx % len(LINE_COLORS)]
            ax.plot(s["dates"], s["scores"],
                    "o-", color=col, linewidth=2.0, markersize=5,
                    markerfacecolor="white", markeredgewidth=2,
                    markeredgecolor=col, label=s["label"], zorder=3)

            # Marquer les transitions de niveau avec un symbole carré
            for i in range(1, len(s["levels"])):
                if s["levels"][i] != s["levels"][i - 1]:
                    ax.plot(s["dates"][i], s["scores"][i],
                            "s", color=col, markersize=8, zorder=4)

        ax.set_ylim(0, 105)
        ax.set_ylabel("Risk Score (/100)", fontsize=8, color=C["muted"])
        ax.tick_params(labelsize=7.5, colors="#78909c")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#eceff1")
        ax.spines["bottom"].set_color("#eceff1")
        ax.grid(axis="y", linestyle="--", alpha=0.35, color="#cfd8dc")

        # Format dates sur l'axe X selon l'étendue
        all_dates = [d for s in series for d in s["dates"]]
        if all_dates:
            span = (max(all_dates) - min(all_dates)).days
            if span <= 1:
                ax.xaxis.set_major_formatter(mdates.DateFormatter("%Hh"))
            elif span <= 7:
                ax.xaxis.set_major_formatter(mdates.DateFormatter("%d/%m %Hh"))
            else:
                ax.xaxis.set_major_formatter(mdates.DateFormatter("%d/%m"))
            plt.setp(ax.xaxis.get_majorticklabels(), rotation=25, ha="right")

        if len(series) > 1:
            ax.legend(fontsize=7, loc="upper right",
                      framealpha=0.85, edgecolor="#cfd8dc")

        # Légende niveaux
        level_handles = [
            mpatches.Patch(color=C["CRITICAL"], alpha=0.55, label="CRITIQUE ≥75"),
            mpatches.Patch(color=C["HIGH"],     alpha=0.55, label="ÉLEVÉ ≥50"),
            mpatches.Patch(color=C["MEDIUM"],   alpha=0.55, label="MODÉRÉ ≥25"),
            mpatches.Patch(color=C["LOW"],      alpha=0.55, label="FAIBLE <25"),
        ]
        ax.legend(handles=level_handles + [
            plt.Line2D([0], [0], color=c, linewidth=2, label=s["label"])
            for s, c in zip(series, LINE_COLORS[:len(series)])
        ], fontsize=6.5, loc="upper right", framealpha=0.85, edgecolor="#cfd8dc",
           ncol=2)

        ax.set_title("Risk Score Evolution — Historical Timeline",
                     fontsize=10, fontweight="bold",
                     color=C["primary"], pad=8, loc="left")
        plt.tight_layout(pad=0.5)
        b64 = _b64png(fig)
        plt.close(fig)
        return b64
    except Exception as exc:
        logger.warning("[Renderer] chart_timeline: %s", exc)
        return None


# ── CSS commun ───────────────────────────────────────────────────────────────

def _css() -> str:
    return f"""
* {{ box-sizing:border-box; margin:0; padding:0; }}
body {{
  font-family: 'Segoe UI', system-ui, sans-serif;
  font-size: 13px; background: {C['page_bg']}; color: {C['text']};
  max-width: 1020px; margin: 0 auto; padding: 0;
}}

/* ── HEADER ── */
.rpt-header {{
  background: {C['header_bg']};
  padding: 22px 32px; display: flex;
  justify-content: space-between; align-items: flex-start;
  flex-wrap: wrap; gap: 12px;
}}
.rpt-header h1 {{
  font-size: 15px; font-weight: 800; letter-spacing: 1.5px;
  text-transform: uppercase; color: #e3f2fd; margin-bottom: 3px;
}}
.rpt-header .subtitle {{
  font-size: 11px; color: #90a4ae; letter-spacing: .5px;
}}
.rpt-header .target-badge {{
  background: rgba(255,255,255,.08); border: 1px solid rgba(255,255,255,.14);
  border-radius: 8px; padding: 8px 16px; text-align: right;
}}
.rpt-header .target-badge .val {{
  font-family: monospace; font-size: 16px; font-weight: 700;
  color: #e3f2fd; letter-spacing: .5px;
}}
.rpt-header .target-badge .type-pill {{
  display: inline-block; background: rgba(21,101,192,.6);
  color: #bbdefb; font-size: 10px; font-weight: 700;
  padding: 2px 8px; border-radius: 10px; margin-left: 6px;
  text-transform: uppercase; letter-spacing: .5px;
}}

/* ── BODY WRAPPER ── */
.rpt-body {{ padding: 24px 28px; }}

/* ── SECTIONS ── */
.section {{ margin-bottom: 26px; }}
.section-title {{
  font-size: 10.5px; font-weight: 700; letter-spacing: 1.2px;
  text-transform: uppercase; color: {C['accent']}; margin-bottom: 12px;
  padding-bottom: 5px; border-bottom: 2px solid {C['accent']};
  display: inline-block;
}}

/* ── KPI GRID ── */
.kpi-grid {{
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(140px, 1fr));
  gap: 12px; margin-bottom: 24px;
}}
.kpi-card {{
  background: white; border: 1px solid {C['border']};
  border-radius: 10px; padding: 16px 18px;
  box-shadow: 0 1px 4px rgba(0,0,0,.06);
}}
.kpi-card .kpi-lbl {{
  font-size: 9.5px; font-weight: 700; text-transform: uppercase;
  letter-spacing: .8px; color: {C['muted']}; margin-bottom: 6px;
}}
.kpi-card .kpi-val {{
  font-size: 26px; font-weight: 900; line-height: 1;
  letter-spacing: -1px; color: {C['primary']};
}}
.kpi-card .kpi-sub {{
  font-size: 10px; color: {C['muted']}; margin-top: 4px;
}}
.kpi-card.kpi-critical {{ border-top: 3px solid {C['CRITICAL']}; }}
.kpi-card.kpi-high     {{ border-top: 3px solid {C['HIGH']}; }}
.kpi-card.kpi-medium   {{ border-top: 3px solid {C['MEDIUM']}; }}
.kpi-card.kpi-low      {{ border-top: 3px solid {C['LOW']}; }}
.kpi-card.kpi-unknown  {{ border-top: 3px solid {C['UNKNOWN']}; }}
.kpi-card.kpi-primary  {{ border-top: 3px solid {C['accent']}; }}

/* ── BADGE de risque ── */
.risk-badge {{
  display: inline-block; padding: 4px 14px; border-radius: 20px;
  font-weight: 800; font-size: 11.5px; letter-spacing: .6px;
  text-transform: uppercase; color: white;
}}
.badge-CRITICAL {{ background:{C['CRITICAL']}; }}
.badge-HIGH     {{ background:{C['HIGH']}; }}
.badge-MEDIUM   {{ background:{C['MEDIUM']}; color:#1a1a2e; }}
.badge-LOW      {{ background:{C['LOW']}; }}
.badge-UNKNOWN  {{ background:{C['UNKNOWN']}; }}

/* ── Score Ring (texte) ── */
.score-display {{
  display: flex; align-items: center; gap: 16px;
  background: white; border: 1px solid {C['border']};
  border-radius: 12px; padding: 18px 22px;
  box-shadow: 0 1px 4px rgba(0,0,0,.06);
}}
.score-num {{
  font-size: 52px; font-weight: 900; letter-spacing: -3px;
  line-height: 1;
}}
.score-denom {{
  font-size: 16px; font-weight: 400; color: {C['muted']}; margin-top: 6px;
}}

/* ── GRILLE 2 colonnes ── */
.grid-2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }}
.grid-3 {{ display: grid; grid-template-columns: repeat(3,1fr); gap: 16px; }}

/* ── CARD générique ── */
.card {{
  background: white; border: 1px solid {C['border']};
  border-radius: 10px; padding: 18px 20px;
  box-shadow: 0 1px 4px rgba(0,0,0,.06);
}}
.card-title {{
  font-size: 10.5px; font-weight: 700; text-transform: uppercase;
  letter-spacing: .8px; color: {C['muted']}; margin-bottom: 12px;
  padding-bottom: 6px; border-bottom: 1px solid {C['border']};
}}

/* ── TABLEAUX ── */
table {{ width:100%; border-collapse:collapse; font-size:12px; }}
th {{
  text-align:left; font-size:9.5px; text-transform:uppercase;
  letter-spacing:.5px; font-weight:700; color:{C['muted']};
  padding:8px 10px; background:{C['table_head']};
  border-bottom: 1px solid {C['border']};
}}
td {{
  padding:9px 10px; border-bottom:1px solid #f0f2f5;
  vertical-align:middle;
}}
tr:last-child td {{ border-bottom:none; }}
tr:nth-child(even) td {{ background:{C['table_alt']}; }}

/* ── Indicateurs sources ── */
.src-ok   {{ color:{C['LOW']};      font-weight:700; }}
.src-warn {{ color:{C['MEDIUM']};   font-weight:700; }}
.src-bad  {{ color:{C['CRITICAL']}; font-weight:700; }}
.src-nd   {{ color:{C['UNKNOWN']};  font-style:italic; }}

/* ── INFO BLOCK ── */
.info-block {{
  background: #e8f4fd; border-left: 3px solid {C['accent']};
  border-radius: 0 8px 8px 0; padding: 12px 16px;
  font-size: 13px; line-height: 1.75; color: #1a2e4a;
}}
.warn-block {{
  background: {C['HIGH_bg']}; border-left: 3px solid {C['HIGH']};
  border-radius: 0 8px 8px 0; padding: 12px 16px;
  font-size: 13px; line-height: 1.75; color: #4a2010;
}}
.danger-block {{
  background: {C['CRITICAL_bg']}; border-left: 3px solid {C['CRITICAL']};
  border-radius: 0 8px 8px 0; padding: 12px 16px;
  font-size: 13px; line-height: 1.75; color: #4a0f0f;
}}
.ok-block {{
  background: {C['LOW_bg']}; border-left: 3px solid {C['LOW']};
  border-radius: 0 8px 8px 0; padding: 12px 16px;
  font-size: 13px; line-height: 1.75; color: #0f3a1f;
}}

/* ── PILL ── */
.pill {{
  display:inline-block; padding:2px 10px; border-radius:12px;
  font-size:10.5px; font-weight:700; margin:2px;
}}

/* ── FOOTER ── */
.rpt-footer {{
  background: {C['header_bg']}; padding: 12px 32px;
  display: flex; justify-content: space-between; align-items: center;
  font-size: 10px; color: #90a4ae;
}}
.rpt-footer b {{ color: #e3f2fd; }}

/* ── ACTIONS LIST ── */
ul.actions {{ list-style:none; padding:0; margin:8px 0; }}
ul.actions li {{
  padding: 5px 0 5px 20px; position:relative;
  border-bottom: 1px solid #f0f2f5; font-size:12px; color:#37474f;
}}
ul.actions li:last-child {{ border-bottom:none; }}
ul.actions li::before {{
  content:"›"; position:absolute; left:5px;
  color:{C['accent']}; font-weight:800; font-size:14px;
}}

img {{ max-width:100%; }}
"""


# ── Helpers HTML ─────────────────────────────────────────────────────────────

def _kpi(label: str, value: str, sub: str = "", css_class: str = "kpi-primary") -> str:
    sub_html = f"<div class='kpi-sub'>{sub}</div>" if sub else ""
    return (f"<div class='kpi-card {css_class}'>"
            f"<div class='kpi-lbl'>{label}</div>"
            f"<div class='kpi-val'>{value}</div>"
            f"{sub_html}"
            f"</div>")


def _level_kpi(level: str, count: int) -> str:
    css = f"kpi-{level.lower()}"
    lbl_fr = LBL.get(level.upper(), level)
    val_color = C.get(level.upper(), C["UNKNOWN"])
    return (f"<div class='kpi-card {css}'>"
            f"<div class='kpi-lbl'>{lbl_fr}</div>"
            f"<div class='kpi-val' style='color:{val_color}'>{count}</div>"
            f"<div class='kpi-sub'>cibles</div>"
            f"</div>")


def _badge(level: str) -> str:
    l = (level or "UNKNOWN").upper()
    return f"<span class='risk-badge badge-{l}'>{LBL.get(l, l)}</span>"


def _section(title: str, content: str) -> str:
    return (f"<div class='section'>"
            f"<div class='section-title'>{title}</div>"
            f"{content}"
            f"</div>")


def _card(title: str, content: str) -> str:
    return (f"<div class='card'>"
            f"<div class='card-title'>{title}</div>"
            f"{content}"
            f"</div>")


def _src_verdict(src_name: str, data: dict) -> tuple[str, str, str]:
    """Retourne (icon_html, verdict_text, detail_text) selon la source."""
    ok_  = "<span class='src-ok'>Propre</span>"
    warn = lambda t: f"<span class='src-warn'>Attention: {t}</span>"
    bad  = lambda t: f"<span class='src-bad'>Alerte: {t}</span>"
    nd_  = "<span class='src-nd'>N/D</span>"

    if src_name == "virustotal":
        hs  = data.get("hash_status")
        vm  = data.get("vt_malicious", data.get("malicious"))
        te  = data.get("total_engines")
        mal = vm if vm is not None else data.get("malicious")
        if hs == "unknown":
            return nd_, warn("Non reference"), "Hash absent de VT"
        if hs == "unavailable":
            return nd_, "<span class='src-nd'>API indisponible</span>", "Impossible d'interroger VT"
        if mal is not None:
            total = te or "?"
            if int(mal) == 0:
                return ok_, ok_, f"0/{total} moteurs"
            return bad(f"{int(mal)}/{total}"), bad("Malveillant"), f"{int(mal)}/{total} moteurs detectent un malware"
        return nd_, nd_, "-"

    if src_name == "abuseipdb":
        sc   = data.get("abuse_confidence_score")
        reps = data.get("total_reports", 0) or 0
        if sc is None:
            return nd_, nd_, "-"
        if sc >= 50:
            return bad(f"{sc:.0f}%"), bad("Signale"), f"Score {sc:.0f}/100 - {reps} signalement(s)"
        if sc >= 10:
            return warn(f"{sc:.0f}%"), warn("Suspect"), f"Score {sc:.0f}/100 - {reps} signalement(s)"
        return ok_, ok_, f"Score {sc:.0f}/100"

    if src_name == "alienvault_otx":
        p = int(data.get("otx_pulse_count", 0) or 0)
        s = data.get("otx_risk_score", 0) or 0
        if p > 0:
            return warn(str(p)), warn(f"{p} flux"), f"{p} pulse(s) - score {s}/100"
        return ok_, ok_, "0 flux connu"

    if src_name == "shodan":
        ports = data.get("ports_open") or []
        np    = len(ports) if isinstance(ports, list) else (int(ports) if ports else 0)
        nv    = data.get("vulnerability_count") or 0
        if nv:
            return warn(str(nv)), warn(f"{nv} CVE"), f"{np} port(s) ouvert(s)"
        if np > 5:
            return warn(str(np)), warn(f"{np} ports"), "Surface exposee"
        return ok_, ok_, f"{np} port(s) ouvert(s)"

    if src_name == "whois":
        rec = data.get("recently_created")
        age = data.get("domain_age_days")
        if rec:
            return warn("Recent"), warn("Domaine recent"), (f"Cree il y a {age:.0f} j" if age else "Domaine recent")
        if age:
            return ok_, ok_, f"Age : {age:.0f} jours"
        return nd_, nd_, "-"

    if src_name == "urlhaus":
        cnt = int(data.get("urlhaus_url_count", 0) or 0)
        if cnt:
            return bad(str(cnt)), bad(f"{cnt} URL(s)"), f"{cnt} URL(s) malveillante(s)"
        return ok_, ok_, "Non repertorie"

    if src_name == "email_osint":
        sc = data.get("risk_score")
        if sc is None:
            return nd_, "<span class='src-nd'>Donnees insuffisantes</span>", "Aucune source email n'a repondu"
        if sc >= 50:
            return bad(f"{sc}"), bad("Risque"), f"Score {sc}/100"
        if sc >= 25:
            return warn(f"{sc}"), warn("Suspect"), f"Score {sc}/100"
        return ok_, ok_, f"Score {sc}/100"

    if src_name == "username_osint":
        accts  = data.get("accounts_found")
        sh_ok  = data.get("sherlock_success", False)
        if not sh_ok:
            return nd_, "<span class='src-nd'>Scan indisponible</span>", data.get("sherlock_reason", "Sherlock non execute")
        if accts is None:
            return nd_, nd_, "-"
        if accts == 0:
            return ok_, ok_, "0 compte trouve (scan complet)"
        return warn(str(accts)), warn(f"{accts} compte(s)"), f"{accts} profil(s) detecte(s)"

    # generique
    lvl = (data.get("risk_level") or "").upper()
    if lvl in ("HIGH", "CRITICAL"):
        return bad(lvl), bad(LBL.get(lvl, lvl)), "-"
    if lvl == "MEDIUM":
        return warn(lvl), warn(LBL.get(lvl, lvl)), "-"
    if lvl == "LOW":
        return ok_, ok_, "-"
    return nd_, nd_, "-"


def _chart_timeline(target_details: list) -> Optional[str]:
    """
    Courbe d'évolution réelle des scores de risque sur la période.
    Chaque cible = une ligne distincte.
    """
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.dates as mdates
        import matplotlib.patches as mpatches
        from datetime import datetime as _dt

        series = []
        for td in target_details:
            pts = td.get("timeline") or []
            if len(pts) < 1:
                continue
            dates, scores, levels = [], [], []
            for p in pts:
                try:
                    d = _dt.fromisoformat(p["date"].replace("Z", ""))
                    dates.append(d)
                    scores.append(float(p["score"]))
                    levels.append((p.get("level") or "LOW").upper())
                except Exception:
                    pass
            if dates:
                series.append({
                    "label":  td.get("target_value", "")[:20],
                    "dates":  dates,
                    "scores": scores,
                    "levels": levels,
                })

        if not series:
            return None

        LINE_COLORS = ["#1565c0", "#c0392b", "#27ae60", "#8e44ad",
                       "#d35400", "#0097a7", "#795548", "#e91e63"]

        fig, ax = plt.subplots(figsize=(7.5, 3.8))
        fig.patch.set_facecolor("white")
        ax.set_facecolor("#f8faff")

        ax.axhspan(75, 100, alpha=0.06, color=C["CRITICAL"])
        ax.axhspan(50, 75,  alpha=0.06, color=C["HIGH"])
        ax.axhspan(25, 50,  alpha=0.06, color=C["MEDIUM"])
        ax.axhspan(0,  25,  alpha=0.06, color=C["LOW"])
        for y, col in [(75, C["CRITICAL"]), (50, C["HIGH"]), (25, C["MEDIUM"])]:
            ax.axhline(y, color=col, linewidth=0.5, linestyle="--", alpha=0.45)

        for idx, s in enumerate(series):
            col = LINE_COLORS[idx % len(LINE_COLORS)]
            ax.plot(s["dates"], s["scores"], "o-", color=col, linewidth=2.0,
                    markersize=5, markerfacecolor="white", markeredgewidth=2,
                    markeredgecolor=col, label=s["label"], zorder=3)
            for i in range(1, len(s["levels"])):
                if s["levels"][i] != s["levels"][i - 1]:
                    ax.plot(s["dates"][i], s["scores"][i], "s", color=col,
                            markersize=8, zorder=4)

        ax.set_ylim(0, 105)
        ax.set_ylabel("Score (/100)", fontsize=8, color=C["muted"])
        ax.tick_params(labelsize=7.5, colors="#78909c")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#eceff1")
        ax.spines["bottom"].set_color("#eceff1")
        ax.grid(axis="y", linestyle="--", alpha=0.35, color="#cfd8dc")

        all_dates = [d for s in series for d in s["dates"]]
        if all_dates:
            span = (max(all_dates) - min(all_dates)).days
            if span <= 1:
                ax.xaxis.set_major_formatter(mdates.DateFormatter("%Hh"))
            elif span <= 7:
                ax.xaxis.set_major_formatter(mdates.DateFormatter("%d/%m %Hh"))
            else:
                ax.xaxis.set_major_formatter(mdates.DateFormatter("%d/%m"))
            plt.setp(ax.xaxis.get_majorticklabels(), rotation=25, ha="right")

        level_handles = [
            mpatches.Patch(color=C["CRITICAL"], alpha=0.55, label="CRITIQUE ≥75"),
            mpatches.Patch(color=C["HIGH"],     alpha=0.55, label="ÉLEVÉ ≥50"),
            mpatches.Patch(color=C["MEDIUM"],   alpha=0.55, label="MODÉRÉ ≥25"),
            mpatches.Patch(color=C["LOW"],      alpha=0.55, label="FAIBLE <25"),
        ]
        ax.legend(
            handles=level_handles + [
                plt.Line2D([0], [0], color=c, linewidth=2, label=s["label"])
                for s, c in zip(series, LINE_COLORS[:len(series)])
            ],
            fontsize=6.5, loc="upper right", framealpha=0.85,
            edgecolor="#cfd8dc", ncol=2,
        )

        ax.set_title("Analyse des risques — évolution des scores",
                     fontsize=10, fontweight="bold",
                     color=C["primary"], pad=8, loc="left")
        plt.tight_layout(pad=0.5)
        b64 = _b64png(fig)
        plt.close(fig)
        return b64
    except Exception as exc:
        logger.warning("[Renderer] chart_timeline: %s", exc)
        return None


# ── RAPPORT INDIVIDUEL ────────────────────────────────────────────────────────

def _render_ioc_graph(ioc_graph: list) -> str:
    """Graphe IOC en SVG inline — nœuds et arêtes, sans JS externe."""
    if not ioc_graph:
        return ""

    # Palette couleur par type de nœud
    NODE_COLORS = {
        "ip":       "#1565c0", "domain":   "#6a1b9a",
        "url":      "#00838f", "malware":  "#c62828",
        "campaign": "#e65100", "email":    "#558b2f",
    }
    NODE_ICONS = {
        "ip": "IP", "domain": "DOM", "url": "URL",
        "malware": "MAL", "campaign": "CAM", "email": "EML",
    }
    RELATION_LABELS = {
        "dns_resolution":         "DNS",
        "otx_co_occurrence":      "OTX",
        "vt_co_detection":        "VT",
        "urlhaus_co_occurrence":  "URLhaus",
        "abuseipdb_common_report":"Abuse",
    }

    # Construire la liste des nœuds uniques
    nodes_map: dict = {}
    for r in ioc_graph:
        for val, ntype in [(r["source_ioc"], r["source_type"]),
                           (r["target_ioc"],  r["target_type"])]:
            if val not in nodes_map:
                nodes_map[val] = ntype

    nodes = list(nodes_map.items())  # [(value, type), ...]
    n = len(nodes)
    if n == 0:
        return ""

    # Limiter à 20 nœuds max pour la lisibilité
    if n > 20:
        nodes = nodes[:20]
        nodes_map = dict(nodes)
        ioc_graph = [r for r in ioc_graph
                     if r["source_ioc"] in nodes_map and r["target_ioc"] in nodes_map]

    # Layout circulaire
    import math
    cx, cy, radius = 380, 200, 140
    positions = {}
    for i, (val, _) in enumerate(nodes):
        angle = (2 * math.pi * i / len(nodes)) - math.pi / 2
        positions[val] = (
            round(cx + radius * math.cos(angle)),
            round(cy + radius * math.sin(angle)),
        )

    # Nœud central = la cible de l'investigation (premier nœud source le plus fréquent)
    from collections import Counter
    src_count = Counter(r["source_ioc"] for r in ioc_graph)
    center_node = src_count.most_common(1)[0][0] if src_count else nodes[0][0]
    positions[center_node] = (cx, cy)

    # SVG
    lines = []
    lines.append('<svg xmlns="http://www.w3.org/2000/svg" '
                 'width="760" height="400" viewBox="0 0 760 400" '
                 'style="background:#f8faff;border-radius:8px;font-family:\'Segoe UI\',sans-serif">')

    # Arêtes
    drawn_edges = set()
    for r in ioc_graph:
        s, t = r["source_ioc"], r["target_ioc"]
        if s not in positions or t not in positions:
            continue
        edge_key = (min(s, t), max(s, t))
        if edge_key in drawn_edges:
            continue
        drawn_edges.add(edge_key)
        x1, y1 = positions[s]
        x2, y2 = positions[t]
        rel_lbl = RELATION_LABELS.get(r["relation_type"], r["relation_type"][:8])
        mx, my = (x1 + x2) // 2, (y1 + y2) // 2
        lines.append(
            f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" '
            f'stroke="#b0bec5" stroke-width="1.5" stroke-dasharray="4,2" opacity="0.7"/>'
        )
        lines.append(
            f'<text x="{mx}" y="{my - 3}" text-anchor="middle" '
            f'font-size="8" fill="#78909c">{rel_lbl}</text>'
        )

    # Nœuds
    for val, ntype in nodes:
        x, y = positions[val]
        color = NODE_COLORS.get(ntype, "#607d8b")
        lbl   = NODE_ICONS.get(ntype, ntype[:3].upper())
        is_center = (val == center_node)
        r_size = 22 if is_center else 16
        stroke_w = "3" if is_center else "1.5"
        # cercle
        lines.append(
            f'<circle cx="{x}" cy="{y}" r="{r_size}" fill="{color}" '
            f'stroke="white" stroke-width="{stroke_w}" opacity="0.92"/>'
        )
        # type label dans le cercle
        lines.append(
            f'<text x="{x}" y="{y + 4}" text-anchor="middle" '
            f'font-size="8" font-weight="700" fill="white">{lbl}</text>'
        )
        # valeur tronquée sous le nœud
        short_val = val if len(val) <= 18 else val[:15] + "…"
        lines.append(
            f'<text x="{x}" y="{y + r_size + 12}" text-anchor="middle" '
            f'font-size="8" fill="#37474f">{short_val}</text>'
        )

    # Légende
    legend_x = 600
    legend_items = [(t, c) for t, c in NODE_COLORS.items()
                    if any(ntype == t for _, ntype in nodes)]
    for i, (ntype, color) in enumerate(legend_items[:6]):
        lx, ly = legend_x, 30 + i * 20
        lines.append(f'<circle cx="{lx}" cy="{ly}" r="7" fill="{color}" opacity="0.85"/>')
        lines.append(
            f'<text x="{lx + 12}" y="{ly + 4}" font-size="9" fill="#455a64">'
            f'{ntype.upper()}</text>'
        )

    lines.append('</svg>')
    return "\n".join(lines)


def _render_risk_matrix(score: float, level: str, osint: list) -> str:
    """Matrice 5x5 rendue comme image PNG base64 — sans tableau HTML texte."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.patches as mpatches
        import numpy as np

        GRAV = ["1\nNegligeable", "2\nMineure", "3\nModeree", "4\nMajeure", "5\nCritique"]
        PROB = ["5 - Tres\nprobable", "4 - Probable", "3 - Possible",
                "2 - Peu\nprobable", "1 - Tres peu\nprobable"]
        TXT = [
            ["Faible", "Moyen",  "Eleve",  "Eleve",  "Eleve"],
            ["Faible", "Moyen",  "Moyen",  "Eleve",  "Eleve"],
            ["Faible", "Faible", "Moyen",  "Eleve",  "Eleve"],
            ["Faible", "Faible", "Moyen",  "Moyen",  "Eleve"],
            ["Faible", "Faible", "Faible", "Faible", "Moyen"],
        ]
        # Couleurs RGB normalisées
        G = (0.18, 0.80, 0.44)   # vert
        Y = (0.94, 0.77, 0.06)   # jaune
        R = (0.91, 0.30, 0.24)   # rouge
        COL = [
            [G, Y, R, R, R],
            [G, Y, Y, R, R],
            [G, G, Y, R, R],
            [G, G, Y, Y, R],
            [G, G, G, G, Y],
        ]
        DARK = (0.05, 0.11, 0.29)  # fond marine

        if not score:
            score = 0.0
        gi = min(int(score / 20), 4)
        sig = sum(
            1 for s in osint for k in
            ("vt_malicious", "malicious", "abuse_confidence_score",
             "otx_pulse_count", "urlhaus_url_count")
            if (s.get("data") or {}).get(k) not in (None, 0)
        )
        pr = max(0, 4 - min(sig + (1 if level in ("HIGH", "CRITICAL") else 0), 4))

        fig, ax = plt.subplots(figsize=(7.2, 3.8))
        fig.patch.set_facecolor(DARK)
        ax.set_facecolor(DARK)

        for ri in range(5):
            for ci in range(5):
                color = COL[ri][ci]
                rect = mpatches.FancyBboxPatch(
                    (ci + 0.03, 4 - ri + 0.03), 0.94, 0.94,
                    boxstyle="round,pad=0.02",
                    facecolor=color, edgecolor="white", linewidth=0.5
                )
                ax.add_patch(rect)
                txt_color = "white" if color in (G, R) else "#111111"
                ax.text(ci + 0.5, 4 - ri + 0.5, TXT[ri][ci],
                        ha="center", va="center",
                        fontsize=8, fontweight="bold", color=txt_color,
                        fontfamily="DejaVu Serif")
                # Marqueur position actuelle
                if ri == pr and ci == gi:
                    ax.plot(ci + 0.5, 4 - ri + 0.5, "o",
                            color="white", markersize=14, zorder=5, alpha=0.35)
                    ax.plot(ci + 0.5, 4 - ri + 0.5, "o",
                            color="white", markersize=7, zorder=6)

        # En-têtes colonnes (Gravite)
        for ci, g in enumerate(GRAV):
            ax.text(ci + 0.5, 5.1, g, ha="center", va="bottom",
                    fontsize=7.5, fontweight="bold", color="#cbd5e1",
                    fontfamily="DejaVu Serif")

        # En-têtes lignes (Probabilite)
        for ri, p in enumerate(PROB):
            ax.text(-0.08, 4 - ri + 0.5, p, ha="right", va="center",
                    fontsize=7, fontweight="bold", color="#cbd5e1",
                    fontfamily="DejaVu Serif")

        # Titre axes
        ax.text(2.5, 5.55, "Gravite", ha="center", va="bottom",
                fontsize=8.5, fontweight="bold", color="#e3f2fd",
                fontfamily="DejaVu Serif")
        ax.text(-1.05, 2.5, "Probabilite", ha="center", va="center",
                fontsize=8.5, fontweight="bold", color="#e3f2fd", rotation=90,
                fontfamily="DejaVu Serif")

        # Legende
        patches = [
            mpatches.Patch(facecolor=R, edgecolor="white", linewidth=0.5, label="Eleve"),
            mpatches.Patch(facecolor=Y, edgecolor="white", linewidth=0.5, label="Moyen"),
            mpatches.Patch(facecolor=G, edgecolor="white", linewidth=0.5, label="Faible"),
        ]
        leg = ax.legend(handles=patches, loc="lower right",
                        bbox_to_anchor=(1.0, -0.01),
                        fontsize=7.5, framealpha=0.15,
                        edgecolor="#cbd5e1", labelcolor="white",
                        fancybox=True)
        for text in leg.get_texts():
            text.set_fontfamily("DejaVu Serif")

        lbl_fr = {"CRITICAL": "CRITIQUE", "HIGH": "ELEVE",
                  "MEDIUM": "MODERE", "LOW": "FAIBLE"}.get(level, level)
        ax.set_title(
            f"Position estimee : Score {score:.1f}/100 - Niveau {lbl_fr} - {sig} signal(s)",
            fontsize=7.5, color="#90a4ae", pad=4, loc="left",
            fontfamily="DejaVu Serif"
        )

        ax.set_xlim(-1.3, 5.1)
        ax.set_ylim(-0.15, 5.7)
        ax.axis("off")
        plt.tight_layout(pad=0.3)

        b64 = _b64png(fig)
        plt.close(fig)
        return f"<img src='data:image/png;base64,{b64}' alt='Matrice des risques' style='width:100%;max-width:680px;display:block;border-radius:6px'>"
    except Exception as exc:
        logger.warning("[Renderer] _render_risk_matrix image: %s", exc)
        # Fallback minimaliste sans tableau
        lbl_fr = {"CRITICAL": "CRITIQUE", "HIGH": "ELEVE", "MEDIUM": "MODERE", "LOW": "FAIBLE"}.get(level, level)
        return f"<p style='color:#90a4ae;font-size:11px'>Matrice non disponible. Score {score:.1f}/100 - Niveau {lbl_fr}</p>"


def _verdict_text(level: str) -> str:
    return {
        "CRITICAL": "Menace critique - action immediate requise",
        "HIGH":     "Risque eleve - investigation prioritaire sous 24 a 48h",
        "MEDIUM":   "Risque modere - surveillance renforcee recommandee",
        "LOW":      "Risque faible - surveillance standard suffisante",
        "UNKNOWN":  "Niveau indetermine - sources insuffisantes",
    }.get(level, "Niveau de risque a evaluer")


def _two_cols_osint(osint: list, level: str) -> str:
    positifs, negatifs = [], []
    for src in osint:
        d = src.get("data") or {}
        s = src.get("source", "")
        lbl = SOURCE_FR.get(s, s)
        vm  = d.get("malicious") or d.get("vt_malicious") or 0
        ab  = d.get("abuse_confidence_score") or 0
        otx = d.get("otx_pulse_count") or 0
        ulh = d.get("urlhaus_url_count") or 0
        rec = d.get("recently_created")
        if vm >= 1:  negatifs.append(f"{lbl} : {int(vm)} moteur(s) positif(s)")
        if ab >= 50: negatifs.append(f"{lbl} : score d'abus {ab:.0f}/100")
        if otx >= 1: negatifs.append(f"OTX : {int(otx)} pulse(s) de menace")
        if ulh >= 1: negatifs.append(f"URLhaus : {int(ulh)} URL malveillante(s)")
        if rec:      negatifs.append("Domaine créé récemment — risque phishing")
        if vm == 0 and ab < 25 and otx == 0 and ulh == 0 and not rec:
            positifs.append(f"{lbl} — aucun signal détecté")
    pos_html = "".join(f"<li>✓ {p}</li>" for p in positifs[:4]) or "<li style='color:#90a4ae'>Aucun point fort identifié</li>"
    neg_html = "".join(f"<li>⚠ {n}</li>" for n in negatifs[:6]) or "<li style='color:#90a4ae'>Aucune non-conformité critique détectée</li>"
    return (
        "<div class='two-cols'>"
        f"<div class='col'><div class='col-title ok'>✓ Signaux positifs</div><ul>{pos_html}</ul></div>"
        f"<div class='col'><div class='col-title bad'>⚠ Signaux d'alerte prioritaires</div><ul>{neg_html}</ul></div>"
        "</div>"
    )


def _osint_audit_table(osint: list) -> str:
    if not osint:
        return "<p style='padding:16px;color:#90a4ae;font-size:11px'>Aucune source OSINT disponible.</p>"
    STATUS_OK  = "<span style='background:#edfaf3;color:#27ae60;font-size:9.5px;font-weight:700;padding:2px 8px;border-radius:10px'>Propre</span>"
    STATUS_BAD = "<span style='background:#fdf2f2;color:#c0392b;font-size:9.5px;font-weight:700;padding:2px 8px;border-radius:10px'>Alerte</span>"
    STATUS_ND  = "<span style='background:#f4f6f7;color:#7f8c8d;font-size:9.5px;font-weight:700;padding:2px 8px;border-radius:10px'>N/D</span>"
    RISK_PILL = {
        "CRITICAL": "<span class='lvl-badge lvl-CRITICAL'>Critique</span>",
        "HIGH":     "<span class='lvl-badge lvl-HIGH'>Élevé</span>",
        "MEDIUM":   "<span class='lvl-badge lvl-MEDIUM'>Moyen</span>",
        "LOW":      "<span class='lvl-badge lvl-LOW'>Faible</span>",
    }
    rows = ""
    for i, src in enumerate(osint, 1):
        d = src.get("data") or {}
        sn = src.get("source", "")
        sl = SOURCE_FR.get(sn, sn)
        _, verd, detail = _src_verdict(sn, d)
        vm = d.get("malicious") or d.get("vt_malicious") or 0
        ab = d.get("abuse_confidence_score") or 0
        otx = d.get("otx_pulse_count") or 0
        ulh = d.get("urlhaus_url_count") or 0
        if vm >= 5 or ab >= 75 or otx >= 5 or ulh >= 1:
            status, risk = STATUS_BAD, RISK_PILL.get("CRITICAL", "")
        elif vm >= 1 or ab >= 25 or otx >= 1:
            status, risk = STATUS_BAD, RISK_PILL.get("HIGH", "")
        elif vm == 0 and ab < 10 and otx == 0:
            status, risk = STATUS_OK, RISK_PILL.get("LOW", "")
        else:
            status, risk = STATUS_ND, "—"
        rows += (
            f"<tr><td style='color:#90a4ae;text-align:center'>{i}</td>"
            f"<td><b>{sl}</b></td><td>{verd}</td>"
            f"<td style='color:#607d8b;max-width:200px'>{detail}</td>"
            f"<td>{status}</td><td>{risk}</td></tr>"
        )
    return (
        "<table class='rpt-table'><thead><tr>"
        "<th>N°</th><th>Source</th><th>Verdict</th><th>Détail</th><th>Statut</th><th>Risque</th>"
        f"</tr></thead><tbody>{rows}</tbody></table>"
    )


def _ml_audit_section(ml, level: str, lbl_fr: str, t_type: str) -> str:
    if ml and ml.get("score") is not None:
        ml_score_pct = ml["score"] * 100 if ml["score"] <= 1 else ml["score"]
        ml_level = (ml.get("level") or level).upper()
        ml_lbl   = LBL.get(ml_level, ml_level)
        shap     = ml.get("shap") or []
        shap_rows = ""
        for cont in sorted(shap, key=lambda x: abs(x.get("shap_value", 0)), reverse=True)[:5]:
            feat  = FEAT_FR.get(cont["feature"], cont["feature"])
            sv    = cont.get("shap_value", 0)
            pct   = min(abs(sv) * 400, 100)
            color = "#c0392b" if sv > 0 else "#27ae60"
            shap_rows += (
                f"<div style='display:flex;align-items:center;gap:10px;margin-bottom:6px'>"
                f"<div style='width:160px;font-size:10px;color:#455a64'>{feat}</div>"
                f"<div style='flex:1;background:#f0f2f8;border-radius:3px;height:8px;overflow:hidden'>"
                f"<div style='width:{pct:.0f}%;height:100%;background:{color};border-radius:3px'></div></div>"
                f"<div style='width:60px;text-align:right;font-size:10px;font-weight:700;color:{color}'>"
                f"{'↑' if sv > 0 else '↓'} {abs(sv):.3f}</div></div>"
            )
        return (
            "<div class='section'><div class='section-title'>Modèle Machine Learning</div>"
            "<div class='section-body'>"
            f"<div style='display:flex;gap:20px;align-items:flex-start;flex-wrap:wrap'>"
            f"<div style='min-width:200px'>"
            f"<div style='margin-bottom:10px'><span style='font-size:10px;color:#607d8b;text-transform:uppercase'>Modèle</span><br><b style='font-size:12px'>{ml.get('model','—')}</b></div>"
            f"<div style='margin-bottom:10px'><span style='font-size:10px;color:#607d8b;text-transform:uppercase'>Probabilité</span><br>"
            "<b style='font-size:20px;color:" + C.get(ml_level, "#7f8c8d") + f"'>{ml_score_pct:.1f}%</b></div>"
            f"<div><span style='font-size:10px;color:#607d8b;text-transform:uppercase'>Prédiction</span><br>"
            f"<span class='lvl-badge lvl-{ml_level}'>{ml_lbl}</span></div></div>"
            f"<div style='flex:1'><div style='font-size:10px;font-weight:700;text-transform:uppercase;letter-spacing:1px;color:#607d8b;margin-bottom:8px'>Facteurs SHAP (contribution au score)</div>"
            + (shap_rows or "<p style='color:#90a4ae;font-size:11px'>Données SHAP non disponibles.</p>") +
            f"</div></div></div></div>"
        )
    ttype_fr = {"HASH":"hash","EMAIL":"e-mail","USERNAME":"nom d'utilisateur","PHONE":"téléphone"}.get(t_type, t_type.lower())
    return (
        "<div class='section'><div class='section-title'>Modèle Machine Learning</div>"
        f"<div class='section-body'><p style='color:#90a4ae;font-size:11px'>"
        f"Pour les cibles de type <b>{ttype_fr}</b>, l'évaluation repose exclusivement sur les renseignements OSINT.</p></div></div>"
    )


def _ioc_audit_section(ioc_graph: list) -> str:
    if not ioc_graph:
        return ""
    RELATION_LABELS = {"dns_resolution":"DNS","otx_co_occurrence":"OTX","vt_co_detection":"VT","urlhaus_co_occurrence":"URLhaus","abuseipdb_common_report":"Abuse"}
    svg_html = _render_ioc_graph(ioc_graph)
    rel_types: dict = {}
    for r in ioc_graph:
        rel_types[r["relation_type"]] = rel_types.get(r["relation_type"], 0) + 1
    rel_summary = " · ".join(f"{RELATION_LABELS.get(rt,rt)} ({cnt})" for rt, cnt in sorted(rel_types.items(), key=lambda x:-x[1]))
    return (
        "<div class='section'>"
        f"<div class='section-title'>Graphe des IOC — {len(ioc_graph)} relation(s)</div>"
        f"<div class='ioc-wrap'>{svg_html}"
        f"<p style='font-size:9.5px;color:#90a4ae;margin-top:8px'>Relations : {rel_summary or '—'}</p>"
        f"</div></div>"
    )


def _action_audit_table(action_plan: list, remediation, priority, level: str, score_color: str) -> str:
    STATUS_STYLES = {"todo": ("#c0392b","À faire"), "en_cours": ("#e67e22","En cours"), "terminé": ("#27ae60","Terminé")}
    DELAY = {0:"Immédiat",1:"1–3 jours",2:"1–2 semaines",3:"1 mois",4:"2–3 mois",5:"3–6 mois"}
    if not action_plan:
        return f"<p style='padding:16px;color:#90a4ae;font-size:11px'>Aucune action recommandée.</p>"
    rows = ""
    for item in action_plan:
        idx  = item.get("index", 0)
        text = item.get("text", "")
        st   = item.get("status", "todo")
        color, lbl = STATUS_STYLES.get(st, ("#607d8b", st))
        delay    = DELAY.get(idx, "3–6 mois")
        prio_lbl = "IMPORTANTE" if idx <= 1 else "NORMALE" if idx <= 3 else "FAIBLE"
        prio_col = "#c0392b" if idx <= 1 else "#e67e22" if idx <= 3 else "#27ae60"
        rows += (
            f"<tr>"
            f"<td><span style='font-size:9.5px;font-weight:800;color:{prio_col};background:{prio_col}18;padding:2px 8px;border-radius:10px'>{prio_lbl}</span></td>"
            f"<td style='font-weight:600;color:#1a2e5a'>{text[:120]}</td>"
            f"<td style='color:#607d8b'>{delay}</td>"
            f"<td><span style='font-size:9.5px;font-weight:700;color:{color};border:1px solid {color};padding:2px 8px;border-radius:10px'>{lbl}</span></td>"
            f"</tr>"
        )
    extra = ""
    if priority and isinstance(priority, str) and priority.strip():
        extra += f"<div style='padding:12px 16px;background:#fef6ec;border-left:3px solid #e67e22;font-size:11px;color:#4a2010'><b>⏱ Priorité :</b> {priority}</div>"
    if remediation and isinstance(remediation, str) and remediation.strip():
        extra += f"<div style='padding:12px 16px;background:#e8f4fd;border-left:3px solid #1565c0;font-size:11px;color:#1a2e4a'><b>🛠 Remédiation :</b> {remediation}</div>"
    return (
        "<table class='action-table'><thead><tr>"
        "<th>PRIORITÉ</th><th>ACTION RECOMMANDÉE</th><th>DÉLAI</th><th>STATUT</th>"
        f"</tr></thead><tbody>{rows}</tbody></table>{extra}"
    )


def _alerts_audit_section(alerts: list) -> str:
    if not alerts:
        return ""
    rows = ""
    for a in alerts:
        sev = (a.get("severity") or "").upper()
        rows += (
            f"<tr><td><span class='lvl-badge lvl-{sev}'>{LBL.get(sev, sev)}</span></td>"
            f"<td style='font-size:10px;color:#607d8b'>{a.get('type','')}</td>"
            f"<td><b>{a.get('title','')}</b></td>"
            f"<td style='color:#90a4ae'>{(a.get('created_at') or '')[:10]}</td></tr>"
        )
    return (
        f"<div class='section'><div class='section-title'>Alertes Détectées ({len(alerts)})</div>"
        f"<div class='section-body' style='padding:0'>"
        f"<table class='rpt-table'><thead><tr><th>Sévérité</th><th>Type</th><th>Description</th><th>Date</th></tr></thead>"
        f"<tbody>{rows}</tbody></table></div></div>"
    )


def _render_action_plan(action_plan: list, remediation, priority) -> str:
    """Plan d'action structuré avec priorité, statut et remédiation."""
    STATUS_STYLES = {
        "todo":      ("⬜", "#607d8b", "#f4f6f7", "À faire"),
        "en_cours":  ("🔄", "#e67e22", "#fff8ee", "En cours"),
        "terminé":   ("✅", "#27ae60", "#edfaf3", "Terminé"),
    }
    PRIORITY_ICON = {
        0: "🔴", 1: "🔴", 2: "🟠", 3: "🟠", 4: "🟡", 5: "🟡", 6: "🟢", 7: "🟢",
    }

    if not action_plan:
        return "<p style='color:#90a4ae;font-size:12px'>Aucune action recommandée.</p>"

    rows = ""
    for item in action_plan:
        idx    = item.get("index", 0)
        text   = item.get("text", "")
        status = item.get("status", "todo")
        icon, color, bg, lbl = STATUS_STYLES.get(status, STATUS_STYLES["todo"])
        p_icon = PRIORITY_ICON.get(idx, "🟢")
        rows += (
            f'<tr style="background:{bg}">'
            f'<td style="text-align:center;font-size:14px;padding:8px 6px">{p_icon}</td>'
            f'<td style="padding:9px 12px;font-size:12px;color:#263238;line-height:1.5">{text}</td>'
            f'<td style="text-align:center;white-space:nowrap;padding:8px 10px">'
            f'<span style="font-size:11px;font-weight:700;color:{color};'
            f'background:white;border:1px solid {color};border-radius:12px;'
            f'padding:2px 10px">{icon} {lbl}</span>'
            f'</td></tr>'
        )

    table = (
        "<table style='width:100%;border-collapse:collapse'>"
        "<thead><tr>"
        "<th style='width:36px;text-align:center;font-size:9px;padding:6px;background:#eceff1;color:#455a64'>PRIO</th>"
        "<th style='font-size:9px;padding:6px;background:#eceff1;color:#455a64'>ACTION RECOMMANDÉE</th>"
        "<th style='width:100px;text-align:center;font-size:9px;padding:6px;background:#eceff1;color:#455a64'>STATUT</th>"
        "</tr></thead>"
        f"<tbody>{rows}</tbody></table>"
    )

    # Remédiation
    rem_html = ""
    if remediation and isinstance(remediation, str) and remediation.strip():
        rem_html = (
            f"<div class='info-block' style='margin-top:14px'>"
            f"<b style='font-size:10px;text-transform:uppercase;letter-spacing:.5px;"
            f"color:{C['accent']}'>🛠 Remédiation</b><br><br>"
            f"{remediation}</div>"
        )
    elif isinstance(remediation, list):
        items_html = "".join(f"<li style='margin-bottom:4px'>{r}</li>" for r in remediation[:6])
        rem_html = (
            f"<div class='info-block' style='margin-top:14px'>"
            f"<b style='font-size:10px;text-transform:uppercase;letter-spacing:.5px;"
            f"color:{C['accent']}'>🛠 Remédiation</b><br><br>"
            f"<ul style='margin:0;padding-left:18px;line-height:1.7'>{items_html}</ul></div>"
        )

    # Priorité
    prio_html = ""
    if priority and isinstance(priority, str) and priority.strip():
        prio_html = (
            f"<div class='warn-block' style='margin-top:12px'>"
            f"<b style='font-size:10px;text-transform:uppercase;letter-spacing:.5px;"
            f"color:{C['HIGH']}'>⏱ Priorité d'intervention</b><br><br>"
            f"{priority}</div>"
        )

    return table + prio_html + rem_html



# ── RAPPORT INDIVIDUEL ────────────────────────────────────────────────────────

def render_individual_html(report_data: dict) -> str:
    identity    = report_data["identity"]
    risk        = report_data["risk"]
    ml          = report_data.get("ml")
    llm         = report_data.get("llm") or {}
    osint       = report_data.get("osint_sources") or []
    alerts      = report_data.get("alerts") or []
    ioc_graph   = report_data.get("ioc_graph") or []
    action_plan = report_data.get("action_plan") or []

    level     = (risk.get("level") or "UNKNOWN").upper()
    score     = risk.get("score") or 0.0
    score_str = f"{score:.1f}"
    lbl_fr    = LBL.get(level, level)
    t_type    = (identity.get("target_type") or "").upper()
    t_value   = identity.get("target_value") or "—"
    date_str  = (identity.get("analysis_date") or "")[:10]
    gen_str   = (report_data.get("generated_at") or "")[:16].replace("T", " ")
    score_color = C.get(level, C["UNKNOWN"])
    sources_count = len(osint)
    explanation   = (llm.get("user_explanation") or "").strip()
    rec_text      = (llm.get("recommendation") or "").strip()

    signals_list = []
    for src in osint:
        d = src.get("data") or {}
        sn = src.get("source","")
        sl = SOURCE_FR.get(sn, sn)
        vm = d.get("malicious") or d.get("vt_malicious") or 0
        ab = d.get("abuse_confidence_score") or 0
        otx = d.get("otx_pulse_count") or 0
        if vm >= 1:  signals_list.append(f"{sl} : {int(vm)} moteur(s) positif(s)")
        if ab >= 50: signals_list.append(f"{sl} : score d'abus {ab:.0f}/100")
        if otx >= 1: signals_list.append(f"OTX : {int(otx)} pulse(s)")

    pos_items = [s for src in osint for s in [] if True]
    pos_html  = ""
    neg_html  = ""
    for src in osint:
        d  = src.get("data") or {}
        sn = src.get("source","")
        sl = SOURCE_FR.get(sn, sn)
        vm  = d.get("malicious") or d.get("vt_malicious") or 0
        ab  = d.get("abuse_confidence_score") or 0
        otx = d.get("otx_pulse_count") or 0
        ulh = d.get("urlhaus_url_count") or 0
        rec = d.get("recently_created")
        if vm == 0 and ab < 25 and otx == 0 and ulh == 0 and not rec:
            pos_html += f"<li style='padding:3px 0;border-bottom:1px solid #f0f2f8;font-size:11px'>{sl} - aucun signal detecte</li>"
        if vm >= 1:  neg_html += f"<li style='padding:3px 0;border-bottom:1px solid #f0f2f8;font-size:11px'>{sl} : {int(vm)} moteur(s) positif(s)</li>"
        if ab >= 50: neg_html += f"<li style='padding:3px 0;border-bottom:1px solid #f0f2f8;font-size:11px'>AbuseIPDB : {ab:.0f}/100</li>"
        if otx >= 1: neg_html += f"<li style='padding:3px 0;border-bottom:1px solid #f0f2f8;font-size:11px'>OTX : {int(otx)} pulse(s)</li>"
        if ulh >= 1: neg_html += f"<li style='padding:3px 0;border-bottom:1px solid #f0f2f8;font-size:11px'>URLhaus : {int(ulh)} URL(s)</li>"
        if rec:      neg_html += f"<li style='padding:3px 0;border-bottom:1px solid #f0f2f8;font-size:11px'>Domaine recemment cree</li>"
    if not pos_html: pos_html = "<li style='font-size:11px;color:#90a4ae'>Aucun point fort identifie</li>"
    if not neg_html: neg_html = "<li style='font-size:11px;color:#90a4ae'>Aucune non-conformite critique detectee</li>"

    # OSINT table
    osint_rows = ""
    for i, src in enumerate(osint, 1):
        d  = src.get("data") or {}
        sn = src.get("source","")
        sl = SOURCE_FR.get(sn, sn)
        _, verd, detail = _src_verdict(sn, d)
        vm  = d.get("malicious") or d.get("vt_malicious") or 0
        ab  = d.get("abuse_confidence_score") or 0
        otx = d.get("otx_pulse_count") or 0
        ulh = d.get("urlhaus_url_count") or 0
        if vm >= 5 or ab >= 75 or ulh >= 1:
            statut = "<span class='pill pill-crit'>Alerte</span>"
            risque = "<span class='pill pill-crit'>Critique</span>"
        elif vm >= 1 or ab >= 25 or otx >= 1:
            statut = "<span class='pill pill-high'>Alerte</span>"
            risque = "<span class='pill pill-high'>Eleve</span>"
        elif (d.get("risk_level") or "").upper() in ("HIGH","CRITICAL"):
            statut = "<span class='pill pill-high'>Alerte</span>"
            risque = "<span class='pill pill-high'>Eleve</span>"
        else:
            statut = "<span class='pill pill-ok'>Propre</span>"
            risque = "<span class='pill pill-ok'>Faible</span>"
        osint_rows += (
            f"<tr>"
            f"<td style='text-align:center;color:#8896b0;font-size:10px'>{i}</td>"
            f"<td style='font-weight:600;color:#1e2433'>{sl}</td>"
            f"<td>{verd}</td>"
            f"<td style='color:#4a5568;font-size:10.5px'>{detail}</td>"
            f"<td style='text-align:center'>{statut}</td>"
            f"<td style='text-align:center'>{risque}</td>"
            f"</tr>"
        )

    # ML section
    ml_html = ""
    if ml and ml.get("score") is not None:
        ml_pct   = ml["score"] * 100 if ml["score"] <= 1 else ml["score"]
        ml_level = (ml.get("level") or level).upper()
        ml_lbl   = LBL.get(ml_level, ml_level)
        shap     = ml.get("shap") or []
        shap_rows = ""
        for cont in sorted(shap, key=lambda x: abs(x.get("shap_value",0)), reverse=True)[:5]:
            feat  = FEAT_FR.get(cont["feature"], cont["feature"])
            sv    = cont.get("shap_value",0)
            pct   = min(abs(sv)*400, 100)
            color = "#c0392b" if sv > 0 else "#27ae60"
            shap_rows += (
                f"<div class='shap-row'>"
                f"<div class='shap-lbl'>{feat}</div>"
                f"<div class='shap-track'>"
                f"<div style='width:{pct:.0f}%;height:100%;background:{color}'></div></div>"
                f"<div class='shap-val' style='color:{color}'>{'[+]' if sv>0 else '[-]'} {abs(sv):.3f}</div>"
                f"</div>"
            )
        ml_html = f"""
  <div>
    <div style='margin-bottom:14px'>
      <div class='ml-kpi-lbl'>Modele</div>
      <div style='font-size:13px;font-weight:700;color:#1e2433'>{ml.get('model', '-')}</div>
    </div>
    <div style='margin-bottom:14px'>
      <div class='ml-kpi-lbl'>Probabilite malveillant</div>
      <div class='ml-kpi-val' style='color:{C.get(ml_level,"#607d8b")}'>{ml_pct:.1f}%</div>
    </div>
    <div>
      <div class='ml-kpi-lbl'>Prediction</div>
      <span style='background:{C.get(ml_level,"#607d8b")};color:white;padding:3px 12px;border-radius:3px;font-size:10px;font-weight:800'>{ml_lbl}</span>
    </div>
  </div>
  <div>
    <div class='shap-section-lbl'>Contributions SHAP - facteurs explicatifs</div>
    {shap_rows or "<p style='color:#8896b0;font-size:10px'>Donnees SHAP non disponibles.</p>"}
  </div>"""
    else:
        ttype_fr = {"HASH": "hash", "EMAIL": "e-mail", "USERNAME": "nom d'utilisateur", "PHONE": "telephone"}.get(t_type, t_type.lower())
        ml_html = f"<p style='color:#8896b0;font-size:10px'>Pour les cibles de type <b>{ttype_fr}</b>, l'evaluation repose exclusivement sur les renseignements OSINT.</p>"

    # Plan d'action — actions par défaut si aucune recommandation LLM disponible
    DEFAULT_ACTIONS = [
        "Bloquer immédiatement la cible sur le pare-feu et les équipements de filtrage réseau.",
        "Signaler l'indicateur aux équipes SOC et déclencher une investigation approfondie sous 24h.",
        "Vérifier les logs d'accès et identifier toute connexion suspecte liée à cette cible.",
        "Mettre à jour les règles de détection SIEM et les signatures IDS/IPS.",
        "Informer les parties prenantes et documenter l'incident dans le registre de sécurité.",
    ]
    if not action_plan:
        action_plan = [{"index": i, "text": t, "status": "todo"} for i, t in enumerate(DEFAULT_ACTIONS)]

    DELAY = {0:"Immediat",1:"1 a 3 jours",2:"1 a 2 semaines",3:"1 mois",4:"2 a 3 mois",5:"3 a 6 mois"}
    plan_rows = ""
    for item in action_plan:
        idx   = item.get("index",0)
        text  = item.get("text","")
        stat  = item.get("status","todo")
        delay = DELAY.get(idx,"3–6 mois")
        prio_lbl = "IMPORTANTE" if idx<=1 else "NORMALE" if idx<=3 else "FAIBLE"
        prio_col = "#c0392b" if idx<=1 else "#e67e22" if idx<=3 else "#27ae60"
        prio_cls = "pill-crit" if idx<=1 else "pill-high" if idx<=3 else "pill-ok"
        stat_cls, stat_lbl = {
            "todo":    ("pill-crit", "A faire"),
            "en_cours":("pill-high", "En cours"),
            "terminé": ("pill-ok",   "Termine"),
        }.get(stat, ("pill-nd", stat))
        plan_rows += (
            f"<tr>"
            f"<td><span class='pill {prio_cls}'>{prio_lbl}</span></td>"
            f"<td style='font-size:11px;line-height:1.5'>{text[:160]}</td>"
            f"<td style='color:#4a5568;font-size:10.5px'>{delay}</td>"
            f"<td><span class='pill {stat_cls}'>{stat_lbl}</span></td>"
            f"</tr>"
        )

    # Alertes
    alert_rows = ""
    for a in alerts:
        sev = (a.get("severity") or "").upper()
        sc  = C.get(sev, C["UNKNOWN"])
        alert_rows += (
            f"<tr>"
            f"<td><span class='pill' style='background:{sc};color:white;border:none'>{LBL.get(sev,sev)}</span></td>"
            f"<td style='font-size:10px;color:#4a5568'>{a.get('type','')}</td>"
            f"<td style='font-weight:600'>{a.get('title','')}</td>"
            f"<td style='color:#8896b0;font-size:10.5px'>{(a.get('created_at') or '')[:10]}</td>"
            f"</tr>"
        )

    # Graphe IOC — supprimé du rapport individuel

    # Matrice risques
    matrix_html = _render_risk_matrix(score, level, osint)

    # Score circle couleur
    sc_bg   = C.get(level, "#7f8c8d")
    sc_text = "#ffffff"

    # ── helper: petite carte KPI sidebar ────────────────────────────────────
    def _sb_kpi(label: str, value: str) -> str:
        return (
            f"<div class='sb-kpi'>"
            f"<div class='sb-kpi-lbl'>{label}</div>"
            f"<div class='sb-kpi-val'>{value}</div>"
            f"</div>"
        )

    # ── KPI cards de la section Threat Assessment ────────────────────────────
    kpi_cards_html = (
        f"<div class='kpi-grid'>"
        f"<div class='kpi-card' style='border-top:3px solid {sc_bg}'>"
        f"<div class='kpi-lbl'>Risk Score</div>"
        f"<div class='kpi-num' style='color:{sc_bg}'>{score_str}</div>"
        f"<div class='kpi-sub'>/ 100</div>"
        f"</div>"
        f"<div class='kpi-card' style='border-top:3px solid {sc_bg}'>"
        f"<div class='kpi-lbl'>Threat Level</div>"
        f"<div class='kpi-num' style='color:{sc_bg};font-size:20px'>{lbl_fr}</div>"
        f"<div class='kpi-sub'>{_verdict_text(level)[:35]}</div>"
        f"</div>"
        f"<div class='kpi-card' style='border-top:3px solid #1a3a6e'>"
        f"<div class='kpi-lbl'>OSINT Sources</div>"
        f"<div class='kpi-num' style='color:#1a3a6e'>{sources_count}</div>"
        f"<div class='kpi-sub'>sources consultees</div>"
        f"</div>"
        f"<div class='kpi-card' style='border-top:3px solid #607d8b'>"
        f"<div class='kpi-lbl'>Target Type</div>"
        f"<div class='kpi-num' style='color:#607d8b;font-size:20px'>{t_type}</div>"
        f"<div class='kpi-sub'>indicateur analyse</div>"
        f"</div>"
        f"</div>"
    )

    # ── CSS ─────────────────────────────────────────────────────────────────
    css = f"""
* {{ box-sizing:border-box; margin:0; padding:0; }}

body {{
  font-family: Arial, Helvetica, sans-serif;
  font-size: 11px;
  background: #eef1f7;
  color: #1a1e2e;
}}

/* ══════════════════════════════════════════════════
   LAYOUT : sidebar gauche + zone principale droite
   Inspiré rapport Bitsight / CTI professionnel
   ══════════════════════════════════════════════════ */

/* ── PAGE WRAPPER ─────────────────────────────── */
.page {{
  display: flex;
  min-height: 100vh;
  width: 794px;   /* A4 72dpi */
  margin: 0 auto;
  background: #eef1f7;
}}

/* ── SIDEBAR ──────────────────────────────────── */
.sidebar {{
  width: 210px;
  min-width: 210px;
  background: linear-gradient(180deg, #0a1628 0%, #0d2044 55%, #122a58 100%);
  color: #cbd8f0;
  display: flex;
  flex-direction: column;
  padding: 0;
  min-height: 100%;
}}

/* Logo / brand area */
.sb-brand {{
  padding: 22px 18px 16px;
  border-bottom: 1px solid rgba(255,255,255,.08);
}}
.sb-platform {{
  font-size: 9px; font-weight: 800; letter-spacing: 2.5px;
  text-transform: uppercase; color: #5b8fc9; margin-bottom: 2px;
}}
.sb-product {{
  font-size: 13px; font-weight: 700; color: #e8f0fe; line-height: 1.3;
}}
.sb-tagline {{
  font-size: 8px; color: #4a6a9a; margin-top: 3px; letter-spacing: .5px;
}}

/* Score hero */
.sb-score-hero {{
  padding: 20px 18px 18px;
  border-bottom: 1px solid rgba(255,255,255,.08);
  text-align: center;
}}
.sb-score-lbl {{
  font-size: 8px; font-weight: 700; letter-spacing: 2px;
  text-transform: uppercase; color: #4a6a9a; margin-bottom: 8px;
}}
.sb-score-big {{
  font-size: 56px; font-weight: 900; line-height: 1;
  color: {sc_bg};
  text-shadow: 0 2px 16px rgba(0,0,0,.4);
}}
.sb-score-denom {{
  font-size: 16px; font-weight: 400; color: rgba(255,255,255,.4);
}}
.sb-level-badge {{
  display: inline-block;
  background: {sc_bg};
  color: white;
  font-size: 11px; font-weight: 800; letter-spacing: 1.5px;
  text-transform: uppercase;
  padding: 5px 16px;
  border-radius: 3px;
  margin: 10px 0 6px;
}}
.sb-verdict {{
  font-size: 9px; color: rgba(255,255,255,.55); letter-spacing: .5px;
  line-height: 1.4;
}}

/* Score bar visuelle */
.sb-bar-wrap {{
  padding: 0 18px 16px;
  border-bottom: 1px solid rgba(255,255,255,.08);
}}
.sb-bar-track {{
  height: 6px; background: rgba(255,255,255,.1);
  border-radius: 3px; overflow: hidden; margin-bottom: 4px;
}}
.sb-bar-fill {{
  height: 100%; width: {min(score,100):.0f}%;
  background: linear-gradient(90deg, #27ae60 0%, #f1c40f 50%, #e74c3c 100%);
  border-radius: 3px;
}}
.sb-bar-labels {{
  display: flex; justify-content: space-between;
  font-size: 7px; color: #3a5a8a;
}}

/* Métadonnées cible */
.sb-meta {{
  padding: 14px 18px;
  border-bottom: 1px solid rgba(255,255,255,.08);
}}
.sb-meta-row {{
  margin-bottom: 9px;
}}
.sb-meta-row:last-child {{ margin-bottom: 0; }}
.sb-meta-lbl {{
  font-size: 7.5px; font-weight: 700; letter-spacing: 1px;
  text-transform: uppercase; color: #3a5a8a; margin-bottom: 2px;
}}
.sb-meta-val {{
  font-size: 10px; color: #a8c4e8; font-weight: 600;
  word-break: break-all; line-height: 1.3;
}}

/* Signaux clés sidebar */
.sb-signals {{
  padding: 14px 18px;
  flex: 1;
}}
.sb-signals-title {{
  font-size: 7.5px; font-weight: 800; letter-spacing: 1.5px;
  text-transform: uppercase; color: #3a5a8a; margin-bottom: 10px;
}}
.sb-signal-item {{
  display: flex; align-items: flex-start; gap: 7px;
  margin-bottom: 7px; font-size: 9px; color: #8ab4d4; line-height: 1.4;
}}
.sb-signal-dot {{
  width: 5px; height: 5px; border-radius: 50%;
  flex-shrink: 0; margin-top: 3px;
}}

/* Footer sidebar */
.sb-footer {{
  padding: 12px 18px;
  border-top: 1px solid rgba(255,255,255,.08);
  font-size: 7.5px; color: #2a4a7a;
  line-height: 1.5;
}}

/* ── ZONE PRINCIPALE ──────────────────────────── */
.main {{
  flex: 1;
  display: flex;
  flex-direction: column;
  background: #f4f6fb;
  min-height: 100%;
}}

/* Header bande du haut (main) */
.main-header {{
  background: #1a2e5a;
  padding: 14px 24px;
  border-bottom: 3px solid {sc_bg};
}}
.main-header-title {{
  font-size: 16px; font-weight: 800; color: #e8f0fe; letter-spacing: .3px;
  margin-bottom: 2px;
}}
.main-header-sub {{
  font-size: 9px; color: #5b80b4; letter-spacing: .5px;
  text-transform: uppercase;
}}

/* Corps principal */
.main-body {{
  padding: 18px 22px;
  flex: 1;
}}

/* ── SECTIONS ─────────────────────────────────── */
.sec {{
  margin-bottom: 18px;
}}
.sec-title {{
  font-size: 9px; font-weight: 800; letter-spacing: 2px;
  text-transform: uppercase; color: #1a2e5a;
  padding-bottom: 5px;
  border-bottom: 2px solid {sc_bg};
  margin-bottom: 12px;
  display: flex; align-items: center; gap: 8px;
}}
.sec-title-accent {{
  width: 3px; height: 14px; background: {sc_bg};
  border-radius: 2px; flex-shrink: 0;
}}

/* ── EXECUTIVE SUMMARY ────────────────────────── */
.exec-card {{
  background: white;
  border-radius: 4px;
  padding: 14px 16px;
  border-left: 4px solid {sc_bg};
  box-shadow: 0 1px 4px rgba(0,0,0,.07);
}}
.exec-verdict {{
  font-size: 12px; font-weight: 700; color: {sc_bg};
  margin-bottom: 6px;
}}
.exec-text {{
  font-size: 10.5px; color: #374151; line-height: 1.65;
}}
.exec-signals-grid {{
  display: grid; grid-template-columns: 1fr 1fr;
  gap: 10px; margin-top: 12px;
}}
.exec-signals-col-title {{
  font-size: 8px; font-weight: 800; text-transform: uppercase;
  letter-spacing: 1px; margin-bottom: 6px;
}}
.exec-signals-col-title.ok  {{ color: #27ae60; }}
.exec-signals-col-title.bad {{ color: #c0392b; }}
.exec-signals-list {{
  list-style: none; padding: 0; margin: 0;
}}
.exec-signals-list li {{
  font-size: 9.5px; color: #4a5568;
  padding: 3px 0;
  border-bottom: 1px solid #f0f3fa;
  line-height: 1.4;
}}
.exec-signals-list li:last-child {{ border-bottom: none; }}
.exec-rec {{
  margin-top: 10px;
  padding: 9px 12px;
  background: #f0f4ff;
  border-left: 3px solid #1a3a8a;
  border-radius: 0 4px 4px 0;
  font-size: 10px; color: #1a2e4a; line-height: 1.6;
}}
.exec-rec-lbl {{
  font-size: 7.5px; font-weight: 800; text-transform: uppercase;
  letter-spacing: 1px; color: #1a3a8a; margin-bottom: 3px;
}}

/* ── KPI CARDS ────────────────────────────────── */
.kpi-grid {{
  display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px;
  margin-bottom: 4px;
}}
.kpi-card {{
  background: white; border-radius: 4px;
  padding: 12px 14px;
  box-shadow: 0 1px 4px rgba(0,0,0,.07);
}}
.kpi-lbl {{
  font-size: 7.5px; font-weight: 700; text-transform: uppercase;
  letter-spacing: 1px; color: #8896b0; margin-bottom: 4px;
}}
.kpi-num {{
  font-size: 26px; font-weight: 900; line-height: 1; color: #1a2e5a;
}}
.kpi-sub {{
  font-size: 8.5px; color: #8896b0; margin-top: 3px;
}}

/* ── OSINT TABLE ──────────────────────────────── */
.osint-table-wrap {{
  background: white; border-radius: 4px;
  overflow: hidden;
  box-shadow: 0 1px 4px rgba(0,0,0,.07);
}}
table.osint-table {{
  width: 100%; border-collapse: collapse; font-size: 10.5px;
}}
table.osint-table thead th {{
  background: #1a2e5a; color: #a8c4e8;
  font-size: 8px; font-weight: 800; text-transform: uppercase;
  letter-spacing: .8px; padding: 9px 11px; text-align: left;
  border: none;
}}
table.osint-table tbody td {{
  padding: 9px 11px;
  border-bottom: 1px solid #eef1f8;
  vertical-align: middle;
  color: #374151;
}}
table.osint-table tbody tr:last-child td {{ border-bottom: none; }}
table.osint-table tbody tr:nth-child(even) td {{ background: #fafbfe; }}

/* ── ML SECTION ──────────────────────────────── */
.ml-card {{
  background: white; border-radius: 4px;
  padding: 14px 16px;
  box-shadow: 0 1px 4px rgba(0,0,0,.07);
  display: grid; grid-template-columns: 180px 1fr; gap: 20px;
}}
.ml-kpi-lbl {{
  font-size: 7.5px; color: #8896b0; text-transform: uppercase;
  letter-spacing: .8px; margin-bottom: 3px; font-weight: 700;
}}
.ml-kpi-val {{
  font-size: 28px; font-weight: 900; line-height: 1;
}}
.shap-row {{
  display: flex; align-items: center; gap: 9px; margin-bottom: 7px;
}}
.shap-lbl {{
  width: 170px; font-size: 9.5px; color: #4a5568;
  flex-shrink: 0; line-height: 1.3;
}}
.shap-track {{
  flex: 1; background: #eef1f8;
  border-radius: 2px; height: 7px; overflow: hidden;
}}
.shap-val {{
  width: 55px; text-align: right;
  font-size: 9px; font-weight: 700;
}}
.shap-section-lbl {{
  font-size: 7.5px; color: #8896b0; text-transform: uppercase;
  letter-spacing: .8px; margin-bottom: 9px; font-weight: 700;
}}

/* ── PLAN D'ACTION ────────────────────────────── */
.action-table-wrap {{
  background: white; border-radius: 4px;
  overflow: hidden;
  box-shadow: 0 1px 4px rgba(0,0,0,.07);
}}
table.action-tbl {{
  width: 100%; border-collapse: collapse; font-size: 10.5px;
}}
table.action-tbl thead th {{
  background: #1a2e5a; color: #a8c4e8;
  font-size: 8px; font-weight: 800; text-transform: uppercase;
  letter-spacing: .8px; padding: 9px 11px; text-align: left;
}}
table.action-tbl tbody td {{
  padding: 10px 11px;
  border-bottom: 1px solid #eef1f8;
  vertical-align: middle;
}}
table.action-tbl tbody tr:last-child td {{ border-bottom: none; }}
table.action-tbl tbody tr:nth-child(even) td {{ background: #fafbfe; }}

/* ── MATRICE WRAP ─────────────────────────────── */
.matrix-wrap {{
  background: white; border-radius: 4px;
  padding: 14px 16px;
  box-shadow: 0 1px 4px rgba(0,0,0,.07);
}}

/* ── ALERTES TABLE ────────────────────────────── */
.alert-table-wrap {{
  background: white; border-radius: 4px;
  overflow: hidden;
  box-shadow: 0 1px 4px rgba(0,0,0,.07);
}}
table.alert-tbl {{
  width: 100%; border-collapse: collapse; font-size: 10.5px;
}}
table.alert-tbl thead th {{
  background: #7f1d1d; color: #fecaca;
  font-size: 8px; font-weight: 800; text-transform: uppercase;
  letter-spacing: .8px; padding: 8px 11px; text-align: left;
}}
table.alert-tbl tbody td {{
  padding: 8px 11px;
  border-bottom: 1px solid #eef1f8;
  vertical-align: middle;
}}
table.alert-tbl tbody tr:last-child td {{ border-bottom: none; }}

/* ── PILLS ────────────────────────────────────── */
.pill {{
  display: inline-block; padding: 2px 9px;
  border-radius: 3px; font-size: 8.5px; font-weight: 800;
  text-transform: uppercase; letter-spacing: .5px;
}}
.pill-crit {{ background:#fef2f2; color:#b91c1c; border:1px solid #fca5a5; }}
.pill-high {{ background:#fff7ed; color:#c2410c; border:1px solid #fdba74; }}
.pill-med  {{ background:#fefce8; color:#92400e; border:1px solid #fde68a; }}
.pill-ok   {{ background:#f0fdf4; color:#166534; border:1px solid #86efac; }}
.pill-nd   {{ background:#f8fafc; color:#64748b; border:1px solid #cbd5e1; }}

/* ── FOOTER MAIN ──────────────────────────────── */
.main-footer {{
  background: #1a2e5a;
  padding: 8px 24px;
  display: flex; justify-content: space-between; align-items: center;
  font-size: 8.5px; color: #3a5a8a;
  border-top: 2px solid {sc_bg};
}}
.main-footer b {{ color: #5b80b4; }}

/* ── PRINT ────────────────────────────────────── */
@media print {{
  body {{ background: white; }}
  .page {{ width: 100%; min-height: auto; }}
  .sidebar {{ min-height: 100vh; }}
  .sec {{ page-break-inside: avoid; }}
  .sec-title {{ page-break-after: avoid; }}
}}
img {{ max-width: 100%; display: block; }}
"""

    # ── Build sidebar signals (points négatifs détectés) ────────────────────
    sb_signals_html = ""
    for src in osint:
        d  = src.get("data") or {}
        sn = src.get("source", "")
        sl = SOURCE_FR.get(sn, sn)
        vm  = d.get("malicious") or d.get("vt_malicious") or 0
        ab  = d.get("abuse_confidence_score") or 0
        otx = d.get("otx_pulse_count") or 0
        ulh = d.get("urlhaus_url_count") or 0
        if vm >= 1:
            sb_signals_html += f"<div class='sb-signal-item'><div class='sb-signal-dot' style='background:#e74c3c'></div><span>{sl} : {int(vm)} moteur(s) positif(s)</span></div>"
        if ab >= 50:
            sb_signals_html += f"<div class='sb-signal-item'><div class='sb-signal-dot' style='background:#e67e22'></div><span>AbuseIPDB : {ab:.0f}/100</span></div>"
        if otx >= 1:
            sb_signals_html += f"<div class='sb-signal-item'><div class='sb-signal-dot' style='background:#f39c12'></div><span>OTX : {int(otx)} pulse(s)</span></div>"
        if ulh >= 1:
            sb_signals_html += f"<div class='sb-signal-item'><div class='sb-signal-dot' style='background:#c0392b'></div><span>URLhaus : {int(ulh)} URL(s)</span></div>"
    if not sb_signals_html:
        sb_signals_html = "<div class='sb-signal-item'><div class='sb-signal-dot' style='background:#27ae60'></div><span>Aucun signal negatif detecte</span></div>"

    # ── Alertes section ──────────────────────────────────────────────────────
    alert_section = ""
    if alert_rows:
        alert_section = f"""
<div class='sec'>
  <div class='sec-title'><div class='sec-title-accent'></div>DETECTED ALERTS ({len(alerts)})</div>
  <div class='alert-table-wrap'>
    <table class='alert-tbl'>
      <thead><tr>
        <th style='width:80px'>Severite</th>
        <th style='width:110px'>Type</th>
        <th>Description</th>
        <th style='width:85px'>Date</th>
      </tr></thead>
      <tbody>{alert_rows}</tbody>
    </table>
  </div>
</div>"""

    # ── Plan d'action table ──────────────────────────────────────────────────
    plan_content = (
        f"<table class='action-tbl'>"
        f"<thead><tr>"
        f"<th style='width:95px'>Priorite</th>"
        f"<th>Action Recommandee</th>"
        f"<th style='width:95px'>Delai</th>"
        f"<th style='width:85px'>Statut</th>"
        f"</tr></thead>"
        f"<tbody>{plan_rows}</tbody>"
        f"</table>"
    ) if plan_rows else "<p style='padding:12px 16px;color:#8896b0;font-size:10px'>Aucune action recommandee.</p>"

    # ── Recommandation block ─────────────────────────────────────────────────
    rec_block = ""
    if rec_text:
        rec_block = f"""
<div class='exec-rec'>
  <div class='exec-rec-lbl'>Recommandation</div>
  {rec_text}
</div>"""

    return f"""<!DOCTYPE html>
<html lang="fr">
<head>
  <meta charset="UTF-8">
  <title>Threat Intelligence Report - {t_value}</title>
  <style>{css}</style>
</head>
<body>

<div class='page'>

  <!-- ═══════════════════ SIDEBAR ═══════════════════ -->
  <div class='sidebar'>

    <!-- Brand -->
    <div class='sb-brand'>
      <div class='sb-platform'>OSINT Platform</div>
      <div class='sb-product'>Threat Intelligence</div>
      <div class='sb-tagline'>Security Assessment Report</div>
    </div>

    <!-- Score hero -->
    <div class='sb-score-hero'>
      <div class='sb-score-lbl'>Risk Score</div>
      <div class='sb-score-big'>{score_str}<span class='sb-score-denom'>/100</span></div>
      <div>
        <span class='sb-level-badge'>{lbl_fr}</span>
      </div>
      <div class='sb-verdict'>{_verdict_text(level)}</div>
    </div>

    <!-- Barre de score -->
    <div class='sb-bar-wrap'>
      <div class='sb-bar-track'>
        <div class='sb-bar-fill'></div>
      </div>
      <div class='sb-bar-labels'>
        <span>Low Risk</span>
        <span>High Risk</span>
      </div>
    </div>

    <!-- Metadonnees cible -->
    <div class='sb-meta'>
      <div class='sb-meta-row'>
        <div class='sb-meta-lbl'>Target</div>
        <div class='sb-meta-val'>{t_value}</div>
      </div>
      <div class='sb-meta-row'>
        <div class='sb-meta-lbl'>Type</div>
        <div class='sb-meta-val'>{t_type}</div>
      </div>
      <div class='sb-meta-row'>
        <div class='sb-meta-lbl'>Date d'analyse</div>
        <div class='sb-meta-val'>{date_str}</div>
      </div>
      <div class='sb-meta-row'>
        <div class='sb-meta-lbl'>Date du rapport</div>
        <div class='sb-meta-val'>{gen_str}</div>
      </div>
      <div class='sb-meta-row'>
        <div class='sb-meta-lbl'>Sources OSINT</div>
        <div class='sb-meta-val'>{sources_count} source(s)</div>
      </div>
    </div>

    <!-- Signaux detectes -->
    <div class='sb-signals'>
      <div class='sb-signals-title'>Key Findings</div>
      {sb_signals_html}
    </div>

    <!-- Footer sidebar -->
    <div class='sb-footer'>
      Rapport confidentiel<br>
      Genere le {gen_str} UTC<br>
      OSINT Platform &mdash; v2.0
    </div>

  </div>
  <!-- ═══════════════════ FIN SIDEBAR ═══════════════════ -->

  <!-- ═══════════════════ ZONE PRINCIPALE ═══════════════════ -->
  <div class='main'>

    <!-- Header bande -->
    <div class='main-header'>
      <div class='main-header-title'>Threat Intelligence Report</div>
      <div class='main-header-sub'>Individual Target Analysis &nbsp;|&nbsp; Confidential &nbsp;|&nbsp; {date_str}</div>
    </div>

    <!-- Corps -->
    <div class='main-body'>

      <!-- THREAT ASSESSMENT (KPI cards) -->
      <div class='sec'>
        <div class='sec-title'><div class='sec-title-accent'></div>THREAT ASSESSMENT</div>
        {kpi_cards_html}
      </div>

      <!-- EXECUTIVE SUMMARY -->
      <div class='sec'>
        <div class='sec-title'><div class='sec-title-accent'></div>EXECUTIVE SUMMARY</div>
        <div class='exec-card'>
          <div class='exec-verdict'>{_verdict_text(level)}</div>
          <div class='exec-text'>{explanation if explanation else "Analyse complete disponible dans les sections ci-dessous."}</div>
          <div class='exec-signals-grid'>
            <div>
              <div class='exec-signals-col-title ok'>Points forts identifies</div>
              <ul class='exec-signals-list'>{pos_html}</ul>
            </div>
            <div>
              <div class='exec-signals-col-title bad'>Non-conformites prioritaires</div>
              <ul class='exec-signals-list'>{neg_html}</ul>
            </div>
          </div>
          {rec_block}
        </div>
      </div>

      <!-- OSINT ANALYSIS -->
      <div class='sec'>
        <div class='sec-title'><div class='sec-title-accent'></div>OSINT ANALYSIS &mdash; SOURCES CONSULTEES</div>
        <div class='osint-table-wrap'>
          <table class='osint-table'>
            <thead><tr>
              <th style='width:28px;text-align:center'>#</th>
              <th style='width:100px'>Source</th>
              <th style='width:120px'>Verdict</th>
              <th>Detail</th>
              <th style='width:75px;text-align:center'>Statut</th>
              <th style='width:65px;text-align:center'>Risque</th>
            </tr></thead>
            <tbody>
              {osint_rows or "<tr><td colspan='6' style='padding:14px;color:#8896b0;text-align:center'>Aucune source applicable pour ce type de cible</td></tr>"}
            </tbody>
          </table>
        </div>
      </div>

      <!-- MACHINE LEARNING -->
      <div class='sec'>
        <div class='sec-title'><div class='sec-title-accent'></div>MACHINE LEARNING ANALYSIS</div>
        <div class='ml-card'>
          {ml_html}
        </div>
      </div>

      <!-- RISK ASSESSMENT MATRIX -->
      <div class='sec'>
        <div class='sec-title'><div class='sec-title-accent'></div>RISK ASSESSMENT MATRIX</div>
        <div class='matrix-wrap'>
          {matrix_html}
        </div>
      </div>

      <!-- PRIORITIZED ACTION PLAN -->
      <div class='sec'>
        <div class='sec-title'><div class='sec-title-accent'></div>PRIORITIZED ACTION PLAN</div>
        <div class='action-table-wrap'>
          {plan_content}
        </div>
      </div>

      <!-- ALERTS -->
      {alert_section}

    </div><!-- /main-body -->

    <!-- Footer bande -->
    <div class='main-footer'>
      <span><b>OSINT Platform</b> &nbsp;|&nbsp; Threat Intelligence Report &nbsp;|&nbsp; Confidential</span>
      <span>Generated {gen_str} UTC</span>
    </div>

  </div>
  <!-- ═══════════════════ FIN ZONE PRINCIPALE ═══════════════════ -->

</div><!-- /page -->
</body>
</html>"""


# ── RAPPORT MONITORING ────────────────────────────────────────────────────────

def _chart_donut(level_counts: dict) -> Optional[str]:
    """Donut chart — répartition des cibles par niveau de risque."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        order  = ["CRITICAL", "HIGH", "MEDIUM", "LOW", "UNKNOWN"]
        vals   = [level_counts.get(l, 0) for l in order]
        labels = [LBL.get(l, l) for l in order]
        cols   = [C[l] for l in order]

        # Filtrer les zéros
        filtered = [(v, lb, c) for v, lb, c in zip(vals, labels, cols) if v > 0]
        if not filtered:
            return None
        vals_f, labels_f, cols_f = zip(*filtered)

        fig, ax = plt.subplots(figsize=(3.6, 3.2))
        fig.patch.set_facecolor("white")
        wedges, _ = ax.pie(
            vals_f, colors=cols_f, startangle=90,
            wedgeprops=dict(width=0.52, edgecolor="white", linewidth=2),
        )
        # Légende à droite
        ax.legend(
            wedges,
            [f"{lb}  {v}" for lb, v in zip(labels_f, vals_f)],
            loc="center left", bbox_to_anchor=(1.0, 0.5),
            fontsize=8, frameon=False,
        )
        ax.set_aspect("equal")
        plt.tight_layout(pad=0.3)
        b64 = _b64png(fig)
        plt.close(fig)
        return b64
    except Exception as exc:
        logger.warning("[Renderer] chart_donut: %s", exc)
        return None


def render_monitoring_html(report_data: dict) -> str:
    period    = report_data["period"]
    overview  = report_data["overview"]
    esc       = report_data.get("escalations") or []
    alerts_d  = report_data["alerts"]
    new_tgts  = report_data.get("new_targets") or []
    llm_sum   = report_data.get("llm_summary") or ""
    details   = report_data.get("target_details") or []
    snap_hist = report_data.get("snapshot_history") or []
    gen_str   = (report_data.get("generated_at") or "")[:16].replace("T", " ")
    report_id = report_data.get("report_id", "—")

    p_start  = (period.get("start") or "")[:10] or "—"
    p_end    = (period.get("end") or "")[:10]
    is_first = period.get("is_first", False)
    period_lbl = period.get("label") or (
        "Premier rapport" if is_first else f"{p_start} → {p_end}"
    )

    by_level  = overview["by_level"]
    by_type   = overview["by_type"]
    total     = overview["total_monitored"]
    avg_score = overview.get("avg_score")

    dominant = "UNKNOWN"
    for l in ("CRITICAL", "HIGH", "MEDIUM", "LOW"):
        if by_level.get(l, 0) > 0:
            dominant = l
            break

    # ── Période footer pour chaque widget ──
    if p_start and p_start != "—" and p_end:
        try:
            ps = datetime.strptime(p_start, "%Y-%m-%d")
            pe = datetime.strptime(p_end, "%Y-%m-%d")
            period_short = f"{ps.strftime('%d/%m/%Y')} — {pe.strftime('%d/%m/%Y')}"
        except Exception:
            period_short = f"{p_start} — {p_end}"
    else:
        period_short = "Toutes données disponibles"

    def _widget(icon: str, title: str, content: str,
                footer_date: str = "", footer_filter: str = "",
                col_span: str = "") -> str:
        """Carte widget avec header icône+titre, mini barre outils, footer discret."""
        footer_parts = " · ".join(p for p in [footer_date, footer_filter] if p)
        footer_html = (
            f"<div class='w-footer'>{footer_parts}</div>"
            if footer_parts else ""
        )
        span_style = f"grid-column:span {col_span};" if col_span else ""
        return (
            f"<div class='widget' style='{span_style}'>"
            f"  <div class='w-header'>"
            f"    <span class='w-title'>{icon} {title}</span>"
            f"    <span class='w-tools'>⊞ ⬇</span>"
            f"  </div>"
            f"  <div class='w-body'>{content}</div>"
            f"  {footer_html}"
            f"</div>"
        )

    # ── CSS dashboard ──
    dom_col = C.get(dominant, C["UNKNOWN"])
    css_dashboard = f"""
* {{ box-sizing:border-box; margin:0; padding:0; }}
body {{
  font-family:'Segoe UI',system-ui,sans-serif;
  font-size:12px; background:#eef1f7; color:#1a1a2e;
  max-width:1060px; margin:0 auto; padding:0;
}}
/* ── HEADER ── */
.rpt-header {{
  background:{C['header_bg']};
  padding:18px 28px; display:flex;
  justify-content:space-between; align-items:flex-start; gap:12px;
}}
.rpt-header h1 {{
  font-size:14px; font-weight:800; letter-spacing:1.4px;
  text-transform:uppercase; color:#e3f2fd; margin-bottom:2px;
}}
.rpt-header .subtitle {{ font-size:10px; color:#90a4ae; letter-spacing:.4px; }}
.rpt-header .meta {{ font-size:10px; color:#78909c; margin-top:5px; font-family:monospace; }}
.target-badge {{
  background:rgba(255,255,255,.07); border:1px solid rgba(255,255,255,.12);
  border-radius:8px; padding:8px 14px; text-align:center; min-width:130px;
}}
.risk-badge {{
  display:inline-block; padding:4px 13px; border-radius:18px;
  font-weight:800; font-size:11px; text-transform:uppercase; color:#fff;
}}
.badge-CRITICAL{{background:{C['CRITICAL']};}}
.badge-HIGH    {{background:{C['HIGH']};}}
.badge-MEDIUM  {{background:{C['MEDIUM']};color:#1a1a2e;}}
.badge-LOW     {{background:{C['LOW']};}}
.badge-UNKNOWN {{background:{C['UNKNOWN']};}}

/* ── DASHBOARD GRID ── */
.dashboard {{
  display:grid;
  grid-template-columns: repeat(3, 1fr);
  gap:14px;
  padding:18px 20px;
}}

/* ── WIDGET ── */
.widget {{
  background:#fff;
  border:1px solid #dde3ec;
  border-radius:10px;
  box-shadow:0 1px 4px rgba(0,0,0,.07);
  display:flex; flex-direction:column;
  overflow:hidden;
}}
.w-header {{
  display:flex; justify-content:space-between; align-items:center;
  padding:10px 14px 8px;
  border-bottom:1px solid #eef1f7;
}}
.w-title {{
  font-size:11px; font-weight:700; color:#37474f; letter-spacing:.3px;
}}
.w-tools {{
  font-size:13px; color:#b0bec5; cursor:default; letter-spacing:3px;
  user-select:none;
}}
.w-body {{
  flex:1; padding:12px 14px; overflow:hidden;
}}
.w-footer {{
  padding:6px 14px;
  font-size:9.5px; color:#90a4ae;
  border-top:1px solid #eef1f7;
  background:#fafbfc;
}}

/* ── MÉTRIQUES inline ── */
.metric-row {{
  display:flex; align-items:center; justify-content:space-between;
  padding:5px 0; border-bottom:1px solid #f0f3f7;
}}
.metric-row:last-child {{ border-bottom:none; }}
.metric-label {{ font-size:11px; color:#546e7a; }}
.metric-val {{
  font-size:20px; font-weight:900; letter-spacing:-1px; line-height:1;
}}
.metric-sub {{ font-size:9.5px; color:#90a4ae; }}

/* ── KPI STRIP (top) ── */
.kpi-strip {{
  display:flex; gap:0;
  background:{C['header_bg']}; padding:0 28px;
  border-bottom:3px solid rgba(255,255,255,.05);
}}
.kpi-chip {{
  padding:10px 20px; color:#e3f2fd; text-align:center;
  border-right:1px solid rgba(255,255,255,.08); flex:1;
}}
.kpi-chip:last-child {{ border-right:none; }}
.kpi-chip .kv {{ font-size:22px; font-weight:900; line-height:1; }}
.kpi-chip .kl {{ font-size:9px; text-transform:uppercase; letter-spacing:.7px; color:#90a4ae; margin-top:2px; }}

/* ── TABLES dans widgets ── */
.w-table {{ width:100%; border-collapse:collapse; font-size:11px; }}
.w-table th {{
  text-align:left; font-size:9px; text-transform:uppercase;
  letter-spacing:.5px; color:#90a4ae; font-weight:700;
  padding:5px 6px; border-bottom:1px solid #eef1f7;
}}
.w-table td {{ padding:6px 6px; border-bottom:1px solid #f5f7fa; vertical-align:middle; }}
.w-table tr:last-child td {{ border-bottom:none; }}
.w-table tr:nth-child(even) td {{ background:#fafbfc; }}

/* ── DOT de couleur ── */
.dot {{
  display:inline-block; width:9px; height:9px;
  border-radius:50%; margin-right:5px; vertical-align:middle;
}}

/* ── EXEC BLOCK ── */
.exec-prose {{
  font-size:12px; line-height:1.75; color:#37474f;
  border-left:3px solid {dom_col};
  padding:10px 14px; border-radius:0 6px 6px 0;
  background:{'#fdf2f2' if dominant=='CRITICAL' else '#fef6ec' if dominant=='HIGH' else '#edfaf3' if dominant=='LOW' else '#e8f4fd'};
}}

/* ── ALERTE ITEM ── */
.alert-item {{
  display:flex; align-items:flex-start; gap:8px;
  padding:6px 0; border-bottom:1px solid #f0f3f7; font-size:11px;
}}
.alert-item:last-child {{ border-bottom:none; }}
.sev-dot {{
  width:8px; height:8px; border-radius:50%;
  flex-shrink:0; margin-top:3px;
}}

/* ── FOOTER DOC ── */
.rpt-footer {{
  background:{C['header_bg']}; padding:10px 28px;
  display:flex; justify-content:space-between;
  font-size:9.5px; color:#90a4ae;
}}
.rpt-footer b {{ color:#e3f2fd; }}

img {{ max-width:100%; border-radius:4px; display:block; }}
"""

    # ── Graphiques ──
    c_donut    = _chart_donut(by_level)
    c_timeline = _chart_timeline(details)
    c_trend    = _chart_trend(snap_hist)

    # ── Résumé exécutif ──
    no_events = (len(esc) == 0 and alerts_d["total"] == 0 and len(new_tgts) == 0)
    if llm_sum and len(llm_sum.strip()) > 20:
        exec_text = llm_sum.strip()
    elif no_events:
        exec_text = (
            f"{total} cible(s) sous surveillance active. "
            "Aucun événement notable détecté sur cette période. "
            "Situation stable — surveillance continue maintenue."
        )
    else:
        exec_text = (
            f"{total} cible(s) surveillées. "
            f"{len(esc)} escalade(s) de niveau et "
            f"{alerts_d['total']} alerte(s) sur la période."
        )

    # ── Widget 1 : Résumé exécutif (pleine largeur) ──
    avg_str = f"{avg_score:.1f}" if avg_score is not None else "—"
    summary_content = (
        f"<div class='exec-prose'>{exec_text}</div>"
        f"<div style='display:flex;gap:16px;margin-top:12px;flex-wrap:wrap'>"
        f"  <span class='metric-sub'>🎯 Score moyen : <b style='color:{dom_col}'>{avg_str}/100</b></span>"
        f"  <span class='metric-sub'>🔺 Escalades : <b>{len(esc)}</b></span>"
        f"  <span class='metric-sub'>🔔 Alertes : <b>{alerts_d['total']}</b></span>"
        f"  <span class='metric-sub'>➕ Nouvelles cibles : <b>{len(new_tgts)}</b></span>"
        f"</div>"
    )
    w_summary = _widget("📋", "Résumé Exécutif", summary_content,
                        footer_date=period_short, footer_filter=report_id,
                        col_span="3")

    # ── Widget 2 : Répartition par niveau (donut) ──
    donut_content = (
        _img(c_donut, "Répartition") if c_donut
        else "<p style='color:#90a4ae;font-style:italic;padding:20px 0;text-align:center'>Aucune donnée</p>"
    )
    w_donut = _widget("🍩", "Répartition par niveau de risque", donut_content,
                      footer_date=period_short, footer_filter="Toutes cibles")

    # ── Widget 3 : Cibles — tableau ──
    target_rows = ""
    for td in details:
        lvl    = (td.get("last_level") or "UNKNOWN").upper()
        lc     = C.get(lvl, C["UNKNOWN"])
        sc     = td.get("last_score")
        sc_s   = f"{sc:.1f}" if sc is not None else "—"
        tv     = td.get("target_value", "")[:22]
        tt     = (td.get("target_type") or "").upper()
        pts    = td.get("history_points", 0)
        bl     = td.get("baseline_score")
        delta_s = ""
        if sc is not None and bl is not None:
            d = sc - bl
            if abs(d) >= 1:
                dc = C["CRITICAL"] if d > 10 else C["HIGH"] if d > 0 else C["LOW"]
                delta_s = f"<span style='color:{dc};font-size:9px'>{'▲' if d>0 else '▼'}{abs(d):.0f}</span>"
        target_rows += (
            f"<tr>"
            f"<td><span class='dot' style='background:{lc}'></span>"
            f"<span style='font-family:monospace'>{tv}</span></td>"
            f"<td style='color:#78909c;font-size:10px'>{tt}</td>"
            f"<td><b style='color:{lc}'>{sc_s}</b>{delta_s}</td>"
            f"<td style='color:#78909c'>{pts}</td>"
            f"</tr>"
        )
    targets_content = (
        f"<table class='w-table'><thead><tr>"
        f"<th>Cible</th><th>Type</th><th>Score</th><th>Analyses</th>"
        f"</tr></thead><tbody>{target_rows}</tbody></table>"
        if target_rows else
        "<p style='color:#90a4ae;font-style:italic'>Aucune cible.</p>"
    )
    w_targets = _widget("🎯", "Cibles surveillées", targets_content,
                        footer_date=period_short,
                        footer_filter=f"{total} cible(s) actives")

    # ── Widget 4 : Évolution des scores (courbe) — 2 colonnes ──
    timeline_content = (
        _img(c_timeline, "Évolution") if c_timeline
        else "<div style='padding:30px;text-align:center;color:#90a4ae;font-style:italic;font-size:11px'>"
             "Données insuffisantes pour la courbe d'évolution.</div>"
    )
    w_timeline = _widget("📈", "Évolution des scores de risque", timeline_content,
                         footer_date=period_short, footer_filter="Scores /100",
                         col_span="2")

    # ── Widget 5 : Tendance inter-rapports ──
    trend_content = (
        _img(c_trend, "Tendance") if c_trend
        else "<div style='padding:30px;text-align:center;color:#90a4ae;font-style:italic;font-size:11px'>"
             "Historique insuffisant — apparaîtra au prochain rapport.</div>"
    )
    w_trend = _widget("📊", "Tendance inter-rapports", trend_content,
                      footer_date=period_short,
                      footer_filter=f"{len(snap_hist)} rapport(s) historisés")

    # ── Widget 6 : Escalades (conditionnel) ──
    w_esc = ""
    if esc:
        esc_rows_html = ""
        for e in esc:
            prev = (e.get("previous_level") or "").upper()
            curr = (e.get("current_level") or "").upper()
            pc = C.get(prev, C["UNKNOWN"])
            cc = C.get(curr, C["UNKNOWN"])
            sc_e = f"{e.get('current_score',0):.0f}" if e.get("current_score") is not None else "—"
            dt_e = (e.get("date") or "")[:10]
            esc_rows_html += (
                f"<tr>"
                f"<td><span class='dot' style='background:{cc}'></span>"
                f"<span style='font-family:monospace'>{e.get('target_value','')[:20]}</span></td>"
                f"<td><span style='color:{pc};font-weight:700;font-size:10px'>{LBL.get(prev,prev)}</span>"
                f" → <b style='color:{cc}'>{LBL.get(curr,curr)}</b></td>"
                f"<td style='font-weight:700;color:{cc}'>{sc_e}/100</td>"
                f"<td style='color:#78909c'>{dt_e}</td>"
                f"</tr>"
            )
        esc_content = (
            f"<table class='w-table'><thead><tr>"
            f"<th>Cible</th><th>Transition</th><th>Score</th><th>Date</th>"
            f"</tr></thead><tbody>{esc_rows_html}</tbody></table>"
        )
        w_esc = _widget("🔺", f"Escalades de niveau ({len(esc)})", esc_content,
                        footer_date=period_short)

    # ── Widget 7 : Alertes (conditionnel) ──
    w_alerts = ""
    if alerts_d["total"] > 0:
        alerts_html = ""
        for a in (alerts_d.get("items") or [])[:12]:
            sev = (a.get("severity") or "").upper()
            sc  = C.get(sev, C["UNKNOWN"])
            alerts_html += (
                f"<div class='alert-item'>"
                f"  <span class='sev-dot' style='background:{sc}'></span>"
                f"  <div>"
                f"    <span style='font-weight:700;color:{sc};font-size:10px'>{LBL.get(sev,sev)}</span>"
                f"    <span style='color:#78909c;margin:0 4px'>·</span>"
                f"    <span style='font-family:monospace;color:#37474f'>{a.get('target_value','')}</span><br>"
                f"    <span style='color:#607d8b'>{a.get('title','')[:55]}</span>"
                f"    <span style='color:#b0bec5;margin-left:6px'>{(a.get('created_at') or '')[:10]}</span>"
                f"  </div>"
                f"</div>"
            )
        by_sev = alerts_d.get("by_severity", {})
        _unk = C["UNKNOWN"]
        sev_summary = "  ".join(
            f"<span class='dot' style='background:{C.get(s.upper(), _unk)}'></span>{v}"
            for s, v in by_sev.items() if v > 0
        )
        w_alerts = _widget(
            "🔔", f"Alertes de monitoring ({alerts_d['total']})",
            f"<div style='margin-bottom:8px;font-size:10px;color:#607d8b'>{sev_summary}</div>"
            + alerts_html,
            footer_date=period_short,
        )

    # ── Widget 8 : Nouvelles cibles (conditionnel) ──
    w_new = ""
    if new_tgts:
        new_rows_html = ""
        for t in new_tgts:
            lvl = (t.get("last_level") or "UNKNOWN").upper()
            lc  = C.get(lvl, C["UNKNOWN"])
            new_rows_html += (
                f"<tr>"
                f"<td><span class='dot' style='background:{lc}'></span>"
                f"<span style='font-family:monospace'>{t.get('target_value','')[:22]}</span></td>"
                f"<td style='color:#78909c;font-size:10px'>{(t.get('target_type') or '').upper()}</td>"
                f"<td><span style='color:{lc};font-weight:700;font-size:10px'>{LBL.get(lvl,lvl)}</span></td>"
                f"<td style='color:#78909c'>{(t.get('activated_at') or '')[:10]}</td>"
                f"</tr>"
            )
        w_new = _widget(
            "➕", f"Nouvelles cibles ({len(new_tgts)})",
            f"<table class='w-table'><thead><tr>"
            f"<th>Cible</th><th>Type</th><th>Niveau</th><th>Ajoutée le</th>"
            f"</tr></thead><tbody>{new_rows_html}</tbody></table>",
            footer_date=period_short,
        )

    # ── Premier rapport ──
    first_note = (
        f"<div style='grid-column:span 3;background:#fff8e1;border:1px solid #ffe082;"
        f"border-radius:8px;padding:9px 14px;font-size:11px;color:#5d4037'>"
        f"⚠ Premier rapport — aucune période de référence précédente.</div>"
        if is_first else ""
    )

    # ── KPI strip sous le header ──
    kpi_strip = (
        f"<div class='kpi-strip'>"
        f"  <div class='kpi-chip'>"
        f"    <div class='kv'>{total}</div>"
        f"    <div class='kl'>Cibles</div>"
        f"  </div>"
        + "".join(
            f"<div class='kpi-chip'>"
            f"  <div class='kv' style='color:{C[l]}'>{by_level.get(l,0)}</div>"
            f"  <div class='kl'>{LBL.get(l,l)}</div>"
            f"</div>"
            for l in ("CRITICAL","HIGH","MEDIUM","LOW")
        )
        + f"  <div class='kpi-chip'>"
        f"    <div class='kv'>{len(esc)}</div>"
        f"    <div class='kl'>Escalades</div>"
        f"  </div>"
        f"  <div class='kpi-chip'>"
        f"    <div class='kv'>{alerts_d['total']}</div>"
        f"    <div class='kl'>Alertes</div>"
        f"  </div>"
        f"</div>"
    )

    # ── Ligne widgets conditionnels ──
    conditional_widgets = "".join(w for w in [w_esc, w_alerts, w_new] if w)

    return f"""<!DOCTYPE html>
<html lang="fr"><head><meta charset="UTF-8">
<title>Rapport de Monitoring Périodique — {p_end}</title>
<style>{css_dashboard}</style>
</head><body>

<div class="rpt-header">
  <div>
    <div class="subtitle">OSINT PLATFORM · Cyber Risk Intelligence</div>
    <h1>Rapport de Monitoring Périodique</h1>
    <div class="meta">{period_lbl} · IP / Domain / URL</div>
    <div class="meta" style="margin-top:3px;opacity:.7">{report_id}</div>
  </div>
  <div class="target-badge">
    <div style="font-size:9px;color:#90a4ae;margin-bottom:4px">RISQUE DOMINANT</div>
    <span class="risk-badge badge-{dominant}">{LBL.get(dominant,dominant)}</span>
    <div style="font-size:9.5px;color:#78909c;margin-top:7px">{gen_str} UTC</div>
  </div>
</div>

{kpi_strip}

<div class="dashboard">
  {first_note}
  {w_summary}
  {w_donut}
  {w_targets}
  {w_timeline}
  {w_trend}
  {conditional_widgets}
</div>

<div class="rpt-footer">
  <span><b>OSINT Platform</b> · Rapport de monitoring · IP / Domain / URL</span>
  <span>{report_id} · Généré le {gen_str} UTC · Confidentiel</span>
</div>
</body></html>"""
    period    = report_data["period"]
    overview  = report_data["overview"]
    esc       = report_data.get("escalations") or []
    alerts_d  = report_data["alerts"]
    new_tgts  = report_data.get("new_targets") or []
    llm_sum   = report_data.get("llm_summary") or ""
    details   = report_data.get("target_details") or []
    snap_hist = report_data.get("snapshot_history") or []
    gen_str   = (report_data.get("generated_at") or "")[:16].replace("T", " ")
    report_id = report_data.get("report_id", "—")

    p_start   = (period.get("start") or "")[:10] or "—"
    p_end     = (period.get("end") or "")[:10]
    is_first  = period.get("is_first", False)
    period_lbl = period.get("label") or (
        "Premier rapport" if is_first else f"{p_start} → {p_end}"
    )

    by_level  = overview["by_level"]
    by_type   = overview["by_type"]
    total     = overview["total_monitored"]
    avg_score = overview.get("avg_score")

    # Niveau dominant
    dominant = "UNKNOWN"
    for l in ("CRITICAL", "HIGH", "MEDIUM", "LOW"):
        if by_level.get(l, 0) > 0:
            dominant = l
            break

    # ── Résumé exécutif ──
    no_events = (len(esc) == 0 and alerts_d["total"] == 0 and len(new_tgts) == 0)
    if llm_sum and len(llm_sum.strip()) > 20:
        exec_summary_text = llm_sum.strip()
    elif no_events:
        exec_summary_text = (
            f"Sur la période {period_lbl}, {total} cible(s) sont sous surveillance active. "
            "Aucun événement notable (escalade, alerte, nouvelle cible) n'a été détecté sur cette période. "
            "La situation reste stable — une surveillance continue est maintenue."
        )
    else:
        exec_summary_text = (
            f"Sur la période {period_lbl}, {total} cible(s) sont sous surveillance active. "
            f"{len(esc)} escalade(s) de niveau et {alerts_d['total']} alerte(s) ont été détectées."
        )

    dom_col = C.get(dominant, C["UNKNOWN"])
    block_cls = {
        "CRITICAL": "danger-block", "HIGH": "warn-block",
        "MEDIUM": "warn-block", "LOW": "ok-block"
    }.get(dominant, "info-block")
    exec_section = _section(
        "Résumé Exécutif",
        f"<div class='{block_cls}' style='border-left-color:{dom_col}'>"
        f"{exec_summary_text}</div>"
    )

    # ── KPI ──
    avg_str = f"{avg_score:.1f}/100" if avg_score is not None else "—"
    kpi_html = (
        "<div class='kpi-grid'>"
        + _kpi("Cibles surveillées", str(total),
               f"IP:{by_type.get('ip',0)} · Dom:{by_type.get('domain',0)} · URL:{by_type.get('url',0)}",
               "kpi-primary")
        + _level_kpi("CRITICAL", by_level.get("CRITICAL", 0))
        + _level_kpi("HIGH",     by_level.get("HIGH", 0))
        + _level_kpi("MEDIUM",   by_level.get("MEDIUM", 0))
        + _level_kpi("LOW",      by_level.get("LOW", 0))
        + _kpi("Score moyen", avg_str, "toutes cibles", f"kpi-{dominant.lower()}" if dominant != "UNKNOWN" else "kpi-primary")
        + _kpi("Escalades", str(len(esc)), "transitions de niveau", "kpi-high" if esc else "kpi-primary")
        + _kpi("Alertes", str(alerts_d["total"]), "sur la période", "kpi-high" if alerts_d["total"] else "kpi-primary")
        + "</div>"
    )

    # ── Graphique d'évolution inter-rapports (remplace barres) ──
    c_trend    = _chart_trend(snap_hist)
    c_timeline = _chart_timeline(details)

    if c_trend:
        trend_html = _img(c_trend, "Évolution du risque par niveau")
    else:
        trend_html = (
            "<div style='padding:20px;text-align:center;color:#78909c;"
            "background:#f9fafb;border-radius:8px;font-size:12px;font-style:italic'>"
            "Historique insuffisant pour afficher une tendance — "
            "ce graphique apparaîtra à partir du prochain rapport."
            "</div>"
        )

    charts_html = "<div class='grid-2'>"
    charts_html += _card("Évolution du risque dans le temps",
                          _img(c_timeline) if c_timeline
                          else "<p style='color:#90a4ae;font-style:italic'>Données insuffisantes pour la courbe (1 point par cible minimum requis).</p>")
    charts_html += _card("Tendance inter-rapports", trend_html)
    charts_html += "</div>"

    graphs_section = _section("Évolution du risque dans le temps", charts_html)

    # ── Cibles surveillées ──
    detail_rows = ""
    for td in details:
        lvl     = (td.get("last_level") or "UNKNOWN").upper()
        lvl_col = C.get(lvl, C["UNKNOWN"])
        sc      = td.get("last_score")
        sc_str  = f"{sc:.1f}" if sc is not None else "—"
        baseline = td.get("baseline_score")
        delta_html = ""
        if sc is not None and baseline is not None:
            delta = sc - baseline
            if abs(delta) >= 1:
                col = C["CRITICAL"] if delta > 10 else C["HIGH"] if delta > 0 else C["LOW"]
                delta_html = f"<span style='color:{col};font-size:10px;margin-left:4px'>{'▲' if delta>0 else '▼'}{abs(delta):.1f}</span>"
        detail_rows += (
            f"<tr>"
            f"<td style='font-family:monospace'>{td.get('target_value','')}</td>"
            f"<td style='text-transform:uppercase;font-size:10px'>{td.get('target_type','')}</td>"
            f"<td><span style='color:{lvl_col};font-weight:700'>{LBL.get(lvl,lvl)}</span></td>"
            f"<td style='font-weight:700;color:{lvl_col}'>{sc_str}{delta_html}</td>"
            f"<td>{td.get('history_points',0)}</td>"
            f"<td style='color:#78909c'>{(td.get('activated_at') or '')[:10]}</td>"
            f"</tr>"
        )
    detail_section = ""
    if detail_rows:
        detail_section = _section(
            "Cibles surveillées",
            "<table><thead><tr>"
            "<th>Cible</th><th>Type</th><th>Niveau</th><th>Score</th><th>Analyses</th><th>Depuis</th>"
            "</tr></thead><tbody>" + detail_rows + "</tbody></table>"
        )

    # ── Sections conditionnelles ──
    # Escalades — affichées seulement si > 0
    esc_section = ""
    if esc:
        esc_rows = ""
        for e in esc:
            prev = (e.get("previous_level") or "").upper()
            curr = (e.get("current_level") or "").upper()
            prev_col = C.get(prev, C["UNKNOWN"])
            curr_col = C.get(curr, C["UNKNOWN"])
            sc_txt = f"{e.get('current_score',0):.0f}/100" if e.get("current_score") is not None else "—"
            dt     = (e.get("date") or "")[:10]
            esc_rows += (
                f"<tr>"
                f"<td style='font-family:monospace'>{e.get('target_value','')}</td>"
                f"<td style='text-transform:uppercase;font-size:10px'>{e.get('target_type','')}</td>"
                f"<td><span style='color:{prev_col};font-weight:700'>{LBL.get(prev,prev)}</span></td>"
                f"<td style='color:#90a4ae'>→</td>"
                f"<td><b><span style='color:{curr_col}'>{LBL.get(curr,curr)}</span></b></td>"
                f"<td style='font-weight:700'>{sc_txt}</td>"
                f"<td style='color:#78909c'>{dt}</td>"
                f"</tr>"
            )
        esc_section = _section(
            f"Escalades de niveau ({len(esc)})",
            "<table><thead><tr>"
            "<th>Cible</th><th>Type</th><th>Avant</th><th></th><th>Après</th><th>Score</th><th>Date</th>"
            "</tr></thead><tbody>" + esc_rows + "</tbody></table>"
        )

    # Alertes — affichées seulement si > 0
    alerts_section = ""
    if alerts_d["total"] > 0:
        alert_rows = ""
        for a in (alerts_d.get("items") or [])[:20]:
            sev     = (a.get("severity") or "").upper()
            sev_col = C.get(sev, C["UNKNOWN"])
            sev_icon = {"CRITICAL": "🔴", "HIGH": "🟠", "MEDIUM": "🟡", "LOW": "🔵"}.get(sev, "⚪")
            alert_rows += (
                f"<tr>"
                f"<td><span style='color:{sev_col};font-weight:700'>{sev_icon} {LBL.get(sev,sev)}</span></td>"
                f"<td style='font-family:monospace'>{a.get('target_value','')}</td>"
                f"<td>{a.get('event_type','')}</td>"
                f"<td>{a.get('title','')[:60]}</td>"
                f"<td style='color:#78909c'>{(a.get('created_at') or '')[:10]}</td>"
                f"</tr>"
            )
        alerts_section = _section(
            f"Alertes de monitoring ({alerts_d['total']})",
            "<table><thead><tr>"
            "<th>Sévérité</th><th>Cible</th><th>Événement</th><th>Titre</th><th>Date</th>"
            "</tr></thead><tbody>" + alert_rows + "</tbody></table>"
        )

    # Nouvelles cibles — affichées seulement si > 0
    new_section = ""
    if new_tgts:
        new_rows = ""
        for t in new_tgts:
            lvl     = (t.get("last_level") or "UNKNOWN").upper()
            lvl_col = C.get(lvl, C["UNKNOWN"])
            since   = (t.get("activated_at") or "")[:10]
            pts     = t.get("history_points", 0)
            partial_note = (
                f"<div style='font-size:9px;color:{C['HIGH']};margin-top:2px'>"
                f"⚠ Historique partiel depuis {since}</div>"
                if t.get("partial_history") else ""
            )
            new_rows += (
                f"<tr>"
                f"<td style='font-family:monospace'>{t.get('target_value','')}</td>"
                f"<td style='text-transform:uppercase;font-size:10px'>{t.get('target_type','')}</td>"
                f"<td style='color:#607d8b'>{since}</td>"
                f"<td><span style='color:{lvl_col};font-weight:700'>{LBL.get(lvl,lvl)}</span>{partial_note}</td>"
                f"<td>{pts} analyse(s)</td>"
                f"</tr>"
            )
        new_section = _section(
            f"Nouvelles cibles ({len(new_tgts)})",
            "<table><thead><tr>"
            "<th>Cible</th><th>Type</th><th>Ajoutée le</th><th>Niveau actuel</th><th>Analyses</th>"
            "</tr></thead><tbody>" + new_rows + "</tbody></table>"
        )

    # Avertissement premier rapport
    first_note = (
        f"<div style='background:#fff8e1;border:1px solid #ffe082;border-radius:8px;"
        f"padding:10px 16px;margin-bottom:20px;font-size:11.5px;color:#5d4037'>"
        f"⚠ Premier rapport — aucune période de référence précédente. "
        f"Les comparaisons historiques ne sont pas disponibles.</div>"
        if is_first else ""
    )

    # Format FR de la plage de dates
    if p_start and p_start != "—" and p_end:
        try:
            ps = datetime.strptime(p_start, "%Y-%m-%d")
            pe = datetime.strptime(p_end, "%Y-%m-%d")
            period_fr = f"Période du {ps.strftime('%d/%m')} au {pe.strftime('%d/%m/%Y')}"
        except Exception:
            period_fr = f"Période : {p_start} → {p_end}"
    else:
        period_fr = "Premier rapport — toutes les données disponibles"

    return f"""<!DOCTYPE html>
<html lang="fr"><head><meta charset="UTF-8">
<title>Rapport de Monitoring Périodique — {p_end}</title>
<style>{_css()}</style>
</head><body>

<div class="rpt-header">
  <div>
    <div class="subtitle">OSINT PLATFORM · Cyber Risk Intelligence</div>
    <h1>Rapport de Monitoring Périodique</h1>
    <div style="margin-top:6px;color:#90a4ae;font-size:11px">
      {period_fr} · {total} cible(s) surveillée(s)
      (IP:{by_type.get('ip',0)} · Dom:{by_type.get('domain',0)} · URL:{by_type.get('url',0)})
    </div>
    <div style="margin-top:4px;font-size:10px;color:#78909c;font-family:monospace">
      {report_id}
    </div>
  </div>
  <div class="target-badge" style="text-align:center">
    <div style="font-size:10px;color:#90a4ae;margin-bottom:4px">RISQUE DOMINANT</div>
    <span class="risk-badge badge-{dominant}">{LBL.get(dominant,dominant)}</span>
    <div style="font-size:10px;color:#78909c;margin-top:8px">{gen_str} UTC</div>
  </div>
</div>

<div class="rpt-body">
  {first_note}
  {exec_section}
  {kpi_html}
  {graphs_section}
  {detail_section}
  {esc_section}
  {alerts_section}
  {new_section}
</div>

<div class="rpt-footer">
  <span><b>OSINT Platform</b> · Rapport de monitoring · IP / Domain / URL</span>
  <span>{report_id} · Généré le {gen_str} UTC · Confidentiel</span>
</div>
</body></html>"""


# ── HTML → PDF ───────────────────────────────────────────────────────────────

def _pdf_risk_matrix(score: float, level: str, osint: list):
    """
    Génère la matrice des risques 5x5 style fabriq directement avec ReportLab.
    Retourne un objet Table ReportLab avec couleurs natives (vert/jaune/rouge).
    Appelée depuis html_to_pdf pour remplacer le parsing HTML insuffisant.
    """
    try:
        from reportlab.platypus import Table, TableStyle, Paragraph
        from reportlab.lib.styles import ParagraphStyle
        from reportlab.lib import colors
        from reportlab.lib.units import cm

        G = colors.HexColor("#2ecc71")   # Faible
        Y = colors.HexColor("#f1c40f")   # Moyen
        R = colors.HexColor("#e74c3c")   # Eleve
        D = colors.HexColor("#0d1b4b")   # Fond marine
        W = colors.white

        GRAV  = ["1 Negligeable", "2 Mineure", "3 Moderee", "4 Majeure", "5 Critique"]
        PROB  = ["5-Tres\nprobable","4-Probable","3-Possible","2-Peu\nprobable","1-Tres peu\nprobable"]
        COL   = [[G,Y,R,R,R],[G,Y,Y,R,R],[G,G,Y,R,R],[G,G,Y,Y,R],[G,G,G,G,Y]]
        TEXTS = [
            ["Faible","Moyen","Eleve","Eleve","Eleve"],
            ["Faible","Moyen","Moyen","Eleve","Eleve"],
            ["Faible","Faible","Moyen","Eleve","Eleve"],
            ["Faible","Faible","Moyen","Moyen","Eleve"],
            ["Faible","Faible","Faible","Faible","Moyen"],
        ]

        if not score: score = 0.0
        gi = min(int(score / 20), 4)
        sig = sum(
            1 for s in osint for k in
            ("vt_malicious","malicious","abuse_confidence_score","otx_pulse_count","urlhaus_url_count")
            if (s.get("data") or {}).get(k) not in (None, 0)
        )
        pr = max(0, 4 - min(sig + (1 if level in ("HIGH","CRITICAL") else 0), 4))

        s_hdr  = ParagraphStyle("mh", fontSize=7,  fontName="Helvetica-Bold", textColor=W, leading=9)
        s_cell = ParagraphStyle("mc", fontSize=7.5, fontName="Helvetica-Bold", textColor=W, leading=9)
        s_act  = ParagraphStyle("ma", fontSize=8,   fontName="Helvetica-Bold", textColor=D, leading=10)

        # Construire les données de la table
        # Ligne d'en-tête
        hdr_row = [Paragraph("Prob / Grav", s_hdr)]
        for g in GRAV:
            hdr_row.append(Paragraph(g, s_hdr))

        data = [hdr_row]
        style_cmds = [
            # Fond marine pour header et colonne prob
            ("BACKGROUND", (0, 0), (-1, 0), D),
            ("BACKGROUND", (0, 1), (0, -1), D),
            ("TEXTCOLOR",  (0, 0), (-1, 0), W),
            ("TEXTCOLOR",  (0, 1), (0, -1), W),
            ("ALIGN",      (0, 0), (-1, -1), "CENTER"),
            ("VALIGN",     (0, 0), (-1, -1), "MIDDLE"),
            ("GRID",       (0, 0), (-1, -1), 1.5, D),
            ("TOPPADDING", (0, 0), (-1, -1), 6),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ]

        for ri, p in enumerate(PROB):
            row = [Paragraph(p, s_hdr)]
            for ci in range(5):
                is_act = (ri == pr and ci == gi)
                txt_style = s_act if is_act else s_cell
                cell_txt = (">> " if is_act else "") + TEXTS[ri][ci]
                row.append(Paragraph(cell_txt, txt_style))
            data.append(row)
            # Couleur de chaque cellule de données
            for ci in range(5):
                bg = COL[ri][ci]
                style_cmds.append(("BACKGROUND", (ci+1, ri+1), (ci+1, ri+1), bg))
                # Cellule active : fond blanc avec texte marine
                if ri == pr and ci == gi:
                    style_cmds.append(("BACKGROUND", (ci+1, ri+1), (ci+1, ri+1), W))
                    style_cmds.append(("BOX",        (ci+1, ri+1), (ci+1, ri+1), 2.5, colors.HexColor("#1565c0")))

        usable_w = 14.86 * cm  # A4 - marges
        col_widths = [2.5*cm] + [usable_w/5.5]*5
        t = Table(data, colWidths=col_widths, rowHeights=[1.1*cm]*6)
        t.setStyle(TableStyle(style_cmds))
        return t

    except Exception as exc:
        return None


def html_to_pdf(html_content: str) -> Optional[bytes]:
    """
    Convertit le HTML du rapport individuel en PDF via ReportLab.
    Parse le contenu par balises sémantiques (h*, table, p) — indépendant des classes CSS.
    """
    try:
        from reportlab.platypus import (
            SimpleDocTemplate, Paragraph, Spacer, Image,
            Table, TableStyle, HRFlowable,
        )
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.units import cm
        from reportlab.lib import colors
        from bs4 import BeautifulSoup
        import re as _re

        W, H = A4
        buf = io.BytesIO()
        doc = SimpleDocTemplate(
            buf, pagesize=A4,
            rightMargin=1.8*cm, leftMargin=1.8*cm,
            topMargin=1.5*cm, bottomMargin=2*cm,
            title="OSINT Platform Report",
        )

        primary  = colors.HexColor("#1a2e5a")
        accent   = colors.HexColor("#1565c0")
        muted    = colors.HexColor("#607d8b")
        text_col = colors.HexColor("#1a1a2e")
        head_bg  = colors.HexColor("#f0f2f8")
        alt_bg   = colors.HexColor("#f8faff")
        border_c = colors.HexColor("#e0e0e0")

        s_title = ParagraphStyle("title", fontSize=18, fontName="Helvetica-Bold",
                                 textColor=primary, spaceBefore=0, spaceAfter=4)
        s_h2 = ParagraphStyle("h2", fontSize=11, fontName="Helvetica-Bold",
                               textColor=accent, spaceBefore=10, spaceAfter=4,
                               borderPadding=(4, 0, 4, 0))
        s_p  = ParagraphStyle("p", fontSize=9, fontName="Helvetica",
                               textColor=text_col, spaceBefore=2, spaceAfter=3, leading=13)
        s_sm = ParagraphStyle("sm", fontSize=8, fontName="Helvetica",
                               textColor=muted, spaceBefore=1, spaceAfter=2)
        s_cell   = ParagraphStyle("cell", fontSize=8, fontName="Helvetica",
                                  textColor=text_col, leading=11)
        s_cell_h = ParagraphStyle("cellh", fontSize=8, fontName="Helvetica-Bold",
                                  textColor=muted, leading=11)

        usable_w = W - 3.6 * cm

        def _clean(text: str) -> str:
            t = _re.sub(r'<[^>]+>', ' ', text or "")
            t = t.replace("&amp;", "&").replace("&#160;", " ").replace("&#9632;", "■")
            t = t.replace("&lt;", "<").replace("&gt;", ">").replace("&#8595;", "↓")
            return " ".join(t.split()).strip()

        def _p(text: str, style=None) -> Paragraph:
            c = _clean(text)
            return Paragraph(c[:600] if c else "—", style or s_p)

        def _make_table(rows_data, col_widths=None):
            if not rows_data:
                return Spacer(1, 2)
            nc = max(len(r) for r in rows_data)
            if col_widths is None:
                col_widths = [usable_w / nc] * nc
            t = Table(rows_data, colWidths=col_widths, repeatRows=1)
            t.setStyle(TableStyle([
                ("BACKGROUND",      (0, 0), (-1, 0), head_bg),
                ("FONTNAME",        (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE",        (0, 0), (-1, -1), 8),
                ("ROWBACKGROUNDS",  (0, 1), (-1, -1), [colors.white, alt_bg]),
                ("GRID",            (0, 0), (-1, -1), 0.3, border_c),
                ("VALIGN",          (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING",      (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING",   (0, 0), (-1, -1), 5),
                ("LEFTPADDING",     (0, 0), (-1, -1), 5),
                ("RIGHTPADDING",    (0, 0), (-1, -1), 5),
            ]))
            return t

        soup  = BeautifulSoup(html_content, "html.parser")
        story = []

        # ── 1. En-tête — premier div bleu marine ─────────────────────────
        body = soup.find("body")
        if body:
            first_div = body.find("div")
            if first_div:
                texts = [t.strip() for t in first_div.stripped_strings if t.strip()]
                if texts:
                    story.append(_p(texts[0], s_title))
                for t in texts[1:3]:
                    story.append(_p(t, s_sm))
                story.append(HRFlowable(width="100%", thickness=1.5,
                                        color=primary, spaceAfter=6))

        # ── 2. Table méta ─────────────────────────────────────────────────
        meta_table = soup.find("table", class_="meta-table")
        if not meta_table:
            # Chercher la première table après le header
            all_tables = soup.find_all("table")
            meta_table = all_tables[0] if all_tables else None

        if meta_table:
            rows = []
            for tr in meta_table.find_all("tr")[:8]:
                cells = tr.find_all("td")
                if len(cells) >= 2:
                    rows.append([
                        Paragraph(_clean(cells[0].get_text()), s_cell_h),
                        Paragraph(_clean(cells[1].get_text()), s_cell),
                    ])
            if rows:
                story.append(_make_table(rows, [4.5*cm, usable_w - 4.5*cm]))
                story.append(Spacer(1, 8))

        # ── 3. Parcours linéaire du document en ordre ─────────────────────
        SECTION_KEYWORDS = [
            "Synth", "Exécutive",
            "Analyse OSINT", "Sources consult",
            "Machine Learning",
            "Matrice", "Risques",
            "Graphe",
            "Plan d", "Action Prioris",
            "Alerte",
        ]

        added_table_ids = set()
        if meta_table:
            added_table_ids.add(id(meta_table))

        # Extraire score et level depuis le HTML pour la matrice ReportLab
        import re as _re2
        _html_score = 50.0
        _html_level = "MEDIUM"
        _score_match = _re2.search(r'(\d{1,3}\.\d)', html_content[:3000])
        if _score_match:
            try:
                _html_score = float(_score_match.group(1))
            except Exception:
                pass
        for lvl in ("CRITICAL", "HIGH", "MEDIUM", "LOW"):
            if lvl in html_content[:2000]:
                _html_level = lvl
                break

        # Parcourir tous les nœuds directs du body en ordre document
        body_el = soup.find("body")
        if body_el:
            for elem in body_el.descendants:
                tag = getattr(elem, "name", None)
                if not tag:
                    continue
                style_attr = elem.get("style", "")
                txt = elem.get_text(" ", strip=True)
                if not txt:
                    continue

                # Titres de section (uppercase dans style, texte court)
                if tag == "div" and "uppercase" in style_attr and 8 < len(txt) < 120:
                    if any(kw in txt for kw in SECTION_KEYWORDS):
                        story.append(Spacer(1, 8))
                        story.append(_p(txt, s_h2))
                        story.append(HRFlowable(width="100%", thickness=0.5,
                                                color=accent, spaceAfter=4))
                        # Injecter la matrice ReportLab native après le titre
                        if "Matrice" in txt or "Risques" in txt:
                            pdf_matrix = _pdf_risk_matrix(_html_score, _html_level, [])
                            if pdf_matrix:
                                story.append(Spacer(1, 4))
                                story.append(pdf_matrix)
                                story.append(Spacer(1, 6))
                        continue

                # Tableaux — uniquement la première fois qu'on les voit
                if tag == "table" and id(elem) not in added_table_ids:
                    added_table_ids.add(id(elem))
                    rows_data = []
                    for tr in elem.find_all("tr"):
                        cells = tr.find_all(["th", "td"])
                        if not cells:
                            continue
                        is_h = cells[0].name == "th"
                        row  = [Paragraph(_clean(c.get_text())[:120],
                                          s_cell_h if is_h else s_cell)
                                for c in cells]
                        if row:
                            rows_data.append(row)
                    if rows_data:
                        story.append(_make_table(rows_data))
                        story.append(Spacer(1, 5))
                    continue

                # Blocs texte avec border-left (recommandation, synthèse)
                if tag == "div" and "border-left" in style_attr:
                    clean_txt = _clean(txt)
                    if 30 < len(clean_txt) < 600:
                        story.append(_p(clean_txt, s_p))
                        story.append(Spacer(1, 4))
                    continue

                # Barre de progression score
                if tag == "div" and "display:flex" in style_attr and "Score de risque" in txt:
                    clean_txt = _clean(txt)
                    if clean_txt:
                        story.append(_p(clean_txt, s_sm))
                        story.append(Spacer(1, 3))
                    continue

        # ── 4. Images base64 (graphiques SHAP, etc.) ──────────────────────
        for img in soup.find_all("img"):
            src = img.get("src", "")
            if src.startswith("data:image/png;base64,"):
                try:
                    img_data = base64.b64decode(src.split(",", 1)[1])
                    img_buf  = io.BytesIO(img_data)
                    img_obj  = Image(img_buf, width=usable_w * 0.9,
                                     height=6*cm, kind="proportional")
                    story.append(img_obj)
                    story.append(Spacer(1, 6))
                except Exception:
                    pass

        # ── Fallback ──────────────────────────────────────────────────────
        if not story:
            story.append(_p("Rapport OSINT généré. Voir la version HTML pour le détail complet.", s_p))

        doc.build(story)
        return buf.getvalue()

    except ImportError as exc:
        raise RuntimeError(
            f"Génération PDF impossible : dépendance manquante ({exc}). "
            "Installez : pip install reportlab beautifulsoup4"
        ) from exc
    except Exception as exc:
        raise RuntimeError(f"Erreur génération PDF : {exc}") from exc




# ── GABARIT PDF UNE PAGE A4 — ReportLab natif ───────────────────────────────

def render_pdf_individual(report_data: dict) -> bytes:
    """
    Génère le rapport PDF individuel UNE SEULE PAGE A4 directement avec ReportLab.
    Reproduit fidèlement la maquette :
      1. En-tête bandeau bleu foncé
      2. Identité (monospace + badges)
      3. Résumé exécutif (pavé verdict + texte)
      4. 4 cartes indicateurs clés
      5. Matrice risque 3×5 + limites (2 colonnes)
      6. Plan d'action (tableau 3 lignes max)
      7. Pied de page
    """
    import math as _math
    import re as _re
    import datetime as _dt
    import io as _io

    from reportlab.platypus import (
        BaseDocTemplate, PageTemplate, Frame,
        Paragraph, Spacer, Table, TableStyle, HRFlowable,
    )
    from reportlab.platypus.flowables import Flowable
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.units import cm, mm
    from reportlab.lib import colors
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont

    W, H = A4  # 595.28 x 841.89 pt
    ML = MR = 1.5 * cm
    MT = 0.0
    MB = 0.0
    CONTENT_W = W - ML - MR  # ≈ 512 pt

    # ── Palette ─────────────────────────────────────────────────────────
    NAVY      = colors.HexColor("#0F2A4A")
    WHITE     = colors.white
    LGRAY     = colors.HexColor("#f0f0f0")
    DGRAY     = colors.HexColor("#555555")
    MGRAY     = colors.HexColor("#888888")
    BORDER    = colors.HexColor("#e0e0e0")
    TEXT      = colors.HexColor("#1a1a2e")
    BLUE_ACC  = colors.HexColor("#1a2e5a")

    LEVEL_FG = {
        "CRITICAL": colors.HexColor("#7b1c1c"),
        "HIGH":     colors.HexColor("#7d3c00"),
        "MEDIUM":   colors.HexColor("#7d6608"),
        "LOW":      colors.HexColor("#145a32"),
        "UNKNOWN":  colors.HexColor("#424242"),
    }
    LEVEL_BG = {
        "CRITICAL": colors.HexColor("#fdf2f2"),
        "HIGH":     colors.HexColor("#fef6ec"),
        "MEDIUM":   colors.HexColor("#fefcec"),
        "LOW":      colors.HexColor("#edfaf3"),
        "UNKNOWN":  colors.HexColor("#f5f5f5"),
    }
    LEVEL_BD = {
        "CRITICAL": colors.HexColor("#f5b7b1"),
        "HIGH":     colors.HexColor("#fad7a0"),
        "MEDIUM":   colors.HexColor("#fde8a0"),
        "LOW":      colors.HexColor("#a9dfbf"),
        "UNKNOWN":  colors.HexColor("#e0e0e0"),
    }

    PRIO_COL = {
        "URGENT":  colors.HexColor("#c62828"),
        "HIGH":    colors.HexColor("#e65100"),
        "HAUTE":   colors.HexColor("#e65100"),
        "MEDIUM":  colors.HexColor("#546e7a"),
        "MOYENNE": colors.HexColor("#546e7a"),
        "LOW":     colors.HexColor("#777777"),
        "FAIBLE":  colors.HexColor("#777777"),
    }
    PRIO_LABEL = {
        "URGENT": "Urgent", "HIGH": "Haute", "HAUTE": "Haute",
        "MEDIUM": "Moyenne", "MOYENNE": "Moyenne", "LOW": "Faible", "FAIBLE": "Faible",
    }
    PRIO_DELAY = {
        "URGENT": "Immédiat", "HIGH": "24 h", "HAUTE": "24 h",
        "MEDIUM": "7 jours",  "MOYENNE": "7 jours", "LOW": "30 jours", "FAIBLE": "30 jours",
    }

    # ── Données ──────────────────────────────────────────────────────────
    identity    = report_data.get("identity") or {}
    risk        = report_data.get("risk") or {}
    osint       = report_data.get("osint_sources") or []
    llm         = report_data.get("llm") or {}
    action_plan = report_data.get("action_plan") or []

    level     = (risk.get("level") or "UNKNOWN").upper()
    score_raw = risk.get("score") or 0.0
    score_pct = score_raw * 100 if score_raw <= 1.0 else float(score_raw)
    score_str = f"{score_pct:.1f}".replace(".", ",")
    lbl_fr    = LBL.get(level, level)
    t_type    = (identity.get("target_type") or "").upper()
    t_value   = identity.get("target_value") or "—"
    gen_at    = report_data.get("generated_at") or ""

    try:
        dt_obj   = _dt.datetime.fromisoformat(gen_at)
        date_str = dt_obj.strftime("%d/%m/%Y · %H:%M")
        ref_year = dt_obj.strftime("%Y")
    except Exception:
        dt_obj   = _dt.datetime.utcnow()
        date_str = dt_obj.strftime("%d/%m/%Y · %H:%M")
        ref_year = dt_obj.strftime("%Y")
    ref_num = f"{abs(hash(t_value + gen_at)) % 10000:04d}"
    ref_str = f"RPT-{ref_year}-{ref_num}"

    fg = LEVEL_FG.get(level, LEVEL_FG["UNKNOWN"])
    bg = LEVEL_BG.get(level, LEVEL_BG["UNKNOWN"])
    bd = LEVEL_BD.get(level, LEVEL_BD["UNKNOWN"])

    # ── Styles paragraphe ─────────────────────────────────────────────
    def ps(name, size, bold=False, color=None, leading=None, align="LEFT"):
        return ParagraphStyle(
            name,
            fontName="Helvetica-Bold" if bold else "Helvetica",
            fontSize=size,
            textColor=color or TEXT,
            leading=leading or (size * 1.3),
            alignment={"LEFT": 0, "CENTER": 1, "RIGHT": 2}.get(align, 0),
            spaceAfter=0,
            spaceBefore=0,
        )

    S_SMALL  = ps("sm",  7,  color=MGRAY)
    S_SMALL_W= ps("smw", 7,  color=WHITE)
    S_SMALL_B= ps("smb", 7,  bold=True, color=WHITE)
    S_BODY   = ps("bd",  9,  color=TEXT)
    S_BODY_G = ps("bdg", 9,  color=DGRAY)
    S_BOLD9  = ps("b9",  9,  bold=True, color=TEXT)
    S_BOLD10 = ps("b10", 10, bold=True, color=BLUE_ACC)
    S_LBL_W  = ps("lw", 8,  bold=True, color=WHITE, align="CENTER")
    S_LEVEL_W= ps("lv", 16, bold=True, color=WHITE, align="CENTER")
    S_SCORE_W= ps("sc", 10, color=WHITE, align="CENTER")
    S_HEAD_R = ps("hr",  9, color=colors.HexColor("#8ab4d4"), align="RIGHT")
    S_NUM_BIG= ps("nb", 22, bold=True)
    S_MONO   = ps("mn", 14, bold=True, color=TEXT)

    # Helper: paragraph
    def P(text, style=None):
        import html as _html_mod
        safe = str(text).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        return Paragraph(safe, style or S_BODY)

    # ── Helpers OSINT ────────────────────────────────────────────────
    def _osint_val(source_key, *fields):
        for src in osint:
            if src.get("source") == source_key:
                d = src.get("data") or {}
                for f in fields:
                    v = d.get(f)
                    if v is not None:
                        return v
        return None

    country_val = _osint_val("abuseipdb", "country") or _osint_val("shodan", "country") or "—"
    isp_val     = (_osint_val("shodan", "org") or _osint_val("shodan", "isp")
                   or _osint_val("abuseipdb", "isp") or "—")
    type_fr_map = {"IP": "IP", "DOMAIN": "Domaine", "URL": "URL", "HASH": "Hash",
                   "EMAIL": "E-mail", "USERNAME": "Username", "PHONE": "Téléphone"}
    type_fr = type_fr_map.get(t_type, t_type)

    vt_val  = _osint_val("virustotal",    "vt_malicious", "malicious")
    ab_val  = _osint_val("abuseipdb",     "abuse_confidence_score")
    otx_val = _osint_val("alienvault_otx","otx_pulse_count")
    shd_val = _osint_val("shodan",        "ports_open_count")

    # ── Résumé exécutif — utilise user_explanation (texte LLM clair, sans SHAP) ──
    # Priorité : user_explanation > summary (phases) > recommendation
    phases_data   = llm.get("action_plan") or {}  # not used here, just reminder
    llm_phases    = {}
    # Try to get analysis_phases from the raw ai_analysis if available
    raw_ai        = (report_data.get("identity") or {})  # fallback
    user_expl     = (llm.get("user_explanation") or "").strip()
    summary_raw   = user_expl or (llm.get("recommendation") or llm.get("summary") or "").strip()
    sentences     = _re.split(r'(?<=[.!?])\s+', summary_raw)
    # Keep up to 3 sentences for the verdict block (more room than 2)
    summary_3     = " ".join(sentences[:3]) if sentences else "Analyse disponible dans le détail de la cible."
    divergence    = ""
    for sent in sentences:
        if "diverge" in sent.lower() or ("osint" in sent.lower() and "ml" in sent.lower()):
            divergence = sent
            break

    # ── Plan d'action ────────────────────────────────────────────────
    recs_raw = []
    llm_ap = llm.get("action_plan")
    if isinstance(llm_ap, list):
        for r in llm_ap:
            if isinstance(r, dict):
                recs_raw.append((r.get("action", ""), r.get("priority", "MEDIUM")))
            elif isinstance(r, str):
                recs_raw.append((r, "MEDIUM"))
    if not recs_raw and action_plan:
        for item in action_plan[:3]:
            idx  = item.get("index", 0)
            prio = "URGENT" if idx == 0 else "HIGH" if idx == 1 else "MEDIUM"
            recs_raw.append((item.get("text", ""), prio))

    seen, clean_recs = set(), []
    for txt, prio in recs_raw:
        key = txt.strip().lower()[:60]
        if key and key not in seen:
            seen.add(key)
            clean_recs.append((txt.strip(), prio.upper()))
    clean_recs = clean_recs[:3]

    if not clean_recs:
        fallbacks = {
            "CRITICAL": [("Bloquer la cible sur le pare-feu et le proxy","URGENT"),
                         ("Analyser les communications des 30 derniers jours","URGENT"),
                         ("Scanner les services internes exposés","HIGH")],
            "HIGH":     [("Décider du blocage sur le périmètre réseau","URGENT"),
                         ("Rechercher toute communication sur 30 jours","HIGH"),
                         ("Ajouter la cible à la liste de surveillance","MEDIUM")],
        }
        clean_recs = fallbacks.get(level, [
            ("Ajouter la cible à la liste de surveillance active","MEDIUM"),
            ("Réévaluer dans 7 jours si nouvelles détections","MEDIUM"),
        ])

    # ── Custom Flowables ─────────────────────────────────────────────

    class ColorRect(Flowable):
        """Rectangle plein coloré, utilisé pour le bandeau en-tête."""
        def __init__(self, w, h, fill_color, stroke_color=None):
            super().__init__()
            self.width  = w
            self.height = h
            self._fill  = fill_color
            self._stroke= stroke_color

        def draw(self):
            self.canv.setFillColor(self._fill)
            if self._stroke:
                self.canv.setStrokeColor(self._stroke)
                self.canv.rect(0, 0, self.width, self.height, fill=1, stroke=1)
            else:
                self.canv.rect(0, 0, self.width, self.height, fill=1, stroke=0)

    class Header(Flowable):
        """Bandeau en-tête bleu foncé avec titre gauche + référence droite."""
        def __init__(self, w, ref, date):
            super().__init__()
            self.width  = w
            self.height = 50
            self._ref   = ref
            self._date  = date

        def draw(self):
            c = self.canv
            c.setFillColor(NAVY)
            c.rect(0, 0, self.width, self.height, fill=1, stroke=0)
            # Titre gauche
            c.setFillColor(WHITE)
            c.setFont("Helvetica-Bold", 16)
            c.drawString(12, self.height - 22, "OSINT Platform")
            c.setFont("Helvetica", 10)
            c.setFillColor(colors.HexColor("#8ab4d4"))
            c.drawString(12, self.height - 37, "Rapport d\u2019\xe9valuation de menace")
            # Référence + date droite
            c.setFillColor(WHITE)
            c.setFont("Helvetica-Bold", 10)
            c.drawRightString(self.width - 12, self.height - 20, f"R\xe9f. {self._ref}")
            c.setFont("Helvetica", 9)
            c.setFillColor(colors.HexColor("#8ab4d4"))
            c.drawRightString(self.width - 12, self.height - 34, self._date)

    class TargetIdentity(Flowable):
        """Ligne identité : label + valeur monospace + badges."""
        def __init__(self, w, value, type_badge, country, isp):
            super().__init__()
            self.width   = w
            self.height  = 52
            self._value  = value
            self._badges = [type_badge, country, isp]

        def draw(self):
            c = self.canv
            # Séparateur bas
            c.setStrokeColor(BORDER)
            c.setLineWidth(0.5)
            c.line(0, 0, self.width, 0)
            # Label
            c.setFillColor(MGRAY)
            c.setFont("Helvetica", 9)
            c.drawString(0, self.height - 12, "Cible analys\xe9e")
            # Valeur monospace
            c.setFillColor(TEXT)
            c.setFont("Helvetica-Bold", 17)
            c.drawString(0, self.height - 30, self._value[:55])
            # Badges pilule
            x = 0
            badge_y = 6
            for badge in self._badges:
                if not badge or badge == "\u2014":
                    continue
                txt_w = len(badge) * 6 + 18
                c.setStrokeColor(colors.HexColor("#cccccc"))
                c.setFillColor(WHITE)
                c.setLineWidth(0.6)
                c.roundRect(x, badge_y, txt_w, 16, 6, fill=1, stroke=1)
                c.setFillColor(colors.HexColor("#444444"))
                c.setFont("Helvetica", 9)
                c.drawString(x + 9, badge_y + 4, badge)
                x += txt_w + 7

    class VerdictBlock(Flowable):
        """Pavé verdict gauche (couleur niveau) + résumé droite."""
        def __init__(self, w, level, lbl, score_str, summary, divergence=""):
            super().__init__()
            self.width     = w
            self.height    = 115  # room for 5 lines at 16pt leading + title
            self._level    = level
            self._lbl      = lbl
            self._score    = score_str
            self._summary  = summary
            self._diverg   = divergence
            self._fg       = LEVEL_FG.get(level, LEVEL_FG["UNKNOWN"])
            self._bg       = LEVEL_BG.get(level, LEVEL_BG["UNKNOWN"])
            self._bd       = LEVEL_BD.get(level, LEVEL_BD["UNKNOWN"])

        def draw(self):
            c = self.canv
            verdict_w = 130

            # Fond verdict gauche
            c.setFillColor(self._fg)
            c.roundRect(0, 0, verdict_w, self.height, 4, fill=1, stroke=0)

            # Texte verdict — centré verticalement dans le pavé
            mid = self.height / 2
            c.setFillColor(WHITE)
            c.setFont("Helvetica", 9)
            c.drawCentredString(verdict_w / 2, mid + 28, "Niveau final")
            c.setFont("Helvetica-Bold", 22)
            c.drawCentredString(verdict_w / 2, mid + 4, self._lbl)
            c.setFont("Helvetica", 11)
            c.drawCentredString(verdict_w / 2, mid - 16, f"Score {self._score} / 100")

            # Fond résumé droite
            rx = verdict_w + 3
            rw = self.width - rx
            c.setFillColor(self._bg)
            c.setStrokeColor(self._bd)
            c.setLineWidth(0.8)
            c.roundRect(rx, 0, rw, self.height, 4, fill=1, stroke=1)

            # Titre résumé
            c.setFillColor(self._fg)
            c.setFont("Helvetica-Bold", 10)
            c.drawString(rx + 14, self.height - 18, "R\xe9sum\xe9 ex\xe9cutif")

            # Texte résumé — 11pt, interligne 16pt
            font_size = 11
            line_h    = 16
            char_w    = 5.9  # approx pt per char at 11pt Helvetica
            max_chars = int((rw - 28) / char_w)

            lines = []
            words = self._summary.split()
            cur = ""
            for w in words:
                test = (cur + " " + w).strip()
                if len(test) <= max_chars:
                    cur = test
                else:
                    if cur:
                        lines.append(cur)
                    cur = w
            if cur:
                lines.append(cur)

            c.setFillColor(colors.HexColor("#374151"))
            c.setFont("Helvetica", font_size)
            y_txt = self.height - 36
            for ln in lines[:5]:
                c.drawString(rx + 14, y_txt, ln)
                y_txt -= line_h

            if self._diverg and y_txt > 10:
                c.setFont("Helvetica-Oblique", 9.5)
                c.setFillColor(colors.HexColor("#555555"))
                c.drawString(rx + 14, y_txt - 2, self._diverg[:85])

    class IndicatorCards(Flowable):
        """4 cartes indicateurs clés côte à côte."""
        def __init__(self, w, cards):
            super().__init__()
            self.width  = w
            self.height = 68
            self._cards = cards  # list of (label, value_str, sub, top_color)

        def draw(self):
            c   = self.canv
            n   = len(self._cards)
            gap = 6
            cw  = (self.width - gap * (n - 1)) / n

            for i, (label, val, sub, top_col) in enumerate(self._cards):
                x = i * (cw + gap)
                # Fond blanc + bordure
                c.setFillColor(WHITE)
                c.setStrokeColor(BORDER)
                c.setLineWidth(0.5)
                c.roundRect(x, 0, cw, self.height, 3, fill=1, stroke=1)
                # Filet coloré haut
                c.setFillColor(colors.HexColor(top_col))
                c.rect(x, self.height - 3, cw, 3, fill=1, stroke=0)
                # Label
                c.setFillColor(MGRAY)
                c.setFont("Helvetica", 9)
                c.drawString(x + 9, self.height - 17, label)
                # Valeur grande
                is_nd = (val == "N/D")
                c.setFillColor(MGRAY if is_nd else colors.HexColor(top_col) if top_col != "#9e9e9e" else TEXT)
                c.setFont("Helvetica-Bold", 22 if not is_nd else 17)
                c.drawString(x + 9, self.height - 40, val)
                # Sous-label
                c.setFillColor(MGRAY)
                c.setFont("Helvetica", 9)
                c.drawString(x + 9, self.height - 55, sub)

    class RiskMatrix(Flowable):
        """Matrice risque 3×5 avec case active marquée."""
        COLORS = [
            ["#f1c40f","#e67e22","#e74c3c","#e74c3c","#c0392b"],
            ["#2ecc71","#f1c40f","#e67e22","#e74c3c","#e74c3c"],
            ["#2ecc71","#2ecc71","#f1c40f","#e67e22","#e74c3c"],
        ]
        LABELS = [
            ["Moyen","Élevé","Élevé","Élevé","Critique"],
            ["Faible","Moyen","Élevé","Élevé","Élevé"],
            ["Faible","Faible","Moyen","Moyen","Élevé"],
        ]
        ACTIVE = {
            "CRITICAL":(0,4),"HIGH":(0,3),"MEDIUM":(1,2),"LOW":(2,1),"UNKNOWN":(1,2),
        }
        PROB_LBL = ["Probable","Possible","Peu probable"]

        def __init__(self, w, level):
            super().__init__()
            self.width  = w
            self.height = 120  # 22 header + 3×22 rows + 14 legend padding
            self._level = level
            self._ar, self._ac = self.ACTIVE.get(level, (1, 2))

        def draw(self):
            c     = self.canv
            row_h = 22
            lbl_w = 68
            col_w = (self.width - lbl_w) / 5
            top_y = self.height - 24  # Y of first data row top

            # Header "Gravité →"
            c.setFillColor(MGRAY)
            c.setFont("Helvetica", 9)
            c.drawString(lbl_w, self.height - 13, "Gravit\xe9 \u2192")

            # Rows
            for r in range(3):
                y = top_y - r * row_h
                # Prob label — vertically centred in row
                c.setFillColor(DGRAY)
                c.setFont("Helvetica", 9)
                c.drawString(0, y - row_h + 6, self.PROB_LBL[r])
                # Cells
                for col in range(5):
                    x = lbl_w + col * col_w
                    is_active = (r == self._ar and col == self._ac)
                    bg = colors.HexColor(self.COLORS[r][col])
                    c.setFillColor(bg)
                    c.setStrokeColor(WHITE)
                    c.setLineWidth(1)
                    c.rect(x, y - row_h + 1, col_w - 1, row_h - 1, fill=1, stroke=1)
                    if is_active:
                        c.setStrokeColor(colors.HexColor("#1a2e5a"))
                        c.setLineWidth(2.5)
                        c.rect(x, y - row_h + 1, col_w - 1, row_h - 1, fill=0, stroke=1)
                        c.setFillColor(WHITE)
                        c.setFont("Helvetica-Bold", 9)
                        c.drawCentredString(x + col_w / 2, y - row_h + 6, "\u25cf " + self.LABELS[r][col])
                    else:
                        c.setFillColor(WHITE)
                        c.setFont("Helvetica", 9)
                        c.drawCentredString(x + col_w / 2, y - row_h + 6, self.LABELS[r][col])

            # Légende sous la grille
            bottom_y = top_y - 3 * row_h - 5
            c.setFillColor(MGRAY)
            c.setFont("Helvetica", 8)
            c.drawString(lbl_w, bottom_y, "Gravit\xe9 faible")
            c.drawRightString(self.width, bottom_y, "Gravit\xe9 critique")

    class ActionTable(Flowable):
        """Tableau plan d'action : Priorité | Action | Délai."""
        def __init__(self, w, rows):
            super().__init__()
            self._rows   = rows   # list of (priority_key, action_text, delay_str)
            self.width   = w
            self.height  = 24 + len(rows) * 26 + 4

        def draw(self):
            c    = self.canv
            row_h = 26
            col_p = 88   # Priorité
            col_d = 70   # Délai
            col_a = self.width - col_p - col_d  # Action

            total_rows = len(self._rows)
            table_h    = 24 + total_rows * row_h

            # Bordure externe
            c.setStrokeColor(BORDER)
            c.setLineWidth(0.5)
            c.roundRect(0, 0, self.width, table_h, 3, fill=0, stroke=1)

            # En-tête
            c.setFillColor(LGRAY)
            c.roundRect(0, table_h - 24, self.width, 24, 3, fill=1, stroke=0)
            c.rect(0, table_h - 24, self.width, 12, fill=1, stroke=0)

            c.setFillColor(DGRAY)
            c.setFont("Helvetica-Bold", 9)
            c.drawString(12, table_h - 15, "Priorit\xe9")
            c.drawString(col_p + 12, table_h - 15, "Action")
            c.drawRightString(self.width - 12, table_h - 15, "D\xe9lai")

            # Lignes
            for i, (prio_key, action_txt, delay) in enumerate(self._rows):
                y      = table_h - 24 - (i + 1) * row_h
                row_bg = WHITE if i % 2 == 0 else colors.HexColor("#f9fafb")
                c.setFillColor(row_bg)
                c.rect(0, y, self.width, row_h, fill=1, stroke=0)
                # Séparateur
                c.setStrokeColor(colors.HexColor("#e8e8e8"))
                c.setLineWidth(0.3)
                c.line(0, y, self.width, y)

                # Badge priorité
                pk = prio_key.upper()
                pcol = PRIO_COL.get(pk, colors.HexColor("#777"))
                plbl = PRIO_LABEL.get(pk, prio_key)
                bw = len(plbl) * 5.8 + 16
                c.setFillColor(pcol)
                c.roundRect(12, y + 7, bw, 14, 3, fill=1, stroke=0)
                c.setFillColor(WHITE)
                c.setFont("Helvetica-Bold", 8.5)
                c.drawString(12 + 8, y + 11, plbl)

                # Action
                c.setFillColor(TEXT)
                c.setFont("Helvetica", 10)
                c.drawString(col_p + 12, y + 9, action_txt[:72])

                # Délai
                c.setFillColor(DGRAY)
                c.setFont("Helvetica", 10)
                c.drawRightString(self.width - 12, y + 9, delay)

    class Footer(Flowable):
        """Pied de page : filet + méthodologie gauche + Confidentiel droite."""
        def __init__(self, w):
            super().__init__()
            self.width  = w
            self.height = 20

        def draw(self):
            c = self.canv
            c.setStrokeColor(BORDER)
            c.setLineWidth(0.5)
            c.line(0, self.height - 1, self.width, self.height - 1)
            c.setFillColor(MGRAY)
            c.setFont("Helvetica", 7.5)
            c.drawString(0, 5, "Méthodologie : modèle ML + OSINT (VirusTotal, AbuseIPDB, OTX, Shodan)")
            c.setFont("Helvetica-Bold", 7.5)
            c.drawRightString(self.width, 5, "Confidentiel")

    # ── Section title helper ──────────────────────────────────────────

    class SectionTitle(Flowable):
        def __init__(self, w, text):
            super().__init__()
            self.width  = w
            self.height = 18
            self._text  = text

        def draw(self):
            c = self.canv
            c.setFillColor(BLUE_ACC)
            c.setFont("Helvetica-Bold", 11)
            c.drawString(0, 4, self._text)

    # ── Indicateur card data ──────────────────────────────────────────

    def _card_top_color(val, lo, hi):
        if val is None: return "#9e9e9e"
        if val >= hi:   return "#c62828"
        if val >= lo:   return "#e65100"
        return "#2e7d32"

    def _card(label, val, sub, lo, hi):
        if val is None:
            return (label, "N/D", "non disponible", "#9e9e9e")
        disp = str(int(val)) if isinstance(val, float) and val == int(val) else str(val)
        return (label, disp, sub, _card_top_color(val, lo, hi))

    cards = [
        _card("VirusTotal",     vt_val,  "moteurs positifs",  1,  5),
        _card("AbuseIPDB",      ab_val,  "score de confiance",25, 75),
        _card("AlienVault OTX", otx_val, "pulses liés",       1,  5),
        _card("Shodan",         shd_val, "ports ouverts",     3,  8),
    ]

    # ── Limites ───────────────────────────────────────────────────────
    lims = []
    if shd_val is None:
        lims.append("Ports ouverts indisponibles")
    vt_data = next((s.get("data") or {} for s in osint if s.get("source") == "virustotal"), {})
    if vt_data.get("max_cvss") is None and vt_data.get("kev_count") is None:
        lims.append("vulnérabilités CVE/KEV indisponibles")
    domain_age = _osint_val("virustotal", "domain_age_days") or _osint_val("whois", "domain_age_days")
    if domain_age is None and t_type in ("DOMAIN", "URL"):
        lims.append("âge du domaine non renseigné")
    if lims:
        limits_text = (f"{', '.join(lims).capitalize()} : "
                       "la nature exacte de la menace ne peut pas être confirmée avec certitude.")
    else:
        limits_text = "Tous les indicateurs clés étaient disponibles lors de cette analyse."

    # ── Limites flowable ──────────────────────────────────────────────

    class LimitsBlock(Flowable):
        def __init__(self, w, text):
            super().__init__()
            self.width  = w
            self.height = 120  # matches RiskMatrix height

        def draw(self):
            c = self.canv
            c.setFillColor(WHITE)
            c.setStrokeColor(BORDER)
            c.setLineWidth(0.5)
            c.roundRect(0, 0, self.width, self.height, 3, fill=1, stroke=1)
            c.setFillColor(DGRAY)
            c.setFont("Helvetica", 9.5)
            max_chars = int(self.width / 5.2)
            words = limits_text.split()
            lines_l, cur = [], ""
            for w in words:
                test = (cur + " " + w).strip()
                if len(test) <= max_chars:
                    cur = test
                else:
                    if cur: lines_l.append(cur)
                    cur = w
            if cur: lines_l.append(cur)
            y0 = self.height - 15
            for ln in lines_l[:4]:
                c.drawString(9, y0, ln)
                y0 -= 13

    # ── Assemblage du document ────────────────────────────────────────

    buf = _io.BytesIO()

    def _draw_page(canvas, doc):
        pass  # pas de fond, tout est dans les flowables

    frame = Frame(ML, MB, CONTENT_W, H - MT - MB,
                  leftPadding=0, rightPadding=0,
                  topPadding=0, bottomPadding=0)
    pt = PageTemplate(id="main", frames=[frame], onPage=_draw_page)
    doc = BaseDocTemplate(
        buf, pagesize=A4,
        leftMargin=ML, rightMargin=MR,
        topMargin=MT, bottomMargin=MB,
        title=f"Rapport OSINT – {t_value}",
    )
    doc.addPageTemplates([pt])

    GAP  = lambda n=4: Spacer(1, n)

    # Plan d'action rows
    action_rows_data = []
    for txt, prio in clean_recs:
        pk    = prio.upper()
        delay = PRIO_DELAY.get(pk, "7 jours")
        action_rows_data.append((pk, txt, delay))

    # Matrice + Limites : 2 colonnes via Table ReportLab
    matrix_w  = CONTENT_W * 0.55
    limits_w  = CONTENT_W * 0.42
    mat_flow  = RiskMatrix(matrix_w, level)
    lim_flow  = LimitsBlock(limits_w, limits_text)

    two_col = Table(
        [[mat_flow, lim_flow]],
        colWidths=[matrix_w, CONTENT_W - matrix_w],
        rowHeights=[mat_flow.height],  # drive height from matrix (tallest)
    )
    two_col.setStyle(TableStyle([
        ("VALIGN",       (0,0), (-1,-1), "TOP"),
        ("LEFTPADDING",  (0,0), (-1,-1), 0),
        ("RIGHTPADDING", (0,0), (-1,-1), 0),
        ("TOPPADDING",   (0,0), (-1,-1), 0),
        ("BOTTOMPADDING",(0,0), (-1,-1), 0),
    ]))

    story = [
        Header(CONTENT_W, ref_str, date_str),
        GAP(8),
        TargetIdentity(CONTENT_W, t_value, type_fr, country_val, isp_val),
        GAP(8),
        VerdictBlock(CONTENT_W, level, lbl_fr, score_str, summary_3, divergence),
        GAP(8),
        SectionTitle(CONTENT_W, "Indicateurs cl\xe9s"),
        GAP(4),
        IndicatorCards(CONTENT_W, cards),
        GAP(8),
        two_col,
        GAP(8),
        SectionTitle(CONTENT_W, "Plan d\u2019action"),
        GAP(4),
        ActionTable(CONTENT_W, action_rows_data),
    ]

    doc.build(story)
    return buf.getvalue()
