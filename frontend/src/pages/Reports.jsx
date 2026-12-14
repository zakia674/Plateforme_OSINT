import { useState, useEffect, useCallback } from 'react';
import {
  getReportsList, getReportConfig, updateReportConfig,
  exportIndividualReport, exportMonitoringReport,
  getMonitoringReportPreview,
} from '../api/apiClient';

const RISK_COLOR = {
  CRITICAL: '#dc2626', HIGH: '#ea580c', MEDIUM: '#ca8a04',
  LOW: '#16a34a', UNKNOWN: '#6b7280',
};

function RiskBadge({ level }) {
  const l = (level || 'UNKNOWN').toUpperCase();
  const color = RISK_COLOR[l] || RISK_COLOR.UNKNOWN;
  return (
    <span className="px-2 py-0.5 rounded text-[10px] font-bold uppercase"
      style={{ backgroundColor: color + '20', color, border: `1px solid ${color}40` }}>
      {l}
    </span>
  );
}

function downloadBlob(blob, filename) {
  const url = URL.createObjectURL(blob);
  const a   = document.createElement('a');
  a.href    = url;
  a.download = filename;
  a.click();
  URL.revokeObjectURL(url);
}

// ---------------------------------------------------------------------------
// Mini sparkline SVG pour la timeline d'une cible
// ---------------------------------------------------------------------------
function Sparkline({ points, width = 120, height = 32 }) {
  if (!points || points.length < 2) return null;
  const scores = points.map(p => p.score);
  const min = Math.min(...scores);
  const max = Math.max(...scores);
  const range = max - min || 1;
  const step  = width / (points.length - 1);

  const pts = points.map((p, i) => {
    const x = i * step;
    const y = height - ((p.score - min) / range) * (height - 4) - 2;
    return `${x.toFixed(1)},${y.toFixed(1)}`;
  }).join(' ');

  const lastLevel = (points[points.length - 1]?.level || 'UNKNOWN').toUpperCase();
  const color = RISK_COLOR[lastLevel] || RISK_COLOR.UNKNOWN;

  return (
    <svg width={width} height={height} style={{ display: 'block' }}>
      <polyline points={pts} fill="none" stroke={color} strokeWidth="1.5" strokeLinejoin="round" />
      {points.map((p, i) => {
        const x = i * step;
        const y = height - ((p.score - min) / range) * (height - 4) - 2;
        const c = RISK_COLOR[(p.level || 'UNKNOWN').toUpperCase()] || RISK_COLOR.UNKNOWN;
        return <circle key={i} cx={x.toFixed(1)} cy={y.toFixed(1)} r="2" fill={c} />;
      })}
    </svg>
  );
}

// ---------------------------------------------------------------------------
// Rapport individuel — liste groupée par cible
// ---------------------------------------------------------------------------
function IndividualReportSection() {
  const [groups, setGroups]     = useState([]);
  const [selected, setSelected] = useState(null); // { investigation_id, target_value, target_type, risk_score, risk_level, created_at }
  const [loading, setLoading]   = useState(false);
  const [error, setError]       = useState(null);
  const [filter, setFilter]     = useState('');
  const [expanded, setExpanded] = useState(null); // target_value en cours d'expansion

  useEffect(() => {
    getReportsList().then(d => {
      const invs = d.individual_reports || [];
      // Grouper par target_value, trier par date décroissante dans chaque groupe
      const map = new Map();
      invs.forEach(inv => {
        if (!map.has(inv.target_value)) map.set(inv.target_value, []);
        map.get(inv.target_value).push(inv);
      });
      const g = Array.from(map.entries()).map(([tv, list]) => {
        const sorted = list.sort((a, b) => (b.created_at || '').localeCompare(a.created_at || ''));
        return { target_value: tv, target_type: sorted[0].target_type, latest: sorted[0], all: sorted };
      });
      // Trier les groupes par date de la dernière analyse décroissante
      g.sort((a, b) => (b.latest.created_at || '').localeCompare(a.latest.created_at || ''));
      setGroups(g);
    }).catch(() => setGroups([]));
  }, []);

  const filtered = groups.filter(g =>
    !filter ||
    g.target_value.toLowerCase().includes(filter.toLowerCase()) ||
    g.target_type.toLowerCase().includes(filter.toLowerCase())
  );

  const handleExport = async () => {
    if (!selected) return;
    setLoading(true);
    setError(null);
    try {
      const blob = await exportIndividualReport(selected.investigation_id);
      const name = `rapport_${selected.target_type}_${selected.target_value.slice(0, 30).replace(/[/:]/g, '_')}.pdf`;
      downloadBlob(blob, name);
    } catch (e) {
      setError(e.message || 'Erreur lors de la génération du rapport.');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="card p-5 space-y-4">
      <div>
        <p className="text-xs font-bold uppercase tracking-widest mb-1" style={{ color: 'var(--text-secondary)' }}>
          Rapport individuel
        </p>
        <p className="text-xs" style={{ color: 'var(--text-muted)' }}>
          {groups.length} cibles distinctes ({groups.reduce((s, g) => s + g.all.length, 0)} analyses). Sélectionnez une analyse et exportez son rapport.
        </p>
      </div>

      <input
        className="input w-full text-sm"
        placeholder="Filtrer par cible ou type..."
        value={filter}
        onChange={e => setFilter(e.target.value)}
      />

      <div style={{ maxHeight: 360, overflowY: 'auto', border: '1px solid var(--border)', borderRadius: 6 }}>
        {filtered.length === 0 ? (
          <p className="text-xs p-4" style={{ color: 'var(--text-muted)' }}>Aucune investigation disponible.</p>
        ) : filtered.map(g => (
          <div key={g.target_value}>
            {/* Ligne principale du groupe */}
            <div
              className="flex items-center justify-between px-3 py-2 cursor-pointer t-hover"
              style={{
                borderBottom: '1px solid var(--border)',
                backgroundColor: selected?.investigation_id === g.latest.investigation_id ? 'var(--accent-light)' : 'transparent',
              }}
              onClick={() => setSelected(g.latest)}
            >
              <div className="flex items-center gap-2 min-w-0">
                <span className="text-[9px] font-mono px-1.5 py-0.5 rounded uppercase flex-shrink-0"
                  style={{ backgroundColor: 'var(--bg-base)', border: '1px solid var(--border)', color: 'var(--text-muted)' }}>
                  {g.target_type}
                </span>
                <span className="text-xs font-mono truncate" style={{ color: 'var(--text-primary)' }}>
                  {g.target_value}
                </span>
              </div>
              <div className="flex items-center gap-2 flex-shrink-0">
                <RiskBadge level={g.latest.risk_level} />
                {g.all.length > 1 && (
                  <button
                    onClick={(e) => { e.stopPropagation(); setExpanded(expanded === g.target_value ? null : g.target_value); }}
                    className="text-[9px] px-1.5 py-0.5 rounded transition-colors hover:bg-gray-100"
                    style={{ backgroundColor: 'var(--bg-base)', color: 'var(--text-muted)', border: '1px solid var(--border)' }}
                    title="Voir les analyses précédentes"
                  >
                    ×{g.all.length} {expanded === g.target_value ? '▲' : '▼'}
                  </button>
                )}
                <span className="text-[10px]" style={{ color: 'var(--text-muted)' }}>
                  {(g.latest.created_at || '').slice(0, 10)}
                </span>
                {selected?.investigation_id === g.latest.investigation_id && (
                  <span className="text-[9px] text-green-500">✓</span>
                )}
              </div>
            </div>

            {/* Analyses dépliées */}
            {expanded === g.target_value && g.all.map(inv => (
              <div
                key={inv.investigation_id}
                onClick={() => setSelected(inv)}
                className="flex items-center justify-between px-6 py-1.5 cursor-pointer"
                style={{
                  borderBottom: '1px solid var(--border)',
                  backgroundColor: selected?.investigation_id === inv.investigation_id
                    ? 'var(--accent-light)' : 'var(--bg-base)',
                }}
              >
                <span className="text-[10px] font-mono" style={{ color: 'var(--text-muted)' }}>
                  {(inv.created_at || '').slice(0, 16).replace('T', ' ')}
                </span>
                <div className="flex items-center gap-2">
                  <span className="text-[10px]" style={{ color: 'var(--text-secondary)' }}>
                    {inv.risk_score?.toFixed(1) ?? '—'}/100
                  </span>
                  <RiskBadge level={inv.risk_level} />
                  {selected?.investigation_id === inv.investigation_id && (
                    <span className="text-[9px] text-green-500">✓ sélectionné</span>
                  )}
                </div>
              </div>
            ))}
          </div>
        ))}
      </div>

      {selected && (
        <div className="rounded-lg px-4 py-3 text-sm space-y-0.5"
          style={{ backgroundColor: 'var(--bg-base)', border: '1px solid var(--border)' }}>
          <p><span style={{ color: 'var(--text-muted)' }}>Cible : </span>
            <span className="font-mono">{selected.target_value}</span></p>
          <p><span style={{ color: 'var(--text-muted)' }}>Type : </span>{selected.target_type}</p>
          <p><span style={{ color: 'var(--text-muted)' }}>Score : </span>
            <b style={{ color: RISK_COLOR[selected.risk_level] || RISK_COLOR.UNKNOWN }}>
              {selected.risk_score?.toFixed(1) ?? '—'}/100
            </b></p>
          <p><span style={{ color: 'var(--text-muted)' }}>Analysé le : </span>
            {(selected.created_at || '').slice(0, 16).replace('T', ' ')}</p>
        </div>
      )}

      {error && (
        <p className="text-xs px-3 py-2 rounded"
          style={{ backgroundColor: '#fef2f2', color: '#dc2626', border: '1px solid #fecaca' }}>
          {error}
        </p>
      )}

      <button
        onClick={handleExport}
        disabled={!selected || loading}
        className="btn-primary text-sm px-4 py-2 disabled:opacity-40"
      >
        {loading ? 'Génération...' : '⬇ Exporter le rapport (PDF)'}
      </button>
    </div>
  );
}

// ---------------------------------------------------------------------------
// Rapport monitoring — aperçu complet
// ---------------------------------------------------------------------------
function MonitoringReportSection() {
  const [config, setConfig]       = useState(null);
  const [preview, setPreview]     = useState(null);
  const [saving, setSaving]       = useState(false);
  const [exporting, setExporting] = useState(false);
  const [error, setError]         = useState(null);
  const [saved, setSaved]         = useState(false);

  const [form, setForm] = useState({
    report_enabled:       false,
    report_frequency:     'weekly',
    report_slack_enabled: false,
  });

  const load = useCallback(async () => {
    try {
      const [cfg, prev] = await Promise.all([getReportConfig(), getMonitoringReportPreview()]);
      setConfig(cfg);
      setPreview(prev);
      setForm({
        report_enabled:       cfg.report_enabled,
        report_frequency:     cfg.report_frequency || 'weekly',
        report_slack_enabled: cfg.report_slack_enabled,
      });
    } catch { setConfig(null); }
  }, []);

  useEffect(() => { load(); }, [load]);

  const handleSave = async () => {
    setSaving(true); setError(null); setSaved(false);
    try { await updateReportConfig(form); setSaved(true); await load(); }
    catch (e) { setError(e.message || 'Erreur lors de la sauvegarde.'); }
    finally { setSaving(false); }
  };

  const handleExport = async () => {
    setExporting(true); setError(null);
    try {
      const blob = await exportMonitoringReport();
      downloadBlob(blob, `rapport_monitoring_${new Date().toISOString().slice(0, 10)}.pdf`);
    } catch (e) {
      setError(e.message || 'Erreur lors de la génération du rapport monitoring.');
    } finally { setExporting(false); }
  };

  const data      = preview?.data;
  const overview  = data?.overview;
  const period    = data?.period;

  return (
    <div className="card p-5 space-y-5">
      <div>
        <p className="text-xs font-bold uppercase tracking-widest mb-1" style={{ color: 'var(--text-secondary)' }}>
          Rapport monitoring périodique
        </p>
        <p className="text-xs" style={{ color: 'var(--text-muted)' }}>
          IP / Domain / URL uniquement. Lecture seule — aucune nouvelle analyse.
          Seules les cibles ajoutées à la surveillance active (page Monitoring) sont incluses.
        </p>
      </div>

      {!preview?.available && (
        <p className="text-xs px-3 py-2 rounded"
          style={{ backgroundColor: '#f9fafb', color: '#6b7280', border: '1px solid var(--border)' }}>
          Aucune cible IP/Domain/URL active dans le monitoring.
        </p>
      )}

      {preview?.available && overview && (
        <div className="rounded-lg px-4 py-3 space-y-2"
          style={{ backgroundColor: 'var(--bg-base)', border: '1px solid var(--border)' }}>
          <p className="text-xs font-semibold" style={{ color: 'var(--text-secondary)' }}>
            Période couverte
          </p>
          <p className="text-xs" style={{ color: 'var(--text-muted)' }}>
            {period?.is_first
              ? 'Premier rapport — toutes les données disponibles'
              : `${(period?.start || '').slice(0, 16).replace('T', ' ')} UTC → ${(period?.end || '').slice(0, 16).replace('T', ' ')} UTC`}
          </p>
          <div className="flex flex-wrap gap-4 pt-1">
            <span className="text-xs">
              <b style={{ color: 'var(--text-primary)' }}>{overview.total_monitored}</b>
              <span style={{ color: 'var(--text-muted)' }}> cibles</span>
            </span>
            {Object.entries(overview.by_type || {}).filter(([, v]) => v > 0).map(([k, v]) => (
              <span key={k} className="text-xs" style={{ color: 'var(--text-muted)' }}>
                {k.toUpperCase()}: <b style={{ color: 'var(--text-primary)' }}>{v}</b>
              </span>
            ))}
            {Object.entries(overview.by_level || {}).filter(([, v]) => v > 0).map(([l, v]) => (
              <span key={l} className="text-xs font-semibold" style={{ color: RISK_COLOR[l] || '#6b7280' }}>
                {l}: {v}
              </span>
            ))}
          </div>
          <p className="text-[10px] italic mt-1" style={{ color: 'var(--text-muted)' }}>
            Le rapport PDF détaille : escalades, alertes, timeline par cible, résumé exécutif.
          </p>
        </div>
      )}

      {/* ── Export ── */}
      <button
        onClick={handleExport}
        disabled={exporting || !preview?.available}
        className="btn-secondary text-sm px-4 py-2 disabled:opacity-40"
      >
        {exporting ? 'Génération PDF + Ollama...' : '⬇ Exporter maintenant (PDF)'}
      </button>
      {exporting && (
        <p className="text-[10px]" style={{ color: 'var(--text-muted)' }}>
          Synthèse LLM en cours (Ollama ~60-90s)…
        </p>
      )}

      {/* ── Configuration rapport automatique ── */}
      <div style={{ borderTop: '1px solid var(--border)', paddingTop: 16 }}>
        <p className="text-xs font-bold uppercase tracking-widest mb-3" style={{ color: 'var(--text-secondary)' }}>
          Configuration rapport automatique
        </p>

        {config && (
          <p className="text-xs mb-3" style={{ color: 'var(--text-muted)' }}>
            Dernier rapport envoyé :{' '}
            {config.last_report_date
              ? config.last_report_date.slice(0, 16).replace('T', ' ') + ' UTC'
              : 'Jamais'}
          </p>
        )}

        <div className="space-y-3">
          <label className="flex items-center gap-2 cursor-pointer">
            <input type="checkbox" checked={form.report_enabled}
              onChange={e => setForm(f => ({ ...f, report_enabled: e.target.checked }))} />
            <span className="text-sm" style={{ color: 'var(--text-secondary)' }}>Activer le rapport périodique</span>
          </label>

          <div className="flex items-center gap-3">
            <span className="text-sm" style={{ color: 'var(--text-secondary)' }}>Fréquence :</span>
            <select
              className="input text-sm px-2 py-1"
              value={form.report_frequency}
              onChange={e => setForm(f => ({ ...f, report_frequency: e.target.value }))}
              disabled={!form.report_enabled}
            >
              <option value="daily">Quotidien</option>
              <option value="weekly">Hebdomadaire</option>
              <option value="monthly">Mensuel</option>
            </select>
          </div>

          <label className="flex items-center gap-2 cursor-pointer">
            <input type="checkbox" checked={form.report_slack_enabled}
              disabled={!form.report_enabled || !(config?.slack_configured)}
              onChange={e => setForm(f => ({ ...f, report_slack_enabled: e.target.checked }))} />
            <span className="text-sm" style={{ color: 'var(--text-secondary)' }}>
              Envoyer sur Slack
              {!config?.slack_configured && (
                <span className="ml-2 text-[10px]" style={{ color: '#92400e' }}>
                  (Slack non configuré — voir Paramètres)
                </span>
              )}
            </span>
          </label>
        </div>

        {error && (
          <p className="text-xs mt-3 px-3 py-2 rounded"
            style={{ backgroundColor: '#fef2f2', color: '#dc2626', border: '1px solid #fecaca' }}>
            {error}
          </p>
        )}
        {saved && (
          <p className="text-xs mt-3 px-3 py-2 rounded"
            style={{ backgroundColor: '#f0fdf4', color: '#15803d', border: '1px solid #bbf7d0' }}>
            Configuration sauvegardée.
          </p>
        )}

        <button onClick={handleSave} disabled={saving}
          className="btn-primary text-sm px-4 py-2 mt-3 disabled:opacity-40">
          {saving ? 'Sauvegarde...' : 'Sauvegarder'}
        </button>
      </div>
    </div>
  );
}

// ---------------------------------------------------------------------------
// Page principale
// ---------------------------------------------------------------------------
export default function Reports() {
  return (
    <div className="flex flex-col h-full">
      <div className="page-header">
        <h1 className="text-sm font-semibold" style={{ color: 'var(--text-primary)' }}>Rapports</h1>
        <p className="text-[10px]" style={{ color: 'var(--text-muted)' }}>
          Export individuel et rapport périodique de monitoring
        </p>
      </div>

      <div className="flex-1 overflow-auto p-4">
        <div className="grid grid-cols-1 gap-4 max-w-5xl mx-auto"
          style={{ gridTemplateColumns: 'repeat(auto-fit, minmax(400px, 1fr))' }}>
          <IndividualReportSection />
          <MonitoringReportSection />
        </div>
      </div>
    </div>
  );
}
