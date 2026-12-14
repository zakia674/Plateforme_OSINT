import { useState, useEffect, useCallback, useMemo } from 'react';
import { useNavigate } from 'react-router-dom';
import { getInvestigations, getAlerts } from '../api/apiClient';
import { formatDate } from '../utils/dashboardUtils';
import { useLang } from '../i18n/LanguageContext';
import SeverityBadge from '../components/ui/SeverityBadge';
import RiskScore from '../components/ui/RiskScore';
import RiskBadge from '../components/ui/RiskBadge';
import LoadingSpinner from '../components/ui/LoadingSpinner';
import ErrorState from '../components/ui/ErrorState';
import {
  BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer, Cell,
  PieChart, Pie, Legend, LineChart, Line, CartesianGrid, Area, AreaChart,
} from 'recharts';

const USE_MOCK = false;

function riskLevel(score) {
  if (score >= 75) return 'CRITICAL';
  if (score >= 50) return 'HIGH';
  if (score >= 25) return 'MEDIUM';
  return 'LOW';
}

// ── KPI Card ──────────────────────────────────────────────────────────────────
function KpiCard({ label, value, color, sub }) {
  return (
    <div className="card px-4 py-3">
      <p className="text-[10px] uppercase tracking-widest mb-1" style={{ color: 'var(--text-muted)' }}>{label}</p>
      <p className="text-2xl font-bold font-mono tabular-nums" style={{ color: color || 'var(--text-primary)' }}>{value}</p>
      {sub && <p className="text-[10px] mt-0.5" style={{ color: 'var(--text-disabled)' }}>{sub}</p>}
    </div>
  );
}

// ── Tooltip personnalisé pour les barres ──────────────────────────────────────
function BarTooltip({ active, payload, label }) {
  if (!active || !payload?.length) return null;
  return (
    <div style={{ background: 'var(--bg-surface)', border: '1px solid var(--border)', borderRadius: 6, padding: '6px 10px', fontSize: 11 }}>
      <p style={{ color: 'var(--text-muted)' }}>{label}</p>
      <p style={{ color: '#ea580c', fontWeight: 600 }}>{payload[0].value} alerte{payload[0].value > 1 ? 's' : ''}</p>
    </div>
  );
}

// ── Tooltip personnalisé pour le pie ──────────────────────────────────────────
function PieTooltip({ active, payload }) {
  if (!active || !payload?.length) return null;
  return (
    <div style={{ background: 'var(--bg-surface)', border: '1px solid var(--border)', borderRadius: 6, padding: '6px 10px', fontSize: 11 }}>
      <p style={{ color: payload[0].payload.color, fontWeight: 600 }}>
        {payload[0].name} : {payload[0].value}
      </p>
    </div>
  );
}

// ── Sources OSINT status ──────────────────────────────────────────────────────
const OSINT_SOURCES = [
  'VirusTotal','Shodan','AbuseIPDB','AlienVault OTX',
  'NVD','CISA KEV','WHOIS','URLhaus',
];

// ── Graphe alertes par sévérité (fenêtre dynamique) ─────────────────────────
const SEV_CFG = {
  critical: { label: 'CRITICAL', color: '#dc2626' },
  high:     { label: 'HIGH',     color: '#ea580c' },
  medium:   { label: 'MEDIUM',   color: '#ca8a04' },
  low:      { label: 'LOW',      color: '#16a34a' },
};

// Calcule la fenêtre optimale : si des alertes existent hors des 7 derniers jours,
// étend la fenêtre pour les inclure (max 30 jours).
function computeWindow(alerts) {
  if (!alerts.length) return 7;
  const now = new Date();
  const oldest = alerts.reduce((min, a) => {
    const d = new Date(a.created_at);
    return d < min ? d : min;
  }, now);
  const diffDays = Math.ceil((now - oldest) / (1000 * 60 * 60 * 24)) + 1;
  return Math.min(Math.max(diffDays, 7), 30);
}

function AlertsChart({ alerts, onNavigate }) {
  const windowDays = useMemo(() => computeWindow(alerts), [alerts]);

  const data = useMemo(() => {
    return Array.from({ length: windowDays }, (_, i) => {
      const d = new Date(); d.setDate(d.getDate() - (windowDays - 1 - i));
      const key = d.toISOString().slice(0, 10);
      const day = alerts.filter((a) => a.created_at?.slice(0, 10) === key);
      return {
        label: `${d.getDate()}/${d.getMonth() + 1}`,
        critical: day.filter((a) => a.severity === 'critical').length,
        high:     day.filter((a) => a.severity === 'high').length,
        medium:   day.filter((a) => a.severity === 'medium').length,
        low:      day.filter((a) => a.severity === 'low').length,
        total:    day.length,
      };
    });
  }, [alerts, windowDays]);

  const totals = useMemo(() => ({
    critical: alerts.filter((a) => a.severity === 'critical').length,
    high:     alerts.filter((a) => a.severity === 'high').length,
    medium:   alerts.filter((a) => a.severity === 'medium').length,
    low:      alerts.filter((a) => a.severity === 'low').length,
  }), [alerts]);

  const isEmpty = alerts.length === 0;

  const CustomTooltip = ({ active, payload, label }) => {
    if (!active || !payload?.length) return null;
    const total = payload.reduce((s, p) => s + (p.value || 0), 0);
    return (
      <div style={{
        background: 'var(--bg-surface)', border: '1px solid var(--border)',
        borderRadius: 8, padding: '8px 12px', fontSize: 11, minWidth: 120,
        boxShadow: '0 4px 12px rgba(0,0,0,0.1)',
      }}>
        <p className="font-semibold mb-1" style={{ color: 'var(--text-secondary)' }}>{label}</p>
        {payload.filter(p => p.value > 0).map((p) => (
          <div key={p.dataKey} className="flex items-center justify-between gap-3">
            <span style={{ color: p.fill }}>{SEV_CFG[p.dataKey]?.label}</span>
            <span className="font-bold" style={{ color: p.fill }}>{p.value}</span>
          </div>
        ))}
        {total > 0 && <div className="mt-1 pt-1 flex justify-between font-bold" style={{ borderTop: '1px solid var(--border)', color: 'var(--text-primary)' }}>
          <span>Total</span><span>{total}</span>
        </div>}
      </div>
    );
  };

  return (
    <div className="card flex flex-col">
      <div className="px-4 py-2.5 flex items-center justify-between" style={{ borderBottom: '1px solid var(--border)' }}>
        <p className="text-[11px] font-medium" style={{ color: 'var(--text-secondary)' }}>Alertes — {windowDays} jours</p>
        <button onClick={onNavigate} className="text-[10px]" style={{ color: 'var(--accent)' }}>Voir tout →</button>
      </div>

      {/* Compteurs par sévérité */}
      <div className="grid grid-cols-4 gap-0" style={{ borderBottom: '1px solid var(--border)' }}>
        {Object.entries(SEV_CFG).map(([key, { label, color }]) => (
          <div key={key} className="flex flex-col items-center py-2.5 px-2" style={{ borderRight: '1px solid var(--border)' }}>
            <span className="text-xs font-bold" style={{ color }}>{totals[key] || 0}</span>
            <span className="text-[9px] font-semibold uppercase tracking-wide mt-0.5" style={{ color }}>{label}</span>
          </div>
        ))}
      </div>

      {/* Graphe area stacked */}
      <div className="flex-1 px-2 pt-3 pb-1">
        {isEmpty ? (
          <div className="flex items-center justify-center h-24">
            <p className="text-xs" style={{ color: 'var(--text-disabled)' }}>Aucune alerte sur 7 jours</p>
          </div>
        ) : (
          <ResponsiveContainer width="100%" height={110}>
            <AreaChart data={data} margin={{ top: 2, right: 4, bottom: 0, left: -20 }}>
              <defs>
                {Object.entries(SEV_CFG).map(([key, { color }]) => (
                  <linearGradient key={key} id={`grad_${key}`} x1="0" y1="0" x2="0" y2="1">
                    <stop offset="5%"  stopColor={color} stopOpacity={0.3} />
                    <stop offset="95%" stopColor={color} stopOpacity={0.02} />
                  </linearGradient>
                ))}
              </defs>
              <CartesianGrid strokeDasharray="3 3" stroke="var(--border)" vertical={false} />
              <XAxis dataKey="label" tick={{ fontSize: 9, fill: 'var(--text-disabled)' }} axisLine={false} tickLine={false} />
              <YAxis allowDecimals={false} tick={{ fontSize: 9, fill: 'var(--text-disabled)' }} axisLine={false} tickLine={false} />
              <Tooltip content={<CustomTooltip />} />
              {Object.entries(SEV_CFG).map(([key, { color }]) => (
                <Area key={key} type="monotone" dataKey={key}
                  stroke={color} strokeWidth={1.5}
                  fill={`url(#grad_${key})`}
                  stackId="1"
                  dot={false} activeDot={{ r: 3, fill: color }}
                />
              ))}
            </AreaChart>
          </ResponsiveContainer>
        )}
      </div>
    </div>
  );
}

// ── Graphe score moyen par type de cible ────────────────────────────────────
function AvgScoreChart({ investigations }) {
  const data = useMemo(() => {
    const map = {};
    investigations.forEach((inv) => {
      if (!map[inv.target_type]) map[inv.target_type] = { sum: 0, count: 0 };
      map[inv.target_type].sum   += inv.risk_score || 0;
      map[inv.target_type].count += 1;
    });
    const colors = { ip: '#1d4ed8', domain: '#7c3aed', url: '#0891b2', email: '#d97706', username: '#6b7280', hash: '#9333ea' };
    return Object.entries(map)
      .map(([type, { sum, count }]) => ({
        type: type.toUpperCase(),
        avg: parseFloat((sum / count).toFixed(1)),
        color: colors[type] || '#9ca3af',
      }))
      .sort((a, b) => b.avg - a.avg);
  }, [investigations]);

  const ScoreTooltip = ({ active, payload }) => {
    if (!active || !payload?.length) return null;
    return (
      <div style={{ background: 'var(--bg-surface)', border: '1px solid var(--border)', borderRadius: 6, padding: '6px 10px', fontSize: 11 }}>
        <p style={{ color: payload[0].payload.color, fontWeight: 600 }}>
          {payload[0].payload.type} : {payload[0].value}/100
        </p>
      </div>
    );
  };

  return (
    <div className="card p-4 flex flex-col">
      <p className="text-[11px] font-medium mb-3" style={{ color: 'var(--text-secondary)' }}>
        Score moyen par type
      </p>
      {data.length === 0 ? (
        <p className="text-xs text-center py-4" style={{ color: 'var(--text-disabled)' }}>Aucune donnée</p>
      ) : (
        <ResponsiveContainer width="100%" height={110}>
          <BarChart data={data} layout="vertical" margin={{ top: 2, right: 30, bottom: 0, left: 10 }}>
            <XAxis type="number" domain={[0, 100]} tick={{ fontSize: 9, fill: 'var(--text-disabled)' }} axisLine={false} tickLine={false} />
            <YAxis type="category" dataKey="type" tick={{ fontSize: 9, fill: 'var(--text-muted)' }} axisLine={false} tickLine={false} width={50} />
            <Tooltip content={<ScoreTooltip />} cursor={{ fill: 'rgba(0,0,0,0.04)' }} />
            <Bar dataKey="avg" radius={[0, 3, 3, 0]}>
              {data.map((entry, i) => (
                <Cell key={i} fill={entry.color} fillOpacity={0.85} />
              ))}
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      )}
    </div>
  );
}

// ── Dashboard ─────────────────────────────────────────────────────────────────
export default function Dashboard() {
  const navigate = useNavigate();
  const { t } = useLang();
  const [state, setState] = useState({ loading: true, error: null, investigations: [], alerts: [] });

  const load = useCallback(async () => {
    setState((s) => ({ ...s, loading: true, error: null }));
    try {
      let investigations, alerts;
      if (USE_MOCK) {
        await new Promise((r) => setTimeout(r, 200));
        investigations = []; alerts = [];
      } else {
        [investigations, alerts] = await Promise.all([getInvestigations(), getAlerts()]);
      }
      setState({ loading: false, error: null, investigations, alerts });
    } catch (err) {
      setState({ loading: false, error: err.message ?? 'Erreur API', investigations: [], alerts: [] });
    }
  }, []);

  useEffect(() => { load(); }, [load]);

  const stats = useMemo(() => {
    const i = state.investigations;
    return {
      total:    i.length,
      critical: i.filter((x) => riskLevel(x.risk_score) === 'CRITICAL').length,
      high:     i.filter((x) => riskLevel(x.risk_score) === 'HIGH').length,
      alerts:   state.alerts.length,
      running:  i.filter((x) => x.status === 'running').length,
    };
  }, [state]);

  const alertsByDay = useMemo(() => {
    return Array.from({ length: 7 }, (_, i) => {
      const d = new Date(); d.setDate(d.getDate() - (6 - i));
      const key = d.toISOString().slice(0, 10);
      return { label: `${d.getDate()}/${d.getMonth() + 1}`, value: state.alerts.filter((a) => a.created_at?.slice(0, 10) === key).length };
    });
  }, [state.alerts]);

  const riskDistrib = useMemo(() => {
    const m = { CRITICAL: 0, HIGH: 0, MEDIUM: 0, LOW: 0 };
    state.investigations.forEach((i) => { const l = riskLevel(i.risk_score); if (m[l] !== undefined) m[l]++; });
    return [
      { label: 'Critique', value: m.CRITICAL, color: '#dc2626' },
      { label: 'Élevé',    value: m.HIGH,     color: '#ea580c' },
      { label: 'Moyen',    value: m.MEDIUM,   color: '#ca8a04' },
      { label: 'Faible',   value: m.LOW,      color: '#16a34a' },
    ];
  }, [state.investigations]);

  const typeDistrib = useMemo(() => {
    const m = {};
    state.investigations.forEach((i) => { m[i.target_type] = (m[i.target_type] || 0) + 1; });
    const colors = { ip: '#1d4ed8', domain: '#7c3aed', url: '#0891b2', email: '#d97706', username: '#6b7280' };
    return Object.entries(m).map(([k, v]) => ({ label: k.toUpperCase(), value: v, color: colors[k] || '#9ca3af' }));
  }, [state.investigations]);

  const priorityThreats = useMemo(() =>
    [...state.investigations].filter((i) => i.status === 'completed' && i.risk_score >= 50)
      .sort((a, b) => b.risk_score - a.risk_score).slice(0, 8),
    [state.investigations]);

  const recentAlerts = useMemo(() =>
    [...state.alerts].sort((a, b) => new Date(b.created_at) - new Date(a.created_at)).slice(0, 5),
    [state.alerts]);

  const recentInv = useMemo(() =>
    [...state.investigations].sort((a, b) => new Date(b.created_at) - new Date(a.created_at)).slice(0, 5),
    [state.investigations]);

  if (state.loading) return <LoadingSpinner />;
  if (state.error)   return <ErrorState message={state.error} onRetry={load} />;

  return (
    <div className="flex flex-col h-full">
      {/* Header */}
      <div className="page-header flex items-center justify-between">
        <div>
          <h1 className="text-sm font-semibold" style={{ color: 'var(--text-primary)' }}>{t.dashboard.title}</h1>
          <p className="text-[10px]" style={{ color: 'var(--text-muted)' }}>{t.dashboard.subtitle}</p>
        </div>
        <button onClick={load} className="btn-secondary text-[11px]">
          <svg className="w-3 h-3" fill="none" stroke="currentColor" viewBox="0 0 24 24">
            <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M4 4v5h.582m15.356 2A8.001 8.001 0 004.582 9m0 0H9m11 11v-5h-.581m0 0a8.003 8.003 0 01-15.357-2m15.357 2H15" />
          </svg>
          Actualiser
        </button>
      </div>

      <div className="flex-1 overflow-auto p-4 space-y-4">

        {/* KPIs */}
        <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-5 gap-3">
          <KpiCard label={t.dashboard.targetsAnalyzed} value={stats.total} />
          <KpiCard label={t.dashboard.criticalThreats} value={stats.critical} color="#b91c1c" sub="Score ≥ 75" />
          <KpiCard label={t.dashboard.highThreats}     value={stats.high}     color="#c2410c" sub="Score ≥ 50" />
          <KpiCard label={t.dashboard.activeAlerts}    value={stats.alerts}   color="#a16207" />
          <KpiCard label="En cours"                    value={stats.running}  color="#1d4ed8" />
        </div>

        {/* Graphe alertes (haut) + Score moyen par type */}
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-3">
          <AlertsChart alerts={state.alerts} onNavigate={() => navigate('/alerts')} />
          <AvgScoreChart investigations={state.investigations} />
        </div>

        {/* Distribution risques + types */}
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-3">
          {/* Distribution des risques */}
          <div className="card p-4">
            <p className="text-[11px] font-medium mb-2" style={{ color: 'var(--text-secondary)' }}>{t.dashboard.riskDistrib}</p>
            {stats.total === 0
              ? <p className="text-xs text-center py-4" style={{ color: 'var(--text-disabled)' }}>Aucune donnée</p>
              : <ResponsiveContainer width="100%" height={140}>
                  <PieChart>
                    <Pie data={riskDistrib} dataKey="value" nameKey="label" cx="50%" cy="50%" innerRadius={30} outerRadius={52} paddingAngle={2}>
                      {riskDistrib.map((entry, i) => <Cell key={i} fill={entry.color} />)}
                    </Pie>
                    <Tooltip content={<PieTooltip />} />
                    <Legend formatter={(v, e) => <span style={{ fontSize: 10, color: 'var(--text-secondary)' }}>{v} ({e.payload.value})</span>} iconSize={8} />
                  </PieChart>
                </ResponsiveContainer>
            }
          </div>

          {/* Distribution des types */}
          <div className="card p-4">
            <p className="text-[11px] font-medium mb-2" style={{ color: 'var(--text-secondary)' }}>{t.dashboard.typeDistrib}</p>
            {typeDistrib.length === 0
              ? <p className="text-xs text-center py-4" style={{ color: 'var(--text-disabled)' }}>Aucune donnée</p>
              : <ResponsiveContainer width="100%" height={140}>
                  <PieChart>
                    <Pie data={typeDistrib} dataKey="value" nameKey="label" cx="50%" cy="50%" innerRadius={30} outerRadius={52} paddingAngle={2}>
                      {typeDistrib.map((entry, i) => <Cell key={i} fill={entry.color} />)}
                    </Pie>
                    <Tooltip content={<PieTooltip />} />
                    <Legend formatter={(v, e) => <span style={{ fontSize: 10, color: 'var(--text-secondary)' }}>{v} ({e.payload.value})</span>} iconSize={8} />
                  </PieChart>
                </ResponsiveContainer>
            }
          </div>
        </div>

        {/* Menaces prioritaires */}
        <div className="card">
          <div className="px-4 py-2.5 flex items-center justify-between" style={{ borderBottom: '1px solid var(--border)' }}>
            <p className="text-[11px] font-medium" style={{ color: 'var(--text-secondary)' }}>{t.dashboard.priorityThreats}</p>
            <button onClick={() => navigate('/investigations')} className="text-[10px]" style={{ color: 'var(--accent)' }}>
              Voir tout →
            </button>
          </div>
          {priorityThreats.length === 0
            ? <p className="p-4 text-xs text-center" style={{ color: 'var(--text-disabled)' }}>Aucune menace prioritaire</p>
            : <div className="overflow-x-auto">
                <table className="data-table w-full">
                  <thead><tr>
                    <th>Cible</th><th>Type</th><th>Score</th><th>Niveau</th><th>Date</th>
                  </tr></thead>
                  <tbody>
                    {priorityThreats.map((inv) => (
                      <tr key={inv.id} onClick={() => navigate(`/investigations/${inv.id}`)}>
                        <td className="font-mono text-xs" style={{ color: 'var(--text-primary)' }}>{inv.target_value}</td>
                        <td><span className="text-[10px] font-mono uppercase" style={{ color: 'var(--text-muted)' }}>{inv.target_type}</span></td>
                        <td><RiskScore score={inv.risk_score} showBar /></td>
                        <td><RiskBadge level={riskLevel(inv.risk_score)} /></td>
                        <td className="text-[10px] whitespace-nowrap" style={{ color: 'var(--text-muted)' }}>{formatDate(inv.created_at)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
          }
        </div>

        {/* Investigations récentes + Alertes récentes */}
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-3">

          {/* Investigations récentes */}
          <div className="card">
            <div className="px-4 py-2.5 flex items-center justify-between" style={{ borderBottom: '1px solid var(--border)' }}>
              <p className="text-[11px] font-medium" style={{ color: 'var(--text-secondary)' }}>{t.dashboard.recentInv}</p>
              <button onClick={() => navigate('/investigations')} className="text-[10px]" style={{ color: 'var(--accent)' }}>Voir tout →</button>
            </div>
            <div>
              {recentInv.length === 0
                ? <p className="p-4 text-xs text-center" style={{ color: 'var(--text-disabled)' }}>Aucune investigation</p>
                : recentInv.map((inv) => (
                    <button key={inv.id} onClick={() => navigate(`/investigations/${inv.id}`)}
                      className="w-full px-4 py-2.5 text-left flex items-center justify-between gap-3 t-hover transition-colors"
                      style={{ borderBottom: '1px solid var(--border)' }}>
                      <div className="min-w-0 flex-1">
                        <p className="text-xs font-mono font-medium truncate" style={{ color: 'var(--text-primary)' }}>{inv.target_value}</p>
                        <p className="text-[10px] uppercase font-semibold" style={{ color: 'var(--text-muted)' }}>{inv.target_type}</p>
                      </div>
                      <RiskScore score={inv.risk_score} showBar={false} />
                    </button>
                  ))
              }
            </div>
          </div>

          {/* Alertes récentes */}
          <div className="card">
            <div className="px-4 py-2.5 flex items-center justify-between" style={{ borderBottom: '1px solid var(--border)' }}>
              <p className="text-[11px] font-medium" style={{ color: 'var(--text-secondary)' }}>Alertes récentes</p>
              <button onClick={() => navigate('/alerts')} className="text-[10px]" style={{ color: 'var(--accent)' }}>Voir tout →</button>
            </div>
            <div>
              {recentAlerts.length === 0
                ? <p className="p-4 text-xs text-center" style={{ color: 'var(--text-disabled)' }}>Aucune alerte</p>
                : recentAlerts.map((alert) => (
                    <div key={alert.id}
                      className="px-4 py-2.5 flex items-center justify-between gap-3"
                      style={{ borderBottom: '1px solid var(--border)' }}>
                      <div className="min-w-0 flex-1">
                        <p className="text-xs font-medium truncate" style={{ color: 'var(--text-primary)' }}>{alert.title}</p>
                        <p className="text-[10px]" style={{ color: 'var(--text-muted)' }}>{formatDate(alert.created_at)}</p>
                      </div>
                      <SeverityBadge severity={alert.severity} />
                    </div>
                  ))
              }
            </div>
          </div>
        </div>

      </div>
    </div>
  );
}
