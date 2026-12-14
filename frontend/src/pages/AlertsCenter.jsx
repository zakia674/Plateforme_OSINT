import { useState, useEffect, useCallback, useMemo } from 'react';
import { useNavigate } from 'react-router-dom';
import { getAlerts } from '../api/apiClient';
import { mockAlerts } from '../mocks/mockData';
import { formatDate } from '../utils/dashboardUtils';
import { useLang } from '../i18n/LanguageContext';
import SeverityBadge from '../components/ui/SeverityBadge';
import LoadingSpinner from '../components/ui/LoadingSpinner';
import ErrorState from '../components/ui/ErrorState';

const USE_MOCK = false;

const SEV_COLORS = {
  critical: { bar: '#dc2626', text: '#b91c1c', bg: '#fef2f2', border: '#fecaca' },
  high:     { bar: '#ea580c', text: '#c2410c', bg: '#fff7ed', border: '#fed7aa' },
  medium:   { bar: '#ca8a04', text: '#a16207', bg: '#fefce8', border: '#fde68a' },
  low:      { bar: '#16a34a', text: '#15803d', bg: '#f0fdf4', border: '#bbf7d0' },
};

const SEV_LABELS = { critical: 'Critique', high: 'Élevé', medium: 'Moyen', low: 'Faible' };

export default function AlertsCenter() {
  const navigate = useNavigate();
  const { t } = useLang();
  const [state, setState]        = useState({ loading: true, error: null, data: [] });
  const [sevFilter, setSev]      = useState('all');
  const [search, setSearch]      = useState('');

  const load = useCallback(async () => {
    setState((s) => ({ ...s, loading: true, error: null }));
    try {
      const data = USE_MOCK ? await new Promise((r) => setTimeout(() => r(mockAlerts), 200)) : await getAlerts();
      setState({ loading: false, error: null, data });
    } catch (err) { setState({ loading: false, error: err.message ?? 'Erreur', data: [] }); }
  }, []);

  useEffect(() => { load(); }, [load]);

  const counts = useMemo(() => {
    const c = { critical: 0, high: 0, medium: 0, low: 0 };
    state.data.forEach((a) => { if (c[a.severity] !== undefined) c[a.severity]++; });
    return c;
  }, [state.data]);

  const filtered = useMemo(() => {
    const q = search.toLowerCase();
    return [...state.data]
      .filter((a) => sevFilter === 'all' || a.severity === sevFilter)
      .filter((a) => !q || a.title.toLowerCase().includes(q) || a.description?.toLowerCase().includes(q))
      .sort((a, b) => {
        const O = { critical: 0, high: 1, medium: 2, low: 3 };
        return (O[a.severity] ?? 4) - (O[b.severity] ?? 4) || new Date(b.created_at) - new Date(a.created_at);
      });
  }, [state.data, sevFilter, search]);

  if (state.loading) return <div className="p-5"><LoadingSpinner /></div>;
  if (state.error)   return <div className="p-5"><ErrorState message={state.error} onRetry={load} /></div>;

  const maxCount = Math.max(...Object.values(counts), 1);

  return (
    <div className="flex flex-col h-full">
      <div className="page-header">
        <h1 className="text-sm font-semibold" style={{ color: 'var(--text-primary)' }}>{t.alerts.title}</h1>
        <p className="text-[10px]" style={{ color: 'var(--text-muted)' }}>{state.data.length} {t.alerts.subtitle}</p>
      </div>

      <div className="flex-1 overflow-auto p-4 space-y-4">

        {/* Barres de comptage */}
        <div className="card p-4">
          <p className="text-[11px] font-medium mb-3" style={{ color: 'var(--text-secondary)' }}>Répartition par niveau</p>
          <div className="space-y-2">
            {Object.entries(SEV_COLORS).map(([key, c]) => (
              <button key={key} onClick={() => setSev(sevFilter === key ? 'all' : key)}
                className="w-full flex items-center gap-3 group">
                <span className="text-[10px] font-semibold w-16 text-right flex-shrink-0" style={{ color: c.text }}>
                  {SEV_LABELS[key]}
                </span>
                <div className="flex-1 h-3 rounded overflow-hidden" style={{ backgroundColor: 'var(--bg-base)' }}>
                  <div className="h-full rounded transition-all" style={{
                    width: `${(counts[key] / maxCount) * 100}%`,
                    backgroundColor: c.bar,
                    opacity: sevFilter === key ? 1 : 0.6,
                  }} />
                </div>
                <span className="text-xs font-mono font-bold w-8 text-left flex-shrink-0" style={{ color: c.text }}>
                  {counts[key]}
                </span>
              </button>
            ))}
          </div>
        </div>

        {/* Filtres + recherche */}
        <div className="flex flex-wrap gap-2 items-center">
          <div className="relative flex-1 min-w-48">
            <svg className="absolute left-2.5 top-1/2 -translate-y-1/2 w-3.5 h-3.5" style={{ color: 'var(--text-muted)' }} fill="none" stroke="currentColor" viewBox="0 0 24 24">
              <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M21 21l-6-6m2-5a7 7 0 11-14 0 7 7 0 0114 0z" />
            </svg>
            <input type="text" placeholder="Rechercher…" value={search}
              onChange={(e) => setSearch(e.target.value)} className="t-input-field pl-8" />
          </div>
          {['all', 'critical', 'high', 'medium', 'low'].map((s) => {
            const lbl = { all: 'Toutes', critical: 'Critique', high: 'Élevé', medium: 'Moyen', low: 'Faible' }[s];
            const active = sevFilter === s;
            return (
              <button key={s} onClick={() => setSev(s)} className="px-2.5 py-1 rounded text-[10px] font-medium"
                style={{
                  backgroundColor: active ? 'var(--accent-light)' : 'var(--bg-surface)',
                  color: active ? 'var(--accent)' : 'var(--text-muted)',
                  border: `1px solid ${active ? 'var(--accent-border)' : 'var(--border)'}`,
                }}>
                {lbl}{s !== 'all' && ` (${counts[s]})`}
              </button>
            );
          })}
        </div>

        {/* Liste */}
        <div className="space-y-1.5">
          {filtered.length === 0
            ? <div className="card p-8 text-center text-xs" style={{ color: 'var(--text-muted)' }}>{t.alerts.noAlerts}</div>
            : filtered.map((alert) => {
                const c = SEV_COLORS[alert.severity] || {};
                return (
                  <button key={alert.id} onClick={() => navigate(`/investigations/${alert.investigation_id}`)}
                    className="w-full card text-left p-3.5 t-hover transition-colors group"
                    style={{ borderLeft: `3px solid ${c.bar || 'var(--border)'}` }}>
                    <div className="flex items-start justify-between gap-3 mb-1.5">
                      <div className="flex items-center gap-2 min-w-0">
                        <SeverityBadge severity={alert.severity} />
                        <p className="text-xs font-medium truncate" style={{ color: 'var(--text-primary)' }}>{alert.title}</p>
                      </div>
                      <div className="flex items-center gap-2 flex-shrink-0">
                        <span className="text-[10px] whitespace-nowrap" style={{ color: 'var(--text-muted)' }}>{formatDate(alert.created_at)}</span>
                        <svg className="w-3.5 h-3.5" style={{ color: 'var(--border-strong)' }} fill="none" stroke="currentColor" viewBox="0 0 24 24">
                          <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M9 5l7 7-7 7" />
                        </svg>
                      </div>
                    </div>
                    <p className="text-[10px] mb-1.5" style={{ color: 'var(--text-muted)' }}>{alert.description}</p>
                    <div className="flex items-center gap-2">
                      <span className="px-1.5 py-0.5 rounded font-mono text-[10px]"
                        style={{ backgroundColor: 'var(--bg-base)', color: 'var(--text-muted)', border: '1px solid var(--border)' }}>
                        {alert.alert_type}
                      </span>
                    </div>
                  </button>
                );
              })
          }
        </div>
      </div>
    </div>
  );
}
