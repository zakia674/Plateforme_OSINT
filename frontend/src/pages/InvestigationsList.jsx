import { useState, useEffect, useCallback, useMemo } from 'react';
import { useNavigate, Link } from 'react-router-dom';
import { getInvestigations } from '../api/apiClient';
import { mockInvestigations } from '../mocks/mockData';
import { formatDate } from '../utils/dashboardUtils';
import { useLang } from '../i18n/LanguageContext';
import StatusBadge from '../components/ui/StatusBadge';
import RiskBadge from '../components/ui/RiskBadge';
import RiskScore from '../components/ui/RiskScore';
import LoadingSpinner from '../components/ui/LoadingSpinner';
import ErrorState from '../components/ui/ErrorState';

const USE_MOCK = false;
function riskLevel(score) {
  if (score >= 75) return 'CRITICAL'; if (score >= 50) return 'HIGH'; if (score >= 25) return 'MEDIUM'; return 'LOW';
}

export default function InvestigationsList() {
  const navigate = useNavigate();
  const { t } = useLang();
  const [state, setState]         = useState({ loading: true, error: null, data: [] });
  const [search, setSearch]       = useState('');
  const [statusFilter, setStatus] = useState('all');
  const [typeFilter, setType]     = useState('all');

  const load = useCallback(async () => {
    setState((s) => ({ ...s, loading: true, error: null }));
    try {
      const data = USE_MOCK ? await new Promise((r) => setTimeout(() => r(mockInvestigations), 200)) : await getInvestigations();
      setState({ loading: false, error: null, data });
    } catch (err) { setState({ loading: false, error: err.message ?? 'Erreur', data: [] }); }
  }, []);

  useEffect(() => { load(); }, [load]);

  const types = useMemo(() => ['all', ...new Set(state.data.map((i) => i.target_type))], [state.data]);

  const filtered = useMemo(() => {
    const q = search.toLowerCase();
    return state.data
      .filter((i) => statusFilter === 'all' || i.status === statusFilter)
      .filter((i) => typeFilter   === 'all' || i.target_type === typeFilter)
      .filter((i) => !q || i.target_value.toLowerCase().includes(q))
      .sort((a, b) => new Date(b.created_at) - new Date(a.created_at));
  }, [state.data, search, statusFilter, typeFilter]);

  if (state.loading) return <div className="p-5"><LoadingSpinner /></div>;
  if (state.error)   return <div className="p-5"><ErrorState message={state.error} onRetry={load} /></div>;

  const STATUSES = ['all', 'pending', 'running', 'completed', 'failed'];
  const S_LABELS = { all: 'Tous', pending: 'En attente', running: 'En cours', completed: 'Terminées', failed: 'Échouées' };

  const FilterBtn = ({ active, onClick, children }) => (
    <button onClick={onClick} className="px-2.5 py-1 rounded text-[10px] font-medium transition-colors"
      style={{
        backgroundColor: active ? 'var(--accent-light)' : 'var(--bg-surface)',
        color: active ? 'var(--accent)' : 'var(--text-muted)',
        border: `1px solid ${active ? 'var(--accent-border)' : 'var(--border)'}`,
      }}>
      {children}
    </button>
  );

  return (
    <div className="flex flex-col h-full">
      <div className="page-header flex items-center justify-between">
        <div>
          <h1 className="text-base font-bold" style={{ color: 'var(--text-primary)' }}>{t.investigations.title}</h1>
          <p className="text-xs" style={{ color: 'var(--text-muted)' }}>{state.data.length} entrée(s)</p>
        </div>
        <Link to="/investigations/new" className="btn-primary">
          <svg className="w-3.5 h-3.5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
            <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M12 4v16m8-8H4" />
          </svg>
          Nouvelle
        </Link>
      </div>

      {/* Filtres */}
      <div className="px-4 py-2.5 space-y-2" style={{ backgroundColor: 'var(--bg-surface)', borderBottom: '1px solid var(--border)' }}>
        <div className="relative">
          <svg className="absolute left-2.5 top-1/2 -translate-y-1/2 w-3.5 h-3.5" style={{ color: 'var(--text-muted)' }} fill="none" stroke="currentColor" viewBox="0 0 24 24">
            <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M21 21l-6-6m2-5a7 7 0 11-14 0 7 7 0 0114 0z" />
          </svg>
          <input type="text" placeholder="Rechercher par cible…" value={search}
            onChange={(e) => setSearch(e.target.value)}
            className="t-input-field pl-8"
          />
        </div>
        <div className="flex flex-wrap gap-1.5 items-center">
          <span className="text-[10px] mr-0.5" style={{ color: 'var(--text-muted)' }}>Type :</span>
          {types.map((tp) => <FilterBtn key={tp} active={typeFilter === tp} onClick={() => setType(tp)}>{tp === 'all' ? 'Tous' : tp.toUpperCase()}</FilterBtn>)}
        </div>
      </div>

      {/* Table */}
      <div className="flex-1 overflow-auto" style={{ backgroundColor: 'var(--bg-surface)' }}>
        {filtered.length === 0
          ? <p className="p-10 text-center text-xs" style={{ color: 'var(--text-muted)' }}>{t.investigations.noResults}</p>
          : <table className="data-table w-full">
              <thead><tr>
                <th>Cible</th><th>Type</th><th>Score</th><th>Niveau</th><th>Date</th><th></th>
              </tr></thead>
              <tbody>
                {filtered.map((inv) => (
                  <tr key={inv.id} onClick={() => navigate(`/investigations/${inv.id}`)}>
                    <td className="font-mono max-w-[220px]">
                      <span className="truncate block text-xs" style={{ color: 'var(--text-primary)' }}>{inv.target_value}</span>
                    </td>
                    <td><span className="text-xs font-mono uppercase font-medium" style={{ color: 'var(--text-muted)' }}>{inv.target_type}</span></td>
                    <td><RiskScore score={inv.risk_score} showBar /></td>
                    <td><RiskBadge level={riskLevel(inv.risk_score)} /></td>
                    <td className="text-xs whitespace-nowrap" style={{ color: 'var(--text-muted)' }}>{formatDate(inv.created_at)}</td>
                    <td><svg className="w-3.5 h-3.5" style={{ color: 'var(--border-strong)' }} fill="none" stroke="currentColor" viewBox="0 0 24 24"><path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M9 5l7 7-7 7" /></svg></td>
                  </tr>
                ))}
              </tbody>
            </table>
        }
      </div>
    </div>
  );
}
