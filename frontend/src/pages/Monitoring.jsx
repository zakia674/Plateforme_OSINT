/**
 * Monitoring.jsx
 * Page de monitoring multi-cibles avec alertes et gestion des cibles surveillées.
 */
import { useEffect, useState, useCallback } from 'react';
import { useNavigate } from 'react-router-dom';
import axios from 'axios';
import { formatDistanceToNow, parseISO } from 'date-fns';
import { fr } from 'date-fns/locale';

const API_BASE = '';

// Instance axios avec token JWT automatique
const api = axios.create({ baseURL: API_BASE });
api.interceptors.request.use((cfg) => {
  const token = localStorage.getItem('osint_token');
  if (token) cfg.headers.Authorization = `Bearer ${token}`;
  return cfg;
});

const LEVEL_COLORS = {
  CRITICAL: 'text-red-400 bg-red-950 border-red-700',
  HIGH:     'text-orange-400 bg-orange-950 border-orange-700',
  MEDIUM:   'text-yellow-400 bg-yellow-950 border-yellow-700',
  LOW:      'text-green-400 bg-green-950 border-green-700',
};


const SEVERITY_ICONS = {
  critical: '🔴',
  high:     '🟠',
  medium:   '🟡',
  low:      '🟢',
};

function relativeDate(isoString) {
  if (!isoString) return '—';
  try {
    return formatDistanceToNow(parseISO(isoString), { addSuffix: true, locale: fr });
  } catch {
    return isoString;
  }
}

export default function Monitoring() {
  const navigate = useNavigate();

  const [targets, setTargets] = useState([]);
  const [alerts, setAlerts] = useState([]);
  const [stats, setStats] = useState({ total: 0, unread: 0 });
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  // Formulaire ajout
  const [addInput, setAddInput] = useState('');
  const [addInterval, setAddInterval] = useState(24);
  const [addLoading, setAddLoading] = useState(false);
  const [addErrors, setAddErrors] = useState([]);
  const [addSuccess, setAddSuccess] = useState('');

  const loadData = useCallback(async () => {
    try {
      const [monRes, alertRes] = await Promise.all([
        axios.get(`${API_BASE}/monitoring`),
        axios.get(`${API_BASE}/monitoring/alerts?limit=20`),
      ]);
      setTargets(monRes.data.targets || []);
      setAlerts(alertRes.data || []);
      setStats({
        total: monRes.data.total_monitored || 0,
        unread: monRes.data.total_unread_alerts || 0,
      });
    } catch (err) {
      setError('Impossible de charger les données de monitoring.');
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => { loadData(); }, [loadData]);

  // ── Ajout de cibles ────────────────────────────────────────────────────
  const handleAdd = async (e) => {
    e.preventDefault();
    setAddErrors([]);
    setAddSuccess('');

    const lines = addInput
      .split('\n')
      .map((l) => l.trim())
      .filter(Boolean);

    if (!lines.length) return;

    setAddLoading(true);
    try {
      const res = await api.post(`${API_BASE}/monitoring`, {
        targets: lines,
        check_interval_hours: addInterval,
      });
      const { added, errors, total_added } = res.data;
      if (total_added > 0) {
        setAddSuccess(`${total_added} cible(s) ajoutée(s) au monitoring.`);
        setAddInput('');
      }
      if (errors?.length) {
        setAddErrors(errors);
      }
      await loadData();
    } catch (err) {
      setAddErrors([{ target: '', error: err.response?.data?.detail || 'Erreur serveur.' }]);
    } finally {
      setAddLoading(false);
    }
  };

  // ── Actions sur les cibles ─────────────────────────────────────────────
  const handlePause = async (id) => {
    await api.patch(`${API_BASE}/monitoring/${id}/pause`);
    await loadData();
  };

  const handleResume = async (id) => {
    await api.patch(`${API_BASE}/monitoring/${id}/resume`);
    await loadData();
  };

  const handleDelete = async (id) => {
    if (!confirm('Supprimer cette cible du monitoring ?')) return;
    await api.delete(`${API_BASE}/monitoring/${id}`);
    await loadData();
  };

  const handleCheckNow = async (id) => {
    await api.post(`${API_BASE}/monitoring/${id}/check-now`);
    setAddSuccess('Vérification lancée en arrière-plan.');
  };

  // ── Alertes ─────────────────────────────────────────────────────────────
  const handleMarkRead = async (alertId, investigationId) => {
    await api.patch(`${API_BASE}/monitoring/alerts/${alertId}/read`);
    if (investigationId) navigate(`/investigations/${investigationId}`);
    await loadData();
  };

  if (loading) {
    return (
      <div className="flex flex-col h-full">
        <div className="page-header">
          <h1 className="text-sm font-semibold" style={{ color: 'var(--text-primary)' }}>Monitoring</h1>
        </div>
        <div className="flex-1 flex items-center justify-center">
          <p className="text-xs" style={{ color: 'var(--text-muted)' }}>Chargement du monitoring…</p>
        </div>
      </div>
    );
  }

  return (
    <div className="flex flex-col h-full">
      {/* Header */}
      <div className="page-header flex items-center justify-between">
        <div>
          <h1 className="text-sm font-semibold" style={{ color: 'var(--text-primary)' }}>Monitoring</h1>
          <div className="flex gap-4 mt-0.5">
            <span className="text-[10px]" style={{ color: 'var(--text-muted)' }}>
              Cibles : <span className="font-semibold" style={{ color: 'var(--text-primary)' }}>{stats.total}</span>
            </span>
            <span className="text-[10px]" style={{ color: 'var(--text-muted)' }}>
              Alertes non lues :{' '}
              <span className="font-semibold" style={{ color: stats.unread > 0 ? '#dc2626' : 'var(--text-primary)' }}>
                {stats.unread}
              </span>
            </span>
          </div>
        </div>
      </div>

      <div className="flex-1 overflow-auto p-4 space-y-4" style={{ backgroundColor: 'var(--bg-base)' }}>

      {error && (
        <div className="notice-warning">
          {error}
        </div>
      )}

      {/* Formulaire ajout */}
      <form onSubmit={handleAdd} className="card p-4 space-y-3">
        <h2 className="text-sm font-semibold" style={{ color: 'var(--text-primary)' }}>+ Ajouter des cibles</h2>

        <div>
          <label className="block text-xs mb-1" style={{ color: 'var(--text-muted)' }}>
            Cibles (une par ligne — IP, domaine ou URL uniquement)
          </label>
          <textarea
            value={addInput}
            onChange={(e) => setAddInput(e.target.value)}
            rows={4}
            placeholder={"94.154.43.12\nexample.com\nhttps://example.com/login"}
            className="t-input-field font-mono resize-y"
          />
          <p className="text-[10px] mt-1" style={{ color: 'var(--text-disabled)' }}>
            Le monitoring supporte uniquement IP, domaines et URLs.
            Hash, email, username et téléphone nécessitent une investigation manuelle.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-3">
          <label className="text-xs" style={{ color: 'var(--text-muted)' }}>Fréquence :</label>
          <select
            value={addInterval}
            onChange={(e) => setAddInterval(Number(e.target.value))}
            className="t-input-field w-auto"
          >
            <option value={1}>1 heure</option>
            <option value={6}>6 heures</option>
            <option value={12}>12 heures</option>
            <option value={24}>24 heures</option>
            <option value={48}>48 heures</option>
            <option value={168}>7 jours</option>
          </select>

          <button type="submit" disabled={addLoading || !addInput.trim()} className="btn-primary">
            {addLoading ? 'Ajout…' : 'Ajouter au monitoring'}
          </button>
        </div>

        {addSuccess && (
          <p className="text-xs" style={{ color: '#16a34a' }}>{addSuccess}</p>
        )}

        {addErrors.length > 0 && (
          <div className="space-y-1">
            {addErrors.map((e, i) => (
              <p key={i} className="text-xs" style={{ color: '#dc2626' }}>
                {e.target && <span className="font-mono mr-2">{e.target}</span>}
                {e.error}
              </p>
            ))}
          </div>
        )}
      </form>

      {/* Tableau des cibles */}
      {targets.length > 0 && (
        <div className="card overflow-hidden">
          <div className="px-4 py-2.5" style={{ borderBottom: '1px solid var(--border)' }}>
            <p className="text-[11px] font-medium" style={{ color: 'var(--text-secondary)' }}>Cibles surveillées</p>
          </div>
          <div className="overflow-x-auto">
            <table className="data-table w-full">
              <thead>
                <tr>
                  <th>Cible</th>
                  <th>Type</th>
                  <th className="text-right">Score</th>
                  <th>Niveau</th>
                  <th className="text-right">Variation</th>
                  <th>Dernier scan</th>
                  <th>Statut</th>
                  <th>Actions</th>
                </tr>
              </thead>
              <tbody>
                {targets.map((t) => (
                  <tr key={t.id}>
                    <td className="font-mono text-xs max-w-[180px] truncate" title={t.target_value}
                      style={{ color: 'var(--text-primary)' }}>
                      {t.target_value}
                    </td>
                    <td className="uppercase text-xs" style={{ color: 'var(--text-muted)' }}>{t.target_type}</td>
                    <td className="text-right font-semibold text-xs" style={{ color: 'var(--text-primary)' }}>
                      {t.last_score != null ? t.last_score.toFixed(1) : '—'}
                    </td>
                    <td>
                      {t.last_level ? (
                        <span className={`px-2 py-0.5 rounded text-xs border font-medium ${LEVEL_COLORS[t.last_level] || ''}`}>
                          {t.last_level}
                        </span>
                      ) : '—'}
                    </td>
                    <td className="text-right text-xs">
                      {t.variation != null ? (
                        <span style={{ color: t.variation > 0 ? '#dc2626' : t.variation < 0 ? '#16a34a' : 'var(--text-muted)' }}>
                          {t.variation > 0 ? '+' : ''}{t.variation.toFixed(1)}
                        </span>
                      ) : '—'}
                    </td>
                    <td className="text-xs" style={{ color: 'var(--text-muted)' }}>
                      {relativeDate(t.last_checked_at)}
                    </td>
                    <td>
                      <span className={`text-xs px-2 py-0.5 rounded ${t.status === 'active' ? 'bg-green-900/40 text-green-400' : 'bg-gray-700/40 text-gray-400'}`}>
                        {t.status === 'active' ? 'Actif' : 'Suspendu'}
                      </span>
                    </td>
                    <td>
                      <div className="flex gap-1">
                        <button onClick={() => handleCheckNow(t.id)} title="Analyser maintenant"
                          className="text-xs px-2 py-1 rounded t-hover" style={{ color: 'var(--accent)' }}>
                          <svg className="w-3.5 h-3.5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                            <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M14.752 11.168l-3.197-2.132A1 1 0 0010 9.87v4.263a1 1 0 001.555.832l3.197-2.132a1 1 0 000-1.664z" />
                            <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M21 12a9 9 0 11-18 0 9 9 0 0118 0z" />
                          </svg>
                        </button>

                        {t.status === 'active' ? (
                          <button onClick={() => handlePause(t.id)} title="Pause"
                            className="text-xs px-2 py-1 rounded t-hover" style={{ color: '#ca8a04' }}>
                            <svg className="w-3.5 h-3.5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                              <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M10 9v6m4-6v6m7-3a9 9 0 11-18 0 9 9 0 0118 0z" />
                            </svg>
                          </button>
                        ) : (
                          <button onClick={() => handleResume(t.id)} title="Reprendre"
                            className="text-xs px-2 py-1 rounded t-hover" style={{ color: '#16a34a' }}>
                            <svg className="w-3.5 h-3.5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                              <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M14.752 11.168l-3.197-2.132A1 1 0 0010 9.87v4.263a1 1 0 001.555.832l3.197-2.132a1 1 0 000-1.664z" />
                              <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M21 12a9 9 0 11-18 0 9 9 0 0118 0z" />
                            </svg>
                          </button>
                        )}

                        <button onClick={() => navigate(`/history/${encodeURIComponent(t.target_normalized)}`)}
                          title="Voir historique" className="text-xs px-2 py-1 rounded t-hover"
                          style={{ color: 'var(--text-muted)' }}>
                          <svg className="w-3.5 h-3.5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                            <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M9 19v-6a2 2 0 00-2-2H5a2 2 0 00-2 2v6a2 2 0 002 2h2a2 2 0 002-2zm0 0V9a2 2 0 012-2h2a2 2 0 012 2v10m-6 0a2 2 0 002 2h2a2 2 0 002-2m0 0V5a2 2 0 012-2h2a2 2 0 012 2v14a2 2 0 01-2 2h-2a2 2 0 01-2-2z" />
                          </svg>
                        </button>

                        <button onClick={() => handleDelete(t.id)} title="Supprimer"
                          className="text-xs px-2 py-1 rounded t-hover" style={{ color: '#dc2626' }}>
                          <svg className="w-3.5 h-3.5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                            <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M19 7l-.867 12.142A2 2 0 0116.138 21H7.862a2 2 0 01-1.995-1.858L5 7m5 4v6m4-6v6m1-10V4a1 1 0 00-1-1h-4a1 1 0 00-1 1v3M4 7h16" />
                          </svg>
                        </button>
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {targets.length === 0 && (
        <div className="card p-10 text-center">
          <p className="text-xs" style={{ color: 'var(--text-muted)' }}>Aucune cible surveillée.</p>
          <p className="text-[10px] mt-1" style={{ color: 'var(--text-disabled)' }}>Ajoutez des cibles via le formulaire ci-dessus.</p>
        </div>
      )}

      {/* Alertes récentes */}
      {alerts.length > 0 && (
        <div className="card overflow-hidden">
          <div className="px-4 py-2.5" style={{ borderBottom: '1px solid var(--border)' }}>
            <p className="text-[11px] font-medium" style={{ color: 'var(--text-secondary)' }}>Alertes récentes</p>
          </div>
          <div>
            {alerts.map((a) => (
              <div
                key={a.id}
                className="flex items-start gap-3 px-4 py-3 cursor-pointer t-hover transition-colors"
                style={{
                  borderBottom: '1px solid var(--border)',
                  backgroundColor: !a.is_read ? 'var(--accent-light)' : undefined,
                }}
                onClick={() => handleMarkRead(a.id, a.investigation_id)}
              >
                <span className="text-base mt-0.5">{SEVERITY_ICONS[a.severity] || '⚪'}</span>
                <div className="flex-1 min-w-0">
                  <div className="flex items-center gap-2">
                    <span className="text-xs font-medium truncate" style={{ color: 'var(--text-primary)' }}>{a.title}</span>
                    {!a.is_read && (
                      <span className="px-1.5 py-0.5 rounded text-[9px] font-bold"
                        style={{ backgroundColor: 'var(--accent)', color: '#fff' }}>NOUVEAU</span>
                    )}
                  </div>
                  <div className="text-[10px] mt-0.5" style={{ color: 'var(--text-muted)' }}>
                    {a.target_value && <span className="font-mono mr-2">{a.target_value}</span>}
                    {relativeDate(a.created_at)}
                  </div>
                  {a.description && (
                    <div className="text-[10px] mt-0.5 truncate" style={{ color: 'var(--text-disabled)' }}>{a.description}</div>
                  )}
                </div>
                {a.current_score != null && (
                  <div className="text-right flex-shrink-0">
                    <div className="text-xs font-bold" style={{ color: 'var(--text-primary)' }}>{a.current_score.toFixed(1)}</div>
                    <div className="text-[10px]" style={{ color: 'var(--text-muted)' }}>/100</div>
                  </div>
                )}
              </div>
            ))}
          </div>
        </div>
      )}

      </div>
    </div>
  );
}
