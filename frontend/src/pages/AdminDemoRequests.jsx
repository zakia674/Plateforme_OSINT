import { useState, useEffect, useCallback } from 'react';
import { useNavigate } from 'react-router-dom';
import { getDemoRequests, updateDemoRequestStatus } from '../api/apiClient';
import axios from 'axios';

const API = import.meta.env.VITE_API_BASE_URL ?? 'http://127.0.0.1:8000';
const auth = () => ({ headers: { Authorization: `Bearer ${localStorage.getItem('osint_token')}` } });

function formatDate(iso) {
  if (!iso) return '—';
  return new Date(iso).toLocaleString('fr-FR', {
    day: '2-digit', month: 'short', year: 'numeric',
    hour: '2-digit', minute: '2-digit',
  });
}

/* ── Modal création org pré-rempli depuis une demande ────────────────────── */
function CreateOrgModal({ demo, onClose, onCreated }) {
  const [form, setForm] = useState({
    org_name:        demo?.company ?? '',
    admin_email:     demo?.email   ?? '',
    admin_full_name: demo?.name    ?? '',
  });
  const [err, setErr]     = useState('');
  const [loading, setLoading] = useState(false);
  const set = (k) => (e) => setForm((p) => ({ ...p, [k]: e.target.value }));

  const handleSubmit = async (e) => {
    e.preventDefault();
    setErr(''); setLoading(true);
    try {
      const res = await axios.post(`${API}/admin/organizations`, form, auth());
      onCreated(res.data);
    } catch (error) {
      const detail = error.response?.data?.detail;
      setErr(typeof detail === 'string' ? detail : detail?.message ?? 'Erreur lors de la création.');
    } finally { setLoading(false); }
  };

  const inputCls = 'w-full rounded-lg px-3 py-2 text-sm border border-gray-200 focus:border-blue-500 outline-none bg-white text-gray-900 placeholder-gray-400 transition-colors';

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center p-4"
      style={{ backgroundColor: 'rgba(0,0,0,0.45)' }}>
      <div className="w-full max-w-md bg-white rounded-2xl shadow-2xl p-6">
        <h3 className="font-semibold text-gray-900 mb-1">Créer l'organisation</h3>
        <p className="text-xs text-gray-400 mb-4">
          Suite à la demande de démo de <span className="font-medium text-gray-700">{demo?.name}</span>.
          Un email d'activation sera envoyé automatiquement.
        </p>
        <form onSubmit={handleSubmit} className="space-y-3">
          <div>
            <label className="block text-xs font-medium text-gray-600 mb-1">Nom de l'organisation</label>
            <input required className={inputCls} value={form.org_name} onChange={set('org_name')} />
          </div>
          <div>
            <label className="block text-xs font-medium text-gray-600 mb-1">Nom complet de l'admin</label>
            <input className={inputCls} value={form.admin_full_name} onChange={set('admin_full_name')} />
          </div>
          <div>
            <label className="block text-xs font-medium text-gray-600 mb-1">Email ORG_ADMIN</label>
            <input required type="email" className={inputCls} value={form.admin_email} onChange={set('admin_email')} />
          </div>
          {err && <p className="text-xs text-red-500">{err}</p>}
          <div className="flex gap-2 pt-1">
            <button type="button" onClick={onClose}
              className="flex-1 py-2 rounded-lg border border-gray-200 text-sm text-gray-600 hover:bg-gray-50 transition-colors">
              Annuler
            </button>
            <button type="submit" disabled={loading}
              className="flex-1 py-2 rounded-lg bg-blue-600 text-white text-sm font-medium hover:bg-blue-700 disabled:opacity-60 transition-colors">
              {loading ? 'Création…' : 'Créer & Envoyer invitation'}
            </button>
          </div>
        </form>
      </div>
    </div>
  );
}

/* ── Toast ───────────────────────────────────────────────────────────────── */
function Toast({ msg, type, onClose }) {
  useEffect(() => { const t = setTimeout(onClose, 6000); return () => clearTimeout(t); }, [onClose]);
  const cls = type === 'error'
    ? 'bg-red-50 border-red-200 text-red-700'
    : 'bg-green-50 border-green-200 text-green-700';
  return (
    <div className={`fixed bottom-6 right-6 z-50 flex items-center gap-2 px-4 py-3 rounded-xl border shadow-lg text-sm max-w-sm ${cls}`}>
      <span>{msg}</span>
      <button onClick={onClose} className="ml-2 opacity-60 hover:opacity-100 text-lg leading-none">×</button>
    </div>
  );
}

/* ── Page principale ─────────────────────────────────────────────────────── */
export default function AdminDemoRequests() {
  const [requests, setRequests] = useState([]);
  const [loading, setLoading]   = useState(true);
  const [filter, setFilter]     = useState('tous');
  const [updating, setUpdating] = useState(null);
  const [createDemo, setCreateDemo] = useState(null); // demande sélectionnée pour création org
  const [toast, setToast]           = useState(null);

  const load = useCallback(async () => {
    setLoading(true);
    try { setRequests(await getDemoRequests()); }
    finally { setLoading(false); }
  }, []);

  useEffect(() => { load(); }, [load]);

  const markStatus = async (id, status) => {
    setUpdating(id);
    try {
      await updateDemoRequestStatus(id, status);
      setRequests((prev) => prev.map((r) => r.id === id ? { ...r, status } : r));
    } finally { setUpdating(null); }
  };

  const handleOrgCreated = async (data) => {
    // Marquer la demande comme traitée automatiquement
    if (createDemo) {
      await updateDemoRequestStatus(createDemo.id, 'traité');
    }
    setCreateDemo(null);
    const sent = data.invitation_sent;
    setToast({
      type: sent ? 'success' : 'error',
      msg: sent
        ? `Organisation créée. Email d'activation envoyé à ${data.admin?.email}.`
        : `Organisation créée. SMTP non configuré — lien : /activate?token=${data.activation_token?.slice(0, 16)}…`,
    });
    load();
  };

  const filtered = filter === 'tous' ? requests : requests.filter((r) => r.status === filter);
  const newCount  = requests.filter((r) => r.status === 'nouveau').length;

  return (
    <div>
      <div className="flex items-center justify-between mb-6">
        <div>
          <h1 className="text-lg font-bold text-gray-900">Demandes de démo</h1>
          <p className="text-xs text-gray-500 mt-0.5">
            {newCount > 0
              ? <span className="text-blue-600 font-medium">{newCount} nouvelle{newCount > 1 ? 's' : ''}</span>
              : 'Aucune nouvelle demande'}
            {' '}· {requests.length} au total
          </p>
        </div>
        <button onClick={load}
          className="text-xs px-3 py-1.5 rounded-lg border border-gray-200 text-gray-500 hover:bg-gray-50 transition-colors">
          Actualiser
        </button>
      </div>

      {/* Filtres */}
      <div className="flex gap-1 mb-4">
        {[
          { key: 'tous',    label: 'Toutes' },
          { key: 'nouveau', label: 'Nouvelles' },
          { key: 'traité',  label: 'Traitées' },
        ].map(({ key, label }) => (
          <button key={key} onClick={() => setFilter(key)}
            className={`px-3 py-1.5 rounded-lg text-xs font-medium transition-colors ${
              filter === key ? 'bg-blue-600 text-white' : 'text-gray-500 hover:bg-gray-100'
            }`}>
            {label}
          </button>
        ))}
      </div>

      {loading ? (
        <p className="text-sm text-gray-400">Chargement…</p>
      ) : filtered.length === 0 ? (
        <div className="text-center py-20 text-gray-400">
          <p className="text-sm">Aucune demande{filter !== 'tous' ? ' avec ce statut' : ''}.</p>
        </div>
      ) : (
        <div className="space-y-3">
          {filtered.map((req) => (
            <div key={req.id}
              className="bg-white rounded-xl p-5 border transition-shadow hover:shadow-sm"
              style={{ borderColor: req.status === 'nouveau' ? '#bfdbfe' : '#e2e8f0' }}>
              <div className="flex items-start justify-between gap-4">
                <div className="flex-1 min-w-0">
                  <div className="flex items-center gap-2 mb-1 flex-wrap">
                    <p className="text-sm font-semibold text-gray-900">{req.name}</p>
                    <span className="text-xs text-gray-400">·</span>
                    <p className="text-xs font-medium text-gray-600">{req.company}</p>
                    <span className={`px-2 py-0.5 rounded-full text-[10px] font-semibold ${
                      req.status === 'nouveau'
                        ? 'bg-blue-100 text-blue-700'
                        : 'bg-gray-100 text-gray-500'
                    }`}>
                      {req.status === 'nouveau' ? 'Nouveau' : 'Traité'}
                    </span>
                  </div>
                  <p className="text-xs text-gray-500 mb-2">
                    <a href={`mailto:${req.email}`} className="text-blue-600 hover:underline">{req.email}</a>
                    <span className="ml-3 text-gray-400">{formatDate(req.created_at)}</span>
                  </p>
                  {req.message && (
                    <p className="text-xs text-gray-600 bg-gray-50 rounded-lg px-3 py-2 border border-gray-100">
                      {req.message}
                    </p>
                  )}
                </div>

                {/* Actions */}
                <div className="flex flex-col gap-1.5 flex-shrink-0">
                  {/* Bouton principal : créer l'org depuis la demande */}
                  {req.status === 'nouveau' && (
                    <button
                      onClick={() => setCreateDemo(req)}
                      className="px-3 py-1.5 rounded-lg bg-blue-600 text-white text-xs font-medium hover:bg-blue-700 transition-colors whitespace-nowrap">
                      + Créer l'organisation
                    </button>
                  )}

                  {/* Marquer traité / rouvrir */}
                  {req.status === 'nouveau' ? (
                    <button
                      onClick={() => markStatus(req.id, 'traité')}
                      disabled={updating === req.id}
                      className="px-3 py-1.5 rounded-lg border border-gray-200 text-gray-500 text-xs hover:bg-gray-50 disabled:opacity-60 transition-colors whitespace-nowrap">
                      {updating === req.id ? '…' : '✓ Marquer traité'}
                    </button>
                  ) : (
                    <button
                      onClick={() => markStatus(req.id, 'nouveau')}
                      disabled={updating === req.id}
                      className="px-3 py-1.5 rounded-lg border border-gray-200 text-gray-500 text-xs hover:bg-gray-50 disabled:opacity-60 transition-colors whitespace-nowrap">
                      {updating === req.id ? '…' : 'Rouvrir'}
                    </button>
                  )}
                </div>
              </div>
            </div>
          ))}
        </div>
      )}

      {createDemo && (
        <CreateOrgModal
          demo={createDemo}
          onClose={() => setCreateDemo(null)}
          onCreated={handleOrgCreated}
        />
      )}

      {toast && <Toast msg={toast.msg} type={toast.type} onClose={() => setToast(null)} />}
    </div>
  );
}
