import { useState, useEffect, useCallback } from 'react';
import axios from 'axios';

const API = '';
const auth = () => ({ headers: { Authorization: `Bearer ${localStorage.getItem('osint_token')}` } });

function formatDate(iso) {
  if (!iso) return '—';
  return new Date(iso).toLocaleDateString('fr-FR', { day: '2-digit', month: 'short', year: 'numeric' });
}

const STATUS_LABELS = {
  actif:               { label: 'Actif',             cls: 'bg-green-100 text-green-700' },
  en_attente:          { label: 'En attente',         cls: 'bg-amber-100 text-amber-700' },
  invitation_expirée:  { label: 'Invitation expirée', cls: 'bg-red-100 text-red-600' },
  aucun:               { label: 'Aucun admin',        cls: 'bg-gray-100 text-gray-500' },
};

function AdminStatusBadge({ status }) {
  const { label, cls } = STATUS_LABELS[status] || STATUS_LABELS.aucun;
  return <span className={`px-2 py-0.5 rounded-full text-[10px] font-semibold ${cls}`}>{label}</span>;
}

function CreateOrgModal({ onClose, onCreated }) {
  const [form, setForm] = useState({ org_name: '', admin_email: '', admin_full_name: '' });
  const [err, setErr]   = useState('');
  const [loading, setLoading] = useState(false);
  // État pour le cas PENDING_USER
  const [pendingUser, setPendingUser] = useState(null);
  const set = (k) => (e) => setForm((p) => ({ ...p, [k]: e.target.value }));

  const handleSubmit = async (e) => {
    e.preventDefault();
    setErr(''); setPendingUser(null); setLoading(true);
    try {
      const res = await axios.post(`${API}/admin/organizations`, form, auth());
      onCreated(res.data);
    } catch (error) {
      const detail = error.response?.data?.detail;
      if (detail?.code === 'PENDING_USER') {
        setPendingUser(detail);
      } else {
        setErr(typeof detail === 'string' ? detail : 'Erreur lors de la création.');
      }
    } finally { setLoading(false); }
  };

  const handleResendFromModal = async () => {
    // On n'a pas l'org_id ici, on envoie juste un message d'info
    setErr('');
    setPendingUser(null);
    setErr(`Un compte en attente existe déjà pour ${form.admin_email}. Retrouvez-le dans la liste et utilisez "Renvoyer l'invitation".`);
  };

  const inputCls = 'w-full rounded-lg px-3 py-2 text-sm border border-gray-200 focus:border-blue-500 outline-none bg-white text-gray-900 placeholder-gray-400 transition-colors';

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center p-4"
      style={{ backgroundColor: 'rgba(0,0,0,0.4)' }}>
      <div className="w-full max-w-md bg-white rounded-2xl shadow-2xl p-6">
        <h3 className="font-semibold text-gray-900 mb-1">Nouvelle organisation</h3>
        <p className="text-xs text-gray-400 mb-4">
          L'administrateur recevra un email pour définir son mot de passe.
        </p>

        {pendingUser ? (
          <div className="rounded-lg bg-amber-50 border border-amber-200 p-4 mb-4">
            <p className="text-sm text-amber-800 mb-3">{pendingUser.message}</p>
            <div className="flex gap-2">
              <button onClick={handleResendFromModal}
                className="flex-1 py-2 rounded-lg bg-amber-500 text-white text-sm font-medium hover:bg-amber-600 transition-colors">
                Voir dans la liste
              </button>
              <button onClick={() => setPendingUser(null)}
                className="flex-1 py-2 rounded-lg border border-gray-200 text-sm text-gray-600 hover:bg-gray-50 transition-colors">
                Annuler
              </button>
            </div>
          </div>
        ) : (
          <form onSubmit={handleSubmit} className="space-y-3">
            <input required className={inputCls} placeholder="Nom de l'organisation *"
              value={form.org_name} onChange={set('org_name')} />
            <input className={inputCls} placeholder="Nom complet de l'admin (optionnel)"
              value={form.admin_full_name} onChange={set('admin_full_name')} />
            <input required type="email" className={inputCls} placeholder="Email ORG_ADMIN *"
              value={form.admin_email} onChange={set('admin_email')} />

            {err && <p className="text-xs text-red-500">{err}</p>}

            <div className="flex gap-2 pt-1">
              <button type="button" onClick={onClose}
                className="flex-1 py-2 rounded-lg border border-gray-200 text-sm text-gray-600 hover:bg-gray-50 transition-colors">
                Annuler
              </button>
              <button type="submit" disabled={loading}
                className="flex-1 py-2 rounded-lg bg-blue-600 text-white text-sm font-medium hover:bg-blue-700 disabled:opacity-60 transition-colors">
                {loading ? 'Création…' : 'Créer & Inviter'}
              </button>
            </div>
          </form>
        )}
      </div>
    </div>
  );
}

// Toast léger
function Toast({ msg, type, onClose }) {
  useEffect(() => { const t = setTimeout(onClose, 5000); return () => clearTimeout(t); }, [onClose]);
  const bg = type === 'error' ? 'bg-red-50 border-red-200 text-red-700' : 'bg-green-50 border-green-200 text-green-700';
  return (
    <div className={`fixed bottom-6 right-6 z-50 flex items-center gap-2 px-4 py-3 rounded-xl border shadow-lg text-sm ${bg}`}>
      {msg}
      <button onClick={onClose} className="ml-2 opacity-60 hover:opacity-100">×</button>
    </div>
  );
}

export default function AdminOrganizations() {
  const [orgs, setOrgs]         = useState([]);
  const [loading, setLoading]   = useState(true);
  const [showCreate, setShowCreate] = useState(false);
  const [resending, setResending]   = useState(null);
  const [toast, setToast]           = useState(null);

  const load = useCallback(async () => {
    setLoading(true);
    try {
      const res = await axios.get(`${API}/admin/organizations`, auth());
      setOrgs(res.data);
    } finally { setLoading(false); }
  }, []);

  useEffect(() => { load(); }, [load]);

  const toggleOrg = async (org) => {
    await axios.patch(`${API}/admin/organizations/${org.id}`, { is_active: !org.is_active }, auth());
    load();
  };

  const resendInvite = async (org) => {
    setResending(org.id);
    try {
      const res = await axios.post(`${API}/admin/organizations/${org.id}/resend-invite`, {}, auth());
      const msg = res.data.invitation_sent
        ? `Invitation renvoyée à ${res.data.email}`
        : `Token généré (SMTP non configuré)${res.data.activation_token ? ` — token: ${res.data.activation_token?.slice(0, 20)}…` : ''}`;
      setToast({ msg, type: 'success' });
      load();
    } catch (err) {
      const status = err.response?.status;
      const detail = err.response?.data?.detail ?? 'Erreur lors du renvoi.';
      setToast({ msg: status === 429 ? `⏱ ${detail}` : detail, type: 'error' });
    } finally { setResending(null); }
  };

  const handleCreated = (data) => {
    setShowCreate(false);
    const token = data.activation_token;
    const msg = data.invitation_sent
      ? `Organisation créée. Invitation envoyée à ${data.admin?.email}.`
      : `Organisation créée. SMTP non configuré — lien d'activation : /activate?token=${token?.slice(0, 16)}…`;
    setToast({ msg, type: data.invitation_sent ? 'success' : 'error' });
    load();
  };

  return (
    <div>
      <div className="flex items-center justify-between mb-6">
        <div>
          <h1 className="text-lg font-bold text-gray-900">Organisations</h1>
          <p className="text-xs text-gray-500 mt-0.5">{orgs.length} organisation{orgs.length !== 1 ? 's' : ''}</p>
        </div>
        <button onClick={() => setShowCreate(true)}
          className="flex items-center gap-1.5 px-4 py-2 rounded-lg bg-blue-600 text-white text-sm font-medium hover:bg-blue-700 transition-colors">
          <svg className="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24">
            <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M12 4v16m8-8H4" />
          </svg>
          Nouvelle org
        </button>
      </div>

      {loading ? (
        <p className="text-sm text-gray-400">Chargement…</p>
      ) : orgs.length === 0 ? (
        <div className="text-center py-20 text-gray-400">
          <p className="text-sm">Aucune organisation. Créez la première.</p>
        </div>
      ) : (
        <div className="rounded-xl overflow-hidden border" style={{ borderColor: '#e2e8f0' }}>
          <table className="w-full text-sm">
            <thead>
              <tr className="bg-gray-50 text-left">
                {['Organisation', 'Admin', 'Statut admin', 'Utilisateurs', 'Créée le', 'Org', ''].map((h) => (
                  <th key={h} className="px-4 py-3 text-xs font-semibold text-gray-500 whitespace-nowrap">{h}</th>
                ))}
              </tr>
            </thead>
            <tbody className="divide-y bg-white" style={{ borderColor: '#f1f5f9' }}>
              {orgs.map((org) => (
                <tr key={org.id} className="hover:bg-gray-50 transition-colors">
                  <td className="px-4 py-3">
                    <p className="font-medium text-gray-900 text-xs">{org.name}</p>
                    <p className="text-[10px] text-gray-400 font-mono">{org.slug}</p>
                  </td>
                  <td className="px-4 py-3 text-xs text-gray-600">{org.admin_email ?? '—'}</td>
                  <td className="px-4 py-3">
                    <AdminStatusBadge status={org.admin_status} />
                  </td>
                  <td className="px-4 py-3 text-xs text-gray-600">{org.user_count}</td>
                  <td className="px-4 py-3 text-xs text-gray-500 whitespace-nowrap">{formatDate(org.created_at)}</td>
                  <td className="px-4 py-3">
                    <span className={`px-2 py-0.5 rounded-full text-[10px] font-semibold ${
                      org.is_active ? 'bg-green-100 text-green-700' : 'bg-red-100 text-red-600'
                    }`}>
                      {org.is_active ? 'Active' : 'Suspendue'}
                    </span>
                  </td>
                  <td className="px-4 py-3">
                    <div className="flex items-center gap-1.5">
                      {/* Renvoyer invitation — si admin en attente ou invitation expirée */}
                      {(org.admin_status === 'en_attente' || org.admin_status === 'invitation_expirée') && (
                        <button
                          onClick={() => resendInvite(org)}
                          disabled={resending === org.id}
                          className="text-[10px] px-2.5 py-1 rounded border border-blue-200 text-blue-600 hover:bg-blue-50 disabled:opacity-50 transition-colors whitespace-nowrap">
                          {resending === org.id ? '…' : '↻ Renvoyer'}
                        </button>
                      )}
                      <button onClick={() => toggleOrg(org)}
                        className="text-[10px] px-2.5 py-1 rounded border transition-colors hover:bg-gray-100 whitespace-nowrap"
                        style={{ borderColor: '#e2e8f0', color: '#64748b' }}>
                        {org.is_active ? 'Suspendre' : 'Réactiver'}
                      </button>
                    </div>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      {showCreate && <CreateOrgModal onClose={() => setShowCreate(false)} onCreated={handleCreated} />}
      {toast && <Toast msg={toast.msg} type={toast.type} onClose={() => setToast(null)} />}
    </div>
  );
}
