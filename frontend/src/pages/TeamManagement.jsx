import { useState, useEffect, useCallback } from 'react';
import axios from 'axios';

const API = import.meta.env.VITE_API_BASE_URL || '';
const auth = () => ({ headers: { Authorization: `Bearer ${localStorage.getItem('osint_token')}` } });

const ROLE_LABELS = { ORG_ADMIN: 'Admin', ANALYST: 'Analyste', VIEWER: 'Lecteur' };
const ROLE_COLORS = { ORG_ADMIN: '#1d4ed8', ANALYST: '#7c3aed', VIEWER: '#64748b' };

function formatDate(iso) {
  if (!iso) return '—';
  return new Date(iso).toLocaleDateString('fr-FR', { day: '2-digit', month: 'short', year: 'numeric' });
}

function InviteModal({ onClose, onInvited }) {
  const [form, setForm] = useState({ email: '', full_name: '', role: 'ANALYST' });
  const [loading, setLoading] = useState(false);
  const [err, setErr] = useState('');
  const [success, setSuccess] = useState('');
  const set = (k) => (e) => setForm((p) => ({ ...p, [k]: e.target.value }));

  const handleSubmit = async (e) => {
    e.preventDefault();
    setErr(''); setLoading(true);
    try {
      const res = await axios.post(`${API}/org/users`, form, auth());
      setSuccess(`Invitation envoyée à ${form.email}.${!res.data.invitation_sent ? ' (SMTP non configuré — lien: /activate?token=…)' : ''}`);
      setTimeout(() => { onInvited(); onClose(); }, 2000);
    } catch (error) {
      setErr(error.response?.data?.detail ?? 'Erreur lors de la création.');
    } finally { setLoading(false); }
  };

  const inputCls = 'w-full rounded-lg px-3 py-2 text-sm border border-gray-200 focus:border-blue-500 outline-none bg-white text-gray-900 placeholder-gray-400 transition-colors';

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center p-4" style={{ backgroundColor: 'rgba(0,0,0,0.4)' }}>
      <div className="w-full max-w-md bg-white rounded-2xl shadow-2xl p-6">
        <h3 className="font-semibold text-gray-900 mb-1">Inviter un membre</h3>
        <p className="text-xs text-gray-400 mb-4">Un email d'activation sera envoyé pour définir le mot de passe.</p>

        {success ? (
          <div className="py-6 text-center">
            <div className="w-12 h-12 rounded-full bg-green-100 flex items-center justify-center mx-auto mb-3">
              <svg className="w-6 h-6 text-green-600" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M5 13l4 4L19 7" />
              </svg>
            </div>
            <p className="text-sm text-green-700">{success}</p>
          </div>
        ) : (
          <form onSubmit={handleSubmit} className="space-y-3">
            <div>
              <label className="block text-xs font-medium text-gray-600 mb-1">Nom complet (optionnel)</label>
              <input className={inputCls} placeholder="Ahmed Benali" value={form.full_name} onChange={set('full_name')} />
            </div>
            <div>
              <label className="block text-xs font-medium text-gray-600 mb-1">Email *</label>
              <input required type="email" className={inputCls} placeholder="ahmed@entreprise.com" value={form.email} onChange={set('email')} />
            </div>
            <div>
              <label className="block text-xs font-medium text-gray-600 mb-1">Rôle</label>
              <select value={form.role} onChange={set('role')}
                className="w-full rounded-lg px-3 py-2 text-sm border border-gray-200 focus:border-blue-500 outline-none bg-white text-gray-900">
                <option value="ANALYST">Analyste — peut créer des investigations</option>
                <option value="VIEWER">Lecteur — consultation uniquement</option>
              </select>
            </div>
            {err && <p className="text-xs text-red-500">{err}</p>}
            <div className="flex gap-2 pt-1">
              <button type="button" onClick={onClose}
                className="flex-1 py-2 rounded-lg border border-gray-200 text-sm text-gray-600 hover:bg-gray-50 transition-colors">
                Annuler
              </button>
              <button type="submit" disabled={loading}
                className="flex-1 py-2 rounded-lg bg-blue-600 text-white text-sm font-medium hover:bg-blue-700 disabled:opacity-60 transition-colors">
                {loading ? 'Envoi…' : 'Inviter'}
              </button>
            </div>
          </form>
        )}
      </div>
    </div>
  );
}

export default function TeamManagement() {
  const [users, setUsers]     = useState([]);
  const [loading, setLoading] = useState(true);
  const [showInvite, setShowInvite] = useState(false);
  const [toggling, setToggling]     = useState(null);

  const load = useCallback(async () => {
    setLoading(true);
    try {
      const res = await axios.get(`${API}/org/users`, auth());
      setUsers(res.data);
    } finally { setLoading(false); }
  }, []);

  useEffect(() => { load(); }, [load]);

  const toggleUser = async (user) => {
    setToggling(user.id);
    try {
      await axios.patch(`${API}/org/users/${user.id}`, { is_active: !user.is_active }, auth());
      load();
    } finally { setToggling(null); }
  };

  return (
    <div className="flex flex-col h-full">
      <div className="page-header flex items-center justify-between">
        <div>
          <h1 className="text-sm font-semibold" style={{ color: 'var(--text-primary)' }}>Gestion des utilisateurs</h1>
          <p className="text-xs" style={{ color: 'var(--text-muted)' }}>{users.length} membre{users.length !== 1 ? 's' : ''}</p>
        </div>
        <button onClick={() => setShowInvite(true)}
          className="flex items-center gap-1.5 btn-primary">
          <svg className="w-3.5 h-3.5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
            <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M12 4v16m8-8H4" />
          </svg>
          Inviter un membre
        </button>
      </div>

      <div className="flex-1 overflow-auto p-4">
        <div className="max-w-3xl mx-auto">
          {loading ? (
            <p className="text-sm text-center py-10" style={{ color: 'var(--text-muted)' }}>Chargement…</p>
          ) : (
            <div className="card overflow-hidden">
              <table className="data-table w-full">
                <thead>
                  <tr>
                    <th>Membre</th><th>Rôle</th><th>Dernière connexion</th><th>Statut</th><th></th>
                  </tr>
                </thead>
                <tbody>
                  {users.map((u) => (
                    <tr key={u.id}>
                      <td>
                        <p className="text-sm font-medium" style={{ color: 'var(--text-primary)' }}>{u.full_name || '—'}</p>
                        <p className="text-xs" style={{ color: 'var(--text-muted)' }}>{u.email}</p>
                      </td>
                      <td>
                        <span className="text-xs font-semibold px-2 py-0.5 rounded"
                          style={{ backgroundColor: (ROLE_COLORS[u.role] || '#64748b') + '15', color: ROLE_COLORS[u.role] || '#64748b' }}>
                          {ROLE_LABELS[u.role] || u.role}
                        </span>
                      </td>
                      <td className="text-xs" style={{ color: 'var(--text-muted)' }}>
                        {u.last_login_at ? formatDate(u.last_login_at) : 'Jamais connecté'}
                      </td>
                      <td>
                        <span className={`text-[10px] font-semibold px-2 py-0.5 rounded-full ${u.is_active ? 'bg-green-100 text-green-700' : 'bg-amber-100 text-amber-700'}`}>
                          {u.is_active ? 'Actif' : 'En attente'}
                        </span>
                      </td>
                      <td>
                        {u.role !== 'ORG_ADMIN' && (
                          <button
                            onClick={() => toggleUser(u)}
                            disabled={toggling === u.id}
                            className="text-[10px] px-2.5 py-1 rounded border hover:bg-gray-50 transition-colors disabled:opacity-50"
                            style={{ borderColor: 'var(--border)', color: 'var(--text-muted)' }}>
                            {toggling === u.id ? '…' : u.is_active ? 'Désactiver' : 'Réactiver'}
                          </button>
                        )}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      </div>

      {showInvite && (
        <InviteModal onClose={() => setShowInvite(false)} onInvited={load} />
      )}
    </div>
  );
}
