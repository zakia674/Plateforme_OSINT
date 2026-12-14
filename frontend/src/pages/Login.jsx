import { useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { loginApi } from '../api/apiClient';
import { useAuth } from '../auth/AuthContext';

export default function Login() {
  const navigate   = useNavigate();
  const { login }  = useAuth();

  const [form, setForm]   = useState({ email: '', password: '' });
  const [error, setError] = useState('');
  const [loading, setLoading] = useState(false);

  const set = (k) => (e) => setForm((p) => ({ ...p, [k]: e.target.value }));

  const handleSubmit = async (e) => {
    e.preventDefault();
    setError('');
    setLoading(true);
    try {
      const data = await loginApi(form.email.trim(), form.password);
      login(data.access_token, data.user);

      // Redirection par rôle
      if (data.user.role === 'SUPERADMIN') {
        navigate('/admin', { replace: true });
      } else {
        navigate('/dashboard', { replace: true });
      }
    } catch (err) {
      console.error('Login error:', err);
      const isTimeout = err?.message?.includes('timeout') || err?.code === 'ECONNABORTED';
      const msg = isTimeout
        ? 'Le serveur ne répond pas. Vérifiez que le backend est démarré.'
        : (err?.message || 'Email ou mot de passe incorrect.');
      setError(msg);
    } finally {
      setLoading(false);
    }
  };

  const inputCls = [
    'w-full rounded-lg px-3 py-2.5 text-sm outline-none transition-colors',
    'bg-white border border-gray-200 focus:border-blue-500 text-gray-900 placeholder-gray-400',
  ].join(' ');

  return (
    <div className="min-h-screen flex items-center justify-center px-4"
      style={{ backgroundColor: '#f0f4ff' }}>
      <div className="w-full max-w-sm">
        {/* Logo */}
        <div className="flex flex-col items-center mb-8">
          <div className="w-12 h-12 rounded-xl bg-blue-700 flex items-center justify-center mb-3 shadow-lg">
            <svg className="w-6 h-6 text-white" fill="none" stroke="currentColor" viewBox="0 0 24 24">
              <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2}
                d="M9 12l2 2 4-4m5.618-4.016A11.955 11.955 0 0112 2.944a11.955 11.955 0 01-8.618 3.04A12.02 12.02 0 003 9c0 5.591 3.824 10.29 9 11.622 5.176-1.332 9-6.03 9-11.622 0-1.042-.133-2.052-.382-3.016z" />
            </svg>
          </div>
          <h1 className="text-xl font-bold text-gray-900">OSINT Platform</h1>
          <p className="text-xs text-gray-500 mt-1">Connexion à votre espace sécurisé</p>
        </div>

        {/* Card */}
        <div className="bg-white rounded-2xl shadow-sm p-7" style={{ border: '1px solid #e2e8f0' }}>
          <form onSubmit={handleSubmit} className="space-y-4">
            <div>
              <label className="block text-xs font-medium text-gray-700 mb-1">Email</label>
              <input required type="email" className={inputCls}
                placeholder="vous@entreprise.com"
                value={form.email} onChange={set('email')} />
            </div>
            <div>
              <label className="block text-xs font-medium text-gray-700 mb-1">Mot de passe</label>
              <input required type="password" className={inputCls}
                placeholder="••••••••"
                value={form.password} onChange={set('password')} />
            </div>

            {error && (
              <p className="text-xs text-red-500 bg-red-50 border border-red-200 rounded-lg px-3 py-2">
                {error}
              </p>
            )}

            <button type="submit" disabled={loading}
              className="w-full py-2.5 rounded-lg text-sm font-semibold text-white transition-colors disabled:opacity-60"
              style={{ backgroundColor: '#1d4ed8' }}
              onMouseEnter={(e) => { if (!loading) e.currentTarget.style.backgroundColor = '#1e40af'; }}
              onMouseLeave={(e) => { e.currentTarget.style.backgroundColor = '#1d4ed8'; }}>
              {loading ? 'Connexion…' : 'Se connecter'}
            </button>
          </form>
        </div>

        {/* Back to landing */}
        <p className="text-center mt-5">
          <button onClick={() => navigate('/')}
            className="text-xs text-gray-500 hover:text-gray-700 transition-colors">
            ← Retour à l'accueil
          </button>
        </p>
      </div>
    </div>
  );
}
