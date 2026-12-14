import { useState, useEffect } from 'react';
import { useNavigate, useSearchParams } from 'react-router-dom';
import axios from 'axios';

const API = '';

const RULES = [
  { test: (p) => p.length >= 8,            label: '8 caractères minimum' },
  { test: (p) => /[A-Za-z]/.test(p),       label: 'Au moins une lettre' },
  { test: (p) => /\d/.test(p),             label: 'Au moins un chiffre' },
];

function StrengthIndicator({ password }) {
  const score = RULES.filter((r) => r.test(password)).length;
  const colors = ['#ef4444', '#f59e0b', '#22c55e'];
  return (
    <div className="mt-2 space-y-1">
      <div className="flex gap-1">
        {[0, 1, 2].map((i) => (
          <div key={i} className="h-1 flex-1 rounded-full transition-colors"
            style={{ backgroundColor: i < score ? colors[score - 1] : '#e2e8f0' }} />
        ))}
      </div>
      <div className="flex flex-col gap-0.5">
        {RULES.map(({ test, label }) => (
          <span key={label} className="text-[10px] flex items-center gap-1"
            style={{ color: test(password) ? '#16a34a' : '#94a3b8' }}>
            {test(password) ? '✓' : '○'} {label}
          </span>
        ))}
      </div>
    </div>
  );
}

export default function Activate() {
  const [searchParams]  = useSearchParams();
  const navigate        = useNavigate();
  const token           = searchParams.get('token') || '';

  const [checkState, setCheckState] = useState('loading'); // loading | valid | invalid
  const [tokenInfo, setTokenInfo]   = useState(null);
  const [invalidMsg, setInvalidMsg] = useState('');

  const [password, setPassword]     = useState('');
  const [confirm, setConfirm]       = useState('');
  const [showPwd, setShowPwd]       = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [submitError, setSubmitError] = useState('');
  const [done, setDone]             = useState(false);

  // ── Vérification du token au montage ──────────────────────────────────────
  useEffect(() => {
    if (!token) { setCheckState('invalid'); setInvalidMsg('Aucun token fourni.'); return; }
    axios.get(`${API}/auth/activate`, { params: { token } })
      .then((r) => { setTokenInfo(r.data); setCheckState('valid'); })
      .catch((err) => {
        setInvalidMsg(err.response?.data?.detail ?? 'Lien invalide ou expiré.');
        setCheckState('invalid');
      });
  }, [token]);

  const allRulesOk = RULES.every((r) => r.test(password));
  const match      = password === confirm && confirm.length > 0;

  // ── Soumission ─────────────────────────────────────────────────────────────
  const handleSubmit = async (e) => {
    e.preventDefault();
    if (!allRulesOk || !match) return;
    setSubmitting(true);
    setSubmitError('');
    try {
      await axios.post(`${API}/auth/activate`, { token, password, password_confirm: confirm });
      setDone(true);
    } catch (err) {
      setSubmitError(err.response?.data?.detail ?? 'Une erreur est survenue.');
    } finally {
      setSubmitting(false);
    }
  };

  const inputCls = 'w-full rounded-lg px-3 py-2.5 text-sm outline-none transition-colors bg-white border border-gray-200 focus:border-blue-500 text-gray-900 placeholder-gray-400';

  // ── États d'affichage ──────────────────────────────────────────────────────
  if (checkState === 'loading') {
    return (
      <div className="min-h-screen flex items-center justify-center" style={{ backgroundColor: '#f0f4ff' }}>
        <p className="text-sm text-gray-400">Vérification du lien…</p>
      </div>
    );
  }

  if (checkState === 'invalid') {
    return (
      <div className="min-h-screen flex items-center justify-center px-4" style={{ backgroundColor: '#f0f4ff' }}>
        <div className="w-full max-w-sm text-center">
          <div className="w-14 h-14 rounded-full bg-red-100 flex items-center justify-center mx-auto mb-4">
            <svg className="w-7 h-7 text-red-500" fill="none" stroke="currentColor" viewBox="0 0 24 24">
              <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M6 18L18 6M6 6l12 12" />
            </svg>
          </div>
          <h2 className="text-lg font-semibold text-gray-900 mb-2">Lien invalide ou expiré</h2>
          <p className="text-sm text-gray-500 mb-6">{invalidMsg}</p>
          <p className="text-xs text-gray-400">
            Contactez votre administrateur pour recevoir un nouveau lien d'invitation.
          </p>
          <button onClick={() => navigate('/login')}
            className="mt-5 px-5 py-2 rounded-lg bg-blue-600 text-white text-sm font-medium hover:bg-blue-700 transition-colors">
            Aller à la connexion
          </button>
        </div>
      </div>
    );
  }

  if (done) {
    return (
      <div className="min-h-screen flex items-center justify-center px-4" style={{ backgroundColor: '#f0f4ff' }}>
        <div className="w-full max-w-sm text-center">
          <div className="w-14 h-14 rounded-full bg-green-100 flex items-center justify-center mx-auto mb-4">
            <svg className="w-7 h-7 text-green-600" fill="none" stroke="currentColor" viewBox="0 0 24 24">
              <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M5 13l4 4L19 7" />
            </svg>
          </div>
          <h2 className="text-lg font-semibold text-gray-900 mb-2">Compte activé !</h2>
          <p className="text-sm text-gray-500 mb-6">
            Votre mot de passe a été défini. Vous pouvez maintenant vous connecter à votre espace {tokenInfo?.org_name}.
          </p>
          <button onClick={() => navigate('/login')}
            className="px-6 py-2.5 rounded-lg bg-blue-600 text-white text-sm font-semibold hover:bg-blue-700 transition-colors">
            Se connecter →
          </button>
        </div>
      </div>
    );
  }

  // ── Formulaire d'activation ────────────────────────────────────────────────
  return (
    <div className="min-h-screen flex items-center justify-center px-4" style={{ backgroundColor: '#f0f4ff' }}>
      <div className="w-full max-w-sm">
        {/* Logo */}
        <div className="flex flex-col items-center mb-7">
          <div className="w-12 h-12 rounded-xl bg-blue-700 flex items-center justify-center mb-3 shadow-lg">
            <svg className="w-6 h-6 text-white" fill="none" stroke="currentColor" viewBox="0 0 24 24">
              <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2}
                d="M9 12l2 2 4-4m5.618-4.016A11.955 11.955 0 0112 2.944a11.955 11.955 0 01-8.618 3.04A12.02 12.02 0 003 9c0 5.591 3.824 10.29 9 11.622 5.176-1.332 9-6.03 9-11.622 0-1.042-.133-2.052-.382-3.016z" />
            </svg>
          </div>
          <h1 className="text-xl font-bold text-gray-900">Activer votre compte</h1>
          {tokenInfo && (
            <p className="text-xs text-gray-500 mt-1 text-center">
              <span className="font-medium text-blue-600">{tokenInfo.email}</span>
              {tokenInfo.org_name && <> · Organisation <span className="font-medium">{tokenInfo.org_name}</span></>}
            </p>
          )}
        </div>

        <div className="bg-white rounded-2xl shadow-sm p-7" style={{ border: '1px solid #e2e8f0' }}>
          <form onSubmit={handleSubmit} className="space-y-4">
            <div>
              <label className="block text-xs font-medium text-gray-700 mb-1">Mot de passe</label>
              <div className="relative">
                <input
                  required
                  type={showPwd ? 'text' : 'password'}
                  className={inputCls}
                  placeholder="Choisissez un mot de passe"
                  value={password}
                  onChange={(e) => setPassword(e.target.value)}
                />
                <button type="button" tabIndex={-1}
                  onClick={() => setShowPwd((v) => !v)}
                  className="absolute right-3 top-1/2 -translate-y-1/2 text-gray-400 hover:text-gray-600">
                  {showPwd
                    ? <svg className="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M13.875 18.825A10.05 10.05 0 0112 19c-4.478 0-8.268-2.943-9.543-7a9.97 9.97 0 011.563-3.029m5.858.908a3 3 0 114.243 4.243M9.878 9.878l4.242 4.242M9.88 9.88l-3.29-3.29m7.532 7.532l3.29 3.29M3 3l3.59 3.59m0 0A9.953 9.953 0 0112 5c4.478 0 8.268 2.943 9.543 7a10.025 10.025 0 01-4.132 5.411m0 0L21 21" /></svg>
                    : <svg className="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M15 12a3 3 0 11-6 0 3 3 0 016 0z" /><path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M2.458 12C3.732 7.943 7.523 5 12 5c4.478 0 8.268 2.943 9.542 7-1.274 4.057-5.064 7-9.542 7-4.477 0-8.268-2.943-9.542-7z" /></svg>
                  }
                </button>
              </div>
              {password && <StrengthIndicator password={password} />}
            </div>

            <div>
              <label className="block text-xs font-medium text-gray-700 mb-1">Confirmer le mot de passe</label>
              <input
                required
                type={showPwd ? 'text' : 'password'}
                className={`${inputCls} ${confirm && !match ? 'border-red-300 focus:border-red-400' : ''}`}
                placeholder="Répétez votre mot de passe"
                value={confirm}
                onChange={(e) => setConfirm(e.target.value)}
              />
              {confirm && !match && (
                <p className="text-[10px] text-red-500 mt-1">Les mots de passe ne correspondent pas.</p>
              )}
            </div>

            {submitError && (
              <p className="text-xs text-red-500 bg-red-50 border border-red-200 rounded-lg px-3 py-2">
                {submitError}
              </p>
            )}

            <button
              type="submit"
              disabled={submitting || !allRulesOk || !match}
              className="w-full py-2.5 rounded-lg text-sm font-semibold text-white transition-colors disabled:opacity-50"
              style={{ backgroundColor: '#1d4ed8' }}>
              {submitting ? 'Activation…' : 'Activer mon compte'}
            </button>
          </form>
        </div>
      </div>
    </div>
  );
}
