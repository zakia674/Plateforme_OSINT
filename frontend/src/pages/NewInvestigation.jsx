import { useState } from 'react';
import { useNavigate, Link } from 'react-router-dom';
import { createInvestigation } from '../api/apiClient';
import { useLang } from '../i18n/LanguageContext';
import AnalysisLoader from '../components/ui/AnalysisLoader';

const TYPE_EXAMPLES = [
  { label: 'IP',       color: '#1d4ed8', example: '8.8.8.8' },
  { label: 'Domaine',  color: '#d97706', example: 'evil-corp.io' },
  { label: 'URL',      color: '#0891b2', example: 'https://site.com' },
  { label: 'Email',    color: '#7c3aed', example: 'attacker@mail.com' },
  { label: 'Hash',     color: '#9333ea', example: 'd41d8cd98f00b204e9800998ecf8427e' },
  { label: 'Username', color: '#6b7280', example: 'john_doe' },
];

function guessType(value) {
  const v = value.trim();
  if (/^[0-9a-fA-F]{64}$/.test(v)) return { label: 'Hash SHA256', color: '#9333ea', type: 'hash' };
  if (/^[0-9a-fA-F]{40}$/.test(v)) return { label: 'Hash SHA1',   color: '#9333ea', type: 'hash' };
  if (/^[0-9a-fA-F]{32}$/.test(v)) return { label: 'Hash MD5',    color: '#9333ea', type: 'hash' };
  if (/^https?:\/\//i.test(v))                                  return { label: 'URL',       color: '#0891b2', type: 'url' };
  if (/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(v))                     return { label: 'Email',     color: '#7c3aed', type: 'email' };
  if (/^\d{1,3}(\.\d{1,3}){3}$/.test(v))                        return { label: 'IP',        color: '#1d4ed8', type: 'ip' };
  if (/^\+?\d[\d\s\-.()]{6,20}$/.test(v) && v.startsWith('+')) return { label: 'Téléphone', color: '#16a34a', type: 'phone' };
  if (/^([a-zA-Z0-9]([a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?\.)+[a-zA-Z]{2,}$/.test(v)) return { label: 'Domaine', color: '#d97706', type: 'domain' };
  if (v.length > 0) return { label: 'Username', color: '#6b7280', type: 'username' };
  return null;
}

export default function NewInvestigation() {
  const navigate = useNavigate();
  const { t } = useLang();
  const [targetValue, setTargetValue] = useState('');
  const [errors, setErrors]           = useState({});
  const [submitting, setSubmitting]   = useState(false);
  const [apiError, setApiError]       = useState(null);

  const detected = guessType(targetValue);

  const validate = () => {
    const e = {};
    if (!targetValue.trim()) e.target_value = t.newInv.targetRequired;
    return e;
  };

  const handleSubmit = async (e) => {
    e.preventDefault();
    const errs = validate();
    if (Object.keys(errs).length) { setErrors(errs); return; }
    setSubmitting(true);
    setApiError(null);
    try {
      const result = await createInvestigation({ target_value: targetValue.trim() });
      setTimeout(() => navigate(`/investigations/${result.id}`), 600);
    } catch (err) {
      setSubmitting(false);
      setApiError(err.message ?? 'Erreur lors de la création');
    }
  };

  const handleChange = (value) => {
    setTargetValue(value);
    if (errors.target_value) setErrors({});
  };

  // ── Loader 3D plein écran ─────────────────────────────────────────────────
  if (submitting) {
    return (
      <div className="flex flex-col h-full">
        <div className="page-header">
          <h1 className="text-sm font-semibold" style={{ color: 'var(--text-primary)' }}>{t.newInv.title}</h1>
        </div>
        <div className="flex-1 flex items-center justify-center" style={{ backgroundColor: 'var(--bg-base)' }}>
          <AnalysisLoader target={targetValue.trim()} targetType={detected?.type || 'ip'} />
        </div>
      </div>
    );
  }

  return (
    <div className="flex flex-col h-full">
      <div className="page-header">
        <h1 className="text-sm font-semibold" style={{ color: 'var(--text-primary)' }}>{t.newInv.title}</h1>
        <p className="text-xs" style={{ color: 'var(--text-muted)' }}>{t.newInv.subtitle}</p>
      </div>

      <div className="flex-1 overflow-auto flex items-center justify-center p-6">
        <div className="w-full max-w-xl">

          <div className="card p-8" style={{
            background: 'linear-gradient(145deg, #ffffff, #f0f4ff)',
            boxShadow: '0 8px 32px rgba(29,78,216,0.12), 0 2px 8px rgba(0,0,0,0.06), inset 0 1px 0 rgba(255,255,255,0.9)',
            border: '1px solid rgba(191,219,254,0.6)',
          }}>
            <form onSubmit={handleSubmit} noValidate>

              {/* Input principal */}
              <div className="relative mb-4">
                <input
                  type="text"
                  value={targetValue}
                  onChange={(e) => handleChange(e.target.value)}
                  placeholder="IP, domaine, URL, email, hash…"
                  className="font-mono w-full rounded-2xl border-2 px-6 py-5 text-base outline-none transition-all"
                  autoFocus
                  style={{
                    borderColor: errors.target_value
                      ? 'var(--risk-critical-text)'
                      : detected ? detected.color + '70' : '#bfdbfe',
                    backgroundColor: '#fafcff',
                    color: 'var(--text-primary)',
                    boxShadow: detected
                      ? `0 6px 24px ${detected.color}25, inset 0 1px 3px rgba(0,0,0,0.04)`
                      : '0 6px 24px rgba(29,78,216,0.10), inset 0 1px 3px rgba(0,0,0,0.04)',
                    fontSize: '1rem',
                    letterSpacing: '0.01em',
                  }}
                />
                {detected && (
                  <span className="absolute right-5 top-1/2 -translate-y-1/2 px-3 py-1.5 rounded-xl text-xs font-bold"
                    style={{
                      backgroundColor: detected.color + '18',
                      color: detected.color,
                      border: `1.5px solid ${detected.color}40`,
                      boxShadow: `0 2px 8px ${detected.color}20`,
                    }}>
                    {detected.label}
                  </span>
                )}
              </div>

              {/* Badges types cliquables */}
              <div className="flex items-center gap-2 flex-wrap mb-6">
                {TYPE_EXAMPLES.map(({ label, color, example }) => (
                  <button
                    key={label}
                    type="button"
                    onClick={() => handleChange(example)}
                    className="px-3 py-1 rounded-lg text-xs font-semibold transition-all hover:scale-105"
                    style={{
                      backgroundColor: color + '12',
                      color,
                      border: `1px solid ${color}35`,
                    }}
                  >
                    {label}
                  </button>
                ))}
              </div>

              {errors.target_value && (
                <p className="mb-3 text-sm" style={{ color: 'var(--risk-critical-text)' }}>{errors.target_value}</p>
              )}

              {apiError && (
                <div className="mb-3 px-3 py-2 rounded text-sm"
                  style={{ backgroundColor: 'var(--risk-critical-bg)', border: '1px solid var(--risk-critical-border)', color: 'var(--risk-critical-text)' }}>
                  {apiError}
                </div>
              )}

              <div className="flex gap-3">
                <button type="submit" className="btn-primary flex-1 py-3 text-sm">
                  <svg className="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                    <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M13 10V3L4 14h7v7l9-11h-7z" />
                  </svg>
                  {t.newInv.launch}
                </button>
                <Link to="/investigations" className="btn-secondary py-3 text-sm">{t.newInv.cancel}</Link>
              </div>
            </form>
          </div>
        </div>
      </div>
    </div>
  );
}
