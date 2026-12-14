import { useState, useEffect } from 'react';
import { useLang } from '../i18n/LanguageContext';
import axios from 'axios';

const API_BASE = '';

// Axios avec token JWT
const api = axios.create({ baseURL: API_BASE });
api.interceptors.request.use((cfg) => {
  const token = localStorage.getItem('osint_token');
  if (token) cfg.headers.Authorization = `Bearer ${token}`;
  return cfg;
});

function Row({ label, children }) {
  return (
    <div className="flex items-center justify-between py-2.5" style={{ borderBottom: '1px solid var(--border)' }}>
      <span className="text-xs" style={{ color: 'var(--text-secondary)' }}>{label}</span>
      <div>{children}</div>
    </div>
  );
}

function Group({ title, children }) {
  return (
    <div className="card p-4 mb-3">
      <p className="text-[10px] uppercase tracking-wider font-semibold mb-2" style={{ color: 'var(--text-muted)' }}>{title}</p>
      {children}
    </div>
  );
}

export default function Settings() {
  const { lang, toggle, t } = useLang();

  // ── LLM info ────────────────────────────────────────────────────────────
  const [llmInfo, setLlmInfo] = useState(null);

  useEffect(() => {
    api.get(`${API_BASE}/settings/llm-info`).then(res => setLlmInfo(res.data)).catch(() => {});
  }, []);

  // ── Notifications state ─────────────────────────────────────────────────
  const [notifConfig, setNotifConfig] = useState({
    email_enabled: false,
    email_address: '',
    slack_enabled: false,
    slack_webhook: '',
    slack_min_severity: 'critical',
  });
  const [notifLoading, setNotifLoading] = useState(false);
  const [notifSaved, setNotifSaved] = useState('');
  const [slackTestResult, setSlackTestResult] = useState(null);
  const [slackTesting, setSlackTesting] = useState(false);

  useEffect(() => {
    api.get(`${API_BASE}/notifications/config`).then(res => {
      const d = res.data;
      setNotifConfig(prev => ({
        ...prev,
        email_enabled:       d.email_enabled ?? false,
        email_address:       d.email_address ?? '',
        slack_enabled:       d.slack_enabled ?? false,
        slack_min_severity:  d.slack_min_severity ?? 'critical',
        slack_webhook_configured: d.slack_webhook_configured,
        slack_webhook_masked:     d.slack_webhook_masked,
      }));
    }).catch(() => {});
  }, []);

  const handleNotifSave = async (e) => {
    e.preventDefault();
    setNotifLoading(true);
    setNotifSaved('');
    try {
      await api.put(`${API_BASE}/notifications/config`, {
        email_enabled:      notifConfig.email_enabled,
        email_address:      notifConfig.email_address || null,
        slack_enabled:      notifConfig.slack_enabled,
        slack_webhook:      notifConfig.slack_webhook || null,
        slack_min_severity: notifConfig.slack_min_severity,
      });
      setNotifSaved('Configuration sauvegardée.');
    } catch {
      setNotifSaved('Erreur lors de la sauvegarde.');
    } finally {
      setNotifLoading(false);
    }
  };

  const inputClass = "w-full bg-gray-800 border border-gray-600 rounded px-3 py-1.5 text-sm focus:outline-none focus:border-blue-500";
  const checkboxClass = "w-4 h-4 accent-blue-500 cursor-pointer";

  const handleSlackTest = async () => {
    setSlackTesting(true);
    setSlackTestResult(null);
    try {
      const res = await api.post(`${API_BASE}/notifications/test`, {
        webhook_url: notifConfig.slack_webhook || null,
      });
      setSlackTestResult(res.data);
    } catch {
      setSlackTestResult({ success: false, error: 'Erreur réseau.' });
    } finally {
      setSlackTesting(false);
    }
  };

  return (
    <div className="flex flex-col h-full">
      <div className="page-header">
        <h1 className="text-sm font-semibold" style={{ color: 'var(--text-primary)' }}>{t.settings.title}</h1>
        <p className="text-[10px]" style={{ color: 'var(--text-muted)' }}>{t.settings.subtitle}</p>
      </div>

      <div className="flex-1 overflow-auto p-4">
        <div className="max-w-xl mx-auto">

          <Group title="Interface">
            <Row label={t.settings.language}>
              <div className="flex gap-1">
                {['fr','en'].map((l) => (
                  <button key={l} onClick={() => lang !== l && toggle()} className="px-3 py-1 rounded text-[10px] font-semibold uppercase"
                    style={{
                      backgroundColor: lang === l ? 'var(--accent-light)' : 'var(--bg-base)',
                      color: lang === l ? 'var(--accent)' : 'var(--text-muted)',
                      border: `1px solid ${lang === l ? 'var(--accent-border)' : 'var(--border)'}`,
                    }}>
                    {l === 'fr' ? 'Français' : 'English'}
                  </button>
                ))}
              </div>
            </Row>
          </Group>

          {/* ── Notifications ─────────────────────────────────────────────── */}
          <form onSubmit={handleNotifSave}>
            <Group title="Notifications — Email">
              <Row label="Activer Email">
                <input type="checkbox" checked={notifConfig.email_enabled}
                  onChange={e => setNotifConfig(p => ({ ...p, email_enabled: e.target.checked }))}
                  className={checkboxClass} />
              </Row>
              {notifConfig.email_enabled && (
                <Row label="Adresse email">
                  <input type="email" value={notifConfig.email_address}
                    onChange={e => setNotifConfig(p => ({ ...p, email_address: e.target.value }))}
                    placeholder="security@example.com" className={`${inputClass} w-48`} />
                </Row>
              )}
            </Group>

            <Group title="Notifications — Slack">
              <p className="text-[10px] mb-2 leading-relaxed" style={{ color: 'var(--text-muted)' }}>
                Obtenez les alertes directement dans Slack.
                Créez un Webhook entrant sur <a href="https://api.slack.com/apps" target="_blank" rel="noopener" className="underline" style={{ color: 'var(--accent)' }}>api.slack.com/apps</a> → 
                votre app → Incoming Webhooks → copier l'URL ci-dessous.
              </p>
              <Row label="Activer Slack">
                <input type="checkbox" checked={notifConfig.slack_enabled}
                  onChange={e => setNotifConfig(p => ({ ...p, slack_enabled: e.target.checked }))}
                  className={checkboxClass} />
              </Row>
              {notifConfig.slack_enabled && (<>
                <Row label="Webhook URL">
                  <div className="flex flex-col gap-1">
                    <input type="password" value={notifConfig.slack_webhook}
                      onChange={e => setNotifConfig(p => ({ ...p, slack_webhook: e.target.value }))}
                      placeholder={notifConfig.slack_webhook_masked || 'https://hooks.slack.com/services/…'}
                      className={`${inputClass} w-56`} />
                    {notifConfig.slack_webhook_configured && !notifConfig.slack_webhook && (
                      <span className="text-[10px] text-gray-500">
                        Webhook configuré ({notifConfig.slack_webhook_masked}). Laisser vide pour conserver.
                      </span>
                    )}
                  </div>
                </Row>
                <Row label="Sévérité minimale">
                  <select value={notifConfig.slack_min_severity}
                    onChange={e => setNotifConfig(p => ({ ...p, slack_min_severity: e.target.value }))}
                    className="bg-gray-800 border border-gray-600 rounded px-2 py-1 text-sm">
                    <option value="medium">MEDIUM</option>
                    <option value="high">HIGH</option>
                    <option value="critical">CRITICAL</option>
                  </select>
                </Row>
                <Row label="Test de connexion">
                  <div className="flex items-center gap-2">
                    <button type="button" onClick={handleSlackTest} disabled={slackTesting}
                      className="px-3 py-1 rounded text-xs bg-blue-600 hover:bg-blue-700 disabled:opacity-50 text-white transition-colors">
                      {slackTesting ? 'Test en cours…' : 'Tester la connexion'}
                    </button>
                    {slackTestResult && (
                      <span className={`text-xs ${slackTestResult.success ? 'text-green-400' : 'text-red-400'}`}>
                        {slackTestResult.success ? '✓ Connexion OK' : `✗ ${slackTestResult.error}`}
                      </span>
                    )}
                  </div>
                </Row>
              </>)}
            </Group>

            <div className="flex items-center gap-3 mt-2">
              <button type="submit" disabled={notifLoading}
                className="px-4 py-1.5 rounded text-sm bg-blue-600 hover:bg-blue-700 disabled:opacity-50 text-white transition-colors">
                {notifLoading ? 'Sauvegarde…' : 'Sauvegarder'}
              </button>
              {notifSaved && (
                <span className={`text-xs ${notifSaved.includes('Erreur') ? 'text-red-400' : 'text-green-400'}`}>
                  {notifSaved}
                </span>
              )}
            </div>
          </form>

        </div>
      </div>
    </div>
  );
}
