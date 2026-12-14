import { useLang } from '../i18n/LanguageContext';

// Sources OSINT réellement intégrées dans le pipeline d'investigation.
// Vérification effectuée sur backend/api/main.py (run_scrapers) et
// backend/scrapers/* — seules les sources effectivement appelées lors
// d'une investigation sont listées ici.
const SOURCES = [
  {
    name:    'VirusTotal',
    role:    'Réputation / Malware',
    targets: ['ip', 'domain', 'url', 'hash'],
  },
  {
    name:    'Shodan',
    role:    'Scan réseau / Ports / Vulnérabilités',
    targets: ['ip'],
  },
  {
    name:    'AbuseIPDB',
    role:    'Réputation IP',
    targets: ['ip'],
  },
  {
    name:    'AlienVault OTX',
    role:    'Threat Intelligence',
    targets: ['ip', 'domain'],
  },
  {
    name:    'WHOIS',
    role:    'Enregistrement domaine',
    targets: ['domain'],
  },
  {
    name:    'URLhaus',
    role:    'URLs malveillantes',
    targets: ['url', 'domain'],
  },
  {
    name:    'EmailRep',
    role:    'Réputation email',
    targets: ['email'],
  },
  {
    name:    'Holehe',
    role:    'Comptes associés à un email',
    targets: ['email'],
  },
  {
    name:    'Gravatar',
    role:    'Profil public associé',
    targets: ['email'],
  },
  {
    name:    'LeakCheck',
    role:    'Exposition dans des fuites',
    targets: ['email'],
  },
  {
    name:    'Sherlock',
    role:    'Présence sur plateformes sociales',
    targets: ['username'],
  },
];

const TARGET_COLORS = {
  ip:       { bg: '#eff6ff', color: '#1d4ed8', border: '#bfdbfe' },
  domain:   { bg: '#f5f3ff', color: '#7c3aed', border: '#ddd6fe' },
  url:      { bg: '#ecfeff', color: '#0891b2', border: '#a5f3fc' },
  hash:     { bg: '#fef9c3', color: '#a16207', border: '#fde68a' },
  email:    { bg: '#fdf2f8', color: '#9d174d', border: '#fbcfe8' },
  username: { bg: '#f0fdf4', color: '#15803d', border: '#bbf7d0' },
};

export default function OsintSources() {
  const { t } = useLang();
  return (
    <div className="flex flex-col h-full">
      <div className="page-header">
        <h1 className="text-sm font-semibold" style={{ color: 'var(--text-primary)' }}>
          {t.sources?.title ?? 'Sources OSINT'}
        </h1>
        <p className="text-[10px]" style={{ color: 'var(--text-muted)' }}>
          {t.sources?.subtitle ?? 'Sources de renseignement intégrées dans le pipeline d\'investigation'}
        </p>
      </div>

      <div className="flex-1 overflow-auto p-4">
        <div className="card overflow-hidden">
          <table className="data-table w-full">
            <thead>
              <tr>
                <th>Source</th>
                <th>Rôle</th>
                <th>Types d'IOC</th>
              </tr>
            </thead>
            <tbody>
              {SOURCES.map((src) => (
                <tr key={src.name}>
                  <td className="font-medium" style={{ color: 'var(--text-primary)' }}>
                    {src.name}
                  </td>
                  <td className="text-[10px]" style={{ color: 'var(--text-secondary)' }}>
                    {src.role}
                  </td>
                  <td>
                    <div className="flex gap-1 flex-wrap">
                      {src.targets.map((tgt) => {
                        const c = TARGET_COLORS[tgt] || { bg: '#f3f4f6', color: '#6b7280', border: '#e5e7eb' };
                        return (
                          <span
                            key={tgt}
                            className="px-1.5 py-0.5 rounded font-mono text-[9px] font-semibold uppercase"
                            style={{ backgroundColor: c.bg, color: c.color, border: `1px solid ${c.border}` }}
                          >
                            {tgt}
                          </span>
                        );
                      })}
                    </div>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        <p className="text-[10px] mt-3" style={{ color: 'var(--text-disabled)' }}>
          11 sources actives dans le pipeline d'investigation.
          NVD, CISA KEV, Tranco et ThreatFox sont disponibles dans les scripts
          d'entraînement ML mais ne font pas partie du pipeline temps-réel.
        </p>
      </div>
    </div>
  );
}
