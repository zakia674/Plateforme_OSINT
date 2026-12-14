import { useState, useEffect, useCallback, useMemo } from 'react';
import { useNavigate } from 'react-router-dom';
import {
  BarChart, Bar, LineChart, Line, XAxis, YAxis, Tooltip,
  ResponsiveContainer, Cell, Legend,
} from 'recharts';
import { ComposableMap, Geographies, Geography } from 'react-simple-maps';
import {
  getThreatIntelGeo, getThreatIntelIoc,
  getThreatIntelCorrelation, getThreatIntelFeed,
  getThreatIntelStats, getThreatIntelTimeline,
} from '../api/apiClient';
import LoadingSpinner from '../components/ui/LoadingSpinner';
import RiskBadge from '../components/ui/RiskBadge';

const GEO_URL = 'https://cdn.jsdelivr.net/npm/world-atlas@2/countries-110m.json';

const ISO_NUMERIC_TO_A2 = {
  "004":"AF","008":"AL","012":"DZ","024":"AO","032":"AR","036":"AU","040":"AT",
  "050":"BD","056":"BE","076":"BR","100":"BG","116":"KH","124":"CA","152":"CL",
  "156":"CN","170":"CO","191":"HR","196":"CY","203":"CZ","208":"DK","818":"EG",
  "231":"ET","246":"FI","250":"FR","276":"DE","288":"GH","300":"GR","344":"HK",
  "348":"HU","356":"IN","360":"ID","364":"IR","368":"IQ","372":"IE","376":"IL",
  "380":"IT","392":"JP","400":"JO","398":"KZ","404":"KE","410":"KR","414":"KW",
  "422":"LB","426":"LS","428":"LV","440":"LT","442":"LU","484":"MX","504":"MA",
  "528":"NL","554":"NZ","566":"NG","578":"NO","586":"PK","591":"PA","604":"PE",
  "608":"PH","616":"PL","620":"PT","630":"PR","634":"QA","642":"RO","643":"RU",
  "682":"SA","688":"RS","702":"SG","703":"SK","710":"ZA","724":"ES","752":"SE",
  "756":"CH","158":"TW","764":"TH","788":"TN","792":"TR","800":"UG","804":"UA",
  "784":"AE","826":"GB","840":"US","858":"UY","862":"VE","704":"VN","887":"YE",
  "716":"ZW",
};

const RISK_COLORS = {
  CRITICAL: '#dc2626', HIGH: '#ea580c', MEDIUM: '#ca8a04',
  LOW: '#16a34a', UNKNOWN: '#6b7280',
};

const CONFIDENCE_COLORS = {
  'Élevé': '#16a34a', 'Moyen': '#ca8a04', 'Faible': '#6b7280',
};

function riskLevel(score) {
  if (score >= 75) return 'CRITICAL';
  if (score >= 50) return 'HIGH';
  if (score >= 25) return 'MEDIUM';
  return 'LOW';
}

function countryFill(d) {
  if (!d) return '#1e293b';
  if (!d.sample_sufficient) {
    if (d.critical > 0) return '#7f1d1d44';
    if (d.malicious > 0) return '#431407aa';
    return '#1e293b';
  }
  const rate = d.critical_rate ?? 0;
  if (rate >= 75) return '#991b1b';
  if (rate >= 40) return '#b45309';
  if (rate >= 15) return '#92400e';
  if (d.critical > 0) return '#78350f';
  if (d.malicious > 0) return '#1d4ed8';
  return '#1e293b';
}

// ── Badge confiance ─────────────────────────────────────────────────────────
function ConfidenceBadge({ level }) {
  const color = CONFIDENCE_COLORS[level] || '#6b7280';
  return (
    <span style={{
      fontSize: 9, fontWeight: 700, padding: '1px 6px', borderRadius: 8,
      background: `${color}18`, color, border: `1px solid ${color}44`,
    }}>
      {level}
    </span>
  );
}

// ── Vue géographique ────────────────────────────────────────────────────────
function GeoView({ data, selected, onSelect, onFilterFeed }) {
  const [sortBy, setSortBy] = useState('malicious');
  const [tooltip, setTooltip] = useState(null);
  const [filterCountry, setFilterCountry] = useState('');

  const dataByCode = useMemo(() => {
    const m = {};
    (data || []).forEach(d => { m[d.country_code] = d; });
    return m;
  }, [data]);

  if (!data || data.length === 0) {
    return (
      <div className="card p-8 text-center">
        <p className="text-xs" style={{ color: 'var(--text-muted)' }}>
          Aucune donnée géographique. Lancez des investigations sur des IP.
        </p>
      </div>
    );
  }

  const filtered = filterCountry
    ? data.filter(d => d.country_code === filterCountry || d.country?.toLowerCase().includes(filterCountry.toLowerCase()))
    : data;

  const top = [...filtered]
    .sort((a, b) => sortBy === 'critical_rate'
      ? (b.critical_rate ?? -1) - (a.critical_rate ?? -1)
      : b.malicious - a.malicious)
    .slice(0, 15);

  const dataKey  = sortBy === 'critical_rate' ? 'critical_rate' : 'malicious';
  const barColor = (d) => {
    if (!d.sample_sufficient) return '#475569';
    if (d.critical_rate >= 75) return '#dc2626';
    if (d.critical_rate >= 40) return '#ea580c';
    if (d.critical > 0)        return '#ca8a04';
    return '#ea580c';
  };

  const CustomTooltip = ({ active, payload, label }) => {
    if (!active || !payload?.length) return null;
    const d = data.find((x) => x.country_code === label) || {};
    return (
      <div style={{ background: 'var(--bg-surface)', border: '1px solid var(--border)', borderRadius: 6, padding: '9px 12px', fontSize: 11 }}>
        <p style={{ fontWeight: 700, color: 'var(--text-primary)', marginBottom: 5 }}>{d.country || label}</p>
        <p style={{ color: 'var(--text-muted)', marginBottom: 2 }}>IOC uniques : <b>{d.total}</b></p>
        <p style={{ color: 'var(--text-muted)', marginBottom: 2 }}>Observations : <b>{d.observations || d.total}</b></p>
        <p style={{ color: '#ea580c', marginBottom: 2 }}>Malveillants : <b>{d.malicious}</b></p>
        <p style={{ color: '#dc2626', marginBottom: 2 }}>Critiques : <b>{d.critical}</b></p>
        {d.sample_sufficient
          ? <p style={{ color: '#dc2626' }}>Taux critique : <b>{d.critical_rate ?? 0}%</b></p>
          : <p style={{ color: '#64748b', fontSize: 10 }}>Taux : échantillon insuffisant</p>}
        {d.correlated_countries?.length > 0 && (
          <p style={{ color: '#f59e0b', marginTop: 4, fontSize: 10 }}>🔗 Infra liée : {d.correlated_countries.join(', ')}</p>
        )}
      </div>
    );
  };

  return (
    <div className="space-y-3">
      {/* Carte mondiale */}
      <div className="card overflow-hidden" style={{ position: 'relative' }}>
        <div className="px-4 py-2.5 flex items-center justify-between flex-wrap gap-2"
          style={{ borderBottom: '1px solid var(--border)' }}>
          <div>
            <p className="text-[11px] font-medium" style={{ color: 'var(--text-secondary)' }}>
              Répartition géographique mondiale
            </p>
            <p className="text-[10px]" style={{ color: 'var(--text-muted)' }}>
              {data.reduce((s, d) => s + d.total, 0)} IOC uniques · {data.reduce((s, d) => s + (d.observations || d.total), 0)} observations · {data.length} pays
            </p>
          </div>
          <div className="flex items-center gap-2 flex-wrap">
            <input
              className="input text-[10px] px-2 py-1"
              style={{ width: 120 }}
              placeholder="Filtrer pays…"
              value={filterCountry}
              onChange={e => setFilterCountry(e.target.value)}
            />
            {[
              { color: '#991b1b', label: 'Taux crit. ≥75%' },
              { color: '#b45309', label: '≥40%' },
              { color: '#78350f', label: 'Critique présent' },
              { color: '#1d4ed8', label: 'Malveillant' },
            ].map(({ color, label }) => (
              <div key={label} className="flex items-center gap-1">
                <div style={{ width: 8, height: 8, background: color, borderRadius: 2 }} />
                <span className="text-[9px]" style={{ color: 'var(--text-muted)' }}>{label}</span>
              </div>
            ))}
          </div>
        </div>
        <div style={{ position: 'relative' }}>
          <ComposableMap projectionConfig={{ rotate: [-10, 0, 0], scale: 147 }}
            style={{ width: '100%', height: 320, background: '#0a0f1e' }}>
            <Geographies geography={GEO_URL}>
              {({ geographies }) => geographies.map((geo) => {
                const numId  = String(geo.id || '').padStart(3, '0');
                const alpha2 = ISO_NUMERIC_TO_A2[numId];
                const d      = alpha2 ? dataByCode[alpha2] : null;
                const isSelected = alpha2 && alpha2 === selected;
                const hasData = d && (d.malicious > 0 || d.critical > 0);
                return (
                  <Geography key={geo.rsmKey} geography={geo}
                    fill={isSelected ? '#3b82f6' : countryFill(d)}
                    stroke="#0f172a" strokeWidth={0.4}
                    style={{
                      default: { outline: 'none', cursor: hasData ? 'pointer' : 'default' },
                      hover:   { outline: 'none', fill: hasData ? '#3b82f688' : '#334155', cursor: hasData ? 'pointer' : 'default' },
                      pressed: { outline: 'none' },
                    }}
                    onMouseEnter={(evt) => { if (d) setTooltip({ x: evt.clientX, y: evt.clientY, d, alpha2 }); }}
                    onMouseMove={(evt)  => { if (d) setTooltip(t => t ? { ...t, x: evt.clientX, y: evt.clientY } : null); }}
                    onMouseLeave={() => setTooltip(null)}
                    onClick={() => {
                      if (alpha2 && hasData) {
                        onSelect(alpha2 === selected ? null : alpha2);
                        if (onFilterFeed) onFilterFeed(alpha2 === selected ? undefined : alpha2);
                      }
                    }}
                  />
                );
              })}
            </Geographies>
          </ComposableMap>
              {tooltip && (
            <div style={{
              position: 'fixed', left: tooltip.x + 12, top: tooltip.y - 10, zIndex: 100,
              background: 'rgba(15,23,42,.97)', border: `1px solid ${tooltip.d.critical > 0 ? '#dc2626' : '#334155'}`,
              borderRadius: 8, padding: '8px 12px', pointerEvents: 'none', fontSize: 11, minWidth: 160,
            }}>
              <p style={{ fontWeight: 700, color: '#e2e8f0', marginBottom: 5 }}>{tooltip.d.country} ({tooltip.alpha2})</p>
              <p style={{ color: '#94a3b8', marginBottom: 2 }}>IOC uniques : <b style={{ color: '#e2e8f0' }}>{tooltip.d.total}</b></p>
              <p style={{ color: '#94a3b8', marginBottom: 2 }}>Malveillants : <b style={{ color: '#ea580c' }}>{tooltip.d.malicious}</b></p>
              <p style={{ color: '#94a3b8', marginBottom: tooltip.d.sample_sufficient ? 2 : 0 }}>Critiques : <b style={{ color: '#dc2626' }}>{tooltip.d.critical}</b></p>
              {tooltip.d.sample_sufficient && tooltip.d.critical_rate != null && (
                <p style={{ color: '#dc2626', fontWeight: 700 }}>Taux critique : {tooltip.d.critical_rate}%</p>
              )}
              {tooltip.d.top_asn?.length > 0 && (
                <p style={{ color: '#94a3b8', marginTop: 4, fontSize: 10 }}>
                  ASN : <span style={{ color: '#cbd5e1' }}>{tooltip.d.top_asn.slice(0, 2).join(', ')}</span>
                </p>
              )}
              {tooltip.d.correlated_countries?.length > 0 && (
                <p style={{ color: '#f59e0b', marginTop: 4, fontSize: 10 }}>🔗 {tooltip.d.correlated_countries.join(', ')}</p>
              )}
              <p style={{ color: '#475569', fontSize: 9, marginTop: 5 }}>Cliquer pour filtrer le feed IOC</p>
            </div>
          )}
        </div>
        <p className="px-4 pb-2 text-[9px]" style={{ color: 'var(--text-disabled)' }}>
          Cliquez sur un pays pour filtrer · IOC uniques (DISTINCT) ≠ observations (total)
        </p>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-3">
        {/* Histogramme */}
        <div className="lg:col-span-2 card p-4">
          <div className="flex items-center justify-between mb-3">
            <p className="text-[11px] font-medium" style={{ color: 'var(--text-secondary)' }}>
              Top pays — {sortBy === 'critical_rate' ? 'taux de criticité' : 'IOC malveillants'}
            </p>
            <div className="flex gap-1">
              {[{ key: 'malicious', label: 'Volume' }, { key: 'critical_rate', label: 'Taux crit.' }].map(({ key, label }) => (
                <button key={key} onClick={() => setSortBy(key)}
                  className="px-2 py-0.5 rounded text-[9px] font-semibold"
                  style={{
                    background: sortBy === key ? 'var(--accent-light)' : 'var(--bg-base)',
                    color: sortBy === key ? 'var(--accent)' : 'var(--text-muted)',
                    border: `1px solid ${sortBy === key ? 'var(--accent-border)' : 'var(--border)'}`,
                  }}>
                  {label}
                </button>
              ))}
            </div>
          </div>
          <ResponsiveContainer width="100%" height={300}>
            <BarChart
              data={top.map(d => ({ ...d, label: d.country_code }))}
              layout="vertical"
              margin={{ top: 0, right: 50, bottom: 0, left: 30 }}>
              <XAxis
                type="number"
                domain={[0, dataMax => Math.ceil(dataMax * 1.1) || 1]}
                tickFormatter={sortBy === 'critical_rate' ? v => `${v}%` : undefined}
                tick={{ fontSize: 9, fill: 'var(--text-disabled)' }}
                axisLine={false} tickLine={false} />
              <YAxis
                type="category" dataKey="label"
                tick={{ fontSize: 10, fill: 'var(--text-muted)' }}
                axisLine={false} tickLine={false} width={30}
                tickCount={top.length} />
              <Tooltip content={<CustomTooltip />} />
              <Bar dataKey={dataKey} radius={[0, 3, 3, 0]} maxBarSize={14}>
                {top.map(d => (
                  <Cell key={d.country_code} fill={barColor(d)}
                    opacity={selected && selected !== d.country_code ? 0.3 : 1}
                    style={{ cursor: 'pointer' }}
                    onClick={() => {
                      onSelect(d.country_code === selected ? null : d.country_code);
                      if (onFilterFeed) onFilterFeed(d.country_code === selected ? undefined : d.country_code);
                    }}
                  />
                ))}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>

        {/* Tableau détail */}
        <div className="card overflow-hidden">
          <div className="px-3 py-2.5 flex items-center justify-between" style={{ borderBottom: '1px solid var(--border)' }}>
            <p className="text-[11px] font-medium" style={{ color: 'var(--text-secondary)' }}>Détail par pays</p>
            {selected && (
              <button className="text-[10px]" style={{ color: 'var(--accent)' }} onClick={() => onSelect(null)}>
                Réinitialiser ×
              </button>
            )}
          </div>
          <div className="overflow-y-auto" style={{ maxHeight: 360 }}>
            <table className="data-table w-full text-[10px]">
              <thead>
                <tr>
                  <th>Pays</th><th className="text-right">Uniq.</th>
                  <th className="text-right">Obs.</th><th className="text-right">Crit.</th>
                  <th className="text-right">Taux%</th>
                </tr>
              </thead>
              <tbody>
                {[...data]
                  .sort((a, b) => sortBy === 'critical_rate'
                    ? (b.critical_rate ?? -1) - (a.critical_rate ?? -1)
                    : b.malicious - a.malicious)
                  .map(d => (
                  <tr key={d.country_code}
                    onClick={() => {
                      onSelect(d.country_code === selected ? null : d.country_code);
                      if (onFilterFeed) onFilterFeed(d.country_code === selected ? undefined : d.country_code);
                    }}
                    style={{ cursor: 'pointer', background: d.country_code === selected ? 'var(--accent-light)' : undefined }}>
                    <td>
                      <div className="flex items-center gap-1">
                        <span className="font-mono font-semibold" style={{ color: 'var(--text-muted)' }}>{d.country_code}</span>
                        <span className="truncate max-w-[60px]" style={{ color: 'var(--text-primary)' }}>{d.country}</span>
                      </div>
                    </td>
                    <td className="text-right" style={{ color: 'var(--text-muted)' }}>{d.total}</td>
                    <td className="text-right" style={{ color: 'var(--text-disabled)' }}>{d.observations || d.total}</td>
                    <td className="text-right font-semibold" style={{ color: d.critical > 0 ? '#dc2626' : 'var(--text-disabled)' }}>{d.critical}</td>
                    <td className="text-right font-mono">
                      {!d.sample_sufficient ? <span style={{ color: '#475569' }}>—</span>
                        : <span style={{ color: d.critical_rate >= 75 ? '#dc2626' : d.critical_rate >= 40 ? '#ea580c' : d.critical_rate > 0 ? '#ca8a04' : 'var(--text-disabled)', fontWeight: d.critical_rate >= 40 ? 700 : 400 }}>
                            {d.critical_rate}%
                          </span>}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </div>

      {/* Corrélations cross-pays */}
      {data.some(d => d.correlated_countries?.length > 0) && (
        <div className="card p-3">
          <p className="text-[10px] font-semibold uppercase tracking-wider mb-2" style={{ color: 'var(--text-muted)' }}>
            Corrélations infrastructure cross-pays
          </p>
          <div className="flex flex-wrap gap-2">
            {data.filter(d => d.correlated_countries?.length > 0).flatMap(d =>
              d.correlated_countries.map(peer => (
                <span key={`${d.country_code}-${peer}`} className="text-[10px] px-2 py-1 rounded"
                  style={{ background: '#f59e0b11', border: '1px solid #f59e0b33', color: '#92400e' }}>
                  <b>{d.country_code} ↔ {peer}</b>{' '}
                  <span style={{ opacity: 0.8 }}>{d.correlation_type?.replace('_', ' ') || 'infra liée'}</span>
                </span>
              ))
            )}
          </div>
        </div>
      )}
    </div>
  );
}

// ── Recherche IOC (inchangé) ─────────────────────────────────────────────────
// ── Panneau latéral fiche IOC ─────────────────────────────────────────────────
function IocDetailPanel({ value, onClose }) {
  const [data, setData]   = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  const navigate = useNavigate();

  const SOURCE_LABELS = {
    virustotal: 'VirusTotal', shodan: 'Shodan', abuseipdb: 'AbuseIPDB',
    alienvault_otx: 'AlienVault OTX', whois: 'WHOIS', urlhaus: 'URLhaus',
    email_osint: 'Email OSINT', username_osint: 'Sherlock', phone_osint: 'Phone',
  };

  useEffect(() => {
    if (!value) return;
    setLoading(true); setError(null); setData(null);
    getThreatIntelIoc(value)
      .then(d => setData(d))
      .catch(() => setError('Impossible de charger la fiche IOC.'))
      .finally(() => setLoading(false));
  }, [value]);

  const level = data?.risk_level || (data?.risk_score != null ? riskLevel(data.risk_score) : 'UNKNOWN');
  const levelColor = RISK_COLORS[level] || '#6b7280';

  return (
    <>
      {/* Overlay */}
      <div
        onClick={onClose}
        style={{
          position: 'fixed', inset: 0, zIndex: 40,
          background: 'rgba(0,0,0,0.35)', backdropFilter: 'blur(2px)',
        }}
      />

      {/* Drawer */}
      <div style={{
        position: 'fixed', top: 0, right: 0, bottom: 0, zIndex: 50,
        width: 'min(440px, 92vw)',
        background: 'var(--bg-surface)',
        borderLeft: '1px solid var(--border)',
        boxShadow: '-8px 0 32px rgba(0,0,0,0.18)',
        display: 'flex', flexDirection: 'column',
        overflowY: 'auto',
      }}>
        {/* Header */}
        <div style={{
          padding: '14px 16px 12px',
          borderBottom: '1px solid var(--border)',
          background: 'var(--bg-base)',
          position: 'sticky', top: 0, zIndex: 10,
        }}>
          <div style={{ display: 'flex', alignItems: 'flex-start', justifyContent: 'space-between', gap: 8 }}>
            <div style={{ minWidth: 0 }}>
              <p style={{ fontSize: 9, textTransform: 'uppercase', letterSpacing: '0.08em', color: 'var(--text-muted)', marginBottom: 4 }}>
                Fiche IOC
              </p>
              <p style={{ fontSize: 13, fontWeight: 700, fontFamily: 'monospace', color: 'var(--text-primary)', wordBreak: 'break-all' }}>
                {value}
              </p>
            </div>
            <button onClick={onClose} style={{
              flexShrink: 0, width: 26, height: 26, borderRadius: 6,
              background: 'var(--bg-surface)', border: '1px solid var(--border)',
              color: 'var(--text-muted)', cursor: 'pointer', fontSize: 15, lineHeight: 1,
              display: 'flex', alignItems: 'center', justifyContent: 'center',
            }}>×</button>
          </div>

          {/* Score + niveau inline */}
          {data && !loading && (
            <div style={{ display: 'flex', alignItems: 'center', gap: 10, marginTop: 10 }}>
              <span style={{
                fontSize: 22, fontWeight: 900, fontFamily: 'monospace',
                color: levelColor, lineHeight: 1,
              }}>
                {data.risk_score != null ? Number(data.risk_score).toFixed(1) : '—'}
              </span>
              <span style={{ fontSize: 10, color: 'var(--text-muted)', marginTop: 2 }}>/&nbsp;100</span>
              <span style={{
                fontSize: 10, fontWeight: 700, padding: '2px 9px', borderRadius: 12,
                background: `${levelColor}18`, color: levelColor, border: `1px solid ${levelColor}44`,
                textTransform: 'uppercase', letterSpacing: '0.06em',
              }}>{level}</span>
              {data.type && (
                <span style={{
                  fontSize: 10, fontWeight: 600, padding: '2px 8px', borderRadius: 10,
                  background: 'var(--bg-base)', color: 'var(--text-muted)',
                  border: '1px solid var(--border)', textTransform: 'uppercase',
                }}>{data.type}</span>
              )}
            </div>
          )}
        </div>

        {/* Content */}
        <div style={{ flex: 1, padding: '12px 16px', display: 'flex', flexDirection: 'column', gap: 14 }}>
          {loading && (
            <div style={{ padding: '32px 0', textAlign: 'center' }}>
              <LoadingSpinner />
            </div>
          )}
          {error && <p style={{ fontSize: 11, color: '#dc2626', textAlign: 'center', padding: '16px 0' }}>{error}</p>}

          {data && !loading && (
            <>
              {/* Géolocalisation + infrastructure */}
              {(data.osint_context?.country || data.osint_context?.isp || data.ioc_node?.org || data.ioc_node?.asn) && (
                <section>
                  <p style={{ fontSize: 9, textTransform: 'uppercase', letterSpacing: '0.08em', fontWeight: 700, color: 'var(--text-muted)', marginBottom: 6 }}>
                    Géolocalisation &amp; Infrastructure
                  </p>
                  <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '6px 12px' }}>
                    {[
                      ['Pays',       data.osint_context?.country],
                      ['Hébergeur',  data.osint_context?.isp || data.ioc_node?.org],
                      ['ASN',        data.ioc_node?.asn],
                      ['TOR',        data.osint_context?.is_tor ? 'Nœud TOR détecté' : null],
                    ].filter(([, v]) => v).map(([k, v]) => (
                      <div key={k}>
                        <p style={{ fontSize: 9, color: 'var(--text-disabled)', marginBottom: 1 }}>{k}</p>
                        <p style={{ fontSize: 11, fontWeight: 600, color: 'var(--text-secondary)' }}>{String(v)}</p>
                      </div>
                    ))}
                  </div>
                </section>
              )}

              {/* Observations */}
              <section>
                <p style={{ fontSize: 9, textTransform: 'uppercase', letterSpacing: '0.08em', fontWeight: 700, color: 'var(--text-muted)', marginBottom: 6 }}>
                  Observations
                </p>
                <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr 1fr', gap: '6px 12px' }}>
                  {[
                    ['Première obs.', data.first_seen?.slice(0, 10)],
                    ['Dernière obs.', data.last_seen?.slice(0, 10)],
                    ['Investigations', data.investigation_count],
                  ].map(([k, v]) => (
                    <div key={k}>
                      <p style={{ fontSize: 9, color: 'var(--text-disabled)', marginBottom: 1 }}>{k}</p>
                      <p style={{ fontSize: 11, fontWeight: 600, color: 'var(--text-secondary)' }}>{v ?? '—'}</p>
                    </div>
                  ))}
                </div>
              </section>

              {/* Indicateurs OSINT */}
              {data.osint_context && (
                <section>
                  <p style={{ fontSize: 9, textTransform: 'uppercase', letterSpacing: '0.08em', fontWeight: 700, color: 'var(--text-muted)', marginBottom: 6 }}>
                    Indicateurs OSINT
                  </p>
                  <div style={{ display: 'flex', flexDirection: 'column', gap: 5 }}>
                    {[
                      ['VirusTotal',       data.osint_context.vt_malicious != null ? `${data.osint_context.vt_malicious} moteurs positifs` : null],
                      ['AbuseIPDB',        data.osint_context.abuse_score != null ? `${data.osint_context.abuse_score}/100` : null],
                      ['OTX pulses',       data.osint_context.otx_pulses != null ? String(data.osint_context.otx_pulses) : null],
                      ['Famille malware',  data.osint_context.malware_family],
                      ['Vulnérabilités',   data.osint_context.vuln_count != null ? `${data.osint_context.vuln_count} CVE` : null],
                    ].filter(([, v]) => v).map(([k, v]) => (
                      <div key={k} style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'baseline', gap: 8 }}>
                        <span style={{ fontSize: 10, color: 'var(--text-disabled)', flexShrink: 0 }}>{k}</span>
                        <span style={{ fontSize: 11, fontWeight: 600, color: 'var(--text-secondary)', textAlign: 'right' }}>{v}</span>
                      </div>
                    ))}
                  </div>
                </section>
              )}

              {/* Sources */}
              {data.sources?.length > 0 && (
                <section>
                  <p style={{ fontSize: 9, textTransform: 'uppercase', letterSpacing: '0.08em', fontWeight: 700, color: 'var(--text-muted)', marginBottom: 6 }}>
                    Sources ({data.sources.length})
                  </p>
                  <div style={{ display: 'flex', flexWrap: 'wrap', gap: 5 }}>
                    {data.sources.map(s => (
                      <span key={s.source} style={{
                        fontSize: 10, padding: '2px 8px', borderRadius: 8,
                        background: 'var(--bg-base)', border: '1px solid var(--border)',
                        color: 'var(--text-secondary)',
                      }}>
                        {SOURCE_LABELS[s.source] || s.source}
                      </span>
                    ))}
                  </div>
                </section>
              )}

              {/* Analyse LLM */}
              {data.llm_summary && (
                <section>
                  <p style={{ fontSize: 9, textTransform: 'uppercase', letterSpacing: '0.08em', fontWeight: 700, color: 'var(--text-muted)', marginBottom: 6 }}>
                    Analyse
                  </p>
                  <p style={{
                    fontSize: 11, lineHeight: 1.65, padding: '8px 10px', borderRadius: 6,
                    background: 'var(--bg-base)', color: 'var(--text-secondary)',
                    border: '1px solid var(--border)',
                  }}>
                    {data.llm_summary}
                  </p>
                </section>
              )}

              {/* IOC liés */}
              {data.relations?.length > 0 && (
                <section>
                  <p style={{ fontSize: 9, textTransform: 'uppercase', letterSpacing: '0.08em', fontWeight: 700, color: 'var(--text-muted)', marginBottom: 6 }}>
                    IOC liés ({data.relations.length})
                  </p>
                  <div style={{ display: 'flex', flexDirection: 'column', gap: 4 }}>
                    {data.relations.slice(0, 8).map((r, i) => {
                      const peer = r.source_ioc === value ? r.target_ioc : r.source_ioc;
                      return (
                        <div key={i} style={{
                          display: 'flex', alignItems: 'center', gap: 6,
                          fontSize: 10, fontFamily: 'monospace',
                          padding: '4px 8px', borderRadius: 5,
                          background: 'var(--bg-base)', border: '1px solid var(--border)',
                        }}>
                          <span style={{
                            fontSize: 9, padding: '1px 6px', borderRadius: 8,
                            background: 'var(--bg-surface)', color: 'var(--text-disabled)',
                            border: '1px solid var(--border)', flexShrink: 0,
                          }}>{r.relation_type}</span>
                          <span style={{ color: 'var(--text-secondary)', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                            {peer}
                          </span>
                        </div>
                      );
                    })}
                  </div>
                </section>
              )}
            </>
          )}
        </div>

        {/* Footer */}
        {data?.found && (
          <div style={{
            padding: '10px 16px', borderTop: '1px solid var(--border)',
            background: 'var(--bg-base)', position: 'sticky', bottom: 0,
          }}>
            <button
              onClick={() => navigate(`/investigations?search=${encodeURIComponent(value)}`)}
              style={{
                fontSize: 11, color: 'var(--accent)', background: 'none',
                border: 'none', cursor: 'pointer', padding: 0,
              }}>
              Voir les investigations →
            </button>
          </div>
        )}
      </div>
    </>
  );
}

// ── Recherche IOC ─────────────────────────────────────────────────────────────
function IocSearch() {
  const navigate = useNavigate();
  const [query, setQuery]   = useState('');
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError]   = useState(null);

  async function search(e) {
    e.preventDefault();
    if (!query.trim()) return;
    setLoading(true); setError(null); setResult(null);
    try {
      const data = await getThreatIntelIoc(query.trim());
      setResult(data);
    } catch { setError('Erreur lors de la recherche.'); }
    finally { setLoading(false); }
  }

  const SOURCE_LABELS = {
    virustotal: 'VirusTotal', shodan: 'Shodan', abuseipdb: 'AbuseIPDB',
    alienvault_otx: 'AlienVault OTX', whois: 'WHOIS', urlhaus: 'URLhaus',
    email_osint: 'Email OSINT', username_osint: 'Sherlock', phone_osint: 'Phone',
  };

  return (
    <div className="space-y-3">
      <form onSubmit={search} className="flex gap-2">
        <div className="relative flex-1">
          <svg className="absolute left-2.5 top-1/2 -translate-y-1/2 w-3.5 h-3.5"
            style={{ color: 'var(--text-muted)' }} fill="none" stroke="currentColor" viewBox="0 0 24 24">
            <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2}
              d="M21 21l-6-6m2-5a7 7 0 11-14 0 7 7 0 0114 0z" />
          </svg>
          <input type="text" value={query} onChange={e => setQuery(e.target.value)}
            placeholder="IP, domaine, URL, hash…"
            className="t-input-field pl-8 text-xs font-mono" />
        </div>
        <button type="submit" className="btn-primary" disabled={loading}>
          {loading ? 'Recherche…' : 'Rechercher'}
        </button>
      </form>

      {error && <p className="text-xs" style={{ color: '#dc2626' }}>{error}</p>}

      {result && !result.found && (
        <div className="card p-4 text-center">
          <p className="text-xs" style={{ color: 'var(--text-muted)' }}>
            Aucune investigation trouvée pour <span className="font-mono">{query}</span>
          </p>
        </div>
      )}

      {result?.found && (
        <div className="card overflow-hidden">
          <div className="px-4 py-3 flex items-center justify-between"
            style={{ borderBottom: '1px solid var(--border)', background: 'var(--bg-base)' }}>
            <div className="flex items-center gap-3 min-w-0">
              <span className="font-mono text-sm font-semibold truncate" style={{ color: 'var(--text-primary)' }}>{result.value}</span>
              <span className="text-[10px] font-semibold uppercase px-2 py-0.5 rounded"
                style={{ background: 'var(--bg-surface)', color: 'var(--text-muted)', border: '1px solid var(--border)' }}>
                {result.type}
              </span>
              <RiskBadge level={result.risk_level || riskLevel(result.risk_score)} />
            </div>
            {result.risk_score != null && (
              <span className="font-mono font-bold text-sm flex-shrink-0"
                style={{ color: RISK_COLORS[result.risk_level || riskLevel(result.risk_score)] }}>
                {Number(result.risk_score).toFixed(1)} / 100
              </span>
            )}
          </div>
          <div className="p-4 grid grid-cols-1 md:grid-cols-2 gap-4">
            <div>
              <p className="text-[10px] uppercase tracking-wider font-semibold mb-2" style={{ color: 'var(--text-muted)' }}>
                Contexte OSINT
              </p>
              <div className="space-y-1.5">
                {[
                  ['Pays', result.osint_context?.country],
                  ['ISP', result.osint_context?.isp],
                  ['VT détections', result.osint_context?.vt_malicious],
                  ['AbuseIPDB', result.osint_context?.abuse_score != null ? `${result.osint_context.abuse_score}/100` : null],
                  ['OTX pulses', result.osint_context?.otx_pulses],
                  ['Famille malware', result.osint_context?.malware_family],
                  ['Nœud TOR', result.osint_context?.is_tor ? 'Oui' : null],
                ].filter(([, v]) => v != null && v !== '').map(([k, v]) => (
                  <div key={k} className="flex justify-between items-baseline gap-2">
                    <span className="text-[10px]" style={{ color: 'var(--text-disabled)' }}>{k}</span>
                    <span className="text-[11px] font-medium text-right" style={{ color: 'var(--text-secondary)' }}>{String(v)}</span>
                  </div>
                ))}
              </div>
            </div>
            <div>
              <p className="text-[10px] uppercase tracking-wider font-semibold mb-2" style={{ color: 'var(--text-muted)' }}>
                Sources ({result.sources.length})
              </p>
              <div className="flex flex-wrap gap-1.5 mb-3">
                {result.sources.map(s => (
                  <span key={s.source} className="text-[10px] px-2 py-0.5 rounded"
                    style={{ background: 'var(--bg-base)', border: '1px solid var(--border)', color: 'var(--text-secondary)' }}>
                    {SOURCE_LABELS[s.source] || s.source}
                  </span>
                ))}
              </div>
              <p className="text-[10px] uppercase tracking-wider font-semibold mb-1" style={{ color: 'var(--text-muted)' }}>Observé</p>
              <p className="text-[11px]" style={{ color: 'var(--text-secondary)' }}>
                Premier : {result.first_seen?.slice(0, 10)}<br />
                Dernier : {result.last_seen?.slice(0, 10)}<br />
                Investigations : {result.investigation_count}
              </p>
            </div>
            {result.llm_summary && (
              <div className="md:col-span-2">
                <p className="text-[10px] uppercase tracking-wider font-semibold mb-1.5" style={{ color: 'var(--text-muted)' }}>Analyse</p>
                <p className="text-xs leading-relaxed p-3 rounded"
                  style={{ background: 'var(--bg-base)', color: 'var(--text-secondary)', border: '1px solid var(--border)' }}>
                  {result.llm_summary}
                </p>
              </div>
            )}
            {result.relations?.length > 0 && (
              <div className="md:col-span-2">
                <p className="text-[10px] uppercase tracking-wider font-semibold mb-2" style={{ color: 'var(--text-muted)' }}>
                  Relations IOC ({result.relations.length})
                </p>
                <div className="space-y-1">
                  {result.relations.slice(0, 6).map((r, i) => (
                    <div key={i} className="flex items-center gap-2 text-[10px] font-mono" style={{ color: 'var(--text-muted)' }}>
                      <span style={{ color: 'var(--text-secondary)' }}>{r.source_ioc}</span>
                      <span className="px-1.5 py-0.5 rounded" style={{ background: 'var(--bg-base)', border: '1px solid var(--border)' }}>
                        {r.relation_type}
                      </span>
                      <span style={{ color: 'var(--text-secondary)' }}>{r.target_ioc}</span>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>
          <div className="px-4 py-2.5 flex justify-end" style={{ borderTop: '1px solid var(--border)' }}>
            <button onClick={() => navigate(`/investigations?search=${encodeURIComponent(result.value)}`)}
              className="text-[10px]" style={{ color: 'var(--accent)' }}>
              Voir les investigations →
            </button>
          </div>
        </div>
      )}
    </div>
  );
}

// ── Exposition de l'entreprise ────────────────────────────────────────────────
function CorrelationSection({ data, loading }) {
  const [selectedIoc, setSelectedIoc] = useState(null);

  if (loading) return <div className="card p-6 text-center"><LoadingSpinner /></div>;
  if (!data) return null;

  const s = data.summary;

  return (
    <div className="space-y-3">
      <div className="card p-3" style={{ borderLeft: '3px solid var(--accent)' }}>
        <p className="text-[11px]" style={{ color: 'var(--text-secondary)' }}>
          Cette vue croise les menaces détectées lors de vos analyses avec les actifs
          sous surveillance. Elle identifie si des actifs de votre périmètre partagent
          une infrastructure avec des IOC connus.
        </p>
      </div>

      {/* KPIs — uniquement les métriques d'exposition pertinentes */}
      <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
        {[
          { label: 'Actifs exposés',       value: s.exposed_assets,              warn: s.exposed_assets > 0,       tip: 'Actifs partageant une infra avec un IOC' },
          { label: 'Actifs à risque ≥50',  value: s.monitored_targets_at_risk,   warn: s.monitored_targets_at_risk > 0, tip: 'Score ≥ 50' },
          { label: 'Confirmés ≥2 sources', value: s.multi_source_confirmed,      warn: s.multi_source_confirmed > 0, tip: 'IOC corroborés par plusieurs sources indépendantes' },
          { label: 'Liens infrastructure', value: s.total_ioc_relations,         tip: 'Relations ioc_relations en base' },
        ].map(({ label, value, warn, tip }) => (
          <div key={label} className="card px-3 py-3" title={tip}>
            <p className="text-[10px] uppercase tracking-wider mb-1" style={{ color: 'var(--text-muted)' }}>{label}</p>
            <p className="text-2xl font-bold font-mono tabular-nums"
              style={{ color: warn ? '#ea580c' : 'var(--text-primary)' }}>
              {value ?? '—'}
            </p>
          </div>
        ))}
      </div>

      {/* Actifs surveillés exposés */}
      {data.monitored_targets?.length > 0 && (
        <div className="card overflow-hidden">
          <div className="px-4 py-2.5" style={{ borderBottom: '1px solid var(--border)' }}>
            <p className="text-[11px] font-medium" style={{ color: 'var(--text-secondary)' }}>
              Actifs surveillés — exposition IOC
            </p>
            <p className="text-[10px] mt-0.5" style={{ color: 'var(--text-muted)' }}>
              {data.monitored_targets.length} actif{data.monitored_targets.length > 1 ? 's' : ''} ·{' '}
              {s.exposed_assets} exposé{s.exposed_assets !== 1 ? 's' : ''} ·{' '}
              {s.monitored_targets_at_risk} à risque
            </p>
          </div>
          <div className="overflow-x-auto">
            <table className="data-table w-full">
              <thead>
                <tr>
                  <th>Actif</th><th>Type</th><th>Score</th><th>Niveau</th><th>Liens IOC</th>
                </tr>
              </thead>
              <tbody>
                {[...data.monitored_targets]
                  .sort((a, b) => (b.last_score ?? 0) - (a.last_score ?? 0))
                  .map((t, i) => (
                    <tr key={i}>
                      <td className="font-mono text-xs max-w-[200px]">
                        <span className="truncate block" style={{ color: 'var(--text-primary)' }}>{t.value}</span>
                      </td>
                      <td>
                        <span className="text-[10px] uppercase px-1.5 py-0.5 rounded"
                          style={{ background: 'var(--bg-base)', border: '1px solid var(--border)', color: 'var(--text-muted)' }}>
                          {t.type}
                        </span>
                      </td>
                      <td>
                        <span className="text-xs font-mono font-semibold"
                          style={{ color: RISK_COLORS[t.risk_level || riskLevel(t.last_score)] }}>
                          {t.last_score != null ? Number(t.last_score).toFixed(1) : '—'}
                        </span>
                      </td>
                      <td><RiskBadge level={t.risk_level || riskLevel(t.last_score)} /></td>
                      <td>
                        {t.ioc_links > 0
                          ? <span className="text-[10px] font-semibold" style={{ color: '#ea580c' }}>🔗 {t.ioc_links}</span>
                          : <span style={{ color: 'var(--text-disabled)', fontSize: 10 }}>—</span>}
                      </td>
                    </tr>
                  ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-3">
        {/* IOC confirmés multi-sources */}
        <div className="card overflow-hidden">
          <div className="px-4 py-2.5" style={{ borderBottom: '1px solid var(--border)' }}>
            <p className="text-[11px] font-medium" style={{ color: 'var(--text-secondary)' }}>
              Menaces confirmées par plusieurs sources OSINT
            </p>
            <p className="text-[10px] mt-0.5" style={{ color: 'var(--text-muted)' }}>
              IOC détectés indépendamment par ≥2 sources — confiance élevée
            </p>
          </div>
          {data.multi_source_ioc.length === 0
            ? <p className="p-4 text-xs text-center" style={{ color: 'var(--text-disabled)' }}>
                Aucun IOC confirmé par plusieurs sources.
              </p>
            : data.multi_source_ioc.slice(0, 10).map((ioc, i) => (
                <div key={i}
                  className="px-4 py-2.5 flex items-center justify-between gap-3"
                  style={{ borderBottom: '1px solid var(--border)' }}>
                  <div className="min-w-0 flex-1">
                    <p className="text-xs font-mono truncate" style={{ color: 'var(--text-primary)' }}>{ioc.value}</p>
                    <p className="text-[10px]" style={{ color: 'var(--text-muted)' }}>
                      {ioc.n_sources} sources · {ioc.type}
                    </p>
                  </div>
                  <div className="flex items-center gap-2 flex-shrink-0">
                    <ConfidenceBadge level={ioc.confidence} />
                    <RiskBadge level={ioc.risk_level || riskLevel(ioc.risk_score)} />
                    <button
                      onClick={() => setSelectedIoc(ioc.value)}
                      style={{
                        fontSize: 10, color: 'var(--accent)', background: 'none',
                        border: '1px solid var(--accent-border)', borderRadius: 5,
                        padding: '1px 7px', cursor: 'pointer',
                      }}>
                      Fiche
                    </button>
                  </div>
                </div>
              ))}
        </div>

        {/* Familles malware */}
        <div className="card overflow-hidden">
          <div className="px-4 py-2.5" style={{ borderBottom: '1px solid var(--border)' }}>
            <p className="text-[11px] font-medium" style={{ color: 'var(--text-secondary)' }}>
              Familles de malware détectées
            </p>
            <p className="text-[10px] mt-0.5" style={{ color: 'var(--text-muted)' }}>
              Catégories de menaces sur les cibles analysées
            </p>
          </div>
          {data.malware_families.length === 0
            ? <p className="p-4 text-xs text-center" style={{ color: 'var(--text-disabled)' }}>
                Aucune famille de malware identifiée.
              </p>
            : data.malware_families.map((f, i) => (
                <div key={i} className="px-4 py-2 flex items-center justify-between gap-3"
                  style={{ borderBottom: '1px solid var(--border)' }}>
                  <p className="text-xs font-medium" style={{ color: 'var(--text-primary)' }}>{f.family}</p>
                  <div className="flex items-center gap-2 flex-shrink-0">
                    <span className="text-[10px]" style={{ color: 'var(--text-muted)' }}>
                      {f.count} cible{f.count > 1 ? 's' : ''}
                    </span>
                    {f.max_score != null && (
                      <span className="text-[10px] font-mono"
                        style={{ color: RISK_COLORS[riskLevel(f.max_score)] }}>
                        max {f.max_score.toFixed(0)}
                      </span>
                    )}
                  </div>
                </div>
              ))}
        </div>
      </div>

      {/* Panneau fiche IOC */}
      {selectedIoc && (
        <IocDetailPanel value={selectedIoc} onClose={() => setSelectedIoc(null)} />
      )}
    </div>
  );
}
function IocFeedTable({ data, loading, filter, onFilterChange }) {
  const [selectedIoc, setSelectedIoc] = useState(null);

  const TYPE_COLORS = {
    ip: '#1d4ed8', domain: '#7c3aed', url: '#0891b2',
    hash: '#9333ea', email: '#d97706', username: '#6b7280',
  };

  // Pays disponibles dans les données actuelles
  const countries = useMemo(() => {
    const set = new Set((data || []).map(d => d.country).filter(Boolean));
    return Array.from(set).sort();
  }, [data]);

  if (loading) return <div className="card p-6 text-center"><LoadingSpinner /></div>;

  return (
    <div className="space-y-3">
      {/* Filtres */}
      <div className="card p-3 flex flex-wrap gap-3 items-center">
        {/* Score min */}
        <div className="flex items-center gap-2">
          <span className="text-xs" style={{ color: 'var(--text-muted)' }}>Score min :</span>
          {[0, 25, 50, 75].map(v => (
            <button key={v} onClick={() => onFilterChange({ ...filter, min_score: v })}
              className="px-2.5 py-1 rounded text-[10px] font-medium"
              style={{
                background: filter.min_score === v ? 'var(--accent-light)' : 'var(--bg-surface)',
                color:      filter.min_score === v ? 'var(--accent)' : 'var(--text-muted)',
                border: `1px solid ${filter.min_score === v ? 'var(--accent-border)' : 'var(--border)'}`,
              }}>
              {v === 0 ? 'Tous' : `≥ ${v}`}
            </button>
          ))}
        </div>

        {/* Type */}
        <div className="flex items-center gap-2">
          <span className="text-xs" style={{ color: 'var(--text-muted)' }}>Type :</span>
          {['', 'ip', 'domain', 'url', 'hash'].map(t => (
            <button key={t} onClick={() => onFilterChange({ ...filter, target_type: t })}
              className="px-2.5 py-1 rounded text-[10px] font-medium"
              style={{
                background: filter.target_type === t ? 'var(--accent-light)' : 'var(--bg-surface)',
                color:      filter.target_type === t ? 'var(--accent)' : 'var(--text-muted)',
                border: `1px solid ${filter.target_type === t ? 'var(--accent-border)' : 'var(--border)'}`,
              }}>
              {t === '' ? 'Tous' : t.toUpperCase()}
            </button>
          ))}
        </div>

        {/* Niveau */}
        <div className="flex items-center gap-2">
          <span className="text-xs" style={{ color: 'var(--text-muted)' }}>Niveau :</span>
          {['', 'CRITICAL', 'HIGH', 'MEDIUM', 'LOW'].map(l => (
            <button key={l} onClick={() => onFilterChange({ ...filter, risk_level: l })}
              className="px-2.5 py-1 rounded text-[10px] font-medium"
              style={{
                background: filter.risk_level === l ? 'var(--accent-light)' : 'var(--bg-surface)',
                color:      filter.risk_level === l ? (RISK_COLORS[l] || 'var(--accent)') : 'var(--text-muted)',
                border: `1px solid ${filter.risk_level === l ? 'var(--accent-border)' : 'var(--border)'}`,
              }}>
              {l === '' ? 'Tous' : l}
            </button>
          ))}
        </div>

        {/* Sources min */}
        <div className="flex items-center gap-2">
          <span className="text-xs" style={{ color: 'var(--text-muted)' }}>Sources min :</span>
          {[0, 1, 2, 3].map(n => (
            <button key={n} onClick={() => onFilterChange({ ...filter, min_sources: n })}
              className="px-2.5 py-1 rounded text-[10px] font-medium"
              style={{
                background: (filter.min_sources || 0) === n ? 'var(--accent-light)' : 'var(--bg-surface)',
                color:      (filter.min_sources || 0) === n ? 'var(--accent)' : 'var(--text-muted)',
                border: `1px solid ${(filter.min_sources || 0) === n ? 'var(--accent-border)' : 'var(--border)'}`,
              }}>
              {n === 0 ? 'Tous' : `≥${n}`}
            </button>
          ))}
        </div>

        {/* Pays */}
        {countries.length > 0 && (
          <div className="flex items-center gap-2">
            <span className="text-xs" style={{ color: 'var(--text-muted)' }}>Pays :</span>
            <select className="input text-[10px] px-2 py-1"
              value={filter.country || ''}
              onChange={e => onFilterChange({ ...filter, country: e.target.value || undefined })}>
              <option value="">Tous</option>
              {countries.map(c => <option key={c} value={c}>{c}</option>)}
            </select>
          </div>
        )}
      </div>

      {(!data || data.length === 0) ? (
        <div className="card p-8 text-center">
          <p className="text-xs" style={{ color: 'var(--text-muted)' }}>
            Aucun IOC extrait — lancez une analyse pour alimenter ce flux.
          </p>
        </div>
      ) : (
        <div className="card overflow-hidden">
          <div className="px-4 py-2" style={{ borderBottom: '1px solid var(--border)' }}>
            <p className="text-[10px]" style={{ color: 'var(--text-muted)' }}>
              {data.length} IOC uniques affichés
            </p>
          </div>
          <div className="overflow-x-auto">
            <table className="data-table w-full">
              <thead>
                <tr>
                  <th>IOC</th><th>Type</th><th>Score</th><th>Niveau</th>
                  <th>Pays</th><th>Malware</th><th>Sources</th>
                  <th>Confiance</th><th>1ère obs.</th><th>Dernière obs.</th>
                </tr>
              </thead>
              <tbody>
                {data.map((ioc, i) => (
                  <tr key={i}
                    onClick={() => setSelectedIoc(ioc.value)}
                    style={{ cursor: 'pointer' }}
                    className="hover:bg-[var(--bg-base)]"
                  >
                    <td className="font-mono text-xs max-w-[160px]">
                      <span className="truncate block" style={{ color: 'var(--accent)' }}>{ioc.value}</span>
                    </td>
                    <td>
                      <span className="text-[10px] font-semibold uppercase px-1.5 py-0.5 rounded"
                        style={{ background: `${TYPE_COLORS[ioc.type] || '#6b7280'}20`, color: TYPE_COLORS[ioc.type] || '#6b7280' }}>
                        {ioc.type}
                      </span>
                    </td>
                    <td>
                      <span className="text-xs font-mono font-semibold"
                        style={{ color: RISK_COLORS[ioc.risk_level || riskLevel(ioc.risk_score)] }}>
                        {ioc.risk_score != null ? Number(ioc.risk_score).toFixed(1) : '—'}
                      </span>
                    </td>
                    <td><RiskBadge level={ioc.risk_level || riskLevel(ioc.risk_score)} /></td>
                    <td className="text-xs" style={{ color: 'var(--text-muted)' }}>{ioc.country || '—'}</td>
                    <td className="text-xs max-w-[100px]">
                      <span className="truncate block" style={{ color: 'var(--text-secondary)' }}>{ioc.malware_family || '—'}</span>
                    </td>
                    <td className="text-xs font-mono" style={{ color: 'var(--text-muted)' }}>{ioc.n_sources}</td>
                    <td><ConfidenceBadge level={ioc.confidence || 'Faible'} /></td>
                    <td className="text-xs whitespace-nowrap" style={{ color: 'var(--text-disabled)' }}>
                      {ioc.first_seen?.slice(0, 10) || '—'}
                    </td>
                    <td className="text-xs whitespace-nowrap" style={{ color: 'var(--text-muted)' }}>
                      {ioc.date?.slice(0, 10) || '—'}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* Panneau fiche IOC */}
      {selectedIoc && (
        <IocDetailPanel value={selectedIoc} onClose={() => setSelectedIoc(null)} />
      )}
    </div>
  );
}

// ── Évolution temporelle ──────────────────────────────────────────────────────
function TimelineSection({ data, loading }) {
  const [days, setDays] = useState(30);

  if (loading) return <div className="card p-6 text-center"><LoadingSpinner /></div>;

  if (!data || data.length === 0) {
    return (
      <div className="card p-8 text-center">
        <p className="text-xs" style={{ color: 'var(--text-muted)' }}>
          Données insuffisantes pour l'évolution temporelle — lancez des analyses sur plusieurs jours.
        </p>
      </div>
    );
  }

  const CustomTooltip = ({ active, payload, label }) => {
    if (!active || !payload?.length) return null;
    return (
      <div style={{ background: 'var(--bg-surface)', border: '1px solid var(--border)', borderRadius: 6, padding: '9px 12px', fontSize: 11 }}>
        <p style={{ fontWeight: 700, color: 'var(--text-primary)', marginBottom: 5 }}>{label}</p>
        {payload.map(p => (
          <p key={p.dataKey} style={{ color: p.color, marginBottom: 2 }}>
            {p.name} : <b>{p.value}</b>
          </p>
        ))}
      </div>
    );
  };

  return (
    <div className="space-y-3">
      <div className="card p-4">
        <div className="flex items-center justify-between mb-3 flex-wrap gap-2">
          <p className="text-[11px] font-medium" style={{ color: 'var(--text-secondary)' }}>
            Évolution temporelle des IOC
          </p>
          <div className="flex items-center gap-2">
            <span className="text-xs" style={{ color: 'var(--text-muted)' }}>Période :</span>
            {[7, 14, 30, 90].map(d => (
              <button key={d} onClick={() => setDays(d)}
                className="px-2.5 py-1 rounded text-[10px] font-medium"
                style={{
                  background: days === d ? 'var(--accent-light)' : 'var(--bg-surface)',
                  color:      days === d ? 'var(--accent)' : 'var(--text-muted)',
                  border: `1px solid ${days === d ? 'var(--accent-border)' : 'var(--border)'}`,
                }}>
                {d}j
              </button>
            ))}
          </div>
        </div>
        <ResponsiveContainer width="100%" height={260}>
          <LineChart data={data} margin={{ top: 5, right: 20, bottom: 5, left: 0 }}>
            <XAxis dataKey="date" tick={{ fontSize: 9, fill: 'var(--text-disabled)' }}
              axisLine={false} tickLine={false}
              tickFormatter={v => v?.slice(5)} />
            <YAxis tick={{ fontSize: 9, fill: 'var(--text-disabled)' }}
              axisLine={false} tickLine={false} />
            <Tooltip content={<CustomTooltip />} />
            <Legend iconSize={8} wrapperStyle={{ fontSize: 10 }} />
            <Line type="monotone" dataKey="new_ioc"         name="Nouveaux IOC"    stroke="#1d4ed8" strokeWidth={2} dot={false} />
            <Line type="monotone" dataKey="critical_ioc"    name="IOC critiques"   stroke="#dc2626" strokeWidth={2} dot={false} />
            <Line type="monotone" dataKey="multi_confirmed" name="Confirmés 2+ src" stroke="#16a34a" strokeWidth={2} dot={false} strokeDasharray="4 2" />
            <Line type="monotone" dataKey="observations"    name="Observations"    stroke="#ca8a04" strokeWidth={1.5} dot={false} strokeDasharray="2 3" />
          </LineChart>
        </ResponsiveContainer>
        <p className="text-[9px] mt-1" style={{ color: 'var(--text-disabled)' }}>
          IOC uniques ≠ Observations — un même IOC peut apparaître dans plusieurs observations
        </p>
      </div>
    </div>
  );
}

// ── Page principale ───────────────────────────────────────────────────────────
export default function ThreatIntel() {
  const [geoData,      setGeoData]      = useState([]);
  const [corrData,     setCorrData]     = useState(null);
  const [feedData,     setFeedData]     = useState([]);
  const [statsData,    setStatsData]    = useState(null);
  const [timelineData, setTimelineData] = useState([]);

  const [geoLoading,      setGeoLoading]      = useState(true);
  const [corrLoading,     setCorrLoading]      = useState(true);
  const [feedLoading,     setFeedLoading]      = useState(true);
  const [timelineLoading, setTimelineLoading]  = useState(false);

  const [geoError,        setGeoError]        = useState(null);
  const [selectedCountry, setSelectedCountry] = useState(null);
  const [activeTab,       setActiveTab]        = useState('geo');
  const [timelineDays,    setTimelineDays]     = useState(30);

  const [feedFilter, setFeedFilter] = useState({
    min_score:   50,
    target_type: '',
    risk_level:  '',
    min_sources: 0,
    country:     undefined,
  });

  const safeGeo  = Array.isArray(geoData)  ? geoData  : [];
  const safeFeed = Array.isArray(feedData) ? feedData : [];

  // ── Loaders ──────────────────────────────────────────────────────────────
  const loadGeo = useCallback(async () => {
    setGeoLoading(true); setGeoError(null);
    try {
      const r = await getThreatIntelGeo();
      setGeoData(Array.isArray(r) ? r : []);
    } catch (e) {
      console.error('[ThreatIntel] geo:', e);
      setGeoError('Erreur de chargement des données géographiques.');
    } finally { setGeoLoading(false); }
  }, []);

  const loadCorr = useCallback(async () => {
    setCorrLoading(true);
    try {
      const r = await getThreatIntelCorrelation();
      setCorrData(r || null);
    } catch (e) { console.error('[ThreatIntel] corr:', e); }
    finally { setCorrLoading(false); }
  }, []);

  const loadFeed = useCallback(async () => {
    setFeedLoading(true);
    try {
      const params = {
        min_score:   feedFilter.min_score,
        limit:       200,
      };
      if (feedFilter.target_type) params.target_type = feedFilter.target_type;
      if (feedFilter.risk_level)  params.risk_level  = feedFilter.risk_level;
      if (feedFilter.min_sources) params.min_sources = feedFilter.min_sources;
      if (feedFilter.country)     params.country     = feedFilter.country;
      const r = await getThreatIntelFeed(params);
      setFeedData(Array.isArray(r) ? r : []);
    } catch (e) { console.error('[ThreatIntel] feed:', e); }
    finally { setFeedLoading(false); }
  }, [feedFilter]);

  const loadStats = useCallback(async () => {
    try {
      const r = await getThreatIntelStats();
      setStatsData(r);
    } catch (e) { console.error('[ThreatIntel] stats:', e); }
  }, []);

  const loadTimeline = useCallback(async () => {
    setTimelineLoading(true);
    try {
      const r = await getThreatIntelTimeline(timelineDays);
      setTimelineData(Array.isArray(r) ? r : []);
    } catch (e) { console.error('[ThreatIntel] timeline:', e); }
    finally { setTimelineLoading(false); }
  }, [timelineDays]);

  useEffect(() => { loadGeo(); loadCorr(); loadStats(); }, [loadGeo, loadCorr, loadStats]);
  useEffect(() => { loadFeed(); }, [loadFeed]);
  useEffect(() => {
    if (activeTab === 'timeline') loadTimeline();
  }, [activeTab, loadTimeline]);

  // ── KPIs globaux depuis /stats (source de vérité) ───────────────────────
  const kpiData = useMemo(() => {
    if (!statsData) return null;
    return {
      unique_ioc:          statsData.unique_ioc,
      unique_ioc_enriched: statsData.unique_ioc_enriched,
      observations:        statsData.observations,
      ioc_relations:       statsData.ioc_relations,
      multi_confirmed:     statsData.multi_source_confirmed,
      geo_countries:       statsData.geo_countries,
      critical_unique:     statsData.critical_unique,
    };
  }, [statsData]);

  // Seuil 100+ IOC
  const IOC_THRESHOLD   = 100;
  const currentIocCount = kpiData?.unique_ioc_enriched ?? kpiData?.unique_ioc ?? 0;
  const enoughData      = currentIocCount >= IOC_THRESHOLD;

  const TABS = [
    { id: 'geo',         label: 'Répartition géographique' },
    { id: 'ioc_search',  label: 'Recherche IOC' },
    { id: 'correlation', label: 'Exposition de l\'entreprise' },
    { id: 'feed',        label: 'IOC Feed' },
    { id: 'timeline',    label: 'Évolution temporelle' },
  ];

  return (
    <div className="flex flex-col h-full">
      <div className="page-header flex items-center justify-between">
        <div>
          <h1 className="text-sm font-semibold" style={{ color: 'var(--text-primary)' }}>
            Threat Intelligence
          </h1>
          <p className="text-[10px]" style={{ color: 'var(--text-muted)' }}>
            Historique et tendances des menaces détectées sur le périmètre analysé
          </p>
        </div>
        <button onClick={() => { loadGeo(); loadCorr(); loadFeed(); loadStats(); }}
          className="btn-secondary text-[11px]">
          <svg className="w-3 h-3" fill="none" stroke="currentColor" viewBox="0 0 24 24">
            <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2}
              d="M4 4v5h.582m15.356 2A8.001 8.001 0 004.582 9m0 0H9m11 11v-5h-.581m0 0a8.003 8.003 0 01-15.357-2m15.357 2H15" />
          </svg>
          Actualiser
        </button>
      </div>

      <div className="flex-1 overflow-auto p-4 space-y-4">

        {/* KPIs globaux */}
        {kpiData && (
          <div className="space-y-2">
            <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-5 gap-3">
              {[
                { label: 'IOC uniques',          value: kpiData.unique_ioc,          tip: 'Cibles distinctes analysées' },
                { label: 'IOC enrichis',          value: kpiData.unique_ioc_enriched, tip: 'IOC uniques + nœuds graphe' },
                { label: 'Confirmés 2+ sources',  value: kpiData.multi_confirmed,     warn: kpiData.multi_confirmed > 0 },
                { label: 'Liens infrastructure',  value: kpiData.ioc_relations,       tip: 'Relations ioc_relations en base' },
                { label: 'Pays sources',          value: kpiData.geo_countries },
              ].map(({ label, value, warn, tip }) => (
                <div key={label} className="card px-3 py-3" title={tip || ''}>
                  <p className="text-[10px] uppercase tracking-wider mb-1"
                    style={{ color: 'var(--text-muted)' }}>{label}</p>
                  <p className="text-xl font-bold font-mono tabular-nums"
                    style={{ color: warn ? '#dc2626' : 'var(--text-primary)' }}>
                    {value ?? '—'}
                  </p>
                </div>
              ))}
            </div>

            {/* Barre de progression IOC enrichis vs seuil 100 */}
            <div className="flex items-center gap-3 px-1">
              <span className="text-[10px] whitespace-nowrap" style={{ color: 'var(--text-muted)' }}>
                IOC enrichis :
              </span>
              <div className="flex-1 h-1.5 rounded-full overflow-hidden" style={{ background: 'var(--border)' }}>
                <div style={{
                  width: `${Math.min(100, (currentIocCount / IOC_THRESHOLD) * 100)}%`,
                  height: '100%',
                  background: enoughData ? '#16a34a' : 'var(--accent)',
                  transition: 'width .4s',
                }} />
              </div>
              <span className="text-[10px] font-mono whitespace-nowrap"
                style={{ color: enoughData ? '#16a34a' : 'var(--text-muted)' }}>
                {currentIocCount}/{IOC_THRESHOLD}
                {enoughData && ' ✓'}
              </span>
            </div>

            {!enoughData && (
              <p className="text-[10px] px-1" style={{ color: '#475569' }}>
                Les statistiques de corrélation géographique seront complètes à partir de {IOC_THRESHOLD} IOC enrichis —
                actuellement {currentIocCount}/{IOC_THRESHOLD}.
                Lancez des analyses supplémentaires pour alimenter le tableau de bord.
              </p>
            )}
          </div>
        )}

        {/* Onglets */}
        <div className="flex-shrink-0"
          style={{ borderBottom: '1px solid var(--border)', backgroundColor: 'var(--bg-surface)' }}>
          <div className="flex overflow-x-auto px-4" style={{ scrollbarWidth: 'none' }}>
            {TABS.map(tab => (
              <button key={tab.id} onClick={() => setActiveTab(tab.id)}
                className={`tab-item flex-shrink-0${activeTab === tab.id ? ' active' : ''}`}>
                {tab.label}
              </button>
            ))}
          </div>
        </div>

        {/* Contenu onglet */}
        {activeTab === 'geo' && (
          geoLoading
            ? <div className="card p-8 text-center"><LoadingSpinner /></div>
            : geoError
              ? <div className="card p-4 text-center text-xs" style={{ color: '#dc2626' }}>{geoError}</div>
              : <GeoView
                  data={safeGeo}
                  selected={selectedCountry}
                  onSelect={setSelectedCountry}
                  onFilterFeed={(country) => {
                    setFeedFilter(f => ({ ...f, country }));
                    setActiveTab('feed');
                  }}
                />
        )}

        {activeTab === 'ioc_search' && <IocSearch />}

        {activeTab === 'correlation' && (
          <CorrelationSection data={corrData} loading={corrLoading} />
        )}

        {activeTab === 'feed' && (
          <IocFeedTable
            data={safeFeed}
            loading={feedLoading}
            filter={feedFilter}
            onFilterChange={setFeedFilter}
          />
        )}

        {activeTab === 'timeline' && (
          <TimelineSection data={timelineData} loading={timelineLoading} />
        )}

      </div>
    </div>
  );
}
