export default function DataUnavailable({ label }) {
  return (
    <span style={{ color: 'var(--text-disabled)', fontStyle: 'italic', fontSize: '0.7rem' }}>
      {label ? `${label} : ` : ''}données indisponibles
    </span>
  );
}

export function DataValue({ label, value, mono = false }) {
  const isNA = value === null || value === undefined || value === '' || value === 'N/A';
  return (
    <div className="flex items-start justify-between gap-4 py-1.5"
      style={{ borderBottom: '1px solid var(--border)' }}>
      <span className="text-[11px] flex-shrink-0" style={{ color: 'var(--text-muted)' }}>{label}</span>
      {isNA
        ? <span className="text-[11px] italic" style={{ color: 'var(--text-disabled)' }}>N/A</span>
        : <span className={`text-[11px] text-right ${mono ? 'font-mono' : ''}`} style={{ color: 'var(--text-primary)' }}>{String(value)}</span>
      }
    </div>
  );
}
