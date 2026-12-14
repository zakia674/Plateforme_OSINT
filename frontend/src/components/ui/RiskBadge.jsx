export default function RiskBadge({ level, size = 'sm' }) {
  const key = String(level || '').toUpperCase();
  const cls = {
    CRITICAL: 'badge-critical',
    HIGH:     'badge-high',
    MEDIUM:   'badge-medium',
    LOW:      'badge-low',
  }[key] || '';

  const dotColor = { CRITICAL: '#b91c1c', HIGH: '#c2410c', MEDIUM: '#a16207', LOW: '#15803d' }[key] || '#9ca3af';
  const padding  = size === 'lg' ? 'px-2.5 py-1 text-xs' : 'px-2 py-0.5 text-[10px]';

  return (
    <span className={`inline-flex items-center gap-1.5 rounded font-mono font-semibold uppercase tracking-wider ${padding} ${cls}`}>
      <span className="w-1.5 h-1.5 rounded-full flex-shrink-0" style={{ backgroundColor: dotColor }} />
      {key || 'N/A'}
    </span>
  );
}
