function barColor(score) {
  if (score >= 75) return '#dc2626';
  if (score >= 50) return '#ea580c';
  if (score >= 25) return '#ca8a04';
  return '#16a34a';
}

function textColor(score) {
  if (score >= 75) return '#b91c1c';
  if (score >= 50) return '#c2410c';
  if (score >= 25) return '#a16207';
  return '#15803d';
}

export default function RiskScore({ score, showBar = true, size = 'md' }) {
  const raw   = parseFloat(score) || 0;
  const pct   = Math.min(100, Math.max(0, raw));
  // Afficher avec 1 décimale si pas un entier, pour éviter l'affichage "100" sur des scores 99.x
  const display = Number.isInteger(raw) ? String(raw) : raw.toFixed(1);
  const color = textColor(pct);
  const bar   = barColor(pct);

  if (size === 'lg') {
    return (
      <div className="flex items-end gap-1">
        <span className="text-4xl font-bold font-mono tabular-nums" style={{ color }}>{display}</span>
        <span className="text-base mb-0.5" style={{ color: 'var(--text-muted)' }}>/100</span>
      </div>
    );
  }

  return (
    <div className="flex items-center gap-2 min-w-[90px]">
      {showBar && (
        <div className="flex-1 h-1.5 rounded-full overflow-hidden" style={{ backgroundColor: 'var(--border)' }}>
          <div className="h-full rounded-full" style={{ width: `${pct}%`, backgroundColor: bar }} />
        </div>
      )}
      <span className="text-xs font-mono font-semibold tabular-nums w-10 text-right flex-shrink-0" style={{ color }}>
        {display}
      </span>
    </div>
  );
}
