/**
 * ScoreRing — cercle SVG avec score.
 * - Par défaut (size=36) : petit anneau pour les listes.
 * - large=true : grand anneau avec badge niveau pour le VerdictBanner.
 */
const COLOR_MAP = {
  CRITICAL: '#dc2626',
  HIGH:     '#ea580c',
  MEDIUM:   '#ca8a04',
  LOW:      '#16a34a',
  UNKNOWN:  '#6b7280',
};

const LEVEL_LABELS = {
  CRITICAL: 'CRITIQUE',
  HIGH:     'ÉLEVÉ',
  MEDIUM:   'MOYEN',
  LOW:      'FAIBLE',
  UNKNOWN:  'INCONNU',
};

export default function ScoreRing({ score, level, size = 36, large = false }) {
  if (large) {
    const raw = parseFloat(score);
    const isUnknown = isNaN(raw) || score === '?' || score === '—';
    const pct = isUnknown ? 0 : Math.min(100, Math.max(0, raw));
    const detectedLevel = level || (pct >= 75 ? 'CRITICAL' : pct >= 50 ? 'HIGH' : pct >= 25 ? 'MEDIUM' : 'LOW');
    const color = COLOR_MAP[detectedLevel] || COLOR_MAP.UNKNOWN;
    const label = LEVEL_LABELS[detectedLevel] || detectedLevel;

    const S = 108, C = 54, R = 44;
    const circ = 2 * Math.PI * R;
    const dash = circ * (pct / 100);
    const display = isUnknown ? '?' : (Number.isInteger(raw) ? String(raw) : raw.toFixed(1));
    const fs = display.length > 5 ? 13 : display.length > 3 ? 15 : 18;

    return (
      <div className="flex flex-col items-center gap-1.5 flex-shrink-0">
        <svg width={S} height={S} viewBox={`0 0 ${S} ${S}`}>
          <circle cx={C} cy={C} r={R} fill="none" stroke="var(--border)" strokeWidth="9" />
          {!isUnknown && (
            <circle cx={C} cy={C} r={R} fill="none" stroke={color} strokeWidth="9"
              strokeLinecap="round"
              strokeDasharray={`${dash} ${circ - dash}`}
              strokeDashoffset={circ / 4}
              style={{ transform: `rotate(-90deg)`, transformOrigin: `${C}px ${C}px`, transition: 'stroke-dashoffset 0.5s ease' }}
            />
          )}
          <text x={C} y={C + fs * 0.38} textAnchor="middle"
            fontSize={fs} fontWeight="800" fontFamily="monospace" fill={color}>
            {display}
          </text>
          {!isUnknown && (
            <text x={C} y={C + fs * 0.38 + 12} textAnchor="middle"
              fontSize="9" fill="var(--text-disabled)" fontFamily="sans-serif">/100</text>
          )}
        </svg>
        <span style={{ backgroundColor: color, color: '#fff', letterSpacing: '0.05em' }}
          className="text-[10px] font-black px-2.5 py-0.5 rounded">
          {label}
        </span>
      </div>
    );
  }

  // ── Small ring (default) ─────────────────────────────────────────────────
  const raw   = parseFloat(score) || 0;
  const pct   = Math.min(100, Math.max(0, raw));
  const detectedLevel = level || (pct >= 75 ? 'CRITICAL' : pct >= 50 ? 'HIGH' : pct >= 25 ? 'MEDIUM' : 'LOW');
  const color = COLOR_MAP[detectedLevel] || COLOR_MAP.UNKNOWN;

  const R   = (size - 4) / 2;
  const C   = size / 2;
  const circ = 2 * Math.PI * R;
  const dash = circ * (pct / 100);

  const display = Number.isInteger(raw) ? String(raw) : raw.toFixed(1);
  const fs = display.length > 4 ? size * 0.22 : size * 0.26;

  return (
    <svg width={size} height={size} viewBox={`0 0 ${size} ${size}`} style={{ flexShrink: 0 }}>
      <circle cx={C} cy={C} r={R} fill="none" stroke="#e5e7eb" strokeWidth="2.5" />
      <circle cx={C} cy={C} r={R} fill="none" stroke={color} strokeWidth="2.5"
        strokeLinecap="round"
        strokeDasharray={`${dash} ${circ - dash}`}
        strokeDashoffset={circ / 4}
        style={{ transform: 'rotate(-90deg)', transformOrigin: `${C}px ${C}px` }}
      />
      <text x={C} y={C + fs * 0.38} textAnchor="middle"
        fontSize={fs} fontWeight="700" fontFamily="monospace" fill={color}>
        {display}
      </text>
    </svg>
  );
}
