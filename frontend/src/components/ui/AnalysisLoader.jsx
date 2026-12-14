import { useState, useEffect } from 'react';

const STEPS = [
  'Identification du type de cible…',
  'Collecte VirusTotal…',
  'Interrogation AbuseIPDB…',
  'Analyse Shodan / WHOIS…',
  'Corrélation OTX & URLhaus…',
  'Calcul du score ML…',
  'Génération du rapport…',
];

const STEP_INTERVAL = 2200;

export default function AnalysisLoader({ target, targetType }) {
  const [stepIndex, setStepIndex] = useState(0);
  const [progress,  setProgress]  = useState(4);
  const [fadeIn,    setFadeIn]    = useState(true);

  useEffect(() => {
    const id = setInterval(() => {
      setFadeIn(false);
      setTimeout(() => { setStepIndex((i) => (i + 1) % STEPS.length); setFadeIn(true); }, 200);
    }, STEP_INTERVAL);
    return () => clearInterval(id);
  }, []);

  useEffect(() => {
    const id = setInterval(() => {
      setProgress((p) => {
        if (p >= 92) return p;
        return Math.min(92, p + (p < 40 ? 3 : p < 70 ? 1.5 : 0.6));
      });
    }, 300);
    return () => clearInterval(id);
  }, []);

  const typeLabel = {
    ip: 'Adresse IP', domain: 'Domaine', url: 'URL',
    email: 'Email', username: 'Username', phone: 'Téléphone', hash: 'Hash',
  }[targetType] || 'Cible';

  return (
    <div className="flex flex-col items-center justify-center h-full select-none py-8">

      {/* Radar SVG — cercle parfait */}
      <div style={{ filter: 'drop-shadow(0 0 28px rgba(29,78,216,0.22))' }}>
        <RadarSVG progress={progress} stepText={STEPS[stepIndex]} fadeIn={fadeIn} />
      </div>

      {/* Cible */}
      {target && (
        <div className="flex items-center gap-2 mt-5 mb-2">
          <span className="text-xs px-2.5 py-1 rounded font-mono font-semibold"
            style={{ backgroundColor: 'var(--accent-light)', color: 'var(--accent)', border: '1px solid var(--accent-border)' }}>
            {typeLabel}
          </span>
          <span className="text-base font-mono font-semibold" style={{ color: 'var(--text-primary)' }}>
            {target}
          </span>
        </div>
      )}

      {/* Barre de progression */}
      <div style={{ width: 340 }} className="mt-4">
        <div className="h-1.5 rounded-full overflow-hidden" style={{ backgroundColor: 'var(--border)' }}>
          <div className="h-full rounded-full transition-all duration-300"
            style={{ width: `${progress}%`, backgroundColor: 'var(--accent)', boxShadow: '0 0 8px rgba(29,78,216,.4)' }} />
        </div>
        <div className="flex justify-between mt-1.5">
          <span className="text-xs" style={{ color: 'var(--text-disabled)' }}>Analyse en cours</span>
          <span className="text-xs font-mono font-semibold" style={{ color: 'var(--text-muted)' }}>{Math.round(progress)}%</span>
        </div>
      </div>
    </div>
  );
}

/* ── Radar SVG cercle parfait ──────────────────────────────────────────────── */
function RadarSVG({ progress, stepText, fadeIn }) {
  const R   = 160;   // rayon principal
  const PAD = 30;    // marge pour l'arc externe
  const SIZE = (R + PAD) * 2;
  const CX   = SIZE / 2;
  const CY   = SIZE / 2;

  // Cercles concentriques (tous avec rx = ry)
  const circles = [
    { r: R,        opacity: 0.5,  sw: 1.2 },
    { r: R * 0.74, opacity: 0.35, sw: 0.8 },
    { r: R * 0.48, opacity: 0.25, sw: 0.7, dash: '4 3' },
    { r: R * 0.25, opacity: 0.4,  sw: 1.0, dash: '3 3' },
  ];

  // Arc de progression sur le cercle externe + PAD
  const R_ARC = R + PAD / 2;
  const C_ARC = 2 * Math.PI * R_ARC;
  const pct   = Math.min(progress / 100, 1);

  // Calcul des points pour l'arc SVG
  const startAngle = -Math.PI / 2;
  const endAngle   = startAngle + 2 * Math.PI * pct;
  const arcX1 = CX + R_ARC * Math.cos(startAngle);
  const arcY1 = CY + R_ARC * Math.sin(startAngle);
  const arcX2 = CX + R_ARC * Math.cos(endAngle);
  const arcY2 = CY + R_ARC * Math.sin(endAngle);
  const largeArc = pct > 0.5 ? 1 : 0;
  const progressPath = pct < 0.999
    ? `M ${arcX1.toFixed(2)} ${arcY1.toFixed(2)} A ${R_ARC} ${R_ARC} 0 ${largeArc} 1 ${arcX2.toFixed(2)} ${arcY2.toFixed(2)}`
    : `M ${arcX1.toFixed(2)} ${arcY1.toFixed(2)} A ${R_ARC} ${R_ARC} 0 1 1 ${(arcX1 + 0.01).toFixed(2)} ${arcY1.toFixed(2)}`;

  return (
    <svg width={SIZE} height={SIZE} viewBox={`0 0 ${SIZE} ${SIZE}`}>
      <defs>
        <radialGradient id="rBg" cx="50%" cy="50%" r="50%">
          <stop offset="0%"   stopColor="var(--accent)" stopOpacity="0.07" />
          <stop offset="100%" stopColor="var(--accent)" stopOpacity="0.01" />
        </radialGradient>
        <clipPath id="rClip">
          <circle cx={CX} cy={CY} r={R} />
        </clipPath>
        <style>{`
          @keyframes sweep { from { transform: rotate(0deg); } to { transform: rotate(360deg); } }
          @keyframes spinR { from { transform: rotate(0deg); } to { transform: rotate(-360deg); } }
          @keyframes blink { 0%,100% { opacity:.15 } 50% { opacity:1 } }
          .sweep-g { transform-origin: ${CX}px ${CY}px; animation: sweep 4s linear infinite; }
          .spin-rv  { transform-origin: ${CX}px ${CY}px; animation: spinR 6s linear infinite; }
          .blink-d  { animation: blink 1.8s ease-in-out infinite; }
        `}</style>
      </defs>

      {/* Fond */}
      <circle cx={CX} cy={CY} r={R} fill="url(#rBg)" />

      {/* Cercles concentriques */}
      {circles.map((c, i) => (
        <circle key={i} cx={CX} cy={CY} r={c.r}
          fill="none" stroke="var(--accent)"
          strokeWidth={c.sw} strokeOpacity={c.opacity}
          strokeDasharray={c.dash || 'none'}
          className={i === 3 ? 'spin-rv' : undefined}
        />
      ))}

      {/* Lignes radiales */}
      {[0, 45, 90, 135].map((deg, i) => {
        const a = deg * Math.PI / 180;
        return (
          <line key={i}
            x1={CX - R * Math.cos(a)} y1={CY - R * Math.sin(a)}
            x2={CX + R * Math.cos(a)} y2={CY + R * Math.sin(a)}
            stroke="var(--accent)" strokeWidth="0.4" strokeOpacity="0.18"
          />
        );
      })}

      {/* Balayage radar */}
      <g className="sweep-g" clipPath="url(#rClip)">
        <path
          d={`M ${CX} ${CY} L ${CX + R} ${CY} A ${R} ${R} 0 0 1 ${(CX + R * Math.cos(80 * Math.PI / 180)).toFixed(2)} ${(CY + R * Math.sin(80 * Math.PI / 180)).toFixed(2)} Z`}
          fill="var(--accent)" fillOpacity="0.06"
        />
        <line x1={CX} y1={CY} x2={CX + R} y2={CY}
          stroke="var(--accent)" strokeWidth="1.2" strokeOpacity="0.5" />
      </g>

      {/* Arc de progression extérieur */}
      <circle cx={CX} cy={CY} r={R_ARC}
        fill="none" stroke="var(--border)" strokeWidth="2" strokeOpacity="0.4" />
      <path d={progressPath} fill="none"
        stroke="var(--accent)" strokeWidth="2.5" strokeLinecap="round" />

      {/* Points cardinaux pulsants */}
      {[0, 90, 180, 270].map((deg, i) => {
        const a = deg * Math.PI / 180;
        return (
          <circle key={i}
            cx={CX + R_ARC * Math.cos(a)}
            cy={CY + R_ARC * Math.sin(a)}
            r="3" fill="var(--accent)"
            className="blink-d"
            style={{ animationDelay: `${i * 0.45}s` }}
          />
        );
      })}

      {/* Croix centrale */}
      <line x1={CX - 8} y1={CY} x2={CX + 8} y2={CY} stroke="var(--accent)" strokeWidth="1.2" strokeOpacity="0.6" />
      <line x1={CX} y1={CY - 8} x2={CX} y2={CY + 8} stroke="var(--accent)" strokeWidth="1.2" strokeOpacity="0.6" />

      {/* Pourcentage au centre */}
      <text x={CX} y={CY - 8} textAnchor="middle"
        fontSize="22" fontFamily="monospace" fontWeight="800"
        fill="var(--accent)" fillOpacity="0.9">
        {Math.round(progress)}%
      </text>

      {/* Texte étape — confondu dans le cercle */}
      <text x={CX} y={CY + 16} textAnchor="middle"
        fontSize="10" fontFamily="system-ui, sans-serif" fontWeight="500"
        fill="var(--accent)" fillOpacity={fadeIn ? 0.7 : 0.1}
        style={{ transition: 'fill-opacity 0.2s' }}>
        {stepText}
      </text>
    </svg>
  );
}
