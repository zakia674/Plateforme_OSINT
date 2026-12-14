export default function SeverityBadge({ severity }) {
  const cfg = {
    critical: { cls: 'badge-critical', label: 'Critique' },
    high:     { cls: 'badge-high',     label: 'Élevé'   },
    medium:   { cls: 'badge-medium',   label: 'Moyen'   },
    low:      { cls: 'badge-low',      label: 'Faible'  },
  }[severity] || { cls: '', label: severity };

  return (
    <span className={`inline-flex items-center px-2 py-0.5 rounded text-[10px] font-semibold uppercase tracking-wide font-mono ${cfg.cls}`}>
      {cfg.label}
    </span>
  );
}
