export default function StatusBadge({ status }) {
  const cfg = {
    pending:   { bg: 'var(--status-pending-bg)',  color: 'var(--status-pending-text)',  dot: '#9ca3af',  label: 'En attente' },
    running:   { bg: 'var(--status-running-bg)',  color: 'var(--status-running-text)',  dot: '#1d4ed8',  label: 'En cours',  pulse: true },
    completed: { bg: 'var(--status-done-bg)',     color: 'var(--status-done-text)',     dot: '#16a34a',  label: 'Terminé' },
    failed:    { bg: 'var(--status-failed-bg)',   color: 'var(--status-failed-text)',   dot: '#dc2626',  label: 'Échoué' },
  }[status] || { bg: 'var(--bg-base)', color: 'var(--text-muted)', dot: '#9ca3af', label: status };

  return (
    <span className="inline-flex items-center gap-1.5 px-2 py-0.5 rounded text-[10px] font-medium"
      style={{ backgroundColor: cfg.bg, color: cfg.color, border: '1px solid', borderColor: cfg.color + '40' }}>
      <span className={`w-1.5 h-1.5 rounded-full flex-shrink-0 ${cfg.pulse ? 'animate-pulse' : ''}`}
        style={{ backgroundColor: cfg.dot }} />
      {cfg.label}
    </span>
  );
}
