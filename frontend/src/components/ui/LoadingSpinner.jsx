export default function LoadingSpinner() {
  return (
    <div className="flex items-center justify-center h-40">
      <div className="flex items-center gap-2">
        <div className="w-4 h-4 border-2 border-t-blue-600 rounded-full animate-spin"
          style={{ borderColor: 'var(--border)', borderTopColor: 'var(--accent)' }} />
        <span className="text-xs" style={{ color: 'var(--text-muted)' }}>Chargement…</span>
      </div>
    </div>
  );
}
