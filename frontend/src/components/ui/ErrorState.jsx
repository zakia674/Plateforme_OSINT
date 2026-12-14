export default function ErrorState({ message, onRetry }) {
  return (
    <div className="flex flex-col items-center justify-center h-40 gap-3">
      <p className="text-xs" style={{ color: 'var(--risk-critical-text)' }}>Erreur : {message}</p>
      {onRetry && (
        <button onClick={onRetry} className="btn-secondary text-xs">Réessayer</button>
      )}
    </div>
  );
}
