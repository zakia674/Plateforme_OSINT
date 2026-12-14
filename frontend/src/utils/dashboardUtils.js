/**
 * Calcule les statistiques globales du dashboard.
 * @param {Array} investigations
 * @param {Array} alerts
 * @returns {{ total, pending, running, completed, failed, alertsCount }}
 */
export function computeDashboardStats(investigations, alerts) {
  const total = investigations.length;
  const pending   = investigations.filter((i) => i.status === 'pending').length;
  const running   = investigations.filter((i) => i.status === 'running').length;
  const completed = investigations.filter((i) => i.status === 'completed').length;
  const failed    = investigations.filter((i) => i.status === 'failed').length;
  const alertsCount = alerts.length;

  return { total, pending, running, completed, failed, alertsCount };
}

/**
 * Retourne les N éléments les plus récents triés par created_at décroissant.
 * @param {Array} items  — éléments avec champ created_at (ISO 8601)
 * @param {number} n     — nombre maximum à retourner (défaut 5)
 * @returns {Array}
 */
export function getTopRecent(items, n = 5) {
  return [...items]
    .sort((a, b) => new Date(b.created_at) - new Date(a.created_at))
    .slice(0, n);
}

/**
 * Retourne la classe Tailwind de couleur selon le score de risque.
 * 0-33 → vert, 34-66 → jaune, 67-100 → rouge
 * @param {number} score
 * @returns {string}
 */
export function riskScoreColor(score) {
  if (score >= 67) return 'text-red-400';
  if (score >= 34) return 'text-yellow-400';
  return 'text-green-400';
}

/**
 * Formate une date ISO en chaîne lisible (fr-FR).
 * @param {string} isoString
 * @returns {string}
 */
export function formatDate(isoString) {
  if (!isoString) return '—';
  return new Date(isoString).toLocaleString('fr-FR', {
    day: '2-digit',
    month: '2-digit',
    year: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
  });
}
