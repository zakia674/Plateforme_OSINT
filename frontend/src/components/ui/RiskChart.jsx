/**
 * RiskChart.jsx
 * Visualisation temporelle Date → Risk Score avec recharts.
 * Exclut visuellement les investigations invalides (is_valid=false).
 */
import {
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ReferenceLine,
  ResponsiveContainer,
  Dot,
} from 'recharts';
import { format, parseISO } from 'date-fns';

/**
 * Couleur de la ligne selon le dernier score.
 */
function lineColor(lastScore) {
  if (lastScore === null || lastScore === undefined) return '#6b7280';
  if (lastScore >= 75) return '#dc2626'; // CRITICAL — rouge
  if (lastScore >= 50) return '#f97316'; // HIGH — orange
  if (lastScore >= 25) return '#eab308'; // MEDIUM — jaune
  return '#22c55e';                      // LOW — vert
}

/**
 * Tooltip personnalisé.
 */
function CustomTooltip({ active, payload, label }) {
  if (!active || !payload?.length) return null;
  const entry = payload[0]?.payload;
  return (
    <div className="bg-gray-900 border border-gray-700 rounded p-2 text-xs text-white shadow-lg">
      <p className="font-semibold">{label}</p>
      <p>Score : <span className="font-bold">{entry?.risk_score?.toFixed(1)}</span>/100</p>
      {entry?.risk_level && <p>Niveau : {entry.risk_level}</p>}
    </div>
  );
}

/**
 * Dot personnalisé — grisé pour les investigations invalides.
 */
function CustomDot(props) {
  const { cx, cy, payload } = props;
  if (!payload?.is_valid) {
    return <Dot cx={cx} cy={cy} r={4} fill="#6b7280" stroke="#374151" strokeWidth={1} />;
  }
  return <Dot cx={cx} cy={cy} r={5} fill={props.stroke} stroke="white" strokeWidth={2} />;
}

/**
 * @param {Array} data  - Tableau [{created_at, risk_score, risk_level, is_valid}]
 */
export default function RiskChart({ data = [] }) {
  if (!data || data.length === 0) {
    return (
      <div className="flex items-center justify-center h-32 text-gray-500 text-sm">
        Aucune donnée d'historique disponible.
      </div>
    );
  }

  // Préparer les données pour recharts
  const chartData = data.map((item) => ({
    ...item,
    // Formater la date pour l'axe X
    dateLabel: item.created_at
      ? format(parseISO(item.created_at), 'dd/MM HH:mm')
      : '?',
    // Masquer le score si invalide sur le graphe (mais garder le point)
    risk_score_display: item.is_valid ? item.risk_score : null,
  }));

  // Dernier score valide pour la couleur de ligne
  const lastValid = [...data].reverse().find((d) => d.is_valid);
  const color = lineColor(lastValid?.risk_score);

  return (
    <ResponsiveContainer width="100%" height={220}>
      <LineChart data={chartData} margin={{ top: 10, right: 16, bottom: 4, left: 0 }}>
        <CartesianGrid strokeDasharray="3 3" stroke="#374151" />

        <XAxis
          dataKey="dateLabel"
          tick={{ fill: '#9ca3af', fontSize: 11 }}
          tickLine={false}
          axisLine={{ stroke: '#4b5563' }}
          interval="preserveStartEnd"
        />

        <YAxis
          domain={[0, 100]}
          tick={{ fill: '#9ca3af', fontSize: 11 }}
          tickLine={false}
          axisLine={false}
          tickFormatter={(v) => `${v}`}
          width={36}
        />

        {/* Lignes de référence des niveaux */}
        <ReferenceLine y={25} stroke="#eab308" strokeDasharray="4 2" label={{ value: 'MEDIUM', fill: '#eab308', fontSize: 10, position: 'insideTopRight' }} />
        <ReferenceLine y={50} stroke="#f97316" strokeDasharray="4 2" label={{ value: 'HIGH', fill: '#f97316', fontSize: 10, position: 'insideTopRight' }} />
        <ReferenceLine y={75} stroke="#dc2626" strokeDasharray="4 2" label={{ value: 'CRITICAL', fill: '#dc2626', fontSize: 10, position: 'insideTopRight' }} />

        <Tooltip content={<CustomTooltip />} />

        <Line
          type="monotone"
          dataKey="risk_score_display"
          name="Risk Score"
          stroke={color}
          strokeWidth={2}
          dot={<CustomDot />}
          activeDot={{ r: 7, stroke: 'white', strokeWidth: 2 }}
          connectNulls={false}
        />
      </LineChart>
    </ResponsiveContainer>
  );
}
