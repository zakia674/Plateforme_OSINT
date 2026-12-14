/**
 * IocGraph.jsx — Graphe IOC centré sur un nœud (Maltego-style).
 * Utilise @xyflow/react v12 avec react-router-dom v7.
 */
import { useCallback, useEffect, useState } from 'react';
import {
  ReactFlow,
  useNodesState,
  useEdgesState,
  Controls,
  MiniMap,
  Background,
  BackgroundVariant,
} from '@xyflow/react';
import '@xyflow/react/dist/style.css';
import { useNavigate } from 'react-router-dom';
import axios from 'axios';

const API = '';

const api = axios.create();
api.interceptors.request.use((cfg) => {
  const token = localStorage.getItem('osint_token');
  if (token) cfg.headers.Authorization = `Bearer ${token}`;
  return cfg;
});

// ── Palette ───────────────────────────────────────────────────────────────────
const RISK = {
  CRITICAL: '#dc2626', HIGH: '#ea580c',
  MEDIUM:   '#ca8a04', LOW:  '#16a34a', UNKNOWN: '#6b7280',
};
const TYPE_ICON = { ip: '🖥', domain: '🌐', url: '🔗' };
const REL_COLOR = {
  resolves_to: '#3b82f6', hosted_on: '#8b5cf6', same_asn: '#06b6d4',
  subdomain_of: '#10b981', same_registrant: '#f59e0b',
  url_of: '#6366f1', co_occurrence: '#ec4899',
};

// ── Layout cercles concentriques ──────────────────────────────────────────────
function layoutNodes(nodes, rootId) {
  const pos = {};
  const others = nodes.filter(n => n.id !== rootId);
  pos[rootId] = { x: 500, y: 360 };
  others.forEach((n, i) => {
    const angle = (i / Math.max(others.length, 1)) * 2 * Math.PI - Math.PI / 2;
    const r = others.length <= 6 ? 260 : (i < 8 ? 260 : 460);
    pos[n.id] = {
      x: 500 + Math.cos(angle) * r,
      y: 360 + Math.sin(angle) * r * 0.75,
    };
  });
  return pos;
}

function buildNodes(apiNodes, rootId, degreMap) {
  const pos = layoutNodes(apiNodes, rootId);
  return apiNodes.map(n => {
    const lvl  = (n.risk_level || 'UNKNOWN').toUpperCase();
    const col  = RISK[lvl] || RISK.UNKNOWN;
    const root = n.id === rootId;
    const deg  = degreMap[String(n.id)] || 0;
    const w    = root ? 150 : 118;
    const h    = root ? 150 : 64;
    const icon = TYPE_ICON[n.node_type] || '?';
    const lbl  = n.value.length > 22 ? n.value.slice(0, 20) + '\u2026' : n.value;

    const propagated = n.score_source === 'propagated';
    const mlScoreStr = n.risk_score != null ? `ML: ${n.risk_score.toFixed(1)}%` : '';
    // Label compact : icône + valeur tronquée + niveau + score ML
    // On n'affiche PAS "● analysé" sur le canvas — trop verbeux
    const propStr   = propagated ? '⟳ propagé' : '';
    const labelText = [icon + '  ' + lbl, lvl, mlScoreStr, propStr]
      .filter(Boolean).join('\n');

    // Nœuds propagés : bordure pointillée + opacité réduite
    const borderStyle = propagated
      ? `2px dashed ${col}99`
      : `${root ? 3 : 2}px solid ${root ? '#fff' : col + 'cc'}`;

    return {
      id: String(n.id),
      position: pos[n.id] || { x: 500, y: 360 },
      data: { label: labelText, raw: n },
      style: {
        background: root
          ? `linear-gradient(135deg, ${col}, ${col}aa)`
          : propagated ? col + '55' : col,
        border: borderStyle,
        borderRadius: root ? '50%' : 10,
        width: w, height: h,
        display: 'flex', alignItems: 'center', justifyContent: 'center',
        boxShadow: root ? `0 0 28px ${col}66` : `0 2px 8px rgba(0,0,0,.4)`,
        cursor: n.investigation_id ? 'pointer' : 'default',
        color: propagated ? col : '#fff',
        fontSize: 10,
        fontFamily: 'monospace',
        whiteSpace: 'pre-line',
        textAlign: 'center',
        padding: '4px 6px',
        wordBreak: 'break-all',
        lineHeight: 1.3,
      },
    };
  });
}

function buildEdges(apiEdges) {
  return apiEdges.map(e => ({
    id: e.id,
    source: e.source,
    target: e.target,
    label: e.label,
    labelStyle: { fill: '#94a3b8', fontSize: 9 },
    labelBgStyle: { fill: '#0f172a', fillOpacity: .8, rx: 3 },
    style: { stroke: REL_COLOR[e.relation_type] || '#64748b', strokeWidth: 1.8 },
    markerEnd: { type: 'arrowclosed', color: REL_COLOR[e.relation_type] || '#64748b' },
    animated: e.relation_type === 'co_occurrence',
  }));
}

// ── Panneau sélection nœud ────────────────────────────────────────────────────
function NodePanel({ onSelect, selectedId }) {
  const [list, setList]   = useState([]);
  const [q, setQ]         = useState('');
  const [typeF, setTypeF] = useState('');
  const [dbInfo, setDbInfo] = useState(null);

  const fetchNodes = useCallback(() => {
    const p = {};
    if (q)     p.search    = q;
    if (typeF) p.node_type = typeF;
    api.get(`${API}/ioc-graph/nodes`, { params: p })
      .then(r => setList(r.data || []))
      .catch(() => setList([]));
  }, [q, typeF]);

  useEffect(() => { fetchNodes(); }, [fetchNodes]);

  // Diagnostic rapide au premier chargement si la liste est vide
  useEffect(() => {
    if (list.length === 0) {
      api.get(`${API}/ioc-graph/debug/status`)
        .then(r => setDbInfo(r.data))
        .catch(() => {});
    }
  }, [list.length]);

  return (
    <div style={{ width: 256, borderRight: '1px solid #1e293b',
                  display: 'flex', flexDirection: 'column', background: '#0f172a', flexShrink: 0 }}>
      <div style={{ padding: '12px 12px 10px', borderBottom: '1px solid #1e293b' }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 8 }}>
          <p style={{ fontSize: 10, fontWeight: 700, textTransform: 'uppercase',
                      letterSpacing: '.8px', color: '#64748b' }}>
            Nœud de départ
          </p>
          <button onClick={fetchNodes}
            style={{ background: 'none', border: '1px solid #334155', color: '#64748b',
                     borderRadius: 4, padding: '2px 7px', fontSize: 10, cursor: 'pointer' }}>
            ↺
          </button>
        </div>
        <input value={q} onChange={e => setQ(e.target.value)}
          placeholder="Rechercher IP / domaine / URL…"
          style={{ width: '100%', background: '#1e293b', border: '1px solid #334155',
                   borderRadius: 6, padding: '6px 10px', fontSize: 12, color: '#e2e8f0',
                   outline: 'none', marginBottom: 6 }} />
        <select value={typeF} onChange={e => setTypeF(e.target.value)}
          style={{ width: '100%', background: '#1e293b', border: '1px solid #334155',
                   borderRadius: 6, padding: '5px 8px', fontSize: 12, color: '#94a3b8' }}>
          <option value="">Tous types</option>
          <option value="ip">IP</option>
          <option value="domain">Domaine</option>
          <option value="url">URL</option>
        </select>
      </div>
      <div style={{ flex: 1, overflowY: 'auto' }}>
        {list.length === 0 ? (
          <div style={{ padding: 14, textAlign: 'center', color: '#475569', fontSize: 11 }}>
            <p>Aucun nœud disponible.</p>
            <p style={{ marginTop: 6, fontSize: 10.5 }}>
              Lancez une investigation IP/domain/URL pour peupler le graphe.
            </p>
            {dbInfo && (
              <div style={{ marginTop: 10, padding: '8px', background: '#1e293b',
                            borderRadius: 6, textAlign: 'left', fontSize: 10 }}>
                <p style={{ color: '#64748b', marginBottom: 4 }}>Diagnostic DB :</p>
                <p style={{ color: dbInfo.node_count > 0 ? '#22c55e' : '#ef4444' }}>
                  {dbInfo.node_count} nœud(s) · {dbInfo.edge_count} arête(s)
                </p>
                <p style={{ color: '#475569', marginTop: 3 }}>{dbInfo.message}</p>
              </div>
            )}
          </div>
        ) : list.map(n => {
          const lvl = (n.risk_level || 'UNKNOWN').toUpperCase();
          const col = RISK[lvl] || RISK.UNKNOWN;
          return (
            <div key={n.id} onClick={() => onSelect(n.id)}
              style={{ padding: '9px 12px', cursor: 'pointer', borderBottom: '1px solid #1e293b',
                       background: selectedId === n.id ? '#1e3a5f' : 'transparent' }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                <span style={{ fontFamily: 'monospace', fontSize: 11, color: '#e2e8f0',
                               overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap',
                               maxWidth: 148 }} title={n.value}>{n.value}</span>
                <span style={{ fontSize: 9, fontWeight: 700, padding: '1px 6px', borderRadius: 10,
                               background: col, color: '#fff', flexShrink: 0 }}>{lvl}</span>
              </div>
              <div style={{ fontSize: 10, color: '#64748b', marginTop: 1 }}>
                {TYPE_ICON[n.node_type]} {n.node_type}
                {n.risk_score != null && ` · ML: ${n.risk_score.toFixed(1)}%`}
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}

// ── Détail nœud ───────────────────────────────────────────────────────────────
function NodeDetail({ node, onClose, onGo }) {
  if (!node) return null;
  const raw = node.data?.raw || {};
  const lvl = (raw.risk_level || 'UNKNOWN').toUpperCase();
  const col = RISK[lvl] || RISK.UNKNOWN;

  // Détecter Tor : valeur contient "tor" ou "for-privacy"
  const isTor = (raw.value || '').toLowerCase().includes('tor')
             || (raw.value || '').toLowerCase().includes('for-privacy')
             || (raw.node_type === 'ip' && raw.risk_score != null && raw.risk_score < 50 && lvl === 'CRITICAL');

  // Score ML brut vs niveau de décision finale (ML+OSINT)
  const hasScoreLevelMismatch = raw.risk_score != null && raw.risk_score < 50
    && (lvl === 'CRITICAL' || lvl === 'HIGH');

  return (
    <div style={{ position: 'absolute', top: 12, right: 12, zIndex: 20, width: 250,
                  background: 'rgba(15,23,42,.97)', border: `1px solid ${col}`,
                  borderRadius: 10, padding: 14 }}>
      <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: 8 }}>
        <span style={{ fontSize: 10, fontWeight: 700, color: '#94a3b8',
                       textTransform: 'uppercase' }}>Détail IOC</span>
        <button onClick={onClose} style={{ background: 'none', border: 'none',
          color: '#64748b', cursor: 'pointer', fontSize: 16, lineHeight: 1 }}>×</button>
      </div>

      <div style={{ fontFamily: 'monospace', fontSize: 11.5, color: '#e2e8f0',
                    wordBreak: 'break-all', marginBottom: 8 }}>{raw.value}</div>

      <div style={{ display: 'flex', gap: 6, marginBottom: 10, flexWrap: 'wrap' }}>
        <span style={{ fontSize: 9.5, padding: '2px 8px', borderRadius: 10,
                       background: '#1e293b', color: '#94a3b8' }}>
          {TYPE_ICON[raw.node_type]} {raw.node_type}
        </span>
        <span style={{ fontSize: 9.5, padding: '2px 8px', borderRadius: 10,
                       background: col, color: '#fff', fontWeight: 700 }}>
          {lvl}
        </span>
        {raw.score_source === 'propagated' && (
          <span style={{ fontSize: 9, padding: '2px 8px', borderRadius: 10,
                         background: '#f59e0b22', color: '#f59e0b',
                         border: '1px dashed #f59e0b' }}>
            ⟳ halo propagé
          </span>
        )}
      </div>

      {/* Séparation claire score ML / niveau décision */}
      {raw.risk_score != null && (
        <div style={{ background: '#0f172a', borderRadius: 6, padding: '8px 10px', marginBottom: 8 }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: 5 }}>
            <span style={{ fontSize: 10, color: '#64748b' }}>Score ML (probabilité)</span>
            <span style={{ fontSize: 11, fontWeight: 700, fontFamily: 'monospace',
                           color: raw.risk_score >= 75 ? RISK.CRITICAL
                                : raw.risk_score >= 50 ? RISK.HIGH
                                : raw.risk_score >= 25 ? RISK.MEDIUM : RISK.LOW }}>
              {raw.risk_score.toFixed(1)} / 100
            </span>
          </div>
          <div style={{ display: 'flex', justifyContent: 'space-between' }}>
            <span style={{ fontSize: 10, color: '#64748b' }}>Niveau (ML + OSINT)</span>
            <span style={{ fontSize: 11, fontWeight: 700, color: col }}>{lvl}</span>
          </div>
          {hasScoreLevelMismatch && (
            <div style={{ marginTop: 6, padding: '4px 6px', borderRadius: 4,
                          background: '#f59e0b11', border: '1px solid #f59e0b44' }}>
              <p style={{ fontSize: 9, color: '#f59e0b', lineHeight: 1.4 }}>
                ⚠ OSINT a surélevé la décision au-delà du score ML comportemental.
              </p>
            </div>
          )}
        </div>
      )}

      {/* Note Tor */}
      {isTor && (
        <div style={{ marginBottom: 8, padding: '5px 7px', borderRadius: 4,
                      background: '#1e293b', border: '1px solid #334155' }}>
          <p style={{ fontSize: 9, color: '#94a3b8', lineHeight: 1.4 }}>
            <span style={{ color: '#f59e0b' }}>⚡ Tor exit</span> — relais Tor ≠ malveillant
            par défaut. Niveau élevé = usage fréquent dans des campagnes malveillantes.
          </p>
        </div>
      )}

      <div style={{ fontSize: 11, color: '#475569', marginBottom: 10 }}>
        Connexions : {raw.degree || 0}
      </div>

      {raw.investigation_id && (
        <button onClick={() => onGo(raw.investigation_id)}
          style={{ width: '100%', background: '#1d4ed8', border: 'none', color: '#fff',
                   borderRadius: 6, padding: '7px 0', fontSize: 12, cursor: 'pointer',
                   fontWeight: 600 }}>
          Voir l'investigation →
        </button>
      )}
    </div>
  );
}

// ── Légende collapsible ────────────────────────────────────────────────────────
function Legend() {
  const [open, setOpen] = useState(false);
  return (
    <div style={{ position: 'absolute', bottom: 12, left: 12, zIndex: 10 }}>
      {/* Bouton toggle */}
      <button
        onClick={() => setOpen(o => !o)}
        style={{
          background: 'rgba(15,23,42,.92)', border: '1px solid #1e293b',
          borderRadius: 6, padding: '4px 10px', fontSize: 10, color: '#94a3b8',
          cursor: 'pointer', display: 'flex', alignItems: 'center', gap: 5,
        }}
      >
        <span>📋</span> Légende {open ? '▼' : '▶'}
      </button>

      {/* Panneau déroulant — horizontal pour ne pas couvrir le graphe */}
      {open && (
        <div style={{
          position: 'absolute', bottom: '100%', left: 0, marginBottom: 6,
          background: 'rgba(15,23,42,.97)', border: '1px solid #1e293b',
          borderRadius: 8, padding: '10px 12px',
          display: 'flex', gap: 20, flexWrap: 'wrap',
          maxWidth: 520, whiteSpace: 'nowrap',
        }}>
          {/* Niveaux */}
          <div>
            <p style={{ fontSize: 9, color: '#64748b', marginBottom: 5, fontWeight: 700,
                         textTransform: 'uppercase', letterSpacing: '.6px' }}>Niveaux</p>
            {Object.entries(RISK).map(([l, c]) => (
              <div key={l} style={{ display: 'flex', alignItems: 'center', gap: 5, marginBottom: 3 }}>
                <div style={{ width: 9, height: 9, borderRadius: 2, background: c, flexShrink: 0 }} />
                <span style={{ fontSize: 9, color: '#94a3b8' }}>{l}</span>
              </div>
            ))}
          </div>

          {/* Relations */}
          <div>
            <p style={{ fontSize: 9, color: '#64748b', marginBottom: 5, fontWeight: 700,
                         textTransform: 'uppercase', letterSpacing: '.6px' }}>Relations</p>
            {Object.entries(REL_COLOR).map(([r, c]) => (
              <div key={r} style={{ display: 'flex', alignItems: 'center', gap: 5, marginBottom: 3 }}>
                <div style={{ width: 16, height: 2, background: c, flexShrink: 0 }} />
                <span style={{ fontSize: 9, color: '#94a3b8' }}>{r.replace(/_/g, ' ')}</span>
              </div>
            ))}
          </div>

          {/* Score source */}
          <div>
            <p style={{ fontSize: 9, color: '#64748b', marginBottom: 5, fontWeight: 700,
                         textTransform: 'uppercase', letterSpacing: '.6px' }}>Score</p>
            <div style={{ display: 'flex', alignItems: 'center', gap: 5, marginBottom: 3 }}>
              <div style={{ width: 9, height: 9, borderRadius: 2, background: '#3b82f6', flexShrink: 0 }} />
              <span style={{ fontSize: 9, color: '#94a3b8' }}>analysé</span>
            </div>
            <div style={{ display: 'flex', alignItems: 'center', gap: 5, marginBottom: 8 }}>
              <div style={{ width: 9, height: 9, borderRadius: 2, border: '1.5px dashed #f59e0b', flexShrink: 0 }} />
              <span style={{ fontSize: 9, color: '#94a3b8' }}>halo propagé</span>
            </div>
            <p style={{ fontSize: 8.5, color: '#475569', lineHeight: 1.4, maxWidth: 140, whiteSpace: 'normal' }}>
              <b style={{ color: '#64748b' }}>ML%</b> = prob. comportementale<br/>
              <b style={{ color: '#64748b' }}>Niveau</b> = ML + OSINT combinés
            </p>
          </div>
        </div>
      )}
    </div>
  );
}

// ── Page principale ───────────────────────────────────────────────────────────
export default function IocGraph() {
  const navigate = useNavigate();

  const [rfNodes, setNodes, onNodesChange] = useNodesState([]);
  const [rfEdges, setEdges, onEdgesChange] = useEdgesState([]);

  const [selectedId, setSelectedId] = useState('');
  const [clicked, setClicked]       = useState(null);
  const [meta, setMeta]             = useState(null);
  const [loading, setLoading]       = useState(false);
  const [error, setError]           = useState(null);

  const [depth, setDepth]     = useState(3);
  const [minLvl, setMinLvl]   = useState('');
  const [relF, setRelF]       = useState('');

  const loadGraph = useCallback(async (nodeId) => {
    if (!nodeId) return;
    setLoading(true); setError(null); setClicked(null);
    try {
      const p = { depth };
      if (minLvl) p.min_level = minLvl;
      if (relF)   p.rel_type  = relF;
      const res = await api.get(`${API}/ioc-graph/${nodeId}`, { params: p });
      const d   = res.data;

      // Calcul degree map
      const deg = {};
      (d.edges || []).forEach(e => {
        const s = String(e.source), t = String(e.target);
        deg[s] = (deg[s] || 0) + 1;
        deg[t] = (deg[t] || 0) + 1;
      });
      // Enrichir les nœuds avec degree
      const nodesWithDeg = (d.nodes || []).map(n => ({ ...n, degree: deg[String(n.id)] || 0 }));

      setNodes(buildNodes(nodesWithDeg, d.root_id, deg));
      setEdges(buildEdges(d.edges || []));
      setMeta(d);
    } catch (e) {
      const msg = e.response?.data?.detail || 'Impossible de charger le graphe.';
      setError(msg); setNodes([]); setEdges([]);
    } finally {
      setLoading(false);
    }
  }, [depth, minLvl, relF, setNodes, setEdges]);

  const select = useCallback((id) => {
    setSelectedId(id);
    loadGraph(id);
  }, [loadGraph]);

  const onNodeClick = useCallback((_, node) => setClicked(node), []);

  return (
    <div style={{ display: 'flex', height: '100%', background: '#0a0f1e', color: '#e2e8f0' }}>
      {/* Panneau gauche */}
      <NodePanel onSelect={select} selectedId={selectedId} />

      {/* Zone principale */}
      <div style={{ flex: 1, display: 'flex', flexDirection: 'column', minWidth: 0 }}>

        {/* Header avec filtres */}
        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between',
                      padding: '9px 16px', borderBottom: '1px solid #1e293b',
                      background: '#0d1b2a', flexWrap: 'wrap', gap: 8 }}>
          <div>
            <span style={{ fontSize: 13.5, fontWeight: 700, color: '#e2e8f0' }}>
              {meta ? `Graphe IOC — ${meta.root_value}` : 'Graphe IOC'}
            </span>
            {meta && (
              <span style={{ fontSize: 11, color: '#64748b', marginLeft: 10 }}>
                {meta.total_nodes} nœud(s) · {meta.total_edges} relation(s) · depth {depth}
              </span>
            )}
          </div>
          <div style={{ display: 'flex', gap: 7, alignItems: 'center', flexWrap: 'wrap' }}>
            {[
              { label: 'Profondeur', val: depth, set: v => setDepth(Number(v)),
                opts: [['1','1 niveau'],['2','2 niveaux'],['3','3 niveaux'],['4','4 niveaux']] },
              { label: 'Niveau min', val: minLvl, set: setMinLvl,
                opts: [['','Tous'],['LOW','≥ LOW'],['MEDIUM','≥ MEDIUM'],['HIGH','≥ HIGH'],['CRITICAL','CRITICAL']] },
              { label: 'Relation', val: relF, set: setRelF,
                opts: [['','Toutes'],['resolves_to','resolves_to'],['hosted_on','hosted_on'],
                       ['same_asn','same_asn'],['same_registrant','same_registrant'],
                       ['subdomain_of','subdomain_of'],
                       ['url_of','url_of'],['co_occurrence','co_occurrence']] },
            ].map(({ label, val, set, opts }) => (
              <select key={label} value={val} onChange={e => set(e.target.value)}
                style={{ background: '#1e293b', border: '1px solid #334155', borderRadius: 6,
                         padding: '4px 8px', fontSize: 11.5, color: '#94a3b8' }}>
                {opts.map(([v, l]) => <option key={v} value={v}>{l}</option>)}
              </select>
            ))}
            {selectedId && (
              <button onClick={() => loadGraph(selectedId)}
                style={{ background: '#1d4ed8', border: 'none', color: '#fff',
                         borderRadius: 6, padding: '5px 13px', fontSize: 12,
                         cursor: 'pointer', fontWeight: 600 }}>
                Actualiser
              </button>
            )}
          </div>
        </div>

        {/* Canvas */}
        <div style={{ flex: 1, position: 'relative' }}>
          {!selectedId && !loading && (
            <div style={{ position: 'absolute', inset: 0, display: 'flex',
                          flexDirection: 'column', alignItems: 'center', justifyContent: 'center',
                          color: '#475569', textAlign: 'center' }}>
              <div style={{ fontSize: 44, marginBottom: 14 }}>🔗</div>
              <p style={{ fontSize: 14, fontWeight: 600, color: '#64748b' }}>
                Sélectionnez un nœud dans le panneau gauche
              </p>
              <p style={{ fontSize: 12, color: '#334155', marginTop: 7, maxWidth: 320 }}>
                Le graphe se centre sur la cible sélectionnée et affiche ses relations
                jusqu'à 3 niveaux de profondeur. Les nœuds en bordure pointillée ont
                un score halo propagé depuis un voisin à risque élevé.
              </p>
            </div>
          )}
          {loading && (
            <div style={{ position: 'absolute', inset: 0, display: 'flex',
                          alignItems: 'center', justifyContent: 'center',
                          background: 'rgba(10,15,30,.8)', zIndex: 10 }}>
              <span style={{ color: '#94a3b8' }}>Chargement…</span>
            </div>
          )}
          {error && (
            <div style={{ position: 'absolute', inset: 0, display: 'flex',
                          alignItems: 'center', justifyContent: 'center' }}>
              <span style={{ color: '#ef4444' }}>{error}</span>
            </div>
          )}
          {!loading && !error && selectedId && rfNodes.length === 0 && (
            <div style={{ position: 'absolute', inset: 0, display: 'flex',
                          flexDirection: 'column', alignItems: 'center', justifyContent: 'center',
                          color: '#475569' }}>
              <p style={{ fontSize: 13 }}>Aucune relation trouvée pour ce nœud.</p>
              <p style={{ fontSize: 11, marginTop: 6, color: '#334155' }}>
                Lancez une investigation pour extraire les relations de cette cible.
              </p>
            </div>
          )}

          <ReactFlow
            nodes={rfNodes}
            edges={rfEdges}
            onNodesChange={onNodesChange}
            onEdgesChange={onEdgesChange}
            onNodeClick={onNodeClick}
            fitView
            fitViewOptions={{ padding: 0.3 }}
            colorMode="dark"
            minZoom={0.1}
            maxZoom={2.5}
            style={{ background: '#0a0f1e' }}
          >
            <Controls />
            <MiniMap
              nodeColor={n => RISK[(n.data?.raw?.risk_level || 'UNKNOWN').toUpperCase()] || '#6b7280'}
              maskColor="rgba(10,15,30,.7)"
              style={{ background: '#0d1b2a', border: '1px solid #1e293b' }}
            />
            <Background variant={BackgroundVariant.Dots} color="#1e293b" gap={22} size={1.5} />
          </ReactFlow>

          <Legend />
          <NodeDetail
            node={clicked}
            onClose={() => setClicked(null)}
            onGo={id => navigate(`/investigations/${id}`)}
          />
        </div>
      </div>
    </div>
  );
}
