import { useState, useEffect, useCallback, lazy, Suspense } from 'react';
import { useParams, useNavigate, Link } from 'react-router-dom';
import { getInvestigation, getActionPlan, updateActionItem } from '../api/apiClient';
import ScoreRing from '../components/ui/ScoreRing';
import { formatDate } from '../utils/dashboardUtils';
import { useLang } from '../i18n/LanguageContext';
import StatusBadge from '../components/ui/StatusBadge';
import SeverityBadge from '../components/ui/SeverityBadge';
import RiskBadge from '../components/ui/RiskBadge';
import { DataValue } from '../components/ui/DataUnavailable';
import LoadingSpinner from '../components/ui/LoadingSpinner';
import ErrorState from '../components/ui/ErrorState';
import axios from 'axios';
import { format, parseISO } from 'date-fns';

// Code-splitting pour RiskChart (recharts est lourd)
const RiskChart = lazy(() => import('../components/ui/RiskChart'));

const API_BASE = '';

// Instance axios avec token JWT automatique
const api = axios.create();
api.interceptors.request.use((cfg) => {
  const token = localStorage.getItem('osint_token');
  if (token) cfg.headers.Authorization = `Bearer ${token}`;
  return cfg;
});

// ── Constantes & helpers ──────────────────────────────────────────────────────

const RISK_CFG = {
  CRITICAL: { color: '#dc2626', bg: '#fff1f2', border: '#fecaca', badge: '#fee2e2', label: 'CRITIQUE',  decision: 'Bloquer immédiatement et escalader' },
  HIGH:     { color: '#ea580c', bg: '#fff7ed', border: '#fed7aa', badge: '#ffedd5', label: 'ÉLEVÉ',     decision: 'Agir sous 24–48 heures' },
  MEDIUM:   { color: '#ca8a04', bg: '#fefce8', border: '#fde68a', badge: '#fef9c3', label: 'MODÉRÉ',    decision: 'Traiter dans la semaine' },
  LOW:      { color: '#16a34a', bg: '#f0fdf4', border: '#bbf7d0', badge: '#dcfce7', label: 'FAIBLE',    decision: 'Surveillance standard' },
  // Types OSINT-only sans modèle ML : hash inconnu, email sans données, etc.
  UNKNOWN:  { color: '#6b7280', bg: '#f9fafb', border: '#e5e7eb', badge: '#f3f4f6', label: 'INCONNU',   decision: 'Données insuffisantes — relancer l\'analyse' },
};

const PRIORITY_CFG = {
  URGENT: { bg: '#fef2f2', border: '#fecaca', text: '#b91c1c', label: 'URGENT' },
  HIGH:   { bg: '#fff7ed', border: '#fed7aa', text: '#c2410c', label: 'HAUTE'  },
  MEDIUM: { bg: '#fefce8', border: '#fde68a', text: '#a16207', label: 'MOYENNE'},
  LOW:    { bg: '#f0fdf4', border: '#bbf7d0', text: '#15803d', label: 'FAIBLE' },
};

const STATUS_ORDER = { URGENT: 0, HIGH: 1, MEDIUM: 2, LOW: 3 };

const FEAT_LABELS = {
  vt_malicious:    { label: 'Moteurs VT malveillants', source: 'VirusTotal' },
  vt_suspicious:   { label: 'Moteurs VT suspects',    source: 'VirusTotal' },
  domain_age_days: { label: 'Âge du domaine (jours)', source: 'WHOIS' },
  ports_open_count:{ label: 'Ports ouverts',           source: 'Shodan' },
  abuse_score:     { label: 'Score d\'abus (/100)',    source: 'AbuseIPDB' },
  abuse_reports:   { label: 'Signalements',            source: 'AbuseIPDB' },
};

const PHASE_META = [
  { key: 'identifier',  label: 'Identifier',  color: '#6366f1' },
  { key: 'investiguer', label: 'Investiguer', color: '#0891b2' },
  { key: 'evaluer',     label: 'Évaluer',     color: '#7c3aed' },
  { key: 'prioriser',   label: 'Prioriser',   color: '#d97706' },
  { key: 'recommander', label: 'Recommander', color: '#059669' },
  { key: 'remedier',    label: 'Remédier',    color: '#0284c7' },
  { key: 'verifier',    label: 'Vérifier',    color: '#16a34a' },
];

function riskLevel(score) {
  if (score >= 75) return 'CRITICAL';
  if (score >= 50) return 'HIGH';
  if (score >= 25) return 'MEDIUM';
  return 'LOW';
}

// Affiche le score avec 2 décimales exactes, sans arrondir à 100
function fmtScore(prob) {
  return (prob * 100).toFixed(2);
}

// ── Résolution des données VT pour un hash ───────────────────────────────────
//
// Problème : osint_context.vt_malicious peut être null pour des investigations
// créées avant le fix du mapping (champ vt_malicious vs malicious).
// Les données sont alors disponibles dans collected_data (résultat brut du scraper).
//
// Priorité de lecture :
//   1. osint_context (nouvelles investigations — champs bien mappés)
//   2. collected_data[source=virustotal].processed_data (fallback universel)
//
// Règle fondamentale :
//   known     → les zéros sont de vraies valeurs (scan effectif, aucun moteur n'a détecté)
//   unknown   → vt_malicious doit être null (le hash n'a jamais été scanné)
//   unavailable → vt_malicious doit être null (API inaccessible)
//
// Retourne : { vt_malicious, total_engines, hash_status, vt_suspicious }
// Tous les champs peuvent être null si vraiment indisponibles.
function resolveHashVtData(aiAnalysis, collectedData) {
  const ctx = aiAnalysis?.osint_context || {};

  // Source 1 : osint_context (post-fix)
  if (ctx.vt_malicious != null || ctx.hash_status != null) {
    const hs = ctx.hash_status;
    // Si hash non référencé ou API down → compteurs sans sens, retourner null
    const countersValid = hs === 'known';
    return {
      vt_malicious:  countersValid ? ctx.vt_malicious  ?? null : null,
      vt_suspicious: countersValid ? ctx.vt_suspicious ?? null : null,
      total_engines: countersValid ? ctx.total_engines ?? null : null,
      hash_status:   hs ?? null,
    };
  }

  // Source 2 : fallback sur collected_data (pré-fix ou hash récent)
  const vtEntry = (collectedData || []).find(d => d.source === 'virustotal');
  const vtData  = vtEntry?.processed_data || {};

  if (vtData.vt_malicious != null || vtData.hash_status != null) {
    const hs = vtData.hash_status;
    const countersValid = hs === 'known';
    return {
      vt_malicious:  countersValid ? (vtData.vt_malicious  ?? null) : null,
      vt_suspicious: countersValid ? (vtData.vt_suspicious ?? null) : null,
      total_engines: countersValid ? (vtData.total_engines ?? null) : null,
      hash_status:   hs ?? null,
    };
  }

  // Cas ancien (pré-fix backend) : vt_malicious=0 stocké en DB sans hash_status
  // Si on trouve vt_malicious=0 sans hash_status, on ne peut pas distinguer
  // unknown de known+0. On retourne les valeurs brutes et on laisse l'affichage
  // gérer l'ambiguïté avec hash_status=null.
  if (vtData.malicious != null) {
    return {
      vt_malicious:  vtData.malicious,
      vt_suspicious: vtData.suspicious ?? null,
      total_engines: vtData.total_engines ?? null,
      hash_status:   null,
    };
  }

  // Aucune donnée disponible
  return { vt_malicious: null, vt_suspicious: null, total_engines: null, hash_status: null };
}

// ── Composants utilitaires ────────────────────────────────────────────────────

function Card({ children, className = '', style = {} }) {
  return (
    <div className={`card ${className}`} style={style}>{children}</div>
  );
}

function SectionTitle({ children, sub }) {
  return (
    <div className="mb-3">
      <p className="text-xs font-bold uppercase tracking-widest" style={{ color: 'var(--text-secondary)' }}>{children}</p>
      {sub && <p className="text-xs mt-0.5" style={{ color: 'var(--text-muted)' }}>{sub}</p>}
    </div>
  );
}

function PriorityBadge({ priority }) {
  const p = (priority || '').toUpperCase();
  const cfg = PRIORITY_CFG[p] || PRIORITY_CFG.LOW;
  return (
    <span className="inline-flex items-center px-2 py-0.5 rounded text-xs font-bold uppercase"
      style={{ backgroundColor: cfg.bg, border: `1px solid ${cfg.border}`, color: cfg.text }}>
      {cfg.label}
    </span>
  );
}

// ── Bandeau de risque principal ───────────────────────────────────────────────

// Calcule le niveau OSINT depuis osint_context.
//
// Sources agrégées (par ordre de priorité) :
//   1. VT (vt_malicious, vt_suspicious)
//   2. AbuseIPDB (abuse_score)
//   3. OTX (otx_risk_score, otx_pulse_count)
//   4. URLhaus (urlhaus_url_count, urlhaus_online) — confirme une URL dans une base malware
//   5. Indicateurs croisés : malware_family, has_known_exploited_vulnerability
//
// Gestion des données manquantes :
//   - Si TOUTES les sources sont null (aucune n'a répondu), retourne null → badge "N/D"
//   - "LOW" signifie que les sources ont répondu et n'ont rien détecté
//   - Une détection positive d'une seule source fait remonter au minimum à MEDIUM
function computeOsintLevel(osintCtx) {
  if (!osintCtx) return null;

  const vt   = osintCtx.vt_malicious;
  const ab   = osintCtx.abuse_score;
  const otx  = osintCtx.otx_risk_score;
  const mal  = osintCtx.malware_family;
  const kev  = osintCtx.has_known_exploited_vulnerability;
  const pls  = osintCtx.otx_pulse_count;
  const uhC  = osintCtx.urlhaus_url_count;    // URLhaus : nb d'URLs malveillantes
  const uhOn = osintCtx.urlhaus_online;       // URLhaus : URL active en ligne

  // Si aucune source n'a retourné de données → état indéterminé (pas "vérifié sain")
  const allNull = (vt == null && ab == null && otx == null && pls == null
               && uhC == null && uhOn == null && !mal && !kev);
  if (allNull) return null;

  // CRITICAL : preuves directes de malveillance grave
  if ((vt   != null && vt  >= 10) ||
      (otx  != null && otx >= 75) ||
      (ab   != null && ab  >= 75) ||
      mal || kev) return 'CRITICAL';

  // HIGH : signaux forts
  if ((vt  != null && vt  >= 5)  ||
      (otx != null && otx >= 50) ||
      (ab  != null && ab  >= 50) ||
      (pls != null && pls >= 5)) return 'HIGH';

  // MEDIUM : signaux modérés ou URLhaus positif
  if ((vt  != null && vt  >= 1)  ||
      (otx != null && otx >= 25) ||
      (ab  != null && ab  >= 25) ||
      (pls != null && pls >= 1)  ||
      (uhC != null && uhC > 0)   ||   // URLhaus : au moins 1 URL malveillante
      uhOn === true)                   // URLhaus : URL encore active
    return 'MEDIUM';

  return 'LOW';
}

// ── Score Ring — voir composant ui/ScoreRing (+ large prop pour le banner) ───

// ── Verdict Banner — vue principale minimaliste ──────────────────────────────

function VerdictBanner({ inv, aiAnalysis, collectedData }) {
  const isIp = inv.target_type === 'ip' && aiAnalysis?.pipeline_version === 'ip_a0_v1';

  let finalLevel, finalLabel, finalIcon, action, mlScore, mlModel, osintLevel, osintCtx, divergence, divergenceReason;

  if (isIp) {
    const decision = aiAnalysis?.ip_decision;
    const ipMl     = aiAnalysis?.ip_ml;
    finalLevel  = decision?.final_level || ipMl?.ip_ml_level || 'LOW';
    finalLabel  = decision?.final_label || finalLevel;
    finalIcon   = null;
    action      = decision?.action      || '—';
    mlScore     = decision?.ml_score    ?? ipMl?.ip_ml_score;
    mlModel     = 'Modèle ML';
    osintLevel  = decision?.osint_level || computeOsintLevel(aiAnalysis?.osint_context) || null;
    osintCtx    = aiAnalysis?.osint_context;
    divergence  = decision?.divergence  || false;
    divergenceReason = decision?.reason || '';
  } else if (inv.target_type === 'url' && aiAnalysis?.pipeline_version === 'url_xgboost_v1') {
    const urlMl    = aiAnalysis?.url_ml;
    const prob     = aiAnalysis?.risk_probability;
    const urlMlLvl = urlMl?.url_ml_level || (prob != null ? riskLevel(prob * 100) : null);
    finalLevel  = aiAnalysis?.risk_level || riskLevel(inv.risk_score);
    finalLabel  = aiAnalysis?.risk_label === 1 ? 'PHISHING' : aiAnalysis?.risk_label === 0 ? 'LÉGITIME' : finalLevel;
    finalIcon   = null;
    action      = RISK_CFG[finalLevel]?.decision || '—';
    mlScore     = urlMl?.url_ml_score ?? prob;
    mlModel     = 'XGBoost URL';
    osintLevel  = computeOsintLevel(aiAnalysis?.osint_context);
    osintCtx    = aiAnalysis?.osint_context;
    divergence  = urlMlLvl != null && urlMlLvl !== finalLevel;
    divergenceReason = divergence
      ? `Niveau ML (${urlMlLvl}) \u2260 Niveau final (${finalLevel})\u00a0\u2014\u00a0`
        + `Score ML\u00a0: ${mlScore != null ? (mlScore * 100).toFixed(2) : '?'}/100\u00a0\u2014\u00a0`
        + `OSINT\u00a0: ${osintLevel || 'LOW'}. `
        + `R\u00e8gle de fusion\u00a0: niveau ML \u00e9lev\u00e9 sans confirmation OSINT \u2192 niveau final r\u00e9trograd\u00e9 (faux positif probable).`
      : '';
  } else if (
    aiAnalysis?.pipeline_version?.startsWith('osint_only_') ||
    ['hash', 'email', 'username', 'phone'].includes(inv.target_type)
  ) {
    // Types sans modèle ML : email, username, hash, phone
    const osintRiskLevel = aiAnalysis?.risk_level;
    const isHash = inv.target_type === 'hash';

    // Actions spécifiques hash — réalistes pour un SOC
    const HASH_ACTION = {
      CRITICAL: 'Mettre en quarantaine et bloquer l\'exécution — escalader au SOC',
      HIGH:     'Bloquer l\'exécution et identifier les systèmes concernés',
      MEDIUM:   'Surveiller les systèmes ayant exécuté ce fichier',
      LOW:      'Surveillance standard — bases antivirus non exhaustives',
      UNKNOWN:  'Soumettre sur VirusTotal ou analyser en sandbox isolée',
    };

    finalLevel  = osintRiskLevel || 'UNKNOWN';
    finalLabel  = finalLevel === 'UNKNOWN' ? 'DONNÉES INSUFFISANTES' : (RISK_CFG[finalLevel]?.label || finalLevel);
    finalIcon   = null;
    action      = isHash
      ? (HASH_ACTION[finalLevel] || 'Analyser en environnement isolé')
      : (RISK_CFG[finalLevel]?.decision || 'Relancer l\'analyse avec plus de sources');
    mlScore     = null;
    mlModel     = null;
    osintLevel  = osintRiskLevel !== 'UNKNOWN' ? osintRiskLevel : null;
    osintCtx    = aiAnalysis?.osint_context;
    divergence  = false;
    divergenceReason = '';
  } else {
    const domainMl  = aiAnalysis?.domain_ml;
    const prob      = aiAnalysis?.risk_probability;
    const domMlLvl  = domainMl?.domain_ml_level || (prob != null ? riskLevel(prob * 100) : null);
    finalLevel  = aiAnalysis?.risk_level || riskLevel(inv.risk_score);
    finalLabel  = aiAnalysis?.risk_label === 1 ? 'MALVEILLANT' : aiAnalysis?.risk_label === 0 ? 'BÉNIN' : finalLevel;
    finalIcon   = null;
    action      = RISK_CFG[finalLevel]?.decision || '—';
    mlScore     = domainMl?.domain_ml_score ?? prob;
    mlModel     = aiAnalysis?.pipeline_version === 'domain_extratrees_v1' ? 'ExtraTrees' : 'XGBoost';
    osintLevel  = computeOsintLevel(aiAnalysis?.osint_context);
    osintCtx    = aiAnalysis?.osint_context;
    divergence  = domMlLvl != null && domMlLvl !== finalLevel;
    divergenceReason = divergence
      ? `Niveau ML (${domMlLvl}) \u2260 Niveau final (${finalLevel})\u00a0\u2014\u00a0`
        + `Score ML\u00a0: ${mlScore != null ? (mlScore * 100).toFixed(2) : '?'}/100\u00a0\u2014\u00a0`
        + `OSINT\u00a0: ${osintLevel || 'LOW'}. `
        + `R\u00e8gle de fusion\u00a0: niveau ML \u00e9lev\u00e9 sans confirmation OSINT \u2192 niveau final r\u00e9trograd\u00e9 (faux positif probable).`
      : '';
  }

  // Types OSINT-only (email, username, hash, phone) : mlScore = null, jamais affiché comme 0
  // Pour les autres types : mlScore est la probabilité brute (0–1) → ×100
  const isOsintOnly = mlModel === null;
  const scoreDisplay = isOsintOnly
    ? (finalLevel !== 'UNKNOWN' && aiAnalysis?.osint_score != null
        ? String(aiAnalysis.osint_score)
        : '—')
    : (mlScore != null ? (mlScore * 100).toFixed(2) : inv.risk_score?.toFixed(2) ?? '—');
  const cfg       = RISK_CFG[finalLevel] || RISK_CFG.UNKNOWN;
  // osintLevel null = aucune source n'a répondu → état "N/D", pas LOW
  const osintCfg  = RISK_CFG[osintLevel] || RISK_CFG.LOW;
  const osintBadge = osintLevel ?? 'N/D';
  const osintBadgeColor = osintLevel ? osintCfg.color : 'var(--text-muted)';

  const vt   = osintCtx?.vt_malicious;
  const ab   = osintCtx?.abuse_score;
  const otx  = osintCtx?.otx_risk_score;
  const uhC  = osintCtx?.urlhaus_url_count;
  const uhOn = osintCtx?.urlhaus_online;

  // Pour les hashes : résoudre les données VT depuis osint_context ou collected_data
  // (fallback pour investigations créées avant le fix du mapping vt_malicious)
  const hashVt = inv.target_type === 'hash'
    ? resolveHashVtData(aiAnalysis, collectedData)
    : null;

  return (
    <div style={{ borderBottom: `1px solid var(--border)`, backgroundColor: 'var(--bg-surface)' }}>
      <div className="px-6 py-5 max-w-4xl mx-auto">

        {/* Identification */}
        <div className="flex items-center gap-2 mb-4" style={{ color: 'var(--text-muted)' }}>
          <span className="font-mono font-semibold text-sm" style={{ color: 'var(--text-primary)' }}>{inv.target_value}</span>
          <span style={{ opacity: 0.3 }}>·</span>
          <span className="text-xs uppercase tracking-wide">{inv.target_type}</span>
          <span style={{ opacity: 0.3 }}>·</span>
          <span className="text-xs">{formatDate(inv.created_at)}</span>
        </div>

        {/* Gauge + infos */}
        <div className="flex items-center gap-8 flex-wrap">

          {/* Score Ring */}
          <div className="flex-shrink-0">
            {divergence ? (
              /* Divergence ML/OSINT : montrer niveau final + score ML séparément */
              <div className="flex flex-col items-center gap-1.5">
                <ScoreRing score={scoreDisplay} level={finalLevel} large />
                <span className="text-[9px] font-semibold uppercase tracking-wide"
                  style={{ color: 'var(--text-muted)' }}>
                  Score ML · Niveau final : {finalLevel}
                </span>
              </div>
            ) : (
              <ScoreRing score={isOsintOnly && finalLevel === 'UNKNOWN' ? '?' : scoreDisplay} level={finalLevel} large />
            )}
          </div>

          {/* Verdict + détails */}
          <div className="flex flex-col gap-3">
            {/* Verdict */}
            <div className="flex items-center gap-3">
              <span className="text-xl font-black tracking-tight" style={{ color: cfg.color }}>{finalLabel}</span>
              {divergence && (
                <span className="text-[10px] font-semibold px-2 py-0.5 rounded"
                  style={{ backgroundColor: '#fefce8', color: '#92400e', border: '1px solid #fde68a' }}>
                  Divergence ML/OSINT
                </span>
              )}
            </div>

            {/* Ligne de métriques */}
            <div className="flex items-start gap-6 flex-wrap">
              {/* Score ML — masqué pour les types OSINT-only */}
              {isOsintOnly ? (
                <div>
                  <p className="text-[10px] uppercase tracking-widest mb-0.5 font-semibold" style={{ color: 'var(--text-muted)' }}>Évaluation OSINT</p>
                  <p className="text-sm font-semibold" style={{ color: cfg.color }}>
                    {finalLevel === 'UNKNOWN' ? 'INSUFFISANT' : scoreDisplay !== '—' ? `${scoreDisplay}/100` : '—'}
                  </p>
                  <p className="text-[10px]" style={{ color: 'var(--text-muted)' }}>Renseignements OSINT uniquement</p>
                </div>
              ) : (
                <div>
                  <p className="text-[10px] uppercase tracking-widest mb-0.5 font-semibold" style={{ color: 'var(--text-muted)' }}>Score ML</p>
                  <p className="text-sm font-black font-mono" style={{ color: divergence ? (RISK_CFG[riskLevel(parseFloat(scoreDisplay))]?.color || cfg.color) : cfg.color }}>
                    {scoreDisplay}<span className="text-xs font-normal" style={{ color: 'var(--text-muted)' }}>/100</span>
                  </p>
                  <p className="text-[10px]" style={{ color: 'var(--text-muted)' }}>{mlModel}</p>
                  {/* Niveau ML brut — affiché uniquement si divergent du niveau final */}
                  {divergence && (
                    <span className="inline-block mt-1 px-1.5 py-0.5 rounded text-[9px] font-bold uppercase"
                      style={{
                        backgroundColor: (RISK_CFG[riskLevel(parseFloat(scoreDisplay))]?.bg) || '#fff1f2',
                        color: (RISK_CFG[riskLevel(parseFloat(scoreDisplay))]?.color) || '#dc2626',
                        border: `1px solid ${(RISK_CFG[riskLevel(parseFloat(scoreDisplay))]?.border) || '#fecaca'}`,
                      }}>
                      Niveau ML : {riskLevel(parseFloat(scoreDisplay))}
                    </span>
                  )}
                </div>
              )}
              <div>
                <p className="text-[10px] uppercase tracking-widest mb-0.5 font-semibold" style={{ color: 'var(--text-muted)' }}>OSINT</p>
                <p className="text-sm font-bold mb-0.5" style={{ color: osintBadgeColor }}>{osintBadge}</p>
                {inv.target_type === 'hash' ? (
                  <p className="text-xs font-mono" style={{ color: 'var(--text-secondary)' }}>
                    {(() => {
                      const vm = hashVt?.vt_malicious;
                      const te = hashVt?.total_engines;
                      const hs = hashVt?.hash_status;
                      if (vm != null && te != null) return `VT ${vm}/${te} moteurs`;
                      if (vm != null)               return `VT ${vm} détections`;
                      if (hs === 'unknown')         return 'VT — hash non référencé';
                      if (hs === 'unavailable')     return 'VT — API indisponible';
                      return 'VT — données insuffisantes';
                    })()}
                  </p>
                ) : (
                  <p className="text-xs font-mono" style={{ color: 'var(--text-secondary)' }}>
                    VT {vt ?? '—'} · Abuse {ab ?? '—'} · OTX {otx ?? '—'}
                    {(uhC != null && uhC > 0) || uhOn === true
                      ? <span style={{ color: '#dc2626', marginLeft: 4 }}>· URLhaus</span>
                      : null}
                  </p>
                )}
              </div>
              <div>
                <p className="text-[10px] uppercase tracking-widest mb-0.5 font-semibold" style={{ color: 'var(--text-muted)' }}>Action</p>
                <p className="text-sm font-semibold" style={{ color: cfg.color }}>{action}</p>
              </div>
            </div>
          </div>
        </div>

        {/* Note divergence */}
        {divergence && divergenceReason && (
          <p className="mt-3 text-[11px] leading-relaxed px-3 py-2 rounded"
            style={{ backgroundColor: '#fefce8', border: '1px solid #fde68a', color: '#92400e' }}>
            {divergenceReason}
          </p>
        )}
      </div>
    </div>
  );
}

function RiskBanner({ inv, aiAnalysis, collectedData }) {
  return <VerdictBanner inv={inv} aiAnalysis={aiAnalysis} collectedData={collectedData} />;
}

// ── Plan d'action checklist ───────────────────────────────────────────────────

// ── Plan d'action checklist (persistant côté serveur) ────────────────────────

function ActionChecklist({ recommendations, invId }) {
  const URGENCY_ORDER = STATUS_ORDER;
  const sorted = [...(recommendations || [])].sort(
    (a, b) => (URGENCY_ORDER[(a.priority || '').toUpperCase()] ?? 9)
            - (URGENCY_ORDER[(b.priority || '').toUpperCase()] ?? 9)
  );

  // Statuts chargés depuis le serveur — { "0": "todo", "1": "en_cours", ... }
  const [statuses, setStatuses] = useState({});
  const [saving, setSaving]     = useState(null); // index en cours de sauvegarde

  useEffect(() => {
    if (!invId) return;
    getActionPlan(invId).then(setStatuses).catch(() => {});
  }, [invId]);

  const changeStatus = async (idx, val) => {
    setStatuses((prev) => ({ ...prev, [String(idx)]: val }));
    setSaving(idx);
    try {
      await updateActionItem(invId, idx, val);
    } catch { /* silencieux — l'état optimiste reste */ }
    finally { setSaving(null); }
  };

  const STATUS_CFG = {
    'todo':      { label: 'À faire',   color: 'var(--text-muted)',  bg: 'var(--bg-base)' },
    'en_cours':  { label: 'En cours',  color: '#0284c7',            bg: '#eff6ff' },
    'terminé':   { label: 'Terminé',   color: '#16a34a',            bg: '#f0fdf4' },
  };

  const done = Object.values(statuses).filter(v => v === 'terminé').length;

  return (
    <Card className="mb-4">
      <div className="px-5 py-3" style={{ borderBottom: '1px solid var(--border)' }}>
        <div className="flex items-center justify-between">
          <SectionTitle>Plan d'action opérationnel</SectionTitle>
          <div className="flex items-center gap-2">
            <div className="w-24 rounded-full" style={{ height: 6, backgroundColor: 'var(--border)' }}>
              <div className="rounded-full transition-all" style={{
                height: 6,
                width: `${sorted.length > 0 ? (done / sorted.length) * 100 : 0}%`,
                backgroundColor: done === sorted.length && sorted.length > 0 ? '#16a34a' : '#0284c7',
              }}/>
            </div>
            <span className="text-xs font-semibold" style={{ color: 'var(--text-secondary)' }}>
              {done}/{sorted.length}
            </span>
          </div>
        </div>
      </div>

      <div className="p-4 space-y-2">
        {sorted.map((rec, i) => {
          const priority = (rec.priority || '').toUpperCase();
          const pcfg     = PRIORITY_CFG[priority] || PRIORITY_CFG.LOW;
          const status   = statuses[String(i)] || 'todo';
          const sCfg     = STATUS_CFG[status] || STATUS_CFG['todo'];
          const isDone   = status === 'terminé';

          return (
            <div key={i} className="rounded-lg p-3 transition-all"
              style={{
                backgroundColor: isDone ? '#f0fdf4' : pcfg.bg,
                border: `1px solid ${isDone ? '#bbf7d0' : pcfg.border}`,
                opacity: isDone ? 0.8 : 1,
              }}>
              <div className="flex items-start gap-3">
                <div className="flex-1 min-w-0">
                  <div className="flex items-start justify-between gap-2 flex-wrap mb-1">
                    <div className="flex items-center gap-2 flex-wrap">
                      <PriorityBadge priority={priority} />
                      <p className={`text-sm font-medium leading-snug ${isDone ? 'line-through' : ''}`}
                        style={{ color: isDone ? 'var(--text-muted)' : 'var(--text-primary)' }}>
                        {rec.action}
                      </p>
                    </div>
                    {/* Sélecteur de statut persistant */}
                    <select
                      value={status}
                      disabled={saving === i}
                      onChange={(e) => changeStatus(i, e.target.value)}
                      className="text-[10px] rounded px-1.5 py-0.5 outline-none cursor-pointer"
                      style={{
                        backgroundColor: sCfg.bg,
                        border: `1px solid var(--border)`,
                        color: sCfg.color,
                        fontWeight: 600,
                        opacity: saving === i ? 0.5 : 1,
                      }}
                    >
                      <option value="todo">À faire</option>
                      <option value="en_cours">En cours</option>
                      <option value="terminé">Terminé</option>
                    </select>
                  </div>
                  {rec.reason && (
                    <p className="text-[11px] mt-1" style={{ color: 'var(--text-muted)' }}>
                      <span className="font-semibold">Justification :</span> {rec.reason}
                    </p>
                  )}
                </div>
              </div>
            </div>
          );
        })}

        {!sorted.length && (
          <p className="text-sm italic text-center py-4" style={{ color: 'var(--text-muted)' }}>
            Aucune action recommandée — surveillance standard suffisante.
          </p>
        )}
      </div>
    </Card>
  );
}

// ── Indicateurs ML A0 spécifiques IP ─────────────────────────────────────────

const IP_FEAT_LABELS = {
  ip_version         : { label: 'Version IP',           note: '' },
  has_reverse_dns    : { label: 'PTR (rDNS)',            note: '0 = absent, 1 = résolu' },
  reverse_dns_pattern: { label: 'Schéma PTR',            note: '' },
  asn_type           : { label: 'Type ASN',              note: '' },
  is_cloud_provider  : { label: 'Cloud provider connu',  note: '0 = non, 1 = oui' },
};

function IpA0Indicators({ aiAnalysis }) {
  const ipMl   = aiAnalysis?.ip_ml;
  const osintCtx = aiAnalysis?.osint_context;
  const osintSrc = aiAnalysis?.osint_sources;
  if (!ipMl) return null;

  const features = ipMl.features_used || {};

  return (
    <Card className="mb-4">
      <div className="px-5 py-3" style={{ borderBottom: '1px solid var(--border)' }}>
        <SectionTitle sub="Indicateurs comportementaux utilisés par le modèle ML">
          Modèle ML — Features d'entrée
        </SectionTitle>
      </div>
      <div className="p-4">
        {/* Features A0 */}
        <div className="grid grid-cols-2 gap-2 mb-4">
          {Object.entries(IP_FEAT_LABELS).map(([key, meta]) => {
            const val = features[key];
            const isMissing = val === null || val === undefined;
            return (
              <div key={key} className="rounded-lg px-3 py-2.5 flex items-center gap-3"
                style={{ backgroundColor: isMissing ? 'var(--bg-base)' : 'var(--bg-surface)', border: '1px solid var(--border)' }}>
                <div className="flex-1 min-w-0">
                  <p className="text-sm" style={{ color: 'var(--text-secondary)' }}>{meta.label}</p>
                  {meta.note && <p className="text-[10px]" style={{ color: 'var(--text-muted)' }}>{meta.note}</p>}
                </div>
                {isMissing
                  ? <span className="text-xs italic font-mono px-1.5 py-0.5 rounded"
                      style={{ backgroundColor: '#f3f4f6', color: 'var(--text-disabled)', border: '1px solid var(--border)' }}>N/D</span>
                  : <span className="text-sm font-bold font-mono" style={{ color: 'var(--text-primary)' }}>{String(val)}</span>
                }
              </div>
            );
          })}
          {/* PTR résolu */}
          {ipMl.ptr && (
            <div className="col-span-2 rounded-lg px-3 py-2 flex items-center gap-3"
              style={{ backgroundColor: 'var(--bg-surface)', border: '1px solid var(--border)' }}>
              <p className="text-xs" style={{ color: 'var(--text-muted)' }}>PTR résolu</p>
              <span className="ml-auto font-mono text-xs" style={{ color: 'var(--text-secondary)' }}>{ipMl.ptr}</span>
            </div>
          )}
        </div>

        {/* Sources OSINT (indépendantes du modèle) */}
        <div style={{ borderTop: '1px solid var(--border)', paddingTop: '12px' }}>
          <p className="text-[10px] font-bold uppercase tracking-widest mb-2" style={{ color: 'var(--text-secondary)' }}>
            Sources OSINT indépendantes (non utilisées par A0)
          </p>
          <div className="grid grid-cols-2 gap-2">
            {[
              { key: 'virustotal',     label: 'VirusTotal',
                val: osintSrc?.virustotal
                  ? `${osintSrc.virustotal.malicious ?? '?'} malveillants / ${osintSrc.virustotal.suspicious ?? '?'} suspects`
                  : null },
              { key: 'abuseipdb',     label: 'AbuseIPDB',
                val: osintSrc?.abuseipdb
                  ? `${osintSrc.abuseipdb.abuse_confidence_score ?? '?'}/100 · ${osintSrc.abuseipdb.total_reports ?? '?'} signalements`
                  : null },
              { key: 'alienvault_otx', label: 'AlienVault OTX',
                val: osintSrc?.alienvault_otx
                  ? `${osintSrc.alienvault_otx.otx_pulse_count ?? '?'} pulses · score ${osintSrc.alienvault_otx.otx_risk_score ?? '?'}/100`
                  : null },
              { key: 'shodan',        label: 'Shodan',
                val: osintSrc?.shodan
                  ? `${osintSrc.shodan.ports_open_count ?? '?'} ports ouverts`
                    + (osintSrc.shodan.vulnerability_count ? ` · ${osintSrc.shodan.vulnerability_count} CVE` : '')
                  : null },
            ].map(({ key, label, val }) => (
              <div key={key} className="rounded-lg px-3 py-2"
                style={{ backgroundColor: 'var(--bg-base)', border: '1px solid var(--border)' }}>
                <p className="text-xs font-semibold" style={{ color: 'var(--text-secondary)' }}>{label}</p>
                {val
                  ? <p className="text-xs font-mono" style={{ color: 'var(--text-primary)' }}>{val}</p>
                  : <p className="text-[10px] italic" style={{ color: 'var(--text-disabled)' }}>Non disponible</p>
                }
              </div>
            ))}
          </div>
        </div>

        {/* Note architecture */}
        <p className="text-[10px] mt-3 flex items-start gap-1.5" style={{ color: 'var(--text-muted)' }}>
          <span className="flex-shrink-0">ℹ</span>
          Le modèle ML utilise ces features comportementales. VT, AbuseIPDB et OTX sont des sources OSINT indépendantes.
        </p>
      </div>
    </Card>
  );
}

// ── Indicateurs OSINT (ML features) ──────────────────────────────────────────

function OSINTIndicators({ aiAnalysis }) {
  if (!aiAnalysis?.features_used) return null;
  const features = aiAnalysis.features_used;
  const missing = aiAnalysis.missing_features ?? [];

  return (
    <Card className="mb-4">
      <div className="px-5 py-3" style={{ borderBottom: '1px solid var(--border)' }}>
        <SectionTitle sub="6 indicateurs envoyés au modèle XGBoost">
          Indicateurs OSINT analysés
        </SectionTitle>
      </div>
      <div className="p-4">
        <div className="grid grid-cols-2 gap-2">
          {Object.entries(features).map(([key, val]) => {
            const meta = FEAT_LABELS[key] || { label: key, source: '' };
            const isMissing = val === null || val === undefined;
            return (
              <div key={key} className="rounded-lg px-3 py-2.5 flex items-center gap-3"
                style={{
                  backgroundColor: isMissing ? 'var(--bg-base)' : 'var(--bg-surface)',
                  border: '1px solid var(--border)',
                }}>
                <div className="flex-1 min-w-0">
                  <p className="text-xs font-medium" style={{ color: 'var(--text-muted)' }}>
                    {meta.source}
                  </p>
                  <p className="text-sm" style={{ color: 'var(--text-secondary)' }}>
                    {meta.label}
                  </p>
                </div>
                {isMissing ? (
                  <span className="text-xs italic font-mono px-1.5 py-0.5 rounded"
                    style={{ backgroundColor: '#f3f4f6', color: 'var(--text-disabled)', border: '1px solid var(--border)' }}>
                    N/D
                  </span>
                ) : (
                  <span className="text-sm font-bold font-mono" style={{ color: 'var(--text-primary)' }}>
                    {val}
                  </span>
                )}
              </div>
            );
          })}
        </div>
        {missing.length > 0 && (
          <p className="text-xs mt-3 flex items-center gap-1.5" style={{ color: '#a16207' }}>
            {missing.length} indicateur(s) indisponible(s) — XGBoost gère les valeurs manquantes nativement (NaN).
          </p>
        )}
      </div>
    </Card>
  );
}

// ── Indicateurs ML URL ───────────────────────────────────────────────────────

const URL_FEAT_LABELS = {
  len_url             : { label: 'Longueur URL' },
  len_hostname        : { label: 'Longueur hostname' },
  len_path            : { label: 'Longueur path' },
  len_query           : { label: 'Longueur query' },
  num_dots            : { label: 'Nombre de points (.)' },
  num_hyphens         : { label: 'Nombre de tirets (-)' },
  num_digits          : { label: 'Nombre de chiffres' },
  ratio_digits        : { label: 'Ratio chiffres' },
  entropy_url         : { label: 'Entropie URL' },
  entropy_hostname    : { label: 'Entropie hostname' },
  num_subdomains      : { label: 'Sous-domaines' },
  path_depth          : { label: 'Profondeur path' },
  num_params          : { label: 'Paramètres query' },
  max_digit_seq       : { label: 'Séquence chiffres max' },
  has_at              : { label: 'Contient @' },
  has_ip_in_url       : { label: 'IP dans URL' },
  num_special_chars   : { label: 'Caractères spéciaux' },
  suspicious_kw_count : { label: 'Mots-clés suspects' },
  has_https           : { label: 'HTTPS' },
};

function UrlIndicators({ aiAnalysis }) {
  const urlMl = aiAnalysis?.url_ml;
  if (!urlMl) return null;
  const features = urlMl.features_used || {};
  const tld      = urlMl.tld_used;

  return (
    <Card className="mb-4">
      <div className="px-5 py-3" style={{ borderBottom: '1px solid var(--border)' }}>
        <SectionTitle sub="19 features lexicales calculées depuis l'URL — sans VT ni AbuseIPDB">
          Modèle ML URL — Features d'entrée
        </SectionTitle>
      </div>
      <div className="p-4">
        <div className="grid grid-cols-2 gap-2 mb-3">
          {Object.entries(URL_FEAT_LABELS).map(([key, meta]) => {
            const val       = features[key];
            const isMissing = val === null || val === undefined;
            return (
              <div key={key} className="rounded-lg px-3 py-2.5 flex items-center gap-3"
                style={{ backgroundColor: isMissing ? 'var(--bg-base)' : 'var(--bg-surface)', border: '1px solid var(--border)' }}>
                <p className="text-sm flex-1 min-w-0" style={{ color: 'var(--text-secondary)' }}>{meta.label}</p>
                {isMissing
                  ? <span className="text-xs italic font-mono px-1.5 py-0.5 rounded"
                      style={{ backgroundColor: '#f3f4f6', color: 'var(--text-disabled)', border: '1px solid var(--border)' }}>N/D</span>
                  : <span className="text-sm font-bold font-mono" style={{ color: 'var(--text-primary)' }}>{String(val)}</span>
                }
              </div>
            );
          })}
        </div>
        {tld && (
          <p className="text-xs flex items-center gap-1.5" style={{ color: 'var(--text-muted)' }}>
            TLD détecté : <span className="font-mono font-semibold">{tld}</span>
            <span style={{ marginLeft: 8 }}>→ encodé via OneHotEncoder (handle_unknown="ignore")</span>
          </p>
        )}
        <p className="text-[10px] mt-2" style={{ color: 'var(--text-muted)' }}>
          Le modèle XGBoost URL utilise ces 19 features lexicales + le TLD encodé.
          VT, AbuseIPDB et OTX sont des sources OSINT indépendantes — elles n'entrent PAS dans ce modèle.
        </p>
      </div>
    </Card>
  );
}

// ── Explication SHAP ──────────────────────────────────────────────────────────

function ShapExplanation({ aiAnalysis }) {
  if (!aiAnalysis?.shap_contributions?.length) return null;
  const contribs = aiAnalysis.shap_contributions;
  const maxAbs = Math.max(...contribs.map(x => Math.abs(x.shap_value)));

  return (
    <Card className="mb-4">
      <div className="px-5 py-3" style={{ borderBottom: '1px solid var(--border)' }}>
        <SectionTitle sub="Explication locale spécifique à cette cible — pas l'importance globale du modèle">
          Pourquoi ce score ? — Analyse SHAP
        </SectionTitle>
      </div>
      <div className="p-4 space-y-3">
        {contribs.map((c, i) => {
          const isPositive = c.shap_value > 0;
          const color  = isPositive ? '#dc2626' : '#16a34a';
          const bgCol  = isPositive ? '#fff1f2' : '#f0fdf4';
          const border = isPositive ? '#fecaca' : '#bbf7d0';
          const barPct = maxAbs > 0 ? Math.round((Math.abs(c.shap_value) / maxAbs) * 100) : 0;
          const meta = FEAT_LABELS[c.feature] || { label: c.feature, source: '' };
          const valStr = c.value !== null && c.value !== undefined ? String(c.value) : 'N/D';

          return (
            <div key={i} className="rounded-lg p-3" style={{ backgroundColor: bgCol, border: `1px solid ${border}` }}>
              <div className="flex items-center justify-between mb-2">
                <div className="flex items-center gap-2">
                  <div>
                    <p className="text-xs font-medium" style={{ color: 'var(--text-muted)' }}>{meta.source}</p>
                    <p className="text-sm font-semibold" style={{ color: 'var(--text-primary)' }}>{meta.label}</p>
                  </div>
                  <span className="text-xs font-mono px-2 py-0.5 rounded font-semibold"
                    style={{ backgroundColor: 'var(--bg-surface)', border: '1px solid var(--border)', color: 'var(--text-secondary)' }}>
                    {valStr}
                  </span>
                </div>
                <div className="flex items-center gap-2 flex-shrink-0">
                  <span className="text-sm font-bold" style={{ color }}>
                    {isPositive ? '↑' : '↓'} {isPositive ? '+' : ''}{c.shap_value.toFixed(4)}
                  </span>
                  <span className="text-[11px] font-medium px-2 py-0.5 rounded"
                    style={{ backgroundColor: isPositive ? '#fef2f2' : '#f0fdf4', color }}>
                    {isPositive ? 'Augmente le risque' : 'Réduit le risque'}
                  </span>
                </div>
              </div>
              <div className="w-full rounded-full" style={{ height: 4, backgroundColor: 'var(--border)' }}>
                <div className="rounded-full transition-all" style={{ height: 4, width: `${barPct}%`, backgroundColor: color }} />
              </div>
            </div>
          );
        })}
      </div>
    </Card>
  );
}

// ── Analyse LLM en 7 phases ───────────────────────────────────────────────────

function SevenPhases({ phases }) {
  const [openKeys, setOpenKeys] = useState(
    Object.fromEntries(PHASE_META.map(p => [p.key, p.key === 'recommander' || p.key === 'prioriser']))
  );

  if (!phases) return null;

  const toggle = (key) => setOpenKeys(s => ({ ...s, [key]: !s[key] }));

  return (
    <Card className="mb-4">
      <div className="px-5 py-3" style={{ borderBottom: '1px solid var(--border)' }}>
        <SectionTitle sub="Analyse structurée générée par le LLM à partir des données OSINT et ML">
          Analyse en 7 phases
        </SectionTitle>
      </div>
      <div className="divide-y" style={{ borderColor: 'var(--border)' }}>
        {PHASE_META.map(({ key, label, color }, idx) => {
          const val = phases[key];
          if (val === undefined || val === null) return null;
          const isOpen = openKeys[key] ?? false;

          return (
            <div key={key}>
              <button
                onClick={() => toggle(key)}
                className="w-full flex items-center gap-3 px-5 py-3 t-hover transition-colors text-left"
              >
                <span className="w-7 h-7 rounded-full flex items-center justify-center text-[11px] font-black flex-shrink-0"
                  style={{ backgroundColor: color + '18', color, border: `1.5px solid ${color}40` }}>
                  {idx + 1}
                </span>
                <span className="text-sm font-semibold flex-1" style={{ color: 'var(--text-primary)' }}>
                  {label}
                </span>
                <svg className={`w-4 h-4 transition-transform flex-shrink-0 ${isOpen ? 'rotate-180' : ''}`}
                  style={{ color: 'var(--text-muted)' }} fill="none" stroke="currentColor" viewBox="0 0 24 24">
                  <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M19 9l-7 7-7-7" />
                </svg>
              </button>

              {isOpen && (
                <div className="px-5 pb-4 pt-1" style={{ backgroundColor: 'var(--bg-base)' }}>
                  {typeof val === 'string' && (
                    <p className="text-sm leading-relaxed" style={{ color: 'var(--text-secondary)' }}>{val}</p>
                  )}
                  {Array.isArray(val) && val.map((item, i) => {
                    if (typeof item === 'string') {
                      return (
                        <div key={i} className="flex items-start gap-2 py-2"
                          style={{ borderBottom: i < val.length - 1 ? '1px solid var(--border)' : 'none' }}>
                          <span className="w-5 h-5 rounded-full text-[10px] font-bold flex items-center justify-center flex-shrink-0 mt-0.5"
                            style={{ backgroundColor: color + '18', color, border: `1px solid ${color}30` }}>
                            {i + 1}
                          </span>
                          <p className="text-sm" style={{ color: 'var(--text-secondary)' }}>{item}</p>
                        </div>
                      );
                    }
                    const priority = (item.priority || '').toUpperCase();
                    const pcfg = PRIORITY_CFG[priority] || PRIORITY_CFG.LOW;
                    const action = item.action || item.step || '';
                    const reason = item.reason || item.tool_or_method || '';
                    return (
                      <div key={i} className="rounded-lg p-3 mb-2"
                        style={{ backgroundColor: pcfg.bg, border: `1px solid ${pcfg.border}` }}>
                        <div className="flex items-start gap-2 mb-1.5">
                          <PriorityBadge priority={priority} />
                          <p className="text-sm font-medium leading-snug" style={{ color: 'var(--text-primary)' }}>{action}</p>
                        </div>
                        {reason && (
                          <p className="text-[11px] pl-1" style={{ color: 'var(--text-muted)' }}>
                            <span className="font-semibold">Justification :</span> {reason}
                          </p>
                        )}
                      </div>
                    );
                  })}
                </div>
              )}
            </div>
          );
        })}
      </div>
    </Card>
  );
}

// ── Indicateurs clés + Limitations ───────────────────────────────────────────

function FindingsLimitations({ llm }) {
  const findings = llm?.key_findings ?? [];
  const limitations = (llm?.limitations ?? []).filter(l =>
    l.toLowerCase().includes('disponible') || l.toLowerCase().includes('not available')
  );
  if (!findings.length && !limitations.length) return null;

  return (
    <div className="grid grid-cols-1 gap-4 mb-4" style={{ gridTemplateColumns: findings.length && limitations.length ? '1fr 1fr' : '1fr' }}>
      {findings.length > 0 && (
        <Card>
          <div className="px-5 py-3" style={{ borderBottom: '1px solid var(--border)' }}>
            <SectionTitle>Indicateurs clés observés</SectionTitle>
          </div>
          <div className="p-4 space-y-2">
            {findings.map((f, i) => (
              <div key={i} className="flex items-start gap-2">
                <span className="mt-1 flex-shrink-0 w-1.5 h-1.5 rounded-full" style={{ backgroundColor: 'var(--accent)' }}/>
                <p className="text-sm" style={{ color: 'var(--text-secondary)' }}>{f}</p>
              </div>
            ))}
          </div>
        </Card>
      )}
      {limitations.length > 0 && (
        <Card>
          <div className="px-5 py-3" style={{ borderBottom: '1px solid var(--border)' }}>
            <SectionTitle>Données indisponibles</SectionTitle>
          </div>
          <div className="p-4 space-y-2">
            {limitations.map((l, i) => (
              <div key={i} className="flex items-start gap-2">
                <span className="text-[11px] font-bold flex-shrink-0 mt-0.5" style={{ color: 'var(--text-muted)' }}>—</span>
                <p className="text-[11px] italic" style={{ color: 'var(--text-muted)' }}>{l}</p>
              </div>
            ))}
          </div>
        </Card>
      )}
    </div>
  );
}

// ── Source card ───────────────────────────────────────────────────────────────

function SourceCard({ item }) {
  const [open, setOpen] = useState(false);
  const LABEL = {
    shodan: 'Shodan', virustotal: 'VirusTotal', abuseipdb: 'AbuseIPDB',
    alienvault_otx: 'AlienVault OTX', whois: 'WHOIS / DNS', urlhaus: 'URLhaus',
    threatfox: 'ThreatFox', email_osint: 'Email OSINT',
  };
  const name = LABEL[item.source] || item.source;
  const d = item.processed_data || {};

  const RenderedData = () => {
    if (Object.keys(d).length === 0)
      return <p className="text-xs italic" style={{ color: 'var(--text-disabled)' }}>Aucune donnée disponible.</p>;

    const FIELDS = {
      // Pour virustotal : adapter selon hash_status si c'est un hash
      // known → afficher les compteurs réels (même 0 est valide)
      // unknown / unavailable → ne pas afficher de compteurs numériques
      virustotal: (() => {
        const hs = d.hash_status;
        if (hs === 'unknown' || hs === 'unavailable') {
          // Hash non référencé ou API indisponible → compteurs sans signification
          return [['Statut VT','hash_status'],['Hash trouvé','hash_found'],['Fichier','file_name'],['Type','file_type']];
        }
        if (hs === 'known') {
          // Hash connu → compteurs réels depuis champs vt_malicious (format hash)
          return [['Moteurs malveillants','vt_malicious'],['Moteurs suspects','vt_suspicious'],['Total moteurs','total_engines'],['Fichier','file_name'],['Type','file_type']];
        }
        // IP / domain / URL → champs sans préfixe vt_
        return [['Moteurs malveillants','malicious'],['Moteurs suspects','suspicious'],['Total moteurs','total_engines'],['Réputation','reputation'],['Pays','country']];
      })(),
      abuseipdb:      [["Score d'abus (/100)",'abuse_confidence_score'],['Signalements totaux','total_reports'],['Signaleurs','distinct_reporters'],['Nœud Tor','is_tor'],['Pays','country_code'],['Dernière alerte','last_reported_at']],
      shodan:         [['Ports ouverts','ports_open'],['Organisation','org'],['OS','os'],['Pays','country'],['Vulnérabilités CVE','vulnerability_count'],['CVSS max','max_cvss']],
      whois:          [['Registrar','registrar'],['Âge (jours)','domain_age_days'],['Créé le','creation_date'],['Expire','expiration_date'],['Domaine récent','recently_created']],
      alienvault_otx: [['Pulses','otx_pulse_count'],['Score OTX','otx_risk_score'],['Famille malware','malware_family'],['Type menace','threat_type'],['Premier vu','first_seen']],
    }[item.source];

    if (FIELDS) {
      return (
        <div className="grid grid-cols-2 gap-0">
          {FIELDS.map(([lbl, key]) => (
            <DataValue key={key} label={lbl}
              value={d[key] !== undefined && d[key] !== null
                ? (typeof d[key] === 'boolean' ? (d[key] ? 'Oui' : 'Non') : d[key])
                : null}
            />
          ))}
        </div>
      );
    }
    return (
      <div className="grid grid-cols-2 gap-0">
        {Object.entries(d).slice(0, 12).map(([k, v]) => (
          <DataValue key={k} label={k} value={typeof v === 'object' ? JSON.stringify(v) : v} />
        ))}
      </div>
    );
  };

  return (
    <Card className="mb-2">
      <button onClick={() => setOpen(v => !v)}
        className="w-full flex items-center justify-between px-4 py-3 t-hover transition-colors text-left rounded">
        <div className="flex items-center gap-3">
          <span className="text-sm font-semibold" style={{ color: 'var(--text-primary)' }}>{name}</span>
          <span className="text-[10px] font-mono px-1.5 py-0.5 rounded"
            style={{ backgroundColor: 'var(--bg-base)', border: '1px solid var(--border)', color: 'var(--text-muted)' }}>
            {item.data_type}
          </span>
        </div>
        <div className="flex items-center gap-2">
          {item.risk_level && <SeverityBadge severity={item.risk_level} />}
          <span className="text-[10px]" style={{ color: 'var(--text-muted)' }}>{formatDate(item.collected_at)}</span>
          <svg className={`w-4 h-4 transition-transform ${open ? 'rotate-180' : ''}`}
            style={{ color: 'var(--text-muted)' }} fill="none" stroke="currentColor" viewBox="0 0 24 24">
            <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M19 9l-7 7-7-7" />
          </svg>
        </div>
      </button>
      {open && (
        <div className="px-4 pb-4 pt-1" style={{ borderTop: '1px solid var(--border)' }}>
          <RenderedData />
        </div>
      )}
    </Card>
  );
}

// ── Barre horizontale simple (CSSpur, pas de lib) ───────────────────────────

function HBar({ label, value, max, color, unit = '' }) {
  const pct = max > 0 ? Math.min((value / max) * 100, 100) : 0;
  return (
    <div className="flex items-center gap-3 py-1.5">
      <span className="text-xs w-28 flex-shrink-0 font-medium truncate"
        style={{ color: 'var(--text-secondary)' }}>{label}</span>
      <div className="flex-1 rounded-full overflow-hidden" style={{ height: 8, backgroundColor: 'var(--border)' }}>
        <div className="rounded-full transition-all" style={{ width: `${pct}%`, height: 8, backgroundColor: color }} />
      </div>
      <span className="text-xs font-bold font-mono w-16 text-right flex-shrink-0"
        style={{ color: pct > 0 ? color : 'var(--text-muted)' }}>
        {value != null ? `${value}${unit}` : '—'}
      </span>
    </div>
  );
}

// ── Explication vulgarisée utilisateur ───────────────────────────────────────

function UserExplanation({ llm, riskLevel }) {
  const explanation = llm?.user_explanation;
  if (!explanation) return null;

  const cfg = RISK_CFG[riskLevel] || RISK_CFG.LOW;

  return (
    <Card className="mb-4" style={{ border: `1.5px solid ${cfg.border}`, backgroundColor: cfg.bg }}>
      <div className="px-5 py-3" style={{ borderBottom: `1px solid ${cfg.border}` }}>
        <div className="flex items-center gap-2">
          <p className="text-xs font-bold uppercase tracking-widest" style={{ color: cfg.color }}>
            Analyse
          </p>
        </div>
        <p className="text-xs mt-0.5" style={{ color: 'var(--text-muted)' }}>
          Synthèse contextuelle de l'investigation
        </p>
      </div>
      <div className="px-5 py-4">
        <p className="text-sm leading-relaxed" style={{ color: 'var(--text-secondary)' }}>
          {explanation}
        </p>
      </div>
    </Card>
  );
}

// ── Onglet Vue d'ensemble ─────────────────────────────────────────────────────

function OverviewTab({ inv, collected_data, alerts, ai_analysis }) {
  // ── Extraire les valeurs OSINT brutes ──────────────────────────────────────
  const osintCtx  = ai_analysis?.osint_context  || {};
  const osintSrc  = ai_analysis?.osint_sources  || {};

  // VT — valeur brute moteurs malveillants
  // Pour un hash : filtrer selon hash_status (unknown/unavailable → None, pas 0)
  const _vtMalRaw  = osintCtx.vt_malicious  ?? osintSrc?.virustotal?.malicious ?? null;
  const _vtSuspRaw = osintCtx.vt_suspicious ?? osintSrc?.virustotal?.suspicious ?? null;
  const _hashStatus = osintCtx.hash_status ?? null;
  const _isHashUnknown = inv.target_type === 'hash' &&
    (_hashStatus === 'unknown' || _hashStatus === 'unavailable' || _hashStatus === null);
  const vtMal  = _isHashUnknown ? null : _vtMalRaw;
  const vtSusp = _isHashUnknown ? null : _vtSuspRaw;
  const vtMax  = 72; // nombre typique de moteurs VT
  // AbuseIPDB — score /100
  const abScore   = osintCtx.abuse_score ?? osintSrc?.abuseipdb?.abuse_confidence_score ?? null;
  const abReports = osintCtx.abuse_reports ?? osintSrc?.abuseipdb?.total_reports ?? null;

  // OTX — pulses + score
  const otxPulses = osintCtx.otx_pulse_count ?? osintSrc?.alienvault_otx?.otx_pulse_count ?? null;
  const otxScore  = osintCtx.otx_risk_score  ?? osintSrc?.alienvault_otx?.otx_risk_score  ?? null;

  // Signaux additionnels
  const malFamily = osintCtx.malware_family;
  const hasKev    = osintCtx.has_known_exploited_vulnerability;
  const isTor     = osintCtx.is_tor;

  // ── Contributions ML (SHAP ou feature_importance IP A0) ──────────────────
  const shap     = ai_analysis?.shap_contributions || [];
  const isIp     = inv.target_type === 'ip' && ai_analysis?.pipeline_version === 'ip_a0_v1';
  const ipMlFeat = ai_analysis?.ip_ml?.features_used || {};

  // Pour l'IP A0 : construire des barres pseudo-importance à partir des features numériques
  const ipBars = isIp && Object.keys(ipMlFeat).length > 0
    ? Object.entries(ipMlFeat)
        .filter(([, v]) => v != null && typeof v === 'number')
        .map(([k, v]) => ({ label: k, value: v, absVal: Math.abs(v) }))
    : [];

  // SHAP : trier par |shap_value| desc, garder top 6
  const shapBars = shap.length > 0
    ? [...shap].sort((a, b) => Math.abs(b.shap_value) - Math.abs(a.shap_value)).slice(0, 6)
    : [];
  const shapMax = shapBars.length > 0 ? Math.abs(shapBars[0].shap_value) : 1;

  const hasOsint = vtMal != null || abScore != null || otxPulses != null || otxScore != null;
  const hasMlViz = shapBars.length > 0 || ipBars.length > 0;

  // Types OSINT-only : hash, email, username, phone
  const OSINT_ONLY_TYPES = ['hash', 'email', 'username', 'phone'];
  const isOsintOnly = OSINT_ONLY_TYPES.includes(inv.target_type)
    || ai_analysis?.pipeline_version?.startsWith('osint_only_');

  // Données OSINT spécifiques selon le type
  const osintScore   = ai_analysis?.osint_score;
  const osintNotes   = ai_analysis?.osint_notes;
  const riskLevel    = ai_analysis?.risk_level;
  const isUnknown    = riskLevel === 'UNKNOWN' || riskLevel == null;

  // Pour les hashes : résolution avec fallback sur collected_data
  const hashVt = inv.target_type === 'hash'
    ? resolveHashVtData(ai_analysis, collected_data)
    : null;

  return (
    <div className="space-y-4">

      {/* ── Explication utilisateur ── */}
      {ai_analysis?.llm_analysis?.user_explanation && (
        <UserExplanation llm={ai_analysis.llm_analysis} riskLevel={ai_analysis?.risk_level || (inv.risk_score >= 75 ? 'CRITICAL' : inv.risk_score >= 50 ? 'HIGH' : inv.risk_score >= 25 ? 'MEDIUM' : 'LOW')} />
      )}

      {/* ── Plan d'action — LLM ou action ML par défaut ── */}
      {(() => {
        const recs = ai_analysis?.llm_analysis?.analysis_phases?.recommander;
        if (recs?.length > 0) {
          return <ActionChecklist recommendations={recs} invId={inv.id} />;
        }
        // Fallback : action issue du modèle ML si LLM indisponible
        const level = ai_analysis?.risk_level || (inv.risk_score >= 75 ? 'CRITICAL' : inv.risk_score >= 50 ? 'HIGH' : inv.risk_score >= 25 ? 'MEDIUM' : 'LOW');
        const ACTION_MAP = {
          CRITICAL: 'Bloquer immédiatement et escalader au SOC',
          HIGH:     'Agir sous 24–48 heures — investigation approfondie requise',
          MEDIUM:   'Traiter dans la semaine — surveiller les évolutions',
          LOW:      'Surveillance standard — aucune action immédiate requise',
        };
        const defaultRec = [{ action: ACTION_MAP[level] || ACTION_MAP.LOW, priority: level === 'CRITICAL' ? 'URGENT' : level, reason: 'Recommandation basée sur le score ML (analyse LLM indisponible).' }];
        return <ActionChecklist recommendations={defaultRec} invId={inv.id} />;
      })()}

      {/* ── Carte Évaluation OSINT (types hash / email / username / phone) ── */}
      {isOsintOnly && (
        <Card style={{ border: `1.5px solid ${isUnknown ? '#e5e7eb' : (RISK_CFG[riskLevel] || RISK_CFG.UNKNOWN).border}` }}>
          <div className="px-5 py-3" style={{ borderBottom: '1px solid var(--border)' }}>
            <SectionTitle>Évaluation OSINT</SectionTitle>
            <p className="text-xs mt-0.5" style={{ color: 'var(--text-muted)' }}>
              Analyse basée exclusivement sur les renseignements OSINT disponibles pour cette cible
            </p>
          </div>
          <div className="px-5 py-4 space-y-3">
            {/* Niveau de risque OSINT */}
            <div className="flex items-center gap-3">
              <span className="text-xs font-semibold uppercase tracking-wider" style={{ color: 'var(--text-muted)', minWidth: 80 }}>Niveau</span>
              <span className="px-2 py-0.5 rounded text-xs font-bold uppercase"
                style={{
                  backgroundColor: (RISK_CFG[riskLevel] || RISK_CFG.UNKNOWN).badge,
                  color: (RISK_CFG[riskLevel] || RISK_CFG.UNKNOWN).color,
                  border: `1px solid ${(RISK_CFG[riskLevel] || RISK_CFG.UNKNOWN).border}`,
                }}>
                {isUnknown ? 'DONNÉES INSUFFISANTES' : (RISK_CFG[riskLevel]?.label || riskLevel)}
              </span>
              {osintScore != null && !isUnknown && (
                <span className="text-sm font-mono font-bold" style={{ color: (RISK_CFG[riskLevel] || RISK_CFG.UNKNOWN).color }}>
                  {osintScore}/100
                </span>
              )}
            </div>

            {/* Note explicative */}
            {osintNotes && (
              <div className="text-sm leading-relaxed p-3 rounded"
                style={{ backgroundColor: 'var(--bg-base)', border: '1px solid var(--border)', color: 'var(--text-secondary)' }}>
                {osintNotes}
              </div>
            )}

            {/* Avertissement données insuffisantes */}
            {isUnknown && (
              <div className="flex items-start gap-2 text-xs p-3 rounded"
                style={{ backgroundColor: '#fefce8', border: '1px solid #fde68a', color: '#92400e' }}>
                <span>Absence de données ≠ absence de menace. Les sources OSINT n'ont pas pu fournir de résultats exploitables pour cette cible.</span>
              </div>
            )}

            {/* Détails spécifiques hash */}
            {inv.target_type === 'hash' && (() => {
              const vm = hashVt?.vt_malicious;
              const te = hashVt?.total_engines;
              const hs = hashVt?.hash_status;
              return (
                <div className="grid grid-cols-2 gap-0 text-xs">
                  <div className="py-1.5 pr-4">
                    <span style={{ color: 'var(--text-muted)' }}>Statut VT</span>
                    <span className="ml-2 font-semibold" style={{
                      color: hs === 'known' && vm > 0 ? '#dc2626'
                           : hs === 'known'            ? '#16a34a'
                           : '#6b7280'
                    }}>
                      {hs === 'known' && vm != null && vm > 0
                        ? `MALVEILLANT — ${vm}/${te ?? '?'} détections`
                        : hs === 'known'
                        ? `Connu — aucun moteur malveillant (${te ?? '?'} moteurs)`
                        : hs === 'unknown'
                        ? 'Non référencé dans VT'
                        : hs === 'unavailable'
                        ? 'API VT indisponible'
                        : 'Données insuffisantes'}
                    </span>
                  </div>
                  {vm != null && (
                    <div className="py-1.5">
                      <span style={{ color: 'var(--text-muted)' }}>Moteurs malveillants</span>
                      <span className="ml-2 font-semibold" style={{ color: vm > 0 ? '#dc2626' : 'var(--text-primary)' }}>
                        {vm}/{te ?? '?'}
                      </span>
                    </div>
                  )}
                  {vm == null && hs === 'unknown' && (
                    <div className="py-1.5">
                      <span style={{ color: 'var(--text-muted)' }}>Interprétation</span>
                      <span className="ml-2 font-semibold" style={{ color: '#92400e' }}>Hash non indexé — pas bénin</span>
                    </div>
                  )}
                </div>
              );
            })()}

            {/* Détails spécifiques email */}
            {inv.target_type === 'email' && (() => {
              const emailData = collected_data?.find(d => d.source === 'email_osint')?.processed_data || {};
              const srcAvail = emailData.sources_available || {};
              const anyAvail = Object.values(srcAvail).some(Boolean);
              return (
                <div className="space-y-1.5 text-xs">
                  {anyAvail ? (
                    <div className="flex flex-wrap gap-2">
                      {Object.entries(srcAvail).map(([src, ok]) => (
                        <span key={src} className="px-2 py-0.5 rounded font-mono"
                          style={{
                            backgroundColor: ok ? '#f0fdf4' : '#f9fafb',
                            border: `1px solid ${ok ? '#bbf7d0' : '#e5e7eb'}`,
                            color: ok ? '#15803d' : '#9ca3af',
                          }}>
                          {src} {ok ? '✓' : '—'}
                        </span>
                      ))}
                    </div>
                  ) : (
                    <p style={{ color: '#92400e' }}>Aucune source email n'a retourné de données exploitables (VT —, Abuse —, OTX —)</p>
                  )}
                  {emailData.data_breaches?.count > 0 && (
                    <p style={{ color: '#dc2626' }}>{emailData.data_breaches.count} fuite(s) de données détectée(s)</p>
                  )}
                </div>
              );
            })()}

            {/* Détails spécifiques username */}
            {inv.target_type === 'username' && (() => {
              const unData = collected_data?.find(d => d.source === 'username_osint')?.processed_data || {};
              const scanStatus = unData.scan_status;
              const sherlockOk = unData.sherlock_success;
              return (
                <div className="space-y-1.5 text-xs">
                  <div className="flex items-center gap-2">
                    <span style={{ color: 'var(--text-muted)' }}>Sherlock</span>
                    <span className="px-2 py-0.5 rounded font-semibold"
                      style={{
                        backgroundColor: sherlockOk ? '#f0fdf4' : '#f9fafb',
                        border: `1px solid ${sherlockOk ? '#bbf7d0' : '#e5e7eb'}`,
                        color: sherlockOk ? '#15803d' : '#9ca3af',
                      }}>
                      {scanStatus === 'completed' ? 'Scan complet' :
                       scanStatus === 'unavailable' ? 'Indisponible' :
                       scanStatus === 'invalid_input' ? 'Username invalide' : scanStatus || '—'}
                    </span>
                    {!sherlockOk && (
                      <span style={{ color: '#92400e' }}>Outil OSINT sans résultat exploitable</span>
                    )}
                  </div>
                  {sherlockOk && unData.accounts_found != null && (
                    <p style={{ color: 'var(--text-secondary)' }}>
                      {unData.accounts_found} compte(s) confirmé(s) par Sherlock
                    </p>
                  )}
                  {!sherlockOk && unData.potential_urls && Object.keys(unData.potential_urls).length > 0 && (
                    <p style={{ color: '#6b7280', fontStyle: 'italic' }}>
                      URLs potentielles listées ci-dessous — non vérifiées, non confirmées
                    </p>
                  )}
                </div>
              );
            })()}
          </div>
        </Card>
      )}

      {/* ── Bar chart OSINT ── */}
      {hasOsint && (
        <Card>
          <div className="px-5 py-3" style={{ borderBottom: '1px solid var(--border)' }}>
            <SectionTitle>Signaux OSINT</SectionTitle>
          </div>
          <div className="px-5 py-4">
            {vtMal  != null && <HBar label="VT — malveillants"  value={vtMal}   max={vtMax} color="#dc2626" />}
            {vtSusp != null && <HBar label="VT — suspects"      value={vtSusp}  max={vtMax} color="#ea580c" />}
            {abScore != null && <HBar label="AbuseIPDB score"   value={abScore} max={100}   color="#f59e0b" unit="/100" />}
            {abReports != null && abReports > 0 && (
              <HBar label="AbuseIPDB signalements" value={abReports} max={Math.max(abReports, 100)} color="#f59e0b" />
            )}
            {otxScore   != null && <HBar label="OTX score"   value={otxScore}   max={100} color="#8b5cf6" unit="/100" />}
            {otxPulses  != null && <HBar label="OTX pulses"  value={otxPulses}  max={Math.max(otxPulses, 20)} color="#8b5cf6" />}

            {/* Signaux booléens */}
            {(malFamily || hasKev || isTor) && (
              <div className="flex flex-wrap gap-2 mt-3 pt-3" style={{ borderTop: '1px solid var(--border)' }}>
                {malFamily && (
                  <span className="text-xs px-2 py-0.5 rounded font-semibold"
                    style={{ backgroundColor: '#fef2f2', border: '1px solid #fecaca', color: '#dc2626' }}>
                    {malFamily}
                  </span>
                )}
                {hasKev && (
                  <span className="text-xs px-2 py-0.5 rounded font-semibold"
                    style={{ backgroundColor: '#fef2f2', border: '1px solid #fecaca', color: '#dc2626' }}>
                    CISA KEV
                  </span>
                )}
                {isTor && (
                  <span className="text-xs px-2 py-0.5 rounded font-semibold"
                    style={{ backgroundColor: '#f5f3ff', border: '1px solid #ddd6fe', color: '#7c3aed' }}>
                    Nœud TOR
                  </span>
                )}
              </div>
            )}

            {!hasOsint && (
              <p className="text-sm italic py-2" style={{ color: 'var(--text-muted)' }}>
                Aucun signal OSINT détecté.
              </p>
            )}
          </div>
        </Card>
      )}

      {/* ── Bar chart ML ── */}
      {hasMlViz && (
        <Card>
          <div className="px-5 py-3" style={{ borderBottom: '1px solid var(--border)' }}>
            <SectionTitle>
              {shapBars.length > 0 ? 'Contributions SHAP — facteurs ML' : 'Features modèle ML'}
            </SectionTitle>
          </div>
          <div className="px-5 py-4">
            {shapBars.length > 0 && shapBars.map((c, i) => {
              const isPos = c.shap_value > 0;
              const color = isPos ? '#dc2626' : '#16a34a';
              const pct   = shapMax > 0 ? (Math.abs(c.shap_value) / shapMax) * 100 : 0;
              const label = FEAT_LABELS[c.feature]?.label || c.feature;
              return (
                <div key={i} className="flex items-center gap-3 py-1.5">
                  <span className="text-xs w-36 flex-shrink-0 truncate font-medium"
                    style={{ color: 'var(--text-secondary)' }}>{label}</span>
                  <div className="flex-1 rounded-full overflow-hidden" style={{ height: 8, backgroundColor: 'var(--border)' }}>
                    <div className="rounded-full" style={{ width: `${pct}%`, height: 8, backgroundColor: color }} />
                  </div>
                  <span className="text-xs font-bold font-mono w-20 text-right flex-shrink-0" style={{ color }}>
                    {isPos ? '+' : ''}{c.shap_value.toFixed(4)}
                  </span>
                </div>
              );
            })}
            {isIp && ipBars.length > 0 && shapBars.length === 0 && ipBars.map(({ label, value }, i) => (
              <div key={i} className="flex items-center gap-3 py-1.5">
                <span className="text-xs w-36 flex-shrink-0 truncate font-medium"
                  style={{ color: 'var(--text-secondary)' }}>{label}</span>
                <div className="flex-1 flex items-center">
                  <span className="text-xs font-mono font-bold" style={{ color: 'var(--text-primary)' }}>{String(value)}</span>
                </div>
              </div>
            ))}
          </div>
        </Card>
      )}

      {/* ── Alertes résumé ── */}
      {alerts.length > 0 && (
        <Card>
          <div className="px-5 py-3" style={{ borderBottom: '1px solid var(--border)' }}>
            <SectionTitle>{alerts.length} alerte(s)</SectionTitle>
          </div>
          <div className="px-5 py-3 space-y-2">
            {alerts.slice(0, 4).map(a => {
              const c = { critical: '#dc2626', high: '#ea580c', medium: '#ca8a04', low: '#16a34a' }[a.severity] || '#9ca3af';
              return (
                <div key={a.id} className="flex items-center gap-3 py-1"
                  style={{ borderLeft: `3px solid ${c}`, paddingLeft: 10 }}>
                  <p className="text-sm" style={{ color: 'var(--text-primary)' }}>{a.title}</p>
                </div>
              );
            })}
            {alerts.length > 4 && (
              <p className="text-xs" style={{ color: 'var(--text-muted)' }}>
                + {alerts.length - 4} alerte(s) → onglet Alertes
              </p>
            )}
          </div>
        </Card>
      )}

      {/* Aucune donnée */}
      {!hasOsint && !hasMlViz && alerts.length === 0 && (
        <Card className="p-8 text-center">
          <p className="text-sm" style={{ color: 'var(--text-muted)' }}>Aucune donnée disponible pour cette investigation.</p>
        </Card>
      )}
    </div>
  );
}

// ── Page principale ───────────────────────────────────────────────────────────

// ── Composant HistoryTab ───────────────────────────────────────────────────

function VariationBadge({ value }) {
  if (value === null || value === undefined) return <span className="text-gray-500">—</span>;
  const sign = value > 0 ? '+' : '';
  const color = value > 0 ? 'text-red-400' : value < 0 ? 'text-green-400' : 'text-gray-400';
  return <span className={`font-semibold ${color}`}>{sign}{value.toFixed(1)} pts</span>;
}

function HistoryTab({ targetNormalized }) {
  const [history, setHistory] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  useEffect(() => {
    if (!targetNormalized) { setLoading(false); return; }
    setLoading(true);
    api.get(`${API_BASE}/history/${encodeURIComponent(targetNormalized)}`)
      .then(res => { setHistory(res.data); setLoading(false); })
      .catch(() => { setError('Impossible de charger l\'historique.'); setLoading(false); });
  }, [targetNormalized]);

  if (!targetNormalized) return (
    <Card className="p-8 text-center">
      <p className="text-sm" style={{ color: 'var(--text-muted)' }}>
        Historique disponible après la prochaine analyse de cette cible.
      </p>
    </Card>
  );

  if (loading) return <div className="py-8"><LoadingSpinner /></div>;
  if (error) return <Card className="p-6"><p className="text-red-400 text-sm">{error}</p></Card>;
  if (!history) return null;

  const { stats, investigations } = history;
  const validItems = investigations.filter(i => i.is_valid);

  return (
    <div className="space-y-5">
      {/* Stats */}
      <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
        {[
          { label: 'Analyses totales', value: history.total_investigations },
          { label: 'Dernier score', value: stats.last_score != null ? `${stats.last_score.toFixed(1)}/100` : '—' },
          { label: 'Variation', value: <VariationBadge value={stats.variation} /> },
          { label: 'Niveau', value: stats.level_transition || stats.last_level || '—' },
        ].map(({ label, value }) => (
          <Card key={label} className="p-3 text-center">
            <p className="text-[10px] uppercase tracking-wider mb-1" style={{ color: 'var(--text-muted)' }}>{label}</p>
            <p className="text-sm font-semibold" style={{ color: 'var(--text-primary)' }}>{value}</p>
          </Card>
        ))}
      </div>

      {/* Graphe temporel */}
      {validItems.length >= 2 && (
        <Card className="p-4">
          <p className="text-xs font-semibold uppercase tracking-wider mb-3" style={{ color: 'var(--text-muted)' }}>
            Évolution du Risk Score
          </p>
          <Suspense fallback={<div className="h-32 flex items-center justify-center text-gray-500 text-sm">Chargement du graphe…</div>}>
            <RiskChart data={validItems} />
          </Suspense>
        </Card>
      )}

      {/* Tableau des investigations */}
      <Card>
        <div className="p-3 border-b" style={{ borderColor: 'var(--border)' }}>
          <p className="text-xs font-semibold uppercase tracking-wider" style={{ color: 'var(--text-muted)' }}>
            Historique des analyses
          </p>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-sm">
            <thead>
              <tr className="text-[10px] uppercase tracking-wider" style={{ color: 'var(--text-muted)', borderBottom: '1px solid var(--border)' }}>
                <th className="text-left px-4 py-2">Date</th>
                <th className="text-right px-4 py-2">Score</th>
                <th className="text-left px-4 py-2">Niveau</th>
              </tr>
            </thead>
            <tbody>
              {[...investigations].reverse().map((inv, idx) => (
                <tr key={inv.id} style={{ borderBottom: '1px solid var(--border)', opacity: inv.is_valid ? 1 : 0.5 }}>
                  <td className="px-4 py-2 text-xs font-mono" style={{ color: 'var(--text-secondary)' }}>
                    {inv.created_at ? format(parseISO(inv.created_at), 'dd/MM/yyyy HH:mm') : '—'}
                  </td>
                  <td className="px-4 py-2 text-right font-semibold text-sm" style={{ color: 'var(--text-primary)' }}>
                    {inv.risk_score != null ? inv.risk_score.toFixed(1) : '—'}
                  </td>
                  <td className="px-4 py-2">
                    {inv.risk_level
                      ? <span className="text-xs px-1.5 py-0.5 rounded font-medium" style={{ background: 'var(--bg-base)', color: 'var(--text-secondary)', border: '1px solid var(--border)' }}>{inv.risk_level}</span>
                      : '—'}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Card>
    </div>
  );
}

export default function InvestigationDetail() {
  const { id }    = useParams();
  const navigate  = useNavigate();
  const { t }     = useLang();
  const [state, setState]   = useState({ loading: true, error: null, data: null });
  const [activeTab, setTab] = useState('overview');

  const load = useCallback(async () => {
    setState(s => ({ ...s, loading: true, error: null }));
    try {
      const data = await getInvestigation(id);
      setState({ loading: false, error: null, data });
    } catch (err) {
      setState({ loading: false, error: err.status === 404 ? '404' : (err.message ?? 'Erreur'), data: null });
    }
  }, [id]);

  useEffect(() => { load(); }, [load]);

  if (state.loading) return <div className="p-8"><LoadingSpinner /></div>;
  if (state.error === '404') return (
    <div className="p-8 flex flex-col items-center justify-center h-64 gap-3">
      <p className="text-sm" style={{ color: 'var(--text-muted)' }}>Investigation introuvable</p>
      <Link to="/investigations" className="text-sm font-medium" style={{ color: 'var(--accent)' }}>← Retour à la liste</Link>
    </div>
  );
  if (state.error) return <div className="p-6"><ErrorState message={state.error} onRetry={load} /></div>;

  const { investigation: inv, collected_data, alerts, ai_analysis } = state.data;

  // Onglets ML masqués pour les types OSINT-only (pas de modèle ML)
  // Double détection : pipeline_version (nouvelles investigations) OU target_type (anciennes)
  const OSINT_ONLY_TYPES = ['hash', 'email', 'username', 'phone'];
  const isOsintOnly = ai_analysis?.pipeline_version?.startsWith('osint_only_')
    || OSINT_ONLY_TYPES.includes(inv.target_type);

  const TABS = [
    { id: 'overview',   label: 'Vue d\'ensemble' },
    { id: 'historique', label: 'Historique' },
    { id: 'sources',    label: `Sources OSINT` },
    { id: 'alerts',     label: `Alertes (${alerts.length})` },
    // Onglets ML : masqués pour username/email/hash — pas de modèle ML disponible
    ...(!isOsintOnly ? [
      { id: 'llm',        label: 'Analyse approfondie' },
      { id: 'indicators', label: 'Indicateurs' },
    ] : [
      { id: 'llm',        label: 'Analyse OSINT' },
      { id: 'indicators', label: 'Indicateurs' },
    ]),
    { id: 'missing',    label: 'Données indisponibles' },
  ];

  const llm = ai_analysis?.llm_analysis;
  const recommendations = llm?.analysis_phases?.recommander ?? [];

  return (
    <div className="flex flex-col h-full overflow-auto">

      {/* Header */}
      <div className="page-header flex items-center gap-3 px-5 py-3">
        <button onClick={() => navigate('/investigations')}
          className="flex items-center gap-1.5 text-sm font-medium transition-colors t-hover px-2 py-1 rounded"
          style={{ color: 'var(--text-muted)' }}>
          <svg className="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24">
            <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M15 19l-7-7 7-7" />
          </svg>
          Retour
        </button>
        <div className="min-w-0 flex-1">
          <h1 className="text-base font-bold truncate font-mono" style={{ color: 'var(--text-primary)' }}>{inv.target_value}</h1>
          <p className="text-xs uppercase font-semibold" style={{ color: 'var(--text-muted)' }}>{inv.target_type}</p>
        </div>
      </div>

      {/* Bandeau risque — scrollable avec le contenu */}
      <div>
        <RiskBanner inv={inv} aiAnalysis={ai_analysis} collectedData={collected_data} />
      </div>

      {/* Onglets — sticky pour rester visibles en scrollant */}
      <div className="flex-shrink-0" style={{
        backgroundColor: 'var(--bg-surface)',
        borderBottom: '1px solid var(--border)',
        position: 'sticky',
        top: 0,
        zIndex: 10,
      }}>
        <div className="flex overflow-x-auto px-5" style={{ scrollbarWidth: 'none', msOverflowStyle: 'none' }}>
          {TABS.map(tab => (
            <button key={tab.id} onClick={() => setTab(tab.id)}
              className={`tab-item flex-shrink-0${activeTab === tab.id ? ' active' : ''}`}>
              {tab.label}
            </button>
          ))}
        </div>
      </div>

      {/* Contenu des onglets */}
      <div style={{ backgroundColor: 'var(--bg-base)', minHeight: '400px' }}>
        <div className="max-w-4xl mx-auto p-5">

          {/* ── Vue d'ensemble ── */}
          {activeTab === 'overview' && (
            <OverviewTab inv={inv} collected_data={collected_data} alerts={alerts} ai_analysis={ai_analysis} />
          )}

          {/* ── Historique ── */}
          {activeTab === 'historique' && (
            <HistoryTab
              targetNormalized={inv.target_normalized || inv.target_value}
              targetValue={inv.target_value}
            />
          )}

          {/* ── Sources OSINT ── */}
          {activeTab === 'sources' && (
            <>
              <p className="text-xs uppercase tracking-wider mb-3 font-semibold" style={{ color: 'var(--text-muted)' }}>
                Données collectées — {collected_data.length} source(s)
              </p>
              {collected_data.length === 0
                ? <Card className="p-8 text-center"><p className="text-sm" style={{ color: 'var(--text-muted)' }}>Aucune donnée collectée.</p></Card>
                : collected_data.map(item => <SourceCard key={item.id} item={item} />)
              }
            </>
          )}

          {/* ── Alertes ── */}
          {activeTab === 'alerts' && (
            <div className="space-y-2">
              {alerts.length === 0
                ? <Card className="p-8 text-center"><p className="text-sm" style={{ color: 'var(--text-muted)' }}>Aucune alerte générée.</p></Card>
                : alerts.map(alert => {
                    const c = { critical: '#dc2626', high: '#ea580c', medium: '#ca8a04', low: '#16a34a' }[alert.severity] || '#9ca3af';
                    return (
                      <Card key={alert.id} style={{ borderLeft: `4px solid ${c}` }}>
                        <div className="p-4">
                          <div className="flex items-start justify-between gap-3 mb-2">
                            <p className="text-sm font-semibold" style={{ color: 'var(--text-primary)' }}>{alert.title}</p>
                            <div className="flex items-center gap-2 flex-shrink-0">
                              <SeverityBadge severity={alert.severity} />
                              <span className="text-[10px]" style={{ color: 'var(--text-muted)' }}>{formatDate(alert.created_at)}</span>
                            </div>
                          </div>
                          <p className="text-sm mb-2" style={{ color: 'var(--text-secondary)' }}>{alert.description}</p>
                          {alert.evidence && Object.keys(alert.evidence).length > 0 && (
                            <div className="flex flex-wrap gap-1.5 mt-2 pt-2" style={{ borderTop: '1px solid var(--border)' }}>
                              {Object.entries(alert.evidence).map(([k, v]) => (
                                <span key={k} className="px-2 py-0.5 rounded font-mono text-[10px]"
                                  style={{ backgroundColor: 'var(--bg-base)', color: 'var(--text-secondary)', border: '1px solid var(--border)' }}>
                                  {k}: {JSON.stringify(v)}
                                </span>
                              ))}
                            </div>
                          )}
                        </div>
                      </Card>
                    );
                  })
              }
            </div>
          )}

          {/* ── Détails ML ── */}
          {activeTab === 'ml' && (
            <>
              {isOsintOnly ? (
                <Card className="p-8 text-center">
                  <p className="text-sm font-semibold mb-2" style={{ color: 'var(--text-secondary)' }}>
                    Évaluation OSINT
                  </p>
                  <p className="text-xs" style={{ color: 'var(--text-muted)' }}>
                    Les types email, username et hash utilisent exclusivement des sources OSINT.
                    L'évaluation du risque provient directement des données collectées.
                  </p>
                </Card>
              ) : (
                <>
                  {ai_analysis?.llm_error && (
                    <div className="notice-warning mb-4">
                      <svg className="w-4 h-4 flex-shrink-0 mt-0.5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                        <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M12 9v2m0 4h.01m-6.938 4h13.856c1.54 0 2.502-1.667 1.732-3L13.732 4c-.77-1.333-2.694-1.333-3.464 0L3.34 16c-.77 1.333.192 3 1.732 3z" />
                      </svg>
                      <span>Analyse LLM indisponible — <span className="font-mono text-xs">{ai_analysis.llm_error}</span>. Le score ML reste valide.</span>
                    </div>
                  )}
                  {!ai_analysis
                    ? <Card className="p-8 text-center"><p className="text-sm" style={{ color: 'var(--text-muted)' }}>Analyse ML non disponible.</p></Card>
                    : inv.target_type === 'url' && ai_analysis?.pipeline_version === 'url_xgboost_v1'
                      ? <UrlIndicators aiAnalysis={ai_analysis} />
                      : <OSINTIndicators aiAnalysis={ai_analysis} />
                  }
                  {<ShapExplanation aiAnalysis={ai_analysis} />}
                </>
              )}
            </>
          )}

          {/* ── Analyse approfondie (LLM 7 phases) ── */}
          {activeTab === 'llm' && (
            <>
              {llm?.analysis_phases
                ? <SevenPhases phases={llm.analysis_phases} />
                : llm?.summary || llm?.recommendation
                  ? (
                    <div className="space-y-3">
                      {llm.summary && (
                        <Card className="p-5">
                          <SectionTitle className="mb-3">Résumé de l'analyse</SectionTitle>
                          <p className="text-sm" style={{ color: 'var(--text-secondary)' }}>{llm.summary}</p>
                        </Card>
                      )}
                      {llm.recommendation && (
                        <Card className="p-5">
                          <SectionTitle className="mb-3">Recommandation</SectionTitle>
                          <p className="text-sm" style={{ color: 'var(--text-secondary)' }}>{llm.recommendation}</p>
                        </Card>
                      )}
                      {llm.key_findings?.length > 0 && (
                        <Card>
                          <div className="px-5 py-3" style={{ borderBottom: '1px solid var(--border)' }}>
                            <SectionTitle>Indicateurs clés</SectionTitle>
                          </div>
                          <div className="p-4 space-y-2">
                            {llm.key_findings.map((f, i) => (
                              <div key={i} className="flex items-start gap-2">
                                <span className="mt-1 flex-shrink-0 w-1.5 h-1.5 rounded-full" style={{ backgroundColor: 'var(--accent)' }} />
                                <p className="text-sm" style={{ color: 'var(--text-secondary)' }}>{f}</p>
                              </div>
                            ))}
                          </div>
                        </Card>
                      )}
                    </div>
                  )
                  : (
                    <Card className="p-8 text-center">
                      <p className="text-sm" style={{ color: 'var(--text-muted)' }}>
                        {ai_analysis?.llm_error
                          ? `Analyse LLM indisponible — ${ai_analysis.llm_error}`
                          : 'Analyse LLM non disponible pour cette investigation.'}
                      </p>
                    </Card>
                  )
              }
            </>
          )}

          {/* ── Indicateurs observés ── */}
          {activeTab === 'indicators' && (
            <>
              {llm
                ? (() => {
                    const findings = llm?.key_findings ?? [];
                    return findings.length > 0
                      ? (
                        <Card>
                          <div className="px-5 py-3" style={{ borderBottom: '1px solid var(--border)' }}>
                            <SectionTitle>Indicateurs clés observés</SectionTitle>
                          </div>
                          <div className="p-4 space-y-2">
                            {findings.map((f, i) => (
                              <div key={i} className="flex items-start gap-2">
                                <span className="mt-1 flex-shrink-0 w-1.5 h-1.5 rounded-full" style={{ backgroundColor: 'var(--accent)' }}/>
                                <p className="text-sm" style={{ color: 'var(--text-secondary)' }}>{f}</p>
                              </div>
                            ))}
                          </div>
                        </Card>
                      )
                      : <Card className="p-8 text-center"><p className="text-sm" style={{ color: 'var(--text-muted)' }}>Aucun indicateur identifié.</p></Card>;
                  })()
                : <Card className="p-8 text-center"><p className="text-sm" style={{ color: 'var(--text-muted)' }}>Analyse LLM non disponible.</p></Card>
              }
            </>
          )}

          {/* ── Données indisponibles ── */}
          {activeTab === 'missing' && (
            <>
              {llm
                ? (() => {
                    const limitations = (llm?.limitations ?? []).filter(l =>
                      l.toLowerCase().includes('disponible') || l.toLowerCase().includes('not available')
                    );
                    return limitations.length > 0
                      ? (
                        <Card>
                          <div className="px-5 py-3" style={{ borderBottom: '1px solid var(--border)' }}>
                            <SectionTitle>Données complémentaires indisponibles</SectionTitle>
                          </div>
                          <div className="p-4 space-y-2">
                            {limitations.map((l, i) => (
                              <div key={i} className="flex items-start gap-2">
                                <span className="text-[11px] font-bold flex-shrink-0 mt-0.5" style={{ color: 'var(--text-muted)' }}>—</span>
                                <p className="text-[11px] italic" style={{ color: 'var(--text-muted)' }}>{l}</p>
                              </div>
                            ))}
                          </div>
                        </Card>
                      )
                      : <Card className="p-8 text-center"><p className="text-sm" style={{ color: 'var(--text-muted)' }}>Aucune donnée manquante signalée.</p></Card>;
                  })()
                : <Card className="p-8 text-center"><p className="text-sm" style={{ color: 'var(--text-muted)' }}>Analyse LLM non disponible.</p></Card>
              }
            </>
          )}

        </div>
      </div>
    </div>
  );
}
