import { useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { submitDemoRequest } from '../api/apiClient';

/* ── Shield 3D component ──────────────────────────────────────────────────── */
function Shield3D() {
  return (
    <div style={{ position: 'relative', width: 340, height: 380 }}>
      <style>{`
        @keyframes orbit1 {
          from { transform: rotate(0deg) translateX(130px) rotate(0deg); }
          to   { transform: rotate(360deg) translateX(130px) rotate(-360deg); }
        }
        @keyframes orbit2 {
          from { transform: rotate(120deg) translateX(110px) rotate(-120deg); }
          to   { transform: rotate(480deg) translateX(110px) rotate(-480deg); }
        }
        @keyframes orbit3 {
          from { transform: rotate(240deg) translateX(95px) rotate(-240deg); }
          to   { transform: rotate(600deg) translateX(95px) rotate(-600deg); }
        }
        @keyframes floatShield {
          0%,100% { transform: translateY(0px); }
          50%     { transform: translateY(-10px); }
        }
        .orbit-ball { position: absolute; top: 50%; left: 50%; width: 14px; height: 14px; margin: -7px 0 0 -7px; }
        .orbit-ball-inner {
          width: 14px; height: 14px; border-radius: 50%;
          background: radial-gradient(circle at 35% 35%, #e0e8ff, #7ba4f8 50%, #3b6fd4);
          box-shadow: 0 2px 8px rgba(59,111,212,0.5), inset 0 1px 2px rgba(255,255,255,0.6);
        }
        .b1 { animation: orbit1 6s linear infinite; }
        .b2 { animation: orbit2 8s linear infinite; }
        .b3 { animation: orbit3 10s linear infinite; }
        .shield-float { animation: floatShield 3s ease-in-out infinite; }
      `}</style>

      {/* Background glow */}
      <div style={{
        position: 'absolute', inset: 0,
        background: 'radial-gradient(ellipse at 50% 60%, rgba(147,197,253,0.35) 0%, transparent 70%)',
        borderRadius: '50%',
      }} />

      {/* Orbit rings (ellipses to give 3D tilt) */}
      <svg style={{ position: 'absolute', inset: 0, width: '100%', height: '100%', overflow: 'visible' }}
        viewBox="0 0 340 340">
        {/* Ring 1 — wide tilt */}
        <ellipse cx="170" cy="200" rx="130" ry="38"
          fill="none" stroke="url(#ring1)" strokeWidth="1.5" opacity="0.55"
          style={{ transform: 'rotate(-18deg)', transformOrigin: '170px 200px' }} />
        {/* Ring 2 — opposite tilt */}
        <ellipse cx="170" cy="200" rx="110" ry="32"
          fill="none" stroke="url(#ring2)" strokeWidth="1.2" opacity="0.45"
          style={{ transform: 'rotate(22deg)', transformOrigin: '170px 200px' }} />
        {/* Ring 3 — subtle */}
        <ellipse cx="170" cy="195" rx="92" ry="26"
          fill="none" stroke="url(#ring3)" strokeWidth="1" opacity="0.35"
          style={{ transform: 'rotate(-5deg)', transformOrigin: '170px 195px' }} />
        <defs>
          <linearGradient id="ring1" x1="0" y1="0" x2="1" y2="0">
            <stop offset="0%" stopColor="#93c5fd" />
            <stop offset="50%" stopColor="#818cf8" />
            <stop offset="100%" stopColor="#93c5fd" />
          </linearGradient>
          <linearGradient id="ring2" x1="0" y1="0" x2="1" y2="0">
            <stop offset="0%" stopColor="#7dd3fc" />
            <stop offset="100%" stopColor="#a5b4fc" />
          </linearGradient>
          <linearGradient id="ring3" x1="0" y1="0" x2="1" y2="0">
            <stop offset="0%" stopColor="#bfdbfe" />
            <stop offset="100%" stopColor="#c7d2fe" />
          </linearGradient>
        </defs>
      </svg>

      {/* Orbiting metallic balls */}
      <div className="orbit-ball b1" style={{ top: '55%', left: '50%' }}>
        <div className="orbit-ball-inner" />
      </div>
      <div className="orbit-ball b2" style={{ top: '55%', left: '50%' }}>
        <div className="orbit-ball-inner" />
      </div>
      <div className="orbit-ball b3" style={{ top: '55%', left: '50%' }}>
        <div className="orbit-ball-inner" />
      </div>

      {/* Layered platform / socle */}
      <div style={{ position: 'absolute', bottom: 28, left: '50%', transform: 'translateX(-50%)', width: 220 }}>
        {/* Layer 3 — bottom */}
        <div style={{
          height: 14, borderRadius: 8,
          background: 'linear-gradient(90deg, #6366f1 0%, #818cf8 40%, #38bdf8 70%, #a78bfa 100%)',
          margin: '0 8px', opacity: 0.7,
          boxShadow: '0 4px 12px rgba(99,102,241,0.3)',
        }} />
        {/* Layer 2 */}
        <div style={{
          height: 16, borderRadius: 10, marginTop: -4,
          background: 'linear-gradient(90deg, #38bdf8 0%, #67e8f9 35%, #a5f3fc 60%, #6366f1 100%)',
          margin: '-4px 4px 0',
          boxShadow: '0 4px 14px rgba(56,189,248,0.35)',
        }} />
        {/* Layer 1 — top platform */}
        <div style={{
          height: 44, borderRadius: 50,
          background: 'linear-gradient(160deg, #e0f2fe 0%, #bfdbfe 40%, #ddd6fe 70%, #f0f9ff 100%)',
          marginTop: -6,
          boxShadow: '0 6px 20px rgba(147,197,253,0.5), inset 0 1px 3px rgba(255,255,255,0.8)',
        }} />
      </div>

      {/* Shield — floating */}
      <div className="shield-float" style={{
        position: 'absolute',
        top: 24, left: '50%',
        transform: 'translateX(-50%)',
        width: 170, height: 195,
      }}>
        <svg viewBox="0 0 170 195" fill="none" xmlns="http://www.w3.org/2000/svg"
          style={{ width: '100%', height: '100%', filter: 'drop-shadow(0 16px 40px rgba(59,130,246,0.45))' }}>
          <defs>
            {/* Outer shield gradient */}
            <linearGradient id="shieldOuter" x1="85" y1="0" x2="85" y2="195" gradientUnits="userSpaceOnUse">
              <stop offset="0%" stopColor="#dbeafe" />
              <stop offset="100%" stopColor="#93c5fd" />
            </linearGradient>
            {/* Inner shield gradient */}
            <linearGradient id="shieldInner" x1="30" y1="20" x2="140" y2="175" gradientUnits="userSpaceOnUse">
              <stop offset="0%" stopColor="#2563eb" />
              <stop offset="40%" stopColor="#1d4ed8" />
              <stop offset="100%" stopColor="#1e40af" />
            </linearGradient>
            {/* Check gradient */}
            <linearGradient id="checkGrad" x1="55" y1="80" x2="120" y2="130" gradientUnits="userSpaceOnUse">
              <stop offset="0%" stopColor="#eff6ff" />
              <stop offset="100%" stopColor="#bfdbfe" />
            </linearGradient>
            {/* Shine overlay */}
            <linearGradient id="shineOuter" x1="40" y1="10" x2="90" y2="80" gradientUnits="userSpaceOnUse">
              <stop offset="0%" stopColor="white" stopOpacity="0.5" />
              <stop offset="100%" stopColor="white" stopOpacity="0" />
            </linearGradient>
            <linearGradient id="shineInner" x1="50" y1="25" x2="85" y2="90" gradientUnits="userSpaceOnUse">
              <stop offset="0%" stopColor="white" stopOpacity="0.35" />
              <stop offset="100%" stopColor="white" stopOpacity="0" />
            </linearGradient>
          </defs>

          {/* Outer hexagonal shield */}
          <path d="M85 4 L158 42 L158 110 Q158 162 85 192 Q12 162 12 110 L12 42 Z"
            fill="url(#shieldOuter)" stroke="#bfdbfe" strokeWidth="1.5" />
          <path d="M85 4 L158 42 L158 110 Q158 162 85 192 Q12 162 12 110 L12 42 Z"
            fill="url(#shineOuter)" />

          {/* Inner shield */}
          <path d="M85 22 L142 54 L142 112 Q142 150 85 172 Q28 150 28 112 L28 54 Z"
            fill="url(#shieldInner)" />
          <path d="M85 22 L142 54 L142 112 Q142 150 85 172 Q28 150 28 112 L28 54 Z"
            fill="url(#shineInner)" />

          {/* Checkmark */}
          <polyline points="54,103 74,123 116,79"
            stroke="url(#checkGrad)" strokeWidth="11" strokeLinecap="round" strokeLinejoin="round"
            fill="none" />
        </svg>
      </div>
    </div>
  );
}

const FEATURES = [
  {
    icon: (
      <svg className="w-5 h-5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
        <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={1.8}
          d="M21 21l-6-6m2-5a7 7 0 11-14 0 7 7 0 0114 0z" />
      </svg>
    ),
    title: 'Analyse multi-cibles',
    desc: 'IP, domaine, URL, email, hash — chaque cible est enrichie par 10+ sources OSINT (VirusTotal, Shodan, AbuseIPDB, OTX, Whois…) et scorée par un modèle ML entraîné.',
  },
  {
    icon: (
      <svg className="w-5 h-5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
        <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={1.8}
          d="M9 19v-6a2 2 0 00-2-2H5a2 2 0 00-2 2v6a2 2 0 002 2h2a2 2 0 002-2zm0 0V9a2 2 0 012-2h2a2 2 0 012 2v10m-6 0a2 2 0 002 2h2a2 2 0 002-2m0 0V5a2 2 0 012-2h2a2 2 0 012 2v14a2 2 0 01-2 2h-2a2 2 0 01-2-2z" />
      </svg>
    ),
    title: 'Monitoring périodique',
    desc: 'Suivez vos actifs en continu. Des alertes automatiques vous préviennent dès qu\'un score de risque évolue ou qu\'une nouvelle menace est détectée sur une cible surveillée.',
  },
  {
    icon: (
      <svg className="w-5 h-5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
        <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={1.8}
          d="M13.828 10.172a4 4 0 00-5.656 0l-4 4a4 4 0 105.656 5.656l1.102-1.101m-.758-4.899a4 4 0 005.656 0l4-4a4 4 0 00-5.656-5.656l-1.1 1.1" />
      </svg>
    ),
    title: 'Graphe de relations IOC',
    desc: 'Visualisez les connexions entre indicateurs de compromission — ASN partagés, domaines liés, infrastructures communes — pour comprendre l\'étendue d\'une menace.',
  },
  {
    icon: (
      <svg className="w-5 h-5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
        <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={1.8}
          d="M9 12h6m-6 4h6m2 5H7a2 2 0 01-2-2V5a2 2 0 012-2h5.586a1 1 0 01.707.293l5.414 5.414a1 1 0 01.293.707V19a2 2 0 01-2 2z" />
      </svg>
    ),
    title: 'Rapports automatisés',
    desc: 'Générez des rapports PDF hebdomadaires enrichis par LLM (Ollama local). Chaque rapport résume les menaces actives, l\'évolution des scores et les recommandations de remédiation.',
  },
];

function DemoModal({ onClose }) {
  const [form, setForm] = useState({ name: '', company: '', email: '', message: '' });
  const [status, setStatus] = useState(null); // null | 'loading' | 'ok' | 'error'
  const [errorMsg, setErrorMsg] = useState('');

  const set = (k) => (e) => setForm((p) => ({ ...p, [k]: e.target.value }));

  const handleSubmit = async (e) => {
    e.preventDefault();
    setStatus('loading');
    try {
      await submitDemoRequest(form);
      setStatus('ok');
    } catch (err) {
      setErrorMsg(err?.message ?? 'Une erreur est survenue.');
      setStatus('error');
    }
  };

  const inputCls = [
    'w-full rounded-lg px-3 py-2 text-sm outline-none transition-colors',
    'bg-white border border-gray-200 focus:border-blue-500 text-gray-900 placeholder-gray-400',
  ].join(' ');

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center p-4"
      style={{ backgroundColor: 'rgba(0,0,0,0.5)', backdropFilter: 'blur(4px)' }}>
      <div className="relative w-full max-w-md rounded-2xl bg-white shadow-2xl p-6">
        <button onClick={onClose}
          className="absolute top-4 right-4 text-gray-400 hover:text-gray-600 transition-colors"
          aria-label="Fermer">
          <svg className="w-5 h-5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
            <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M6 18L18 6M6 6l12 12" />
          </svg>
        </button>

        {status === 'ok' ? (
          <div className="text-center py-6">
            <div className="w-14 h-14 rounded-full bg-green-100 flex items-center justify-center mx-auto mb-4">
              <svg className="w-7 h-7 text-green-600" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M5 13l4 4L19 7" />
              </svg>
            </div>
            <h3 className="text-lg font-semibold text-gray-900 mb-1">Demande envoyée</h3>
            <p className="text-sm text-gray-500">Notre équipe vous contactera sous 48h.</p>
            <button onClick={onClose}
              className="mt-5 px-5 py-2 rounded-lg bg-blue-600 text-white text-sm font-medium hover:bg-blue-700 transition-colors">
              Fermer
            </button>
          </div>
        ) : (
          <form onSubmit={handleSubmit}>
            <h3 className="text-lg font-semibold text-gray-900 mb-1">Demander une démo</h3>
            <p className="text-xs text-gray-500 mb-5">
              Décrivez votre contexte, on revient vers vous rapidement pour organiser une démonstration.
            </p>

            <div className="space-y-3">
              <input required className={inputCls} placeholder="Votre nom *"
                value={form.name} onChange={set('name')} />
              <input required className={inputCls} placeholder="Entreprise *"
                value={form.company} onChange={set('company')} />
              <input required type="email" className={inputCls} placeholder="Email professionnel *"
                value={form.email} onChange={set('email')} />
              <textarea rows={3} className={inputCls} placeholder="Message (optionnel) — taille de l'équipe, cas d'usage…"
                value={form.message} onChange={set('message')} />
            </div>

            {status === 'error' && (
              <p className="text-xs text-red-500 mt-2">{errorMsg}</p>
            )}

            <button type="submit" disabled={status === 'loading'}
              className="mt-4 w-full py-2.5 rounded-lg bg-blue-600 text-white text-sm font-medium hover:bg-blue-700 disabled:opacity-60 transition-colors">
              {status === 'loading' ? 'Envoi…' : 'Envoyer ma demande'}
            </button>
          </form>
        )}
      </div>
    </div>
  );
}

export default function Landing() {
  const navigate = useNavigate();
  const [showDemo, setShowDemo] = useState(false);

  return (
    <div className="min-h-screen" style={{ backgroundColor: '#f0f4ff', color: '#1e293b' }}>
      {/* ── Header ──────────────────────────────────────────────────────── */}
      <header className="flex items-center justify-between px-8 py-4"
        style={{ backgroundColor: 'rgba(255,255,255,0.85)', backdropFilter: 'blur(8px)', borderBottom: '1px solid #e2e8f0', position: 'sticky', top: 0, zIndex: 40 }}>
        <div className="flex items-center gap-2.5">
          <div className="w-8 h-8 rounded-lg bg-blue-700 flex items-center justify-center">
            <svg className="w-4 h-4 text-white" fill="none" stroke="currentColor" viewBox="0 0 24 24">
              <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2}
                d="M9 12l2 2 4-4m5.618-4.016A11.955 11.955 0 0112 2.944a11.955 11.955 0 01-8.618 3.04A12.02 12.02 0 003 9c0 5.591 3.824 10.29 9 11.622 5.176-1.332 9-6.03 9-11.622 0-1.042-.133-2.052-.382-3.016z" />
            </svg>
          </div>
          <span className="font-bold text-sm tracking-wide text-gray-900">OSINT PLATFORM</span>
        </div>

        <button onClick={() => navigate('/login')}
          className="px-4 py-1.5 rounded-lg border border-blue-700 text-blue-700 text-sm font-medium hover:bg-blue-50 transition-colors">
          Se connecter
        </button>
      </header>

      {/* ── Hero ────────────────────────────────────────────────────────── */}
      <section className="max-w-6xl mx-auto px-8 pt-20 pb-16 grid grid-cols-1 lg:grid-cols-2 gap-12 items-center">
        <div>
          <span className="inline-flex items-center gap-1.5 px-3 py-1 rounded-full text-xs font-medium mb-6"
            style={{ backgroundColor: '#dbeafe', color: '#1d4ed8' }}>
            <span className="w-1.5 h-1.5 rounded-full bg-blue-600" />
            Cyber Threat Intelligence · PME &amp; ETI
          </span>

          <h1 className="text-4xl lg:text-5xl font-extrabold leading-tight text-gray-900 mb-5">
            Détectez les cybermenaces<br />
            <span style={{ color: '#1d4ed8' }}>avant qu'elles frappent.</span>
          </h1>

          <p className="text-base text-gray-500 leading-relaxed mb-8 max-w-md">
            Monitoring OSINT automatisé, scoring ML en temps réel, et alertes précoces
            sur vos domaines, IPs et URLs — sans infrastructure complexe.
          </p>

          <div className="flex items-center gap-3">
            <button onClick={() => setShowDemo(true)}
              className="flex items-center gap-2 px-6 py-3 rounded-xl text-sm font-semibold text-white transition-all hover:shadow-lg"
              style={{ backgroundColor: '#1d4ed8' }}>
              Demander une démo
              <svg className="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M17 8l4 4m0 0l-4 4m4-4H3" />
              </svg>
            </button>
            <button onClick={() => navigate('/login')}
              className="px-6 py-3 rounded-xl text-sm font-medium text-gray-600 hover:text-gray-900 transition-colors">
              Se connecter →
            </button>
          </div>
        </div>

        {/* Visual — 3D shield illustration */}
        <div className="hidden lg:flex items-center justify-center">
          <Shield3D />
        </div>
      </section>

      {/* ── Stats bar ───────────────────────────────────────────────────── */}
      <section style={{ backgroundColor: 'white', borderTop: '1px solid #e2e8f0', borderBottom: '1px solid #e2e8f0' }}>
        <div className="max-w-4xl mx-auto px-8 py-8 grid grid-cols-2 sm:grid-cols-4 gap-6 text-center">
          {[
            { value: '10+', label: 'Sources OSINT' },
            { value: '4',   label: 'Types de cibles' },
            { value: 'ML',  label: 'Scoring automatique' },
            { value: '24/7', label: 'Monitoring continu' },
          ].map(({ value, label }) => (
            <div key={label}>
              <p className="text-3xl font-extrabold" style={{ color: '#1d4ed8' }}>{value}</p>
              <p className="text-xs text-gray-500 mt-1">{label}</p>
            </div>
          ))}
        </div>
      </section>

      {/* ── Features ────────────────────────────────────────────────────── */}
      <section className="max-w-6xl mx-auto px-8 py-20">
        <h2 className="text-2xl font-bold text-center text-gray-900 mb-3">Ce que la plateforme fait pour vous</h2>
        <p className="text-sm text-center text-gray-500 mb-12">
          Une suite complète de renseignement sur les menaces, sans coût d'infrastructure cloud.
        </p>

        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-6">
          {FEATURES.map(({ icon, title, desc }) => (
            <div key={title} className="rounded-2xl p-6 bg-white shadow-sm hover:shadow-md transition-shadow"
              style={{ border: '1px solid #e2e8f0' }}>
              <div className="w-10 h-10 rounded-xl flex items-center justify-center mb-4 text-blue-700"
                style={{ backgroundColor: '#dbeafe' }}>
                {icon}
              </div>
              <h3 className="text-sm font-semibold text-gray-900 mb-2">{title}</h3>
              <p className="text-xs text-gray-500 leading-relaxed">{desc}</p>
            </div>
          ))}
        </div>
      </section>

      {/* ── CTA bottom ──────────────────────────────────────────────────── */}
      <section className="max-w-3xl mx-auto px-8 pb-20 text-center">
        <div className="rounded-2xl p-10" style={{ background: 'linear-gradient(135deg, #1d4ed8, #7c3aed)' }}>
          <h2 className="text-2xl font-bold text-white mb-2">Prêt à sécuriser vos actifs numériques ?</h2>
          <p className="text-blue-200 text-sm mb-7">
            Accès sur invitation uniquement — provisionnement contrôlé par votre administrateur plateforme.
          </p>
          <div className="flex items-center justify-center gap-3">
            <button onClick={() => setShowDemo(true)}
              className="px-6 py-2.5 rounded-lg bg-white text-blue-700 text-sm font-semibold hover:bg-blue-50 transition-colors">
              Demander un accès
            </button>
            <button onClick={() => navigate('/login')}
              className="px-6 py-2.5 rounded-lg border border-white/40 text-white text-sm font-medium hover:bg-white/10 transition-colors">
              Déjà client →
            </button>
          </div>
        </div>
      </section>

      {/* ── Footer ──────────────────────────────────────────────────────── */}
      <footer className="border-t text-center py-6 text-xs text-gray-400"
        style={{ borderColor: '#e2e8f0' }}>
        OSINT Platform · Cyber Risk Intelligence · Accès restreint
      </footer>

      {showDemo && <DemoModal onClose={() => setShowDemo(false)} />}
    </div>
  );
}
