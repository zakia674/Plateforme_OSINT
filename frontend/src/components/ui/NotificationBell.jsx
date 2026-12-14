/**
 * NotificationBell.jsx
 * Icône cloche avec badge pour les alertes de monitoring In-App.
 * Polling toutes les 30 secondes.
 */
import { useEffect, useRef, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import axios from 'axios';
import { formatDistanceToNow, parseISO } from 'date-fns';
import { fr } from 'date-fns/locale';

const API_BASE = '';
const POLL_INTERVAL_MS = 30_000;

// Instance avec token JWT automatique
const api = axios.create();
api.interceptors.request.use((cfg) => {
  const token = localStorage.getItem('osint_token');
  if (token) cfg.headers.Authorization = `Bearer ${token}`;
  return cfg;
});

const SEVERITY_ICONS = {
  critical: '🔴',
  high:     '🟠',
  medium:   '🟡',
  low:      '🔵',
};

function relativeDate(isoString) {
  if (!isoString) return '';
  try {
    return formatDistanceToNow(parseISO(isoString), { addSuffix: true, locale: fr });
  } catch {
    return '';
  }
}

export default function NotificationBell() {
  const navigate = useNavigate();
  const [alerts, setAlerts] = useState([]);
  const [open, setOpen] = useState(false);
  const dropdownRef = useRef(null);

  const unreadCount = alerts.filter((a) => !a.is_read).length;

  const loadAlerts = async () => {
    try {
      const res = await api.get(`${API_BASE}/monitoring/alerts?limit=10`);
      setAlerts(res.data || []);
    } catch {
      // Silencieux — ne pas casser l'UI si l'endpoint est indisponible
    }
  };

  // Polling
  useEffect(() => {
    loadAlerts();
    const interval = setInterval(loadAlerts, POLL_INTERVAL_MS);
    return () => clearInterval(interval);
  }, []);

  // Fermer le dropdown en cliquant ailleurs
  useEffect(() => {
    const handler = (e) => {
      if (dropdownRef.current && !dropdownRef.current.contains(e.target)) {
        setOpen(false);
      }
    };
    document.addEventListener('mousedown', handler);
    return () => document.removeEventListener('mousedown', handler);
  }, []);

  const handleClick = async (alert) => {
    setOpen(false);
    try {
      await api.patch(`${API_BASE}/monitoring/alerts/${alert.id}/read`);
      setAlerts((prev) =>
        prev.map((a) => (a.id === alert.id ? { ...a, is_read: true } : a))
      );
    } catch { /* silencieux */ }

    if (alert.investigation_id) {
      navigate(`/investigations/${alert.investigation_id}`);
    }
  };

  return (
    <div className="relative" ref={dropdownRef}>
      <button
        onClick={() => setOpen((v) => !v)}
        className="relative p-2 rounded-lg hover:bg-gray-800 transition-colors"
        aria-label="Notifications"
      >
        <svg
          xmlns="http://www.w3.org/2000/svg"
          className="h-5 w-5 text-gray-300"
          fill="none"
          viewBox="0 0 24 24"
          stroke="currentColor"
        >
          <path
            strokeLinecap="round"
            strokeLinejoin="round"
            strokeWidth={2}
            d="M15 17h5l-1.405-1.405A2.032 2.032 0 0118 14.158V11a6.002 6.002 0 00-4-5.659V5a2 2 0 10-4 0v.341C7.67 6.165 6 8.388 6 11v3.159c0 .538-.214 1.055-.595 1.436L4 17h5m6 0v1a3 3 0 11-6 0v-1m6 0H9"
          />
        </svg>

        {unreadCount > 0 && (
          <span className="absolute top-1 right-1 flex h-4 w-4 items-center justify-center rounded-full bg-red-500 text-[10px] font-bold text-white">
            {unreadCount > 9 ? '9+' : unreadCount}
          </span>
        )}
      </button>

      {/* Dropdown */}
      {open && (
        <div className="absolute right-0 top-full mt-2 w-80 bg-gray-900 border border-gray-700 rounded-xl shadow-2xl z-50 overflow-hidden">
          <div className="px-4 py-3 border-b border-gray-700 flex items-center justify-between">
            <span className="text-sm font-semibold text-white">Alertes de monitoring</span>
            <button
              onClick={() => { setOpen(false); navigate('/monitoring'); }}
              className="text-xs text-blue-400 hover:text-blue-300"
            >
              Tout voir
            </button>
          </div>

          {alerts.length === 0 ? (
            <div className="px-4 py-6 text-center text-gray-500 text-sm">
              Aucune alerte récente.
            </div>
          ) : (
            <div className="divide-y divide-gray-800 max-h-80 overflow-y-auto">
              {alerts.map((a) => (
                <div
                  key={a.id}
                  className={`flex items-start gap-3 px-4 py-3 cursor-pointer hover:bg-gray-800/60 transition-colors ${!a.is_read ? 'bg-gray-800/30' : ''}`}
                  onClick={() => handleClick(a)}
                >
                  <span className="text-base mt-0.5 shrink-0">
                    {SEVERITY_ICONS[a.severity] || '⚪'}
                  </span>
                  <div className="flex-1 min-w-0">
                    <p className="text-xs font-medium text-white truncate">{a.title}</p>
                    {a.target_value && (
                      <p className="text-[11px] text-gray-400 font-mono truncate">{a.target_value}</p>
                    )}
                    <p className="text-[11px] text-gray-500 mt-0.5">{relativeDate(a.created_at)}</p>
                  </div>
                  {!a.is_read && (
                    <span className="w-2 h-2 rounded-full bg-blue-500 shrink-0 mt-1.5" />
                  )}
                </div>
              ))}
            </div>
          )}
        </div>
      )}
    </div>
  );
}
