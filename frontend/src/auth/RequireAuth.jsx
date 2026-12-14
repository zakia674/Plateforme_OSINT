import { Navigate, useLocation } from 'react-router-dom';
import { useAuth } from './AuthContext';

/**
 * Protège les routes authentifiées.
 * - Si non connecté → redirige vers /login (avec retour après login)
 * - Si rôle insuffisant → redirige vers /dashboard (ou /admin si SUPERADMIN)
 */
export function RequireAuth({ children, minRole }) {
  const { auth } = useAuth();
  const location = useLocation();

  if (!auth) {
    return <Navigate to="/login" state={{ from: location }} replace />;
  }

  const HIERARCHY = { SUPERADMIN: 4, ORG_ADMIN: 3, ANALYST: 2, VIEWER: 1 };
  if (minRole && (HIERARCHY[auth.user.role] ?? 0) < (HIERARCHY[minRole] ?? 0)) {
    const fallback = auth.user.role === 'SUPERADMIN' ? '/admin' : '/dashboard';
    return <Navigate to={fallback} replace />;
  }

  return children;
}

/**
 * Redirige les utilisateurs déjà connectés loin des pages publiques (login, landing).
 * Un SUPERADMIN connecté qui accède à / ou /login est renvoyé vers /admin.
 */
export function RequireGuest({ children }) {
  const { auth } = useAuth();
  if (auth) {
    const dest = auth.user.role === 'SUPERADMIN' ? '/admin' : '/dashboard';
    return <Navigate to={dest} replace />;
  }
  return children;
}
