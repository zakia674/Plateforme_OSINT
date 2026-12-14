import { BrowserRouter, Routes, Route, Link, Navigate } from 'react-router-dom';
import { Suspense, lazy } from 'react';
import { AuthProvider } from './auth/AuthContext';
import { RequireAuth, RequireGuest } from './auth/RequireAuth';
import { LanguageProvider } from './i18n/LanguageContext';

// Public pages
import Landing  from './pages/Landing';
import Login    from './pages/Login';
import Activate from './pages/Activate';

// Admin pages (SUPERADMIN)
import AdminLayout        from './pages/AdminLayout';
import AdminOrganizations from './pages/AdminOrganizations';
import AdminDemoRequests  from './pages/AdminDemoRequests';

// App shell (authenticated)
import Sidebar           from './components/layout/Sidebar';
import NotificationBell  from './components/ui/NotificationBell';
import Dashboard         from './pages/Dashboard';
import InvestigationsList   from './pages/InvestigationsList';
import NewInvestigation     from './pages/NewInvestigation';
import InvestigationDetail  from './pages/InvestigationDetail';
import AlertsCenter   from './pages/AlertsCenter';
import ThreatIntel    from './pages/ThreatIntel';
import OsintSources   from './pages/OsintSources';
import Reports        from './pages/Reports';
import Settings       from './pages/Settings';
import TeamManagement from './pages/TeamManagement';

const Monitoring = lazy(() => import('./pages/Monitoring'));
const IocGraph   = lazy(() => import('./pages/IocGraph'));

const Spinner = () => (
  <div className="flex items-center justify-center h-64 text-gray-400 text-sm">Chargement…</div>
);

/** Layout de l'application authentifiée (sidebar + top bar) */
function AppShell({ children }) {
  return (
    <div className="flex h-screen overflow-hidden" style={{ backgroundColor: 'var(--bg-base)', color: 'var(--text-primary)' }}>
      <Sidebar />
      <main className="flex-1 overflow-hidden flex flex-col h-screen">
        <div className="flex justify-end items-center px-4 py-2 border-b flex-shrink-0"
          style={{ borderColor: 'var(--border)', backgroundColor: 'var(--bg-surface)' }}>
          <NotificationBell />
        </div>
        <div className="flex-1 overflow-auto">
          <Suspense fallback={<Spinner />}>
            {children}
          </Suspense>
        </div>
      </main>
    </div>
  );
}

function NotFound() {
  return (
    <div className="flex flex-col items-center justify-center h-full min-h-[300px] gap-3">
      <p className="text-sm" style={{ color: 'var(--text-muted)' }}>Page introuvable</p>
      <Link to="/dashboard" className="text-xs" style={{ color: 'var(--accent)' }}>← Tableau de bord</Link>
    </div>
  );
}

export default function App() {
  return (
    <AuthProvider>
      <LanguageProvider>
        <BrowserRouter>
          <Routes>

            {/* ── Public routes ─────────────────────────────────────────── */}
            <Route path="/" element={
              <RequireGuest><Landing /></RequireGuest>
            } />
            <Route path="/login" element={
              <RequireGuest><Login /></RequireGuest>
            } />
            <Route path="/activate" element={<Activate />} />

            {/* ── SUPERADMIN routes ──────────────────────────────────────── */}
            <Route path="/admin" element={
              <RequireAuth minRole="SUPERADMIN"><AdminLayout /></RequireAuth>
            }>
              <Route index element={<AdminOrganizations />} />
              <Route path="demo-requests" element={<AdminDemoRequests />} />
            </Route>

            {/* ── App routes (ORG users) ─────────────────────────────────── */}
            <Route path="/dashboard" element={
              <RequireAuth>
                <AppShell><Dashboard /></AppShell>
              </RequireAuth>
            } />
            {/* Redirection / vers /dashboard pour les users connectés */}
            <Route path="/" element={
              <RequireGuest><Landing /></RequireGuest>
            } />
            <Route path="/investigations/new" element={
              <RequireAuth minRole="ANALYST">
                <AppShell><NewInvestigation /></AppShell>
              </RequireAuth>
            } />
            <Route path="/investigations/:id" element={
              <RequireAuth>
                <AppShell><InvestigationDetail /></AppShell>
              </RequireAuth>
            } />
            <Route path="/investigations" element={
              <RequireAuth>
                <AppShell><InvestigationsList /></AppShell>
              </RequireAuth>
            } />
            <Route path="/alerts" element={
              <RequireAuth>
                <AppShell><AlertsCenter /></AppShell>
              </RequireAuth>
            } />
            <Route path="/monitoring" element={
              <RequireAuth>
                <AppShell><Monitoring /></AppShell>
              </RequireAuth>
            } />
            <Route path="/ioc-graph" element={
              <RequireAuth>
                <AppShell><IocGraph /></AppShell>
              </RequireAuth>
            } />
            <Route path="/threat-intel" element={
              <RequireAuth>
                <AppShell><ThreatIntel /></AppShell>
              </RequireAuth>
            } />
            <Route path="/osint-sources" element={
              <RequireAuth>
                <AppShell><OsintSources /></AppShell>
              </RequireAuth>
            } />
            <Route path="/reports" element={
              <RequireAuth>
                <AppShell><Reports /></AppShell>
              </RequireAuth>
            } />
            <Route path="/settings" element={
              <RequireAuth>
                <AppShell><Settings /></AppShell>
              </RequireAuth>
            } />
            <Route path="/team" element={
              <RequireAuth minRole="ORG_ADMIN">
                <AppShell><TeamManagement /></AppShell>
              </RequireAuth>
            } />

            {/* Old / route that used to hit Dashboard directly */}
            <Route path="/app" element={<Navigate to="/dashboard" replace />} />

            <Route path="*" element={
              <RequireAuth>
                <AppShell><NotFound /></AppShell>
              </RequireAuth>
            } />
          </Routes>
        </BrowserRouter>
      </LanguageProvider>
    </AuthProvider>
  );
}
