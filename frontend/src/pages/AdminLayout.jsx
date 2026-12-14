import { NavLink, Outlet, useNavigate } from 'react-router-dom';
import { useAuth } from '../auth/AuthContext';

const NAV = [
  { to: '/admin',          label: 'Organisations', end: true },
  { to: '/admin/demo-requests', label: 'Demandes démo' },
];

export default function AdminLayout() {
  const { logout } = useAuth();
  const navigate   = useNavigate();

  const handleLogout = () => { logout(); navigate('/', { replace: true }); };

  return (
    <div className="min-h-screen flex flex-col" style={{ backgroundColor: '#f8fafc' }}>
      {/* Top bar */}
      <header className="flex items-center justify-between px-6 py-3 bg-white border-b"
        style={{ borderColor: '#e2e8f0' }}>
        <div className="flex items-center gap-2.5">
          <div className="w-7 h-7 rounded-md bg-blue-700 flex items-center justify-center">
            <svg className="w-4 h-4 text-white" fill="none" stroke="currentColor" viewBox="0 0 24 24">
              <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2}
                d="M9 12l2 2 4-4m5.618-4.016A11.955 11.955 0 0112 2.944a11.955 11.955 0 01-8.618 3.04A12.02 12.02 0 003 9c0 5.591 3.824 10.29 9 11.622 5.176-1.332 9-6.03 9-11.622 0-1.042-.133-2.052-.382-3.016z" />
            </svg>
          </div>
          <span className="text-xs font-bold text-gray-900 tracking-wide">OSINT PLATFORM</span>
          <span className="px-2 py-0.5 rounded text-[10px] font-semibold bg-purple-100 text-purple-700">
            SUPERADMIN
          </span>
        </div>

        <nav className="flex items-center gap-1">
          {NAV.map(({ to, label, end }) => (
            <NavLink key={to} to={to} end={end}
              className={({ isActive }) =>
                `px-3 py-1.5 rounded-lg text-xs font-medium transition-colors ${
                  isActive
                    ? 'bg-blue-600 text-white'
                    : 'text-gray-600 hover:bg-gray-100'
                }`}>
              {label}
            </NavLink>
          ))}
        </nav>

        <button onClick={handleLogout}
          className="px-3 py-1.5 rounded-lg text-xs font-medium text-gray-500 hover:text-gray-800 hover:bg-gray-100 transition-colors">
          Déconnexion
        </button>
      </header>

      <main className="flex-1 max-w-6xl w-full mx-auto px-6 py-8">
        <Outlet />
      </main>
    </div>
  );
}
