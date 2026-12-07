import { useEffect, useState } from 'react';
import { createRoot } from 'react-dom/client';
import { BrowserRouter, Link, NavLink, Navigate, Outlet, Route, Routes, useLocation, useNavigate } from 'react-router-dom';
import '@fontsource/inter/400.css';
import '@fontsource/inter/500.css';
import '@fontsource/inter/600.css';
import '@fontsource/inter/700.css';
import './styles.css';
import { api, ApiError, errorMessage, type Account, type Config } from './api';
import { Brand, Loading, Notice, PageTitle } from './ui';
import { AuthPage, Landing } from './public';
import { Dashboard, History, Profile, ResultRoute, Upload } from './user';
import { AccountDetail, AdminDashboard, AuditLog, FeedbackManagement, ModelComparison, ScreeningDetail, ScreeningManagement, SystemSettings, UserManagement } from './admin';

const memberLinks = [['/dashboard', 'Dashboard'], ['/upload', 'Upload & quality check'], ['/reports', 'Reports & history'], ['/profile', 'Profile & settings']];
const adminLinks = [['/admin', 'Admin dashboard'], ['/admin/users', 'User management'], ['/admin/screenings', 'Screening management'],
  ['/admin/models', 'Model comparison'], ['/admin/feedback', 'Feedback management'], ['/admin/audit', 'Audit logs'], ['/admin/settings', 'System settings']];

function Layout({ account, config, onLogout }: { account: Account; config?: Config; onLogout: () => void }) {
  const [menu, setMenu] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const navigate = useNavigate();
  const links = account.role === 'admin' ? adminLinks : memberLinks;

  async function logout() {
    setBusy(true); setError('');
    try { await api.logout(); onLogout(); navigate('/login', { replace: true }); }
    catch (reason) { setError(errorMessage(reason)); }
    finally { setBusy(false); }
  }

  return <div className="workspace">
    <aside className="sidebar">
      <div className="sidebar-heading"><Brand/><button className="menu-toggle" aria-expanded={menu} aria-controls="workspace-nav" onClick={() => setMenu(!menu)}>Menu</button></div>
      <div id="workspace-nav" className={'sidebar-body ' + (menu ? 'open' : '')}>
        <div className="workspace-identity"><small>{account.role === 'admin' ? 'Technical admin' : 'Personal workspace'}</small><strong>{account.name}</strong></div>
        <nav aria-label="Workspace navigation">
          {links.map(([to, title]) => <NavLink key={to} to={to} end={to === '/admin'} onClick={() => setMenu(false)}>{title}</NavLink>)}
        </nav>
        <div className="sidebar-account"><Link to="/">RetinaCare website</Link><button type="button" onClick={logout} disabled={busy}>{busy ? 'Signing out…' : 'Sign out'}</button></div>
        {error && <Notice tone="error">{error}</Notice>}
      </div>
    </aside>
    <div className="workspace-content">
      <header className="workspace-topbar"><span>{account.role === 'admin' ? 'Administration' : 'Your screening workspace'}</span>
        {config?.demo && <small>Demo examples available</small>}
      </header>
      <main className="workspace-main" id="main"><Outlet/></main>
    </div>
  </div>;
}

function App() {
  const [account, setAccount] = useState<Account | null>();
  const [config, setConfig] = useState<Config>();
  const [error, setError] = useState('');
  const location = useLocation();

  useEffect(() => {
    api.me().then(setAccount).catch(reason => {
      if (!(reason instanceof ApiError) || reason.status !== 401) setError(errorMessage(reason));
      setAccount(null);
    });
  }, []);

  useEffect(() => {
    let active = true;
    api.config().then(value => { if (active) setConfig(value); })
      .catch(reason => { if (active) setError(errorMessage(reason)); });
    return () => { active = false; };
  }, [location.pathname]);

  useEffect(() => {
    if (!location.hash) window.scrollTo(0, 0);
  }, [location.pathname, location.hash]);

  function gate(role: Account['role']) {
    if (account === undefined) return <main className="container section"><Loading/></main>;
    if (!account) return <Navigate to={role === 'admin' ? '/login?next=admin' : '/login?next=user'} replace/>;
    if (account.role !== role) return <Navigate to={account.role === 'admin' ? '/admin' : '/dashboard'} replace/>;
    return <Layout account={account} config={config} onLogout={() => setAccount(null)}/>;
  }

  return <>
    {error && <Notice tone="error">{error} <button type="button" className="text-button" onClick={() => window.location.reload()}>Reload</button></Notice>}
    <Routes>
      <Route path="/" element={<Landing account={account} demo={config?.demo}/>}/>
      <Route path="/about" element={<Navigate to={'/' + location.hash} replace/>}/>
      <Route path="/register" element={<AuthPage key="register" mode="register" demo={config?.demo} onAccount={setAccount}/>}/>
      <Route path="/login" element={<AuthPage key="login" mode="login" demo={config?.demo} onAccount={setAccount}/>}/>
      <Route path="/forgot-password" element={<AuthPage key="forgot" mode="forgot" demo={config?.demo} onAccount={setAccount}/>}/>
      <Route path="/reset-password" element={<AuthPage key="reset" mode="reset" demo={config?.demo} onAccount={setAccount}/>}/>
      <Route element={gate('user')}>
        <Route path="/dashboard" element={account && <Dashboard account={account} config={config}/>}/>
        <Route path="/upload" element={<Upload config={config}/>}/>
        <Route path="/results/:id" element={<ResultRoute mode="overview"/>}/>
        <Route path="/analysis/:id" element={<ResultRoute mode="analysis"/>}/>
        <Route path="/reports" element={<History/>}/>
        <Route path="/reports/:id" element={<ResultRoute mode="report"/>}/>
        <Route path="/profile" element={account && <Profile account={account} onAccount={setAccount}/>}/>
      </Route>
      <Route path="/admin" element={gate('admin')}>
        <Route index element={<AdminDashboard/>}/>
        <Route path="users" element={<UserManagement/>}/>
        <Route path="roles" element={<Navigate to="/admin/users" replace/>}/>
        <Route path="users/:id" element={account && <AccountDetail viewer={account}/>}/>
        <Route path="screenings/:id" element={<ScreeningDetail/>}/>
        <Route path="screenings" element={<ScreeningManagement/>}/>
        <Route path="models" element={<ModelComparison/>}/>
        <Route path="feedback" element={<FeedbackManagement/>}/>
        <Route path="audit" element={<AuditLog/>}/>
        <Route path="settings" element={<SystemSettings onConfig={setConfig}/>}/>
      </Route>
      <Route path="*" element={<main className="container section"><PageTitle title="Page not found"/><Link to="/">Return home</Link></main>}/>
    </Routes>
  </>;
}

createRoot(document.getElementById('root')!).render(<BrowserRouter><App/></BrowserRouter>);
