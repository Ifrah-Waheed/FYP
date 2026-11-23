import { useState, type FormEvent } from 'react';
import { Link, useLocation, useNavigate } from 'react-router-dom';
import { api, errorMessage, type Account } from './api';
import { Brand, Notice } from './ui';

export function PublicHeader({ account }: { account?: Account | null }) {
  return <header className="public-header"><nav className="container nav" aria-label="Main navigation">
    <Brand/>
    <div className="nav-links"><a href="/#how-it-works">How it works</a><a href="/#faq">FAQs</a></div>
    <div className="public-actions">
      {account?.role === 'user' && <Link className="button" to="/dashboard">Dashboard</Link>}
      {!account && <Link className="public-sign-in" to="/login">Sign in</Link>}
      <Link className="button admin-entry" to={account?.role === 'user' ? '/login?next=admin' : '/admin'}>Admin Panel</Link>
      {!account && <Link className="button" to="/register">Create account</Link>}
    </div>
  </nav></header>;
}

export function Landing({ account, demo }: { account?: Account | null; demo?: boolean }) {
  const next = account?.role === 'admin' ? '/admin' : account ? '/upload' : '/register';
  return <div className="figma-landing">
    <PublicHeader account={account}/>
    <main>
      <section className="hero">
        <div className="container hero-grid">
          <div className="hero-copy">
            <h1>A clearer view of your retinal image.</h1>
            <p>Check image quality, review your screening result, and download a report.</p>
            <div className="button-row"><Link className="button" to={next}>Start Screening</Link><a className="text-link" href="#how-it-works">See how it works</a></div>
            <p className="hero-note">University screening project · {demo ? 'Demo examples available' : 'For educational use'}</p>
          </div>
          <figure className="hero-image"><img src="/fundus-preview.webp" fetchPriority="high" alt="Illustrated fundus with branching retinal blood vessels"/><figcaption>Illustrative fundus view</figcaption></figure>
        </div>
      </section>
      <section className="container section" id="how-it-works">
        <h2>How screening works</h2>
        <div className="cards landing-steps">
          {[['Upload an image', 'Choose a fundus photo and select the eye.'],
            ['Check image quality', 'See if the photo is suitable for screening.'],
            ['Review the result', 'View the screening grade and available explanations.'],
            ['Save your report', 'Download a PDF from your screening history.']].map(([title, copy], index) =>
            <article className="card" key={title}><span className="landing-step-num" aria-hidden="true">0{index + 1}</span><h3>{title}</h3><p>{copy}</p></article>)}
        </div>
      </section>
      <section className="container section landing-grades">
        <h2>Understanding the grade</h2>
        <p>The model estimates a diabetic retinopathy screening grade from 0 to 4.</p>
        <ol>{['No DR detected', 'Mild', 'Moderate', 'Severe', 'Proliferative'].map((label, grade) =>
          <li className="card" key={label}><strong>{grade}</strong><span>{label}</span></li>)}</ol>
        <p className="landing-note">Grade 0 applies only to diabetic retinopathy. Screening results are for educational use.</p>
      </section>
      <section className="container section faq" id="faq">
        <h2>Common questions</h2>
        <details><summary>What kind of image can I upload?</summary><p>Choose an existing retinal fundus photograph in JPEG, PNG, or WebP format. Use de-identified sample images for this prototype.</p></details>
        <details><summary>What does demo mode show?</summary><p>Demo mode uses a fixed illustrative result with sample scores. Uploaded images receive quality checks and can receive experimental DR grading when a trained CNN is configured.</p></details>
        <details><summary>Can I use RetinaCare for a diagnosis?</summary><p>RetinaCare is a university screening prototype. Consult an eye care professional for diagnosis and treatment.</p></details>
      </section>
    </main>
    <footer><div className="container nav"><Brand/></div></footer>
  </div>;
}

type AuthMode = 'register' | 'login' | 'forgot' | 'reset';

export function AuthPage({ mode, onAccount, demo }: { mode: AuthMode; onAccount: (account: Account) => void; demo?: boolean }) {
  const navigate = useNavigate();
  const location = useLocation();
  const token = new URLSearchParams(location.hash.slice(1)).get('token');
  const [error, setError] = useState('');
  const [message, setMessage] = useState('');
  const [resetToken, setResetToken] = useState('');
  const [busy, setBusy] = useState(false);
  const titles = { register: 'Create your account', login: 'Sign in', forgot: 'Recover your account', reset: 'Set a new password' };
  const actions = { register: 'Create account', login: 'Sign in', forgot: 'Request reset link', reset: 'Save new password' };

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const data = new FormData(event.currentTarget);
    const email = String(data.get('email') ?? '');
    const password = String(data.get('password') ?? '');
    setBusy(true);
    setError('');
    setMessage('');
    setResetToken('');
    try {
      if (mode === 'forgot') {
        const result = await api.forgot(email);
        setMessage(result.message);
        setResetToken(result.token ?? '');
      } else if (mode === 'reset') {
        await api.reset(token ?? '', password);
        navigate('/login', { replace: true, state: { reset: true } });
      } else {
        const account = mode === 'register' ? await api.register(String(data.get('name')), email, password) : await api.login(email, password);
        onAccount(account);
        navigate(account.role === 'admin' ? '/admin' : '/dashboard', { replace: true });
      }
    } catch (reason) { setError(errorMessage(reason)); }
    finally { setBusy(false); }
  }

  return <div className="auth-split">
    <aside className="auth-intro">
      <Brand/>
      <div><p className="auth-eyebrow">PERSONAL SCREENING</p><p className="auth-headline">Your image. Your screening results.</p>
        <p>Check your retinal photo and keep your results in one place.</p></div>
      <p className="auth-caption">RetinaCare · University screening project</p>
    </aside>
    <main className="auth-layout">
      <div className="auth-card">
        <Link className="auth-back" to="/">Back to RetinaCare</Link>
        <h1>{titles[mode]}</h1>
        {mode === 'login' && new URLSearchParams(location.search).get('next') === 'admin' &&
          <p>Sign in with an administrator account.</p>}
        {demo && <p className="auth-demo">Demo examples available</p>}
        {mode === 'forgot' && <p>Enter the email associated with your account.</p>}
        {mode === 'login' && location.state?.reset && <Notice>Password updated. Sign in with your new password.</Notice>}
        {mode === 'reset' && !token ? <Notice tone="warning">Request a new reset link to continue.</Notice> :
          <form onSubmit={submit}>
            {mode === 'register' && <label>Name<input name="name" maxLength={80} autoComplete="name" required/></label>}
            {mode !== 'reset' && <label>Email<input name="email" type="email" maxLength={254} autoComplete="email" required/></label>}
            {mode !== 'forgot' && <label>Password<input name="password" type="password" minLength={12} maxLength={128}
              autoComplete={mode === 'login' ? 'current-password' : 'new-password'} required/></label>}
            {(mode === 'register' || mode === 'reset') && <p className="muted">Use at least 12 characters.</p>}
            {error && <Notice tone="error">{error}</Notice>}
            {message && <Notice>{message} {resetToken && <Link to={'/reset-password#token=' + encodeURIComponent(resetToken)}>Open development reset link</Link>}</Notice>}
            <button className="button full" disabled={busy}>{busy ? 'Please wait…' : actions[mode]}</button>
          </form>}
        <div className="auth-links">
          {mode === 'login' ? <><Link to="/forgot-password">Forgot password?</Link><Link to="/register">Create an account</Link></> :
            <Link to={mode === 'reset' ? '/forgot-password' : '/login'}>{mode === 'reset' ? 'Request a reset link' : 'Back to sign in'}</Link>}
        </div>
      </div>
    </main></div>;
}
