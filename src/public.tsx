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
      {account?.role !== 'user' && <Link className="public-sign-in" to="/login?next=user">Sign in</Link>}
      <Link className="button admin-entry" to={account?.role === 'admin' ? '/admin' : '/login?next=admin'}>Admin Panel</Link>
      <Link className="button" to="/register">Create account</Link>
    </div>
  </nav></header>;
}

export function Landing({ account, demo }: { account?: Account | null; demo?: boolean }) {
  const next = account?.role === 'user' ? '/upload' : '/register';
  return <div className="figma-landing">
    <PublicHeader account={account}/>
    <main>
      <section className="hero">
        <div className="container hero-grid">
          <div className="hero-copy">
            <h1>A clearer view of your retinal screening.</h1>
            <p>Check fundus image quality, review diabetic retinopathy screening results, and explore how the model reached its grade.</p>
            <div className="button-row"><Link className="button" to={next}>Start Screening</Link><a className="text-link" href="#how-it-works">See how it works</a></div>
            <p className="hero-note">University screening project · {demo ? 'Demo examples available' : 'For educational use'}</p>
          </div>
          <figure className="hero-image"><img src="/fundus-preview.webp" fetchPriority="high" alt="Illustrated fundus with branching retinal blood vessels"/><figcaption>Illustrative fundus view</figcaption></figure>
        </div>
      </section>
      <section className="container section" id="how-it-works">
        <h2>How screening works</h2>
        <div className="cards landing-steps">
          {[['Upload a retinal image', 'Choose an existing fundus photograph and select the eye.'],
            ['Check quality and DR severity', 'Suitable images can be graded when a trained DR model is available.'],
            ['Explore the explanation', 'Review available Grad-CAM views and save a PDF report.']].map(([title, copy], index) =>
            <article className="card" key={title}><span className="landing-step-num" aria-hidden="true">0{index + 1}</span><h3>{title}</h3><p>{copy}</p></article>)}
        </div>
      </section>
      <section className="container section landing-grades">
        <h2>Understanding the screening grade</h2>
        <p>Diabetic retinopathy (DR) is the primary assessment. The model grades suitable images on a five-class scale.</p>
        <ol aria-label="Diabetic retinopathy grades">{['No DR detected', 'Mild NPDR', 'Moderate NPDR', 'Severe NPDR', 'Proliferative DR'].map((label, grade) =>
          <li className="card" key={label}><strong>Grade {grade}</strong><span>{label}</span></li>)}</ol>
        <p className="grade-key">NPDR stands for non-proliferative diabetic retinopathy.</p>
      </section>
      <div className="container landing-explanation-width">
        <aside className="landing-note landing-grade-notice">
          <span className="landing-info-icon" aria-hidden="true">i</span>
          <div><strong>No DR does not mean no eye condition</strong>
            <p>A screening output cannot rule out all disease. Glaucoma and AMD are shown as Not assessed when their models are unavailable.</p></div>
        </aside>
      </div>
      <section className="container section landing-explanation landing-explanation-width">
        <figure className="landing-heatmap">
          <img src="/gradcam-reference.png" width="642" height="460" loading="lazy" alt="Illustrative Grad-CAM heatmap on a blue retinal image"/>
          <figcaption><strong>Demo</strong> Illustrative Grad-CAM · Model attention only</figcaption>
        </figure>
        <div>
          <p className="landing-explanation-label">03 / Look beyond the label</p>
          <h2>An explanation with its limits in view.</h2>
          <p>Class probabilities show how the model distributes its output across the five grades. Grad-CAM highlights regions that influenced the CNN score.</p>
          <p>Confirming disease or locating individual lesions requires separate evidence. Automatic lesion segmentation is unavailable in this prototype.</p>
          {account?.role !== 'admin' && <Link to={account ? '/reports' : '/login'}>Explore the Detailed Analysis <span aria-hidden="true">→</span></Link>}
        </div>
      </section>
      <section className="landing-responsibility">
        <div className="container section">
          <h2>Your image deserves careful handling</h2>
          <div className="cards two">
            <article className="card"><h3>You stay in control</h3>
              <p>Upload only de-identified images you have permission to use. You and the technical administrator can review your submitted screenings and reports.</p>
            </article>
            <article className="card"><h3>What the screening can tell you</h3>
              <p>RetinaCare provides an experimental DR screening grade for eligible images. Images that fail quality checks receive no disease grade. Consult an eye care professional for diagnosis and treatment.</p>
            </article>
          </div>
          <aside className="landing-note urgent-note"><strong>Get emergency care for sudden vision loss or sudden, severe eye pain</strong>
            <p>Seek care immediately. <a href="https://www.nhs.uk/conditions/vision-loss/">NHS guidance on vision loss</a></p></aside>
        </div>
      </section>
      <section className="container section faq" id="faq">
        <h2>A few important questions</h2>
        <details><summary>Can I take a picture with my webcam?</summary><p>Use an existing retinal fundus photograph taken with a fundus camera. Supported formats are JPEG and PNG.</p></details>
        <details><summary>Does 72% confidence mean 72% accuracy?</summary><p>Confidence reflects how strongly the model scored a grade for one image. Accuracy measures how often a model was correct across an evaluation dataset.</p></details>
        <details><summary>Are glaucoma and AMD included?</summary><p>The current models grade diabetic retinopathy. Glaucoma and age-related macular degeneration are marked Not assessed.</p></details>
        <details><summary>What does demo mode show?</summary><p>Demo mode uses a fixed illustrative result with sample scores. Uploaded images receive quality checks and can receive experimental DR grading when a trained CNN is configured.</p></details>
        <details><summary>Can I use RetinaCare for a diagnosis?</summary><p>RetinaCare is a university screening prototype. Consult an eye care professional for diagnosis and treatment.</p></details>
      </section>
    </main>
    <footer><div className="container nav"><Brand/><span>Final Year Project · Ifrah Waheed and Mahnoor Wasif</span></div></footer>
  </div>;
}

type AuthMode = 'register' | 'login' | 'forgot' | 'reset';

export function AuthPage({ mode, onAccount, demo }: { mode: AuthMode; onAccount: (account: Account) => void; demo?: boolean }) {
  const navigate = useNavigate();
  const location = useLocation();
  const token = new URLSearchParams(location.hash.slice(1)).get('token');
  const next = new URLSearchParams(location.search).get('next');
  const role = next === 'admin' || next === 'user' ? next : undefined;
  const adminLogin = mode === 'login' && role === 'admin';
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
        const account = mode === 'register' ? await api.register(String(data.get('name')), email, password) : await api.login(email, password, role);
        onAccount(account);
        navigate(account.role === 'admin' ? '/admin' : '/dashboard', { replace: true });
      }
    } catch (reason) { setError(errorMessage(reason)); }
    finally { setBusy(false); }
  }

  return <div className="auth-split">
    <aside className="auth-intro">
      <Brand/>
      <div><p className="auth-eyebrow">{adminLogin ? 'TECHNICAL ADMINISTRATION' : 'PERSONAL SCREENING'}</p>
        <p className="auth-headline">{adminLogin ? 'RetinaCare administration' : 'Your image. Your screening results.'}</p>
        <p>{adminLogin ? 'Review screenings and manage user access.' : 'Check your retinal photo and keep your results in one place.'}</p></div>
      <p className="auth-caption">RetinaCare · University screening project</p>
    </aside>
    <main className="auth-layout">
      <div className="auth-card">
        <Link className="auth-back" to="/">Back to RetinaCare</Link>
        <h1>{adminLogin ? 'Admin sign in' : titles[mode]}</h1>
        {adminLogin && <p>Sign in with the Technical Admin account.</p>}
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
          {mode === 'login' ? !adminLogin && <><Link to="/forgot-password">Forgot password?</Link><Link to="/register">Create an account</Link></> :
            <Link to={mode === 'reset' ? '/forgot-password' : '/login?next=user'}>{mode === 'reset' ? 'Request a reset link' : 'Back to sign in'}</Link>}
        </div>
      </div>
    </main></div>;
}
