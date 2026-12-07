import { useCallback, useEffect, useState, type FormEvent } from 'react';
import { Link, useParams } from 'react-router-dom';
import { api, errorMessage, type Account, type Config, type ScreeningPrediction } from './api';
import { date, labels, Loading, Notice, PageTitle, percent, shortId, Status, Table, useResource } from './ui';
import { AnalysisViewer, QualityChecks, Stat } from './user';

export function AdminDashboard() {
  const accounts = useResource(api.accounts);
  const runs = useResource(api.operations);
  const feedback = useResource(api.feedbackList);
  const error = accounts.error || runs.error || feedback.error;
  return <>
    <PageTitle title="Admin dashboard" description="Monitor accounts, processing activity, and application feedback."/>
    {error ? <Notice tone="error">{error}</Notice> : !accounts.data || !runs.data || !feedback.data ? <Loading/> :
      <div className="cards two">
        <Stat label="Total user screenings" value={runs.data.filter(run => !run.demo).length}/>
        <Stat label="Active user accounts" value={accounts.data.filter(user => user.active && user.role === 'user').length}/>
        <Stat label="Processing failures" value={runs.data.filter(run =>
          run.processing_status === 'failed' || run.flags?.includes('DINOv2 failed')).length}/>
        <Stat label="Unreviewed feedback" value={feedback.data.filter(row => !row.reviewed).length}/>
      </div>}
    <section className="card block"><h2>Technical operations</h2><p>Review processing statuses, model evaluation availability, and upload settings.</p>
      <div className="button-row"><Link className="button secondary" to="/admin/screenings">Screening management</Link>
        <Link className="button secondary" to="/admin/models">Model comparison</Link></div>
    </section>
  </>;
}

export function UserManagement() {
  const resource = useResource(api.accounts);
  const [query, setQuery] = useState('');
  const [role, setRole] = useState('');
  const [status, setStatus] = useState('');
  const rows = resource.data?.filter(row =>
    (row.name + ' ' + row.email).toLowerCase().includes(query.trim().toLowerCase()) &&
    (!role || row.role === role) && (!status || row.active === (status === 'active')));
  return <>
    <PageTitle title="User management" description="Search screening accounts and manage access."/>
    <section className="card">
      <div className="list-filters">
        <label>Search accounts<input type="search" value={query} onChange={event => setQuery(event.target.value)} placeholder="Name or email"/></label>
        <label>Role<select value={role} onChange={event => setRole(event.target.value)}>
          <option value="">All roles</option><option value="user">User</option><option value="admin">Technical admin</option>
        </select></label>
        <label>Status<select value={status} onChange={event => setStatus(event.target.value)}>
          <option value="">All statuses</option><option value="active">Active</option><option value="suspended">Suspended</option>
        </select></label>
      </div>
      {resource.error ? <Notice tone="error">{resource.error}</Notice> : !rows ? <Loading/> : !rows.length ? <p>No matching accounts.</p> :
        <Table headers={['Name', 'Email', 'Role', 'Status', 'Action']}>
          {rows.map(row => <tr key={row.id}><td>{row.name}</td><td>{row.email}</td><td>{row.role === 'admin' ? 'Technical admin' : 'User'}</td>
            <td><Status value={row.active ? 'Active' : 'Suspended'}/></td>
            <td><Link to={'/admin/users/' + row.id}>Open account</Link></td></tr>)}
        </Table>}
    </section>
  </>;
}

export function AccountDetail({ viewer }: { viewer: Account }) {
  const { id = '' } = useParams();
  return <AccountEditor key={id} id={id} viewer={viewer}/>;
}

function AccountEditor({ id, viewer }: { id: string; viewer: Account }) {
  const [row, setRow] = useState<Account>();
  const [error, setError] = useState('');
  const [message, setMessage] = useState('');
  const [busy, setBusy] = useState(false);
  useEffect(() => {
    let active = true;
    api.account(id).then(value => { if (active) setRow(value); })
      .catch(reason => { if (active) setError(errorMessage(reason)); });
    return () => { active = false; };
  }, [id]);

  async function save(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const form = new FormData(event.currentTarget);
    setBusy(true); setError(''); setMessage('');
    try {
      setRow(await api.editAccount(id, { name: String(form.get('name')), active: form.get('status') === 'active' }));
      setMessage('Account saved.');
    } catch (reason) { setError(errorMessage(reason)); }
    finally { setBusy(false); }
  }

  return <>
    <Link to="/admin/users">Back to users</Link>
    <PageTitle title="Account details" description={row?.email}/>
    {error && <Notice tone="error">{error}</Notice>}{message && <Notice>{message}</Notice>}
    {!row ? !error && <Loading/> : <form className="card admin-form" onSubmit={save}>
      <fieldset disabled={busy || row.id === viewer.id}>
        <label>Display name<input name="name" defaultValue={row.name} required maxLength={80}/></label>
        <label>Role<input value={row.role === 'admin' ? 'Technical admin' : 'User'} readOnly/></label>
        <label>Account status<select name="status" defaultValue={row.active ? 'active' : 'suspended'}>
          <option value="active">Active</option><option value="suspended">Suspended</option>
        </select></label>
        {row.id !== viewer.id && <button className="button">{busy ? 'Saving?' : 'Save account'}</button>}
      </fieldset>
      {row.id === viewer.id && <p>Your own access settings are read-only.</p>}
    </form>}
  </>;
}

export function ScreeningManagement() {
  const resource = useResource(api.operations);
  const [query, setQuery] = useState('');
  const [status, setStatus] = useState('');
  const rows = resource.data?.filter(row => row.id.toLowerCase().includes(query.trim().toLowerCase()) &&
    (!status || (status === 'flagged' ? Boolean(row.flags?.length) :
      status === 'failed' ? row.processing_status === 'failed' || row.flags?.includes('DINOv2 failed') :
      row.processing_status === status)));
  return <>
    <PageTitle title="Screening management" action={<button className="button secondary" onClick={resource.reload}>Refresh records</button>}/>
    <section className="card">
      <div className="list-filters">
        <label>Screening ID<input type="search" value={query} onChange={event => setQuery(event.target.value)}/></label>
        <label>Processing status<select value={status} onChange={event => setStatus(event.target.value)}><option value="">All statuses</option>
          <option value="flagged">Flagged for review</option>
          {['completed', 'rejected', 'model_unavailable', 'uncertain', 'failed', 'processing'].map(value =>
            <option key={value} value={value}>{labels[value]}</option>)}
        </select></label>
      </div>
      {resource.error ? <Notice tone="error">{resource.error}</Notice> : !rows ? <Loading/> : !rows.length ? <p>No matching screenings.</p> :
        <Table headers={['Screening', 'Date', 'Source', 'Processing', 'Quality', 'Review flags']}>
          {rows.map(row => <tr key={row.id}><td><Link to={'/admin/screenings/' + row.id}>{shortId(row.id)}</Link></td>
            <td>{date(row.created_at)}</td><td>{row.demo ? 'Demo' : 'Upload'}</td>
            <td><Status value={row.processing_status}/></td><td><Status value={row.quality_status}/></td>
            <td>{row.flags?.join(', ') || 'None'}</td></tr>)}
        </Table>}
    </section>
  </>;
}

export function ScreeningDetail() {
  const { id = '' } = useParams();
  const load = useCallback(() => api.operation(id), [id]);
  const { data, error } = useResource(load);
  const report = '/api/admin/screenings/' + encodeURIComponent(id) + '/report';
  return <>
    <Link to="/admin/screenings">Back to screenings</Link>
    <PageTitle title="Screening details" description={data?.id}
      action={data && <div className="button-row"><a className="button secondary" href={report}>{data.demo ? 'Download demo PDF' : 'Download CNN PDF'}</a>
        {data.prediction.dinov2 && <a className="button secondary" href={report + '?model=dinov2'}>Download DINOv2 PDF</a>}
        {data.prediction.efficientnet_b1 && <a className="button secondary" href={report + '?model=efficientnet_b1'}>Download EfficientNet-B1 PDF</a>}</div>}/>
    {error ? <Notice tone="error">{error}</Notice> : !data ? <Loading/> : <>
      <section className="card block">
      {data.demo && <Notice tone="warning">Demo screening with illustrative results.</Notice>}
      <dl className="definitions"><dt>Screening account</dt><dd><Link to={'/admin/users/' + data.owner.id}>{data.owner.name}</Link> · {data.owner.email}</dd>
        <dt>Date</dt><dd>{date(data.created_at)}</dd>
        <dt>Eye</dt><dd>{labels[data.eye]}</dd>
        <dt>Source</dt><dd>{data.demo ? 'Demo' : 'Upload'}</dd>
        <dt>Processing</dt><dd><Status value={data.processing_status}/></dd>
        <dt>Image quality</dt><dd><Status value={data.quality_status}/></dd>
        {!data.quality.checks && data.quality.issues.length > 0 && <><dt>Quality issues</dt><dd>{data.quality.issues.join(' ')}</dd></>}
        <dt>Review flags</dt><dd>{data.flags?.join(', ') || 'None'}</dd>
        {data.error && <><dt>Technical detail</dt><dd>{data.error}</dd></>}
      </dl>
      <QualityChecks quality={data.quality} originalImage={data.image_url}/>
      </section>
      <div className="cards two block">
        <AdminPrediction title={data.demo ? 'Illustrative result' : 'CNN result'} result={data.prediction}/>
        {data.prediction.dinov2 && <AdminPrediction title="DINOv2 result" result={data.prediction.dinov2}/>}
        {data.prediction.efficientnet_b1 && <AdminPrediction title="EfficientNet-B1 result" result={data.prediction.efficientnet_b1}/>}
      </div>
      <AnalysisViewer key={data.id} run={data}/>
      <section className="card block"><h2>Screening limitations</h2><p>{data.limitations}</p><p>{data.guidance}</p></section>
    </>}
  </>;
}

function AdminPrediction({ title, result }: { title: string; result: ScreeningPrediction }) {
  const { dr } = result;
  return <section className="card">
    <h2>{title}</h2><p>{result.explanation}</p>
    <dl className="definitions">
      <dt>Diabetic retinopathy</dt><dd>{dr.grade === null ? dr.label : `Grade ${dr.grade} · ${dr.label}`}</dd>
      {dr.score !== null && <><dt>Model score</dt><dd>{percent(dr.score)}</dd></>}
      <dt>Glaucoma</dt><dd>{result.glaucoma.state === 'not_assessed' ? 'Not assessed' : result.glaucoma.state}</dd>
      <dt>AMD</dt><dd>{result.amd.state === 'not_assessed' ? 'Not assessed' : result.amd.state}</dd>
    </dl>
    {dr.probabilities && <details className="disclosure"><summary>Class probabilities</summary>
      <ul className="feature-list">{dr.probabilities.map((score, grade) => <li key={grade}>Grade {grade} · {percent(score)}</li>)}</ul>
    </details>}
  </section>;
}

export function ModelComparison() {
  const resource = useResource(api.models);
  const metric = (value: number | null | undefined) => value == null ? 'Not evaluated' : percent(value);
  return <>
    <PageTitle title="Model comparison" description="Review measured evaluation results for candidate DR models."/>
    <section className="card">{resource.error ? <Notice tone="error">{resource.error}</Notice> : !resource.data ? <Loading/> :
      !resource.data.length ? <p>No models available.</p> :
      <>
        <Table headers={['Model', 'Dataset and split', 'Accuracy', 'Balanced accuracy', 'Macro F1', 'Quadratic weighted kappa', 'Status']}>
          {resource.data.map(row => <tr key={row.name}><td>{row.name}</td>
            <td>{row.split ? <>{row.dataset ?? 'Dataset name unrecorded'}<br/>{row.split}</> : 'Not evaluated'}</td>
            <td>{metric(row.accuracy)}</td><td>{metric(row.balanced_accuracy)}</td><td>{metric(row.macro_f1)}</td>
            <td>{row.kappa?.toFixed(3) ?? 'Not evaluated'}</td><td><Status value={row.status}/></td></tr>)}
        </Table>
        <details className="disclosure"><summary>Additional evaluation metrics</summary>
          <Table headers={['Model', 'Sensitivity', 'Specificity', 'AUC', 'Forward time per image', 'Score coverage', 'Accepted accuracy']}>
            {resource.data.map(row => <tr key={row.name}><td>{row.name}</td>
              <td>{metric(row.sensitivity)}</td><td>{metric(row.specificity)}</td>
              <td>{row.auc ?? 'Not evaluated'}</td><td>{row.inference_ms == null ? 'Not evaluated' : row.inference_ms.toFixed(2) + ' ms'}</td>
              <td>{metric(row.coverage)}</td><td>{metric(row.accepted_accuracy)}</td></tr>)}
          </Table>
        </details>
      </>}</section>
  </>;
}

export function AuditLog() {
  const resource = useResource(api.audit);
  const [page, setPage] = useState(0);
  const rows = resource.data?.slice(page * 20, (page + 1) * 20);
  return <>
    <PageTitle title="Audit logs" description="Recent account, feedback, and upload-setting changes made by technical admins."
      action={<button className="button secondary" onClick={() => { setPage(0); resource.reload(); }}>Refresh log</button>}/>
    <section className="card">{resource.error ? <Notice tone="error">{resource.error}</Notice> : !rows ? <Loading/> :
      !rows.length ? <p>No admin changes have been recorded yet.</p> : <>
        <Table headers={['Date and time', 'Admin', 'Action', 'Target']}>
          {rows.map(row => <tr key={row.id}><td>{new Date(row.created_at).toLocaleString()}</td>
            <td>#{row.actor_id}</td><td>{row.action}</td><td>{row.target}</td></tr>)}
        </Table>
        {resource.data!.length > 20 && <div className="button-row block">
          <button className="button secondary" disabled={page === 0} onClick={() => setPage(page - 1)}>Previous</button>
          <span>Page {page + 1} of {Math.ceil(resource.data!.length / 20)}</span>
          <button className="button secondary" disabled={(page + 1) * 20 >= resource.data!.length} onClick={() => setPage(page + 1)}>Next</button>
        </div>}
      </>}
    </section>
  </>;
}

export function FeedbackManagement() {
  const resource = useResource(api.feedbackList);
  const [query, setQuery] = useState('');
  const [status, setStatus] = useState('');
  const [error, setError] = useState('');
  const [pending, setPending] = useState<number>();
  const rows = resource.data?.filter(row => row.message.toLowerCase().includes(query.trim().toLowerCase()) &&
    (!status || row.reviewed === (status === 'reviewed')));
  async function review(id: number) {
    setPending(id); setError('');
    try {
      await api.reviewFeedback(id);
      resource.setData(current => current?.map(row => row.id === id ? { ...row, reviewed: true } : row));
    } catch (reason) { setError(errorMessage(reason)); }
    finally { setPending(undefined); }
  }
  return <>
    <PageTitle title="Feedback management"/>
    <div className="card block list-filters">
      <label>Search feedback<input type="search" value={query} onChange={event => setQuery(event.target.value)}/></label>
      <label>Review status<select value={status} onChange={event => setStatus(event.target.value)}>
        <option value="">All statuses</option><option value="new">New</option><option value="reviewed">Reviewed</option>
      </select></label>
    </div>
    {(error || resource.error) && <Notice tone="error">{error || resource.error}</Notice>}
    {!rows ? !resource.error && <Loading/> : !rows.length ? <div className="card"><p>No matching feedback.</p></div> :
      <div className="cards two">{rows.map(row => <article className="card" key={row.id}>
        <div className="split"><h2>Feedback #{row.id}</h2><Status value={row.reviewed ? 'Reviewed' : 'New'}/></div>
        <p className="muted">{date(row.created_at)}</p><p className="feedback-text">{row.message}</p>
        {!row.reviewed && <button className="button secondary" disabled={pending !== undefined} onClick={() => void review(row.id)}>
          {pending === row.id ? 'Saving…' : 'Mark reviewed'}</button>}
      </article>)}</div>}
  </>;
}

export function SystemSettings({ onConfig }: { onConfig: (config: Config) => void }) {
  const resource = useResource(api.config);
  const [message, setMessage] = useState('');
  const [error, setError] = useState('');
  const [busy, setBusy] = useState(false);
  async function save(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const enabled = new FormData(event.currentTarget).get('uploads') === 'on';
    setBusy(true); setError(''); setMessage('');
    try { const settings = await api.setUploads(enabled); resource.setData(settings); onConfig(settings); setMessage('Settings saved.'); }
    catch (reason) { setError(errorMessage(reason)); }
    finally { setBusy(false); }
  }
  return <>
    <PageTitle title="System settings" description="Control incoming uploads and review the server configuration."/>
    {resource.error ? <Notice tone="error">{resource.error}</Notice> : !resource.data ? <Loading/> :
      <div className="cards two">
        <form className="card" onSubmit={save}><h2>Upload availability</h2>
          <label className="check"><input type="checkbox" name="uploads" defaultChecked={resource.data.uploads_enabled} disabled={busy}/> Allow new image uploads</label>
          {error && <Notice tone="error">{error}</Notice>}{message && <Notice>{message}</Notice>}
          <button className="button" disabled={busy}>{busy ? 'Saving…' : 'Save settings'}</button>
        </form>
        <section className="card"><h2>Server configuration</h2><dl className="definitions">
          <dt>Demo mode</dt><dd>{resource.data.demo ? 'Enabled' : 'Disabled'}</dd>
          <dt>Maximum file size</dt><dd>{(resource.data.max_bytes / 1048576).toFixed(1)} MiB</dd>
          <dt>Minimum image edge</dt><dd>{resource.data.min_edge} px</dd>
          <dt>Maximum pixels</dt><dd>{resource.data.max_pixels.toLocaleString()}</dd>
        </dl></section>
      </div>}
  </>;
}
