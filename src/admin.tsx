import { useCallback, useEffect, useState, type FormEvent } from 'react';
import { Link, useParams } from 'react-router-dom';
import { api, errorMessage, type Account, type Config } from './api';
import { date, labels, Loading, Notice, PageTitle, percent, shortId, Status, Table, useResource } from './ui';
import { Stat } from './user';

export function AdminDashboard() {
  const accounts = useResource(api.accounts);
  const runs = useResource(api.operations);
  const feedback = useResource(api.feedbackList);
  const error = accounts.error || runs.error || feedback.error;
  return <>
    <PageTitle title="Admin dashboard" description="Monitor accounts, processing activity, and application feedback."/>
    {error ? <Notice tone="error">{error}</Notice> : !accounts.data || !runs.data || !feedback.data ? <Loading/> :
      <div className="cards three">
        <Stat label="Active user accounts" value={accounts.data.filter(user => user.active && user.role === 'user').length}/>
        <Stat label="Processing failures" value={runs.data.filter(run => run.processing_status === 'failed').length}/>
        <Stat label="Unreviewed feedback" value={feedback.data.filter(row => !row.reviewed).length}/>
      </div>}
    <section className="card block"><h2>Technical operations</h2><p>Review processing statuses, model evaluation availability, and upload settings.</p>
      <div className="button-row"><Link className="button secondary" to="/admin/screenings">Screening management</Link>
        <Link className="button secondary" to="/admin/models">Model comparison</Link></div>
    </section>
  </>;
}

export function UserManagement({ roles = false }: { roles?: boolean }) {
  const resource = useResource(api.accounts);
  const [query, setQuery] = useState('');
  const [role, setRole] = useState('');
  const [status, setStatus] = useState('');
  const rows = resource.data?.filter(row =>
    (row.name + ' ' + row.email).toLowerCase().includes(query.trim().toLowerCase()) &&
    (!role || row.role === role) && (!status || row.active === (status === 'active')));
  return <>
    <PageTitle title={roles ? 'Role management' : 'User management'}
      description={roles ? 'Assign User or Technical admin access.' : undefined}/>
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
            <td><Link to={'/admin/users/' + row.id}>{roles ? 'Manage role' : 'Open account'}</Link></td></tr>)}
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
    const role = form.get('role') === 'admin' ? 'admin' : 'user';
    setBusy(true); setError(''); setMessage('');
    try {
      setRow(await api.editAccount(id, { name: String(form.get('name')), role, active: form.get('status') === 'active' }));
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
        <label>Role<select name="role" defaultValue={row.role}><option value="user">User</option><option value="admin">Technical admin</option></select></label>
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
    (!status || row.processing_status === status));
  return <>
    <PageTitle title="Screening management" action={<button className="button secondary" onClick={resource.reload}>Refresh records</button>}/>
    <section className="card">
      <div className="list-filters">
        <label>Screening ID<input type="search" value={query} onChange={event => setQuery(event.target.value)}/></label>
        <label>Processing status<select value={status} onChange={event => setStatus(event.target.value)}><option value="">All statuses</option>
          {['completed', 'rejected', 'model_unavailable', 'uncertain', 'failed', 'processing'].map(value =>
            <option key={value} value={value}>{labels[value]}</option>)}
        </select></label>
      </div>
      {resource.error ? <Notice tone="error">{resource.error}</Notice> : !rows ? <Loading/> : !rows.length ? <p>No matching screenings.</p> :
        <Table headers={['Screening', 'Date', 'Source', 'Processing', 'Quality']}>
          {rows.map(row => <tr key={row.id}><td><Link to={'/admin/screenings/' + row.id}>{shortId(row.id)}</Link></td>
            <td>{date(row.created_at)}</td><td>{row.demo ? 'Demo' : 'Upload'}</td>
            <td><Status value={row.processing_status}/></td><td><Status value={row.quality_status}/></td></tr>)}
        </Table>}
    </section>
  </>;
}

export function ScreeningDetail() {
  const { id = '' } = useParams();
  const load = useCallback(() => api.operation(id), [id]);
  const { data, error } = useResource(load);
  return <>
    <Link to="/admin/screenings">Back to screenings</Link>
    <PageTitle title="Screening details" description={data && shortId(data.id)}/>
    {error ? <Notice tone="error">{error}</Notice> : !data ? <Loading/> : <section className="card admin-form">
      <dl className="definitions"><dt>Date</dt><dd>{date(data.created_at)}</dd>
        <dt>Source</dt><dd>{data.demo ? 'Demo' : 'Upload'}</dd>
        <dt>Processing</dt><dd><Status value={data.processing_status}/></dd>
        <dt>Image quality</dt><dd><Status value={data.quality_status}/></dd>
        {data.error && <><dt>Technical detail</dt><dd>{data.error}</dd></>}
      </dl>
    </section>}
  </>;
}

export function ModelComparison() {
  const resource = useResource(api.models);
  const metric = (value: number | null) => value === null ? 'Not evaluated' : percent(value);
  return <>
    <PageTitle title="Model comparison" description="Review measured evaluation results for candidate DR models."/>
    <section className="card">{resource.error ? <Notice tone="error">{resource.error}</Notice> : !resource.data ? <Loading/> :
      !resource.data.length ? <p>No models available.</p> :
      <Table headers={['Model', 'Task', 'Dataset', 'Split', 'Sensitivity', 'Specificity', 'AUC', 'Quadratic weighted kappa', 'Inference', 'Status']}>
        {resource.data.map(row => <tr key={row.name}><td>{row.name}</td><td>{row.task}</td>
          <td>{row.dataset ?? 'Not evaluated'}</td><td>{row.split ?? 'Not evaluated'}</td><td>{metric(row.sensitivity)}</td><td>{metric(row.specificity)}</td>
          <td>{row.auc ?? 'Not evaluated'}</td><td>{row.kappa ?? 'Not evaluated'}</td><td>{row.inference_ms === null ? 'Not evaluated' : row.inference_ms + ' ms'}</td>
          <td><Status value={row.status}/></td></tr>)}
      </Table>}</section>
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
