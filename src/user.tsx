import { useEffect, useState, type FormEvent, type ReactNode } from 'react';
import { Link, useNavigate, useParams, useSearchParams } from 'react-router-dom';
import { api, errorMessage, type Account, type Config, type Screening } from './api';
import { date, labels, Loading, Notice, PageTitle, percent, shortId, Status, Table, useResource } from './ui';

const grades = ['No DR detected', 'Mild non-proliferative DR', 'Moderate non-proliferative DR',
  'Severe non-proliferative DR', 'Proliferative DR'];

function HistoryTable({ records }: { records: Screening[] }) {
  if (!records.length) return <div className="empty"><span className="step-icon" aria-hidden="true">▤</span><h3>No screenings yet</h3><p>Your results will appear here after your first upload.</p></div>;
  return <Table headers={['Screening', 'Date', 'Eye', 'Quality', 'Status', 'Report']}>
    {records.map(row => <tr key={row.id}>
      <td><Link to={'/results/' + row.id}>{shortId(row.id)}</Link></td><td>{date(row.created_at)}</td><td>{labels[row.eye]}</td>
      <td><Status value={row.quality.status}/></td><td>{row.prediction.dinov2 && <span className="muted">CNN </span>}<Status value={row.processing_status}/></td>
      <td><Link to={'/reports/' + row.id}>Preview</Link></td>
    </tr>)}
  </Table>;
}

function SampleAction() {
  const navigate = useNavigate();
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  async function open() {
    setBusy(true);
    setError('');
    try { navigate('/results/' + (await api.demo()).id); }
    catch (reason) { setError(errorMessage(reason)); }
    finally { setBusy(false); }
  }
  return <section className="card sample-card">
    <div><h2>Explore a sample result</h2><p>Preview an illustrative assessment and PDF.</p>
      {error && <Notice tone="error">{error}</Notice>}</div>
    <button className="button secondary" disabled={busy} onClick={open}>{busy ? 'Opening sample…' : 'Open demo case'}</button>
  </section>;
}

export function Dashboard({ account, config }: { account: Account; config?: Config }) {
  const history = useResource(api.history);
  const uploads = history.data?.filter(run => !run.demo);
  const latest = uploads?.[0];
  return <>
    <PageTitle title={'Welcome, ' + account.name}/>
    <section className="card dashboard-start block">
      <div><h2>Start a screening</h2><p>Upload a retinal photo to check its quality.</p>
        <Link className="button" to="/upload">Upload Fundus Image</Link></div>
      <img src="/fundus-preview.webp" alt="" />
    </section>
    {history.error ? <Notice tone="error">{history.error}</Notice> : !uploads ? <Loading/> : <>
      <div className="cards three">
        <Stat label="Total uploads" value={uploads.length}/>
        <Stat label="Completed assessments" value={uploads.filter(run => run.processing_status === 'completed').length}/>
        <Stat label="Cases needing attention" value={uploads.filter(run => run.processing_status !== 'completed' || run.quality.status !== 'suitable').length}/>
      </div>
      {latest && <section className="card block">
        <h2>Latest assessment</h2>
        <div className="split"><div><strong>{labels[latest.eye]}</strong><p>{date(latest.created_at)} <Status value={latest.processing_status}/></p></div>
          <Link className="button secondary" to={'/results/' + latest.id}>View assessment</Link></div>
      </section>}
      <section className="card block"><h2>Recent screening history</h2><HistoryTable records={history.data?.slice(0, 5) ?? []}/></section>
    </>}
    {config?.demo && <SampleAction/>}
  </>;
}

export function Stat({ label, value }: { label: string; value: number }) {
  return <article className="card stat"><span>{label}</span><strong>{value}</strong></article>;
}

export function Upload({ config }: { config?: Config }) {
  const [file, setFile] = useState<File>();
  const [preview, setPreview] = useState('');
  const [eye, setEye] = useState('');
  const [consent, setConsent] = useState(false);
  const [busy, setBusy] = useState(false);
  const [drag, setDrag] = useState(false);
  const [error, setError] = useState('');
  const navigate = useNavigate();

  useEffect(() => {
    if (!file) { setPreview(''); return; }
    const url = URL.createObjectURL(file);
    setPreview(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);

  function select(next?: File) {
    if (!next) return;
    setError('');
    if (!['image/jpeg', 'image/png', 'image/webp'].includes(next.type)) {
      setError('Choose a JPEG, PNG, or WebP image.');
      return;
    }
    if (config && next.size > config.max_bytes) {
      setError('This file exceeds the upload size limit.');
      return;
    }
    setFile(next);
  }

  async function submit(event: FormEvent) {
    event.preventDefault();
    if (!file || !eye || !consent) { setError('Select an image and eye and grant processing permission.'); return; }
    setBusy(true);
    setError('');
    try { navigate('/results/' + (await api.upload(file, eye, consent)).id); }
    catch (reason) { setError(errorMessage(reason)); }
    finally { setBusy(false); }
  }

  if (busy) return <>
    <PageTitle title="Checking image quality" description="Keep this page open while RetinaCare processes your image."/>
    <ScreeningSteps current="Quality check"/>
    <div className="quality-workspace">
      {preview && <figure className="card screening-preview"><img src={preview} alt="Selected fundus image preview"/><figcaption>{file?.name}</figcaption></figure>}
      <section className="card quality-progress" aria-busy="true">
        <h2>Screening in progress</h2>
        <progress aria-label="Screening in progress"/>
        <p role="status">Your image is being checked. Results will open automatically.</p>
      </section>
    </div>
  </>;

  return <>
    <PageTitle title="Upload & quality check"/>
    <ScreeningSteps current="Upload"/>
    {config?.uploads_enabled === false && <Notice tone="warning">Image uploads are temporarily paused.</Notice>}
    <div className="upload-workspace">
    <form className="card upload-card" onSubmit={submit}>
      <fieldset disabled={busy || config?.uploads_enabled === false}>
        <legend className="sr-only">Fundus image submission</legend>
        <label className={'drop-zone ' + (drag ? 'drag' : '')}
          onDragOver={event => { event.preventDefault(); if (!busy) setDrag(true); }}
          onDragLeave={() => setDrag(false)}
          onDrop={event => {
            event.preventDefault(); setDrag(false);
            if (!busy && config?.uploads_enabled !== false) select(event.dataTransfer.files[0]);
          }}>
          <span className="step-icon" aria-hidden="true">↑</span><strong>{file ? 'Choose a replacement image' : 'Choose an image or drag it here'}</strong>
          <span>JPEG, PNG, or WebP{config && ' · up to ' + (config.max_bytes / 1048576).toFixed(1) + ' MiB'}</span>
          {config && <span>Minimum {config.min_edge} px per side · up to {config.max_pixels.toLocaleString()} pixels</span>}
          <input type="file" accept="image/jpeg,image/png,image/webp" onChange={event => {
            select(event.target.files?.[0]); event.target.value = '';
          }}/>
        </label>
        {file && <div className="preview-row">
          {preview && <img src={preview} alt="Selected fundus image preview"/>}
          <span>{file.name}</span><button className="button secondary" type="button" onClick={() => { setFile(undefined); setError(''); }}>Remove</button>
        </div>}
        <label>Eye<select value={eye} onChange={event => setEye(event.target.value)} required>
          <option value="">Select eye</option><option value="left">Left eye</option><option value="right">Right eye</option>
        </select></label>
        <label className="check"><input type="checkbox" checked={consent} onChange={event => setConsent(event.target.checked)} required/>
          I give permission for RetinaCare to store and process this image.</label>
        {error && <Notice tone="error">{error}</Notice>}
        <button className="button">Run quality check</button>
      </fieldset>
    </form>
    <aside className="card upload-guidance"><h2>Choose a clear photo</h2>
      <ul className="feature-list"><li>Keep the full retinal field visible.</li><li>Avoid glare, blur, and heavy shadows.</li></ul>
    </aside>
    </div>
    {config?.demo && <SampleAction/>}
  </>;
}

function ScreeningSteps({ current }: { current: 'Upload' | 'Quality check' | 'Result' }) {
  return <ol className="screening-steps" aria-label="Screening steps">
    {['Upload', 'Quality check', 'Result'].map((step, index) => <li key={step}
      aria-current={step === current ? 'step' : undefined}><span aria-hidden="true">0{index + 1}</span>{step}</li>)}
  </ol>;
}

export function History() {
  const history = useResource(api.history);
  return <>
    <PageTitle title="Reports & history" description="Open your previous screenings and download PDF reports."
      action={<Link to="/upload" className="button">Upload Fundus Image</Link>}/>
    <section className="card">{history.error ? <Notice tone="error">{history.error}</Notice> :
      !history.data ? <Loading/> : <HistoryTable records={history.data}/>}</section>
  </>;
}

function Grade({ run }: { run: Screening }) {
  const dr = run.prediction.dr;
  return <div><span className="result-label">{run.demo ? 'Illustrative DR grade' : 'Diabetic retinopathy'}</span>
    <h2>{dr.grade === null ? 'Not assessed' : 'Grade ' + dr.grade + ' · ' + dr.label}</h2>
    {dr.grade === 0 && <p>Grade 0 applies only to diabetic retinopathy.</p>}</div>;
}

function QualitySummary({ run }: { run: Screening }) {
  return <><Status value={run.quality.status}/>
    {run.quality.issues.length > 0 && <ul className="feature-list">{run.quality.issues.map(issue => <li key={issue}>{issue}</li>)}</ul>}
    <details className="disclosure"><summary>Quality check details</summary><p>{run.quality.method}</p>
      {run.quality.width && <p>{run.quality.width} × {run.quality.height} pixels</p>}
    </details></>;
}

function AnalysisViewer({ run, showGradCam = true }: { run: Screening; showGradCam?: boolean }) {
  const { heatmap, lesions } = run.prediction;
  const [tab, setTab] = useState<'image' | 'heatmap' | 'lesions'>(heatmap ? 'heatmap' : 'image');
  const [overlay, setOverlay] = useState(true);
  const [opacity, setOpacity] = useState(60);
  const originalAlt = run.demo ? 'Illustrative fundus sample' : 'Original uploaded fundus image';
  const tabs = [{ key: 'image', title: 'Original image' }, { key: 'heatmap', title: 'Grad-CAM' }, { key: 'lesions', title: 'Lesion analysis' }] as const;
  return <section className="card analysis-viewer">
    <h2>{showGradCam ? 'Grad-CAM & image review' : 'Image review'}</h2>
    <div className="tabs" aria-label="Image views">{tabs.filter(item => showGradCam || item.key !== 'heatmap').map(item =>
      <button key={item.key} type="button" aria-pressed={tab === item.key} onClick={() => setTab(item.key)}>{item.title}</button>)}</div>
    {tab === 'image' && (run.image_url ? <figure className="analysis-original"><img className="viewer-image" src={run.image_url} alt={originalAlt}/></figure> : <p>Original image unavailable.</p>)}
    {tab === 'heatmap' && (heatmap ? <>
      <div className={'image-comparison' + (run.image_url ? ' has-original' : '')}>
        {run.image_url && <figure><figcaption>Original fundus image</figcaption>
          <div className="viewer-layer"><img className="viewer-image" src={run.image_url} alt={originalAlt}/></div>
        </figure>}
        <figure><figcaption>{overlay && run.image_url ? 'Grad-CAM overlay' : 'Grad-CAM heatmap'}</figcaption>
          <div className="viewer-layer">
            {overlay && run.image_url ? <><img className="viewer-image" src={run.image_url} alt=""/>
              <img className="viewer-overlay" src={heatmap.overlay_url} style={{ opacity: opacity / 100 }} alt="Grad-CAM overlay on the original fundus image"/></> :
              <img className="viewer-image" src={heatmap.image_url} alt="Grad-CAM heatmap"/>}
          </div>
        </figure>
      </div>
      {run.image_url && <div className="analysis-controls">
        <label className="check"><input type="checkbox" checked={overlay} onChange={event => setOverlay(event.target.checked)}/> Show overlay</label>
        {overlay && <label>Opacity ({opacity}%) <input type="range" min={0} max={100} value={opacity} onChange={event => setOpacity(Number(event.target.value))}/></label>}
      </div>}
      <p className="legend"><span/> Lower to higher relative influence within this image</p>
      <Notice tone="warning">The heatmap highlights model attention. Identifying retinal lesions requires separate evidence.</Notice>
    </> : <p>Grad-CAM heatmap unavailable. This case has no explanation artifact.</p>)}
    {tab === 'lesions' && (lesions ? <><img className="viewer-image" src={lesions.image_url} alt="Lesion segmentation mask"/><p>{lesions.categories.join(', ')}</p></> :
      <p>Lesion analysis unavailable.</p>)}
  </section>;
}

function Assessment({ run, mode, onRetry }: { run: Screening; mode: 'overview' | 'analysis' | 'report'; onRetry: (next: Screening) => void }) {
  const [retrying, setRetrying] = useState(false);
  const [retryError, setRetryError] = useState('');
  const [query, setQuery] = useSearchParams();
  const isDino = !run.demo && query.get('model') === 'dinov2';
  const missingDino = isDino && !run.prediction.dinov2;
  const suffix = isDino ? '?model=dinov2' : '';
  const existingPrediction = run.prediction;
  if (isDino) {
    const selected = existingPrediction.dinov2;
    const result = selected ?? {
      dr: { state: 'unavailable', grade: null, score: null, probabilities: null, label: 'Not assessed' },
      glaucoma: { state: 'not_assessed' }, amd: { state: 'not_assessed' },
      heatmap: null, lesions: null,
      explanation: run.processing_status === 'rejected' ? 'The image did not pass the quality check.' : 'No DINOv2 result was saved for this screening.',
    };
    const state = result.dr.state;
    run = { ...run, prediction: result, error: state === 'failed' ? result.explanation : null,
      processing_status: run.processing_status === 'rejected' ? 'rejected' :
        state === 'assessed' ? 'completed' : state === 'uncertain' || state === 'failed' ? state : 'model_unavailable' };
  }
  const dr = run.prediction.dr;
  const needsImage = run.processing_status === 'rejected';
  const failed = run.processing_status === 'failed';
  const assessmentDetails = <dl className="definitions">
    {mode === 'report' && <><dt>Screening ID</dt><dd>{run.id}</dd></>}
    <dt>Diseases assessed</dt><dd>{dr.state === 'assessed' ? 'Diabetic retinopathy' : 'None'}</dd>
    <dt>Glaucoma</dt><dd>{run.prediction.glaucoma.state === 'not_assessed' ? 'Not assessed' : run.prediction.glaucoma.state}</dd>
    <dt>AMD</dt><dd>{run.prediction.amd.state === 'not_assessed' ? 'Not assessed' : run.prediction.amd.state}</dd>
  </dl>;

  async function retry() {
    setRetrying(true);
    setRetryError('');
    try { onRetry(await api.retry(run.id)); }
    catch (reason) { setRetryError(errorMessage(reason)); }
    finally { setRetrying(false); }
  }

  return <div className={'assessment assessment-' + mode}>
    <Link className="assessment-back" to={mode === 'analysis' ? '/results/' + run.id + suffix : '/reports'}>{mode === 'analysis' ? '‹ Screening overview' : '‹ Reports & history'}</Link>
    <PageTitle title={mode === 'overview' ? needsImage ? 'This image cannot be screened' : 'Screening overview' : mode === 'analysis' ? 'Detailed analysis' : 'Report preview'}
      description={shortId(run.id) + ' · ' + labels[run.eye] + ' · ' + date(run.created_at)}
      action={mode === 'report' ? !missingDino && <a className="button" href={'/api/screenings/' + run.id + '/report' + suffix}>Download PDF</a> :
        needsImage ? <Link className="button" to="/upload">Upload another image</Link> :
        failed && !isDino ? <button className="button" disabled={retrying} onClick={retry}>{retrying ? 'Retrying…' : 'Retry processing'}</button> : undefined}/>
    {mode === 'overview' && <ScreeningSteps current={needsImage ? 'Quality check' : 'Result'}/>}
    <nav className="assessment-nav" aria-label="Assessment views">
      <Link aria-current={mode === 'overview' ? 'page' : undefined} to={'/results/' + run.id + suffix}>Overview</Link>
      <Link aria-current={mode === 'analysis' ? 'page' : undefined} to={'/analysis/' + run.id + suffix}>Detailed analysis</Link>
      <Link aria-current={mode === 'report' ? 'page' : undefined} to={'/reports/' + run.id + suffix}>{mode === 'report' ? 'Report' : 'Preview report'}</Link>
    </nav>
    {!run.demo && <div className="tabs" role="group" aria-label="Screening model">
      <button type="button" aria-pressed={!isDino} onClick={() => setQuery({})}>CNN Result</button>
      <button type="button" aria-pressed={isDino} onClick={() => setQuery({ model: 'dinov2' })}>DINOv2 Result</button>
    </div>}
    {run.demo && <Notice tone="warning">DEMO — NOT A CLINICAL REPORT. This is a sample result.</Notice>}
    {failed && <Notice tone="error">{retryError || run.error || 'Processing failed.'}</Notice>}
    <div className={'assessment-grid' + (mode === 'analysis' ? ' analysis-summary' : mode === 'overview' && run.image_url && !needsImage ? ' with-preview' : '')}>
      {mode === 'overview' && run.image_url && !needsImage && <figure className="card screening-preview result-preview">
        <img src={run.image_url} alt={run.demo ? 'Illustrative fundus sample' : 'Uploaded fundus image'}/>
        <figcaption>{run.demo ? 'Illustrative fundus sample' : labels[run.eye] + ' · Uploaded image'}</figcaption>
      </figure>}
      <section className="card result-card">
        <div className="result-content">
          <Status value={run.processing_status}/>
          <Grade run={run}/>
          <p>{run.prediction.explanation}</p>
          {dr.score !== null && <div className="result-score"><strong>{percent(dr.score)}</strong><span>{run.demo ? 'Illustrative score' : 'Model score'}</span></div>}
          {mode === 'report' ? assessmentDetails : <details className="disclosure"><summary>Conditions assessed</summary>{assessmentDetails}</details>}
        </div>
      </section>
      {mode === 'analysis' ? <section className="card"><h2>Class probabilities</h2>
        {dr.probabilities ? <ul className="scores">{dr.probabilities.map((value, grade) =>
          <li key={grade}><div className="split"><span>{grade} · {grades[grade]}</span><strong>{percent(value)}</strong></div>
            <meter min="0" max="1" value={value} aria-label={grades[grade]}/></li>)}</ul> : <p>No model scores are available for this case.</p>}
      </section> : <section className="card quality-card"><h2>Image quality</h2><QualitySummary run={run}/></section>}
    </div>
    {mode === 'analysis' && <>
      <AnalysisViewer key={isDino ? 'dinov2' : 'cnn'} run={run} showGradCam={!isDino}/>
      <section className="card block technical-explanation"><h2>Technical explanation</h2>
        <p>{isDino ? 'DINOv2 ViT-S/14 extracts image features. A separate linear classifier assigns a score to each DR grade.' : run.prediction.heatmap ? 'Grad-CAM uses gradients from the selected class to map which regions contributed to that score.' : 'A Grad-CAM visualization is shown when the screening produces an explanation artifact.'}</p>
        {dr.probabilities && <p>Class probabilities are uncalibrated model scores.</p>}
        <details className="disclosure"><summary>Image quality and limitations</summary><QualitySummary run={run}/><p>{run.limitations}</p></details>
      </section>
    </>}
    <section className="card block guidance"><h2>What to do next</h2><p>{run.guidance}</p>
      {mode !== 'analysis' && <details className="disclosure" open={mode === 'report' ? true : undefined}><summary>About this result</summary><p>{run.limitations}</p></details>}
    </section>
  </div>;
}

export function ResultRoute({ mode }: { mode: 'overview' | 'analysis' | 'report' }) {
  const { id } = useParams();
  return id ? <ResultContent key={id} id={id} mode={mode}/> : <Notice tone="error">Missing screening ID.</Notice>;
}

function ResultContent({ id, mode }: { id: string; mode: 'overview' | 'analysis' | 'report' }) {
  const [run, setRun] = useState<Screening>();
  const [error, setError] = useState('');
  useEffect(() => {
    let active = true;
    api.screening(id).then(result => { if (active) setRun(result); })
      .catch(reason => { if (active) setError(errorMessage(reason)); });
    return () => { active = false; };
  }, [id]);
  return error ? <Notice tone="error">{error} <Link to="/reports">Go to history</Link></Notice> :
    run ? <Assessment run={run} mode={mode} onRetry={setRun}/> : <Loading/>;
}

export function Profile({ account, onAccount }: { account: Account; onAccount: (next: Account) => void }) {
  const [name, setName] = useState(account.name);
  const [message, setMessage] = useState('');
  const [error, setError] = useState('');
  const [busy, setBusy] = useState(false);
  const [feedback, setFeedback] = useState('');
  const [feedbackStatus, setFeedbackStatus] = useState<ReactNode>();
  const [sending, setSending] = useState(false);
  async function save(event: FormEvent) {
    event.preventDefault();
    setBusy(true); setMessage(''); setError('');
    try { const next = await api.profile(name); onAccount(next); setName(next.name); setMessage('Profile saved.'); }
    catch (reason) { setError(errorMessage(reason)); }
    finally { setBusy(false); }
  }
  async function send(event: FormEvent) {
    event.preventDefault(); setSending(true); setFeedbackStatus(undefined);
    try { const result = await api.feedback(feedback); setFeedback(''); setFeedbackStatus(<Notice>{result.message}</Notice>); }
    catch (reason) { setFeedbackStatus(<Notice tone="error">{errorMessage(reason)}</Notice>); }
    finally { setSending(false); }
  }
  return <>
    <PageTitle title="Profile & settings" description="Manage your display name and share feedback about the application."/>
    <div className="cards two">
      <form className="card" onSubmit={save}><h2>Profile</h2>
        <label>Display name<input value={name} onChange={event => setName(event.target.value)} maxLength={80} required/></label>
        <label>Email<input value={account.email} readOnly/></label>
        {error && <Notice tone="error">{error}</Notice>}{message && <Notice>{message}</Notice>}
        <button className="button" disabled={busy}>{busy ? 'Saving…' : 'Save profile'}</button>
      </form>
      <form className="card" onSubmit={send}><h2>Send feedback</h2>
        <label>Feedback<textarea value={feedback} onChange={event => setFeedback(event.target.value)} maxLength={2000} rows={5} required/></label>
        <p className="muted">Share technical feedback without including patient information.</p>
        {feedbackStatus}
        <button className="button" disabled={sending}>{sending ? 'Sending…' : 'Submit feedback'}</button>
      </form>
    </div>
  </>;
}
