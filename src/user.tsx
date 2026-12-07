import { useEffect, useState, type FormEvent, type ReactNode } from 'react';
import { Link, useNavigate, useParams, useSearchParams } from 'react-router-dom';
import { api, errorMessage, type Account, type Config, type ImageQuality, type Screening } from './api';
import { date, labels, Loading, Notice, PageTitle, percent, shortId, Status, Table, useResource } from './ui';

const grades = ['No DR detected', 'Mild non-proliferative DR', 'Moderate non-proliferative DR',
  'Severe non-proliferative DR', 'Proliferative DR'];

const dashboardPrivacyKey = (id: number) => 'retinacare.hide-dashboard-details.' + id;

function dashboardDetailsHidden(id: number) {
  try { return localStorage.getItem(dashboardPrivacyKey(id)) === 'true'; }
  catch { return false; }
}

function HistoryTable({ records }: { records: Screening[] }) {
  if (!records.length) return <div className="empty"><span className="step-icon" aria-hidden="true">▤</span><h3>No screenings yet</h3><p>Your results will appear here after your first upload.</p></div>;
  return <Table headers={['Screening', 'Date', 'Eye', 'Quality', 'Status', 'DR summary', 'Report']}>
    {records.map(row => <tr key={row.id}>
      <td><Link to={'/results/' + row.id}>{shortId(row.id)}</Link></td><td>{date(row.created_at)}</td><td>{labels[row.eye]}</td>
      <td><Status value={row.quality.status}/></td><td>{row.prediction.dinov2 && <span className="muted">CNN </span>}<Status value={row.processing_status}/></td>
      <td>{row.processing_status === 'rejected' ? 'Image not suitable' : row.prediction.dr.grade === null ? 'Not assessed' : `${row.demo ? 'Sample' : 'CNN'} · Grade ${row.prediction.dr.grade}`}
        {row.prediction.dinov2?.dr.grade != null && <><br/>DINOv2 · Grade {row.prediction.dinov2.dr.grade}</>}
        {row.prediction.efficientnet_b1?.dr.grade != null && <><br/>EfficientNet-B1 · Grade {row.prediction.efficientnet_b1.dr.grade}</>}</td>
      <td><Link to={'/reports/' + row.id} aria-label={'Preview report for ' + shortId(row.id)}>Preview</Link></td>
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
  const hideDetails = dashboardDetailsHidden(account.id);
  const uploads = history.data?.filter(run => !run.demo);
  const latest = uploads?.[0];
  return <>
    <PageTitle title={'Welcome, ' + account.name}/>
    <section className="card dashboard-start block">
      <div><h2>Start a screening</h2><p>Upload a retinal photo to check its quality.</p>
        <Link className="button" to="/upload">Upload Fundus Image</Link></div>
      <img src="/fundus-preview.webp" alt="" />
    </section>
    {hideDetails ? <section className="card block">
      <div className="split section-heading"><h2>Screening activity is hidden on this dashboard</h2><Link to="/reports">Open screening history</Link></div>
    </section> : history.error ? <Notice tone="error">{history.error}</Notice> : !uploads ? <Loading/> : <>
      <div className="activity-strip"><strong>{uploads.length}</strong> personal {uploads.length === 1 ? 'screening' : 'screenings'}</div>
      {latest && <section className="card block">
        <h2>Latest assessment</h2>
        <div className="split"><div><strong>{labels[latest.eye]} · {latest.processing_status === 'rejected' ? 'Image not suitable' : latest.prediction.dr.label}</strong><p>{date(latest.created_at)} <Status value={latest.processing_status}/></p></div>
          <Link className="button secondary" to={'/results/' + latest.id}>View assessment</Link></div>
      </section>}
      <section className="card block"><div className="split section-heading"><h2>Recent screening history</h2><Link to="/reports">View all screenings</Link></div><HistoryTable records={uploads.slice(0, 5)}/></section>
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
  const [quality, setQuality] = useState<ImageQuality>();
  const [qualityError, setQualityError] = useState('');
  const [qualityAttempt, setQualityAttempt] = useState(0);
  const navigate = useNavigate();

  useEffect(() => {
    if (!file) { setPreview(''); return; }
    const url = URL.createObjectURL(/\.jfif$/i.test(file.name) ? new Blob([file], { type: 'image/jpeg' }) : file);
    setPreview(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);

  useEffect(() => {
    if (!file) return;
    const controller = new AbortController();
    api.checkQuality(file, controller.signal)
      .then(result => { if (!controller.signal.aborted) setQuality(result); })
      .catch(reason => { if (!controller.signal.aborted) setQualityError(errorMessage(reason)); });
    return () => controller.abort();
  }, [file, qualityAttempt]);

  function select(next?: File) {
    if (!next) return;
    setError('');
    setFile(undefined);
    setQuality(undefined);
    setQualityError('');
    setConsent(false);
    const problem = next.size === 0 ? 'The image file is empty.' :
      config && next.size > config.max_bytes ? 'This file exceeds the upload size limit.' :
      next.type && !['image/jpeg', 'image/png', 'image/jfif'].includes(next.type) && !/\.jfif$/i.test(next.name) ?
        'Choose a JPEG or PNG image. The file format is unsupported.' : '';
    if (problem) {
      setQuality({
        status: 'unsuitable', issues: [problem], method: 'Browser file validation.', width: null, height: null,
        checks: {
          file_validation: { passed: false, reason: problem },
          fundus_check: { passed: null, reason: 'Skipped because file validation failed.' },
          quality_metrics: { passed: null, reason: 'Skipped because file validation failed.' },
        },
      });
      return;
    }
    setFile(next);
  }

  async function submit(event: FormEvent) {
    event.preventDefault();
    if (!quality || quality.status === 'unsuitable') return;
    if (!file || !eye || !consent) { setError('Select an image and eye and grant processing permission.'); return; }
    setBusy(true);
    setError('');
    try { navigate('/results/' + (await api.upload(file, eye, consent)).id); }
    catch (reason) { setError(errorMessage(reason)); }
    finally { setBusy(false); }
  }

  if (busy) return <>
    <PageTitle title="Submitting your screening" description="Keep this page open until your result is ready."/>
    <div className="quality-workspace">
      {preview && <figure className="card screening-preview"><img src={preview} alt="Selected fundus image preview"/><figcaption>{file?.name}</figcaption></figure>}
      <section className="card quality-progress" aria-busy="true">
        <h2>Screening in progress</h2>
        <progress aria-label="Screening in progress"/>
        <p role="status">RetinaCare is uploading your image and waiting for the screening response.</p>
      </section>
    </div>
  </>;

  return <>
    <PageTitle title="Upload & quality check"/>
    <ScreeningSteps current={file ? 'Quality check' : 'Upload'}/>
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
          <span className="step-icon" aria-hidden="true">↑</span><strong>{file ? 'Replace image' : 'Browse files'}</strong>
          <span>Or drag a fundus photograph here</span>
          <span>Selecting a file sends it for a quality preview. It is saved only if you submit a screening.</span>
          <span>JPEG (including JFIF) or PNG{config && ' · up to ' + (config.max_bytes / 1048576).toFixed(1) + ' MiB'}</span>
          {config && <span>Minimum {config.min_edge} px per side · {config.low_resolution_warn_edge} px or more recommended</span>}
          <input className="sr-only" type="file" accept="image/jpeg,image/png,image/jfif,.jpg,.jpeg,.jfif,.png" aria-label={file ? 'Replace image' : 'Browse files'} onChange={event => {
            select(event.target.files?.[0]); event.target.value = '';
          }}/>
        </label>
        {file && <div className="preview-row">
          {preview && <img src={preview} alt="Selected fundus image preview"/>}
          <span>{file.name}</span><button className="button secondary" type="button" onClick={() => { setFile(undefined); setQuality(undefined); setQualityError(''); setConsent(false); setError(''); }}>Remove</button>
        </div>}
        {(file || quality) && (qualityError ? <>
          <Notice tone="error">{qualityError}</Notice>
          <button className="button secondary" type="button" onClick={() => { setQualityError(''); setQualityAttempt(attempt => attempt + 1); }}>Retry quality check</button>
        </> : quality ? <Notice tone={quality.status === 'unsuitable' ? 'error' : quality.status === 'needs_attention' ? 'warning' : 'info'}>
          <strong>{qualityLabel(quality)}</strong>
          <QualityChecks quality={quality} originalImage={preview}/>
          {quality.status === 'unsuitable' && <p>Choose another JPEG or PNG fundus photograph.</p>}
        </Notice> : <section className="quality-progress" aria-busy="true">
          <Loading>Checking image quality and enhancing if needed…</Loading>
          <progress aria-label="Image assessment in progress"/>
        </section>)}
        <label>Eye<select value={eye} onChange={event => setEye(event.target.value)} required>
          <option value="">Select eye</option><option value="left">Left eye</option><option value="right">Right eye</option>
        </select></label>
        <label className="check"><input type="checkbox" checked={consent} onChange={event => setConsent(event.target.checked)} required/>
          I give permission for RetinaCare to store and process this image.</label>
        <p className="muted">The technical administrator can review submitted screenings and reports.</p>
        {error && <Notice tone="error">{error}</Notice>}
        <button className="button" disabled={!quality || quality.status === 'unsuitable'}>Continue to screening</button>
      </fieldset>
    </form>
    <aside className="card upload-guidance"><h2>Choose a clear photo</h2>
      <p>Use an existing retinal fundus photograph taken with a fundus camera. A phone photo of the outside of the eye is unsuitable.</p>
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
  return <><Status value={run.quality.status}/> {run.quality.decision && <strong>{qualityLabel(run.quality)}</strong>}
    {!run.quality.checks && run.quality.issues.length > 0 && <ul className="feature-list">{run.quality.issues.map(issue => <li key={issue}>{issue}</li>)}</ul>}
    <QualityChecks quality={run.quality} originalImage={run.image_url}/></>;
}

function qualityLabel(quality: ImageQuality) {
  if (quality.decision === 'enhanced_accepted') return 'Enhanced and accepted';
  if (quality.decision === 'rejected_after_enhancement') return 'Rejected after enhancement';
  if (quality.decision === 'good') return 'Good';
  return quality.status === 'unsuitable' ? 'Image not suitable' : quality.status === 'needs_attention' ? 'Needs attention' : 'Image suitable';
}

const checkNames = { file_validation: 'File validation', fundus_check: 'Fundus check', quality_metrics: 'Quality metrics' } as const;
const metricNames: Record<string, string> = {
  field_coverage: 'Field coverage (fraction)', field_circularity: 'Field circularity',
  field_box_fill: 'Bounding box fill (fraction)', field_aspect: 'Field aspect ratio',
  sharpness: 'Sharpness (Laplacian variance)', mean_brightness: 'Mean brightness (0–255)',
  contrast: 'Contrast (intensity standard deviation)', dark_fraction: 'Dark pixels (fraction)',
  bright_fraction: 'Bright pixels (fraction)', illumination_variation: 'Illumination variation',
  noise_residual: 'Noise proxy (median residual)',
};

const metricValue = (value?: number) => value?.toLocaleString(undefined, { maximumFractionDigits: 5 }) ?? 'Unavailable';

export function QualityChecks({ quality, originalImage }: { quality: ImageQuality; originalImage?: string | null }) {
  const { checks, metrics, enhancement } = quality;
  const [view, setView] = useState<'both' | 'original' | 'enhanced'>('both');
  return <>
    {quality.resolution_warning && <Notice tone="warning">{quality.resolution_warning}</Notice>}
    {checks && <ul className="quality-check-list">{(Object.keys(checkNames) as (keyof typeof checkNames)[]).map(key => {
      const { passed, reason } = checks[key];
      return <li key={key}><strong>{checkNames[key]} · {passed === null ? 'Skipped' : passed ? 'Pass' : 'Fail'}</strong><p>{reason}</p></li>;
    })}</ul>}
    {quality.decision === 'unsuitable' && quality.issues[0] !== checks?.fundus_check.reason &&
      <p>{quality.issues.join(' ')}</p>}
    {enhancement && <section className="block">
      <h3>Enhancement attempt</h3>
      {quality.status === 'unsuitable' && <p>{quality.issues.join(' ')}</p>}
      <ul className="feature-list">{enhancement.steps.map(step => <li key={step.name}><strong>{step.name}.</strong> {step.reason}</li>)}</ul>
      {originalImage && quality.enhanced_image_url && <>
        <div className="tabs" aria-label="Enhancement image views">
          <button type="button" aria-pressed={view === 'both'} onClick={() => setView('both')}>Compare images</button>
          <button type="button" aria-pressed={view === 'original'} onClick={() => setView('original')}>View original</button>
          <button type="button" aria-pressed={view === 'enhanced'} onClick={() => setView('enhanced')}>View enhanced</button>
        </div>
        <div className={'image-comparison' + (view === 'both' ? ' has-original' : '')}>
          {view !== 'enhanced' && <figure><figcaption>Original · {enhancement.before.width} × {enhancement.before.height} px</figcaption><img className="viewer-image" src={originalImage} alt="Original image before enhancement"/></figure>}
          {view !== 'original' && <figure><figcaption>Enhanced preview · source {enhancement.after.width} × {enhancement.after.height} px</figcaption><img className="viewer-image" src={quality.enhanced_image_url} alt="Image after enhancement"/></figure>}
        </div>
      </>}
      {quality.inference_input && <p>Model input: {quality.inference_input} image.</p>}
      {quality.pipeline_version && quality.quality_duration_ms !== undefined &&
        <p className="muted">Quality pipeline {quality.pipeline_version} · {quality.quality_duration_ms} ms</p>}
    </section>}
    <details className="disclosure" open={enhancement ? true : undefined}><summary>{enhancement ? 'Before and after quality metrics' : 'Quality check details'}</summary><p>{quality.method}</p>
      {quality.width && <p>{quality.width} × {quality.height} pixels</p>}
      {enhancement ? <Table headers={['Metric', 'Before', 'After']}>
        {Object.keys(metricNames).map(key => <tr key={key}><td>{metricNames[key]}</td>
          <td>{metricValue(enhancement.before.metrics?.[key])}</td><td>{metricValue(enhancement.after.metrics?.[key])}</td>
        </tr>)}
      </Table> : metrics && Object.keys(metrics).length > 0 && <dl className="definitions">
        {Object.entries(metrics).map(([key, value]) => <div className="quality-metric" key={key}>
          <dt>{metricNames[key] ?? key}</dt><dd>{metricValue(value)}</dd>
        </div>)}
      </dl>}
    </details>
  </>;
}

export function AnalysisViewer({ run, showGradCam = true }: { run: Screening; showGradCam?: boolean }) {
  const { heatmap, lesions } = run.prediction;
  const [tab, setTab] = useState<'image' | 'heatmap' | 'lesions'>(heatmap ? 'heatmap' : 'image');
  const [overlay, setOverlay] = useState(true);
  const [opacity, setOpacity] = useState(60);
  const originalAlt = run.demo ? 'Illustrative fundus sample' : 'Original uploaded fundus image';
  const overlayBase = run.quality.inference_input === 'enhanced' ? run.quality.enhanced_image_url : run.image_url;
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
        <figure><figcaption>{overlay && overlayBase ? 'Grad-CAM overlay' : 'Grad-CAM heatmap'}</figcaption>
          <div className="viewer-layer">
            {overlay && overlayBase ? <><img className="viewer-image" src={overlayBase} alt=""/>
              <img className="viewer-overlay" src={heatmap.overlay_url} style={{ opacity: opacity / 100 }} alt="Grad-CAM overlay on the model input image"/></> :
              <img className="viewer-image" src={heatmap.image_url} alt="Grad-CAM heatmap"/>}
          </div>
        </figure>
      </div>
      {overlayBase && <div className="analysis-controls">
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
  const requested = query.get('model');
  const model = !run.demo && run.processing_status !== 'rejected' && (requested === 'dinov2' || requested === 'efficientnet_b1') ? requested : 'cnn';
  const modelName = { cnn: 'CNN', dinov2: 'DINOv2', efficientnet_b1: 'EfficientNet-B1' }[model];
  const isDino = model === 'dinov2';
  const missingModel = model !== 'cnn' && !run.prediction[model];
  const suffix = model === 'cnn' ? '' : '?model=' + model;
  const existingPrediction = run.prediction;
  if (model !== 'cnn') {
    const selected = existingPrediction[model];
    const result = selected ?? {
      dr: { state: 'unavailable', grade: null, score: null, probabilities: null, label: 'Not assessed' },
      glaucoma: { state: 'not_assessed' }, amd: { state: 'not_assessed' },
      heatmap: null, lesions: null,
      explanation: 'No ' + modelName + ' result was saved for this screening.' +
        (model === 'efficientnet_b1' ? ' Run a new screening after a trained checkpoint is configured.' : ''),
    };
    const state = result.dr.state;
    run = { ...run, prediction: result, error: state === 'failed' ? result.explanation : null,
      processing_status: state === 'assessed' ? 'completed' : state === 'uncertain' || state === 'failed' ? state : 'model_unavailable' };
  }
  const dr = run.prediction.dr;
  const failed = run.processing_status === 'failed';
  const assessmentDetails = <dl className="definitions">
    {mode !== 'analysis' && <><dt>Screening ID</dt><dd>{run.id}</dd></>}
    <dt>Diseases assessed</dt><dd>{run.demo ? 'Illustrative DR sample' : dr.state === 'assessed' ? 'Diabetic retinopathy' : 'None'}</dd>
    <dt>Glaucoma</dt><dd>{run.prediction.glaucoma.state === 'not_assessed' ? 'Not assessed' : run.prediction.glaucoma.state}</dd>
    <dt>Age-related macular degeneration</dt><dd>{run.prediction.amd.state === 'not_assessed' ? 'Not assessed' : run.prediction.amd.state}</dd>
  </dl>;

  async function retry() {
    setRetrying(true);
    setRetryError('');
    try { onRetry(await api.retry(run.id)); }
    catch (reason) { setRetryError(errorMessage(reason)); }
    finally { setRetrying(false); }
  }

  if (run.processing_status === 'rejected') return <div className={'assessment assessment-' + mode}>
    <Link className="assessment-back" to="/reports">‹ Reports & history</Link>
    <PageTitle title="Image not suitable" description={shortId(run.id) + ' · ' + labels[run.eye] + ' · ' + date(run.created_at)}
      action={<Link className="button" to="/upload">Upload another image</Link>}/>
    {mode === 'overview' && <ScreeningSteps current="Quality check"/>}
    <section className="card quality-card">
      <h2>Image quality</h2>
      <QualitySummary run={run}/>
      <p>This image did not pass the quality check. Upload a clearer fundus photograph to start another screening.</p>
      {mode === 'report' ? <a className="button secondary" href={'/api/screenings/' + run.id + '/report'}>Download PDF</a> :
        <Link to={'/reports/' + run.id}>Preview quality report</Link>}
    </section>
  </div>;

  return <div className={'assessment assessment-' + mode}>
    <Link className="assessment-back" to={mode === 'analysis' ? '/results/' + run.id + suffix : '/reports'}>{mode === 'analysis' ? '‹ Screening overview' : '‹ Reports & history'}</Link>
    <PageTitle title={mode === 'overview' ? 'Screening overview' : mode === 'analysis' ? 'Detailed analysis' : 'Report preview'}
      description={shortId(run.id) + ' · ' + labels[run.eye] + ' · ' + date(run.created_at)}
      action={mode === 'report' ? !missingModel && <a className="button" href={'/api/screenings/' + run.id + '/report' + suffix}>Download PDF</a> :
        failed && model === 'cnn' ? <button className="button" disabled={retrying} onClick={retry}>{retrying ? 'Retrying…' : 'Retry processing'}</button> : undefined}/>
    {mode === 'overview' && <ScreeningSteps current="Result"/>}
    <nav className="assessment-nav" aria-label="Assessment views">
      <Link aria-current={mode === 'overview' ? 'page' : undefined} to={'/results/' + run.id + suffix}>Overview</Link>
      <Link aria-current={mode === 'analysis' ? 'page' : undefined} to={'/analysis/' + run.id + suffix}>Detailed analysis</Link>
      <Link aria-current={mode === 'report' ? 'page' : undefined} to={'/reports/' + run.id + suffix}>{mode === 'report' ? 'Report' : 'Preview report'}</Link>
    </nav>
    {!run.demo && <div className="tabs" role="group" aria-label="Screening model">
      <button type="button" aria-pressed={model === 'cnn'} onClick={() => setQuery({})}>CNN Result</button>
      <button type="button" aria-pressed={isDino} onClick={() => setQuery({ model: 'dinov2' })}>DINOv2 Result</button>
      <button type="button" aria-pressed={model === 'efficientnet_b1'} onClick={() => setQuery({ model: 'efficientnet_b1' })}>EfficientNet-B1 Result</button>
    </div>}
    {run.demo && <Notice tone="warning">DEMO — NOT A CLINICAL REPORT. This is a sample result.</Notice>}
    {failed && <Notice tone="error">{retryError || run.error || 'Processing failed.'}</Notice>}
    <div className={'assessment-grid' + (mode === 'analysis' ? ' analysis-summary' : mode === 'overview' && run.image_url ? ' with-preview' : '')}>
      {mode === 'overview' && run.image_url && <figure className="card screening-preview result-preview">
        <img src={run.image_url} alt={run.demo ? 'Illustrative fundus sample' : 'Uploaded fundus image'}/>
        <figcaption>{run.demo ? 'Illustrative fundus sample' : labels[run.eye] + ' · Uploaded image'}</figcaption>
      </figure>}
      <section className="card result-card">
        <div className="result-content">
          <Status value={run.processing_status}/>
          <Grade run={run}/>
          <p>{run.prediction.explanation}</p>
          {dr.score !== null && <div className="result-score"><strong>{percent(dr.score)}</strong><span>{run.demo ? 'Illustrative score' : 'Model score'}</span></div>}
          {mode === 'analysis' ? <details className="disclosure"><summary>Conditions assessed</summary>{assessmentDetails}</details> : assessmentDetails}
        </div>
      </section>
      {mode === 'analysis' ? <section className="card"><h2>Class probabilities</h2>
        {dr.probabilities ? <ul className="scores">{dr.probabilities.map((value, grade) =>
          <li key={grade}><div className="split"><span>{grade} · {grades[grade]}</span><strong>{percent(value)}</strong></div>
            <meter min="0" max="1" value={value} aria-label={grades[grade]}/></li>)}</ul> : <p>No model scores are available for this case.</p>}
      </section> : <section className="card quality-card"><h2>Image quality</h2><QualitySummary run={run}/></section>}
    </div>
    {mode === 'report' && <section className="card block">
      <h2>Grad-CAM heatmap</h2>
      {run.prediction.heatmap ? <figure className="report-heatmap">
        <img className="viewer-image" src={run.prediction.heatmap.image_url} alt={modelName + ' Grad-CAM heatmap included in the PDF'}/>
        <figcaption className="legend"><span/> Lower to higher relative influence on the {modelName} result</figcaption>
      </figure> : isDino && existingPrediction.heatmap ? <>
        <p>The heatmap is available in the CNN report for this screening.</p>
        <a className="button secondary" href={'/api/screenings/' + run.id + '/report'}>Download CNN PDF with heatmap</a>
      </> : <p>{run.demo ? 'The illustrative case has no generated heatmap.' : 'This screening has no saved ' + modelName + ' heatmap.'}</p>}
    </section>}
    {mode === 'analysis' && <>
      <AnalysisViewer key={model} run={run} showGradCam={!isDino}/>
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
  const [hideDetails, setHideDetails] = useState(() => dashboardDetailsHidden(account.id));
  const [privacyError, setPrivacyError] = useState('');
  function savePrivacy(hidden: boolean) {
    try {
      localStorage.setItem(dashboardPrivacyKey(account.id), String(hidden));
      setHideDetails(hidden);
      setPrivacyError('');
    } catch {
      setPrivacyError('This browser could not save your display preference.');
    }
  }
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
    <section className="card block"><h2>Screening privacy</h2>
      <p>Your originals and reports are available to you and the technical administrator. You grant permission separately for each image you upload. Use de-identified images for this prototype.</p>
      <label className="check"><input type="checkbox" checked={hideDetails} onChange={event => savePrivacy(event.target.checked)}/> Hide screening activity on my dashboard in this browser</label>
      {privacyError && <Notice tone="error">{privacyError}</Notice>}
    </section>
  </>;
}
