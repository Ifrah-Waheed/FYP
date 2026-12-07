export interface Account {
  id: number;
  name: string;
  email: string;
  role: 'user' | 'admin';
  active: boolean;
  created_at: string;
}

export interface Config {
  demo: boolean;
  dev_reset: boolean;
  uploads_enabled: boolean;
  max_bytes: number;
  min_edge: number;
  low_resolution_warn_edge: number;
  max_pixels: number;
}

export type Processing = 'processing' | 'completed' | 'rejected' | 'model_unavailable' | 'uncertain' | 'failed';
export type Quality = 'suitable' | 'needs_attention' | 'unsuitable' | 'not_checked';
interface QualityCheck {
  passed: boolean | null;
  reason: string;
}
export interface ImageQuality {
  status: Quality;
  issues: string[];
  method: string;
  width: number | null;
  height: number | null;
  checks?: Record<'file_validation' | 'fundus_check' | 'quality_metrics', QualityCheck>;
  metrics?: Record<string, number>;
  decision?: 'good' | 'unsuitable' | 'enhanced_accepted' | 'rejected_after_enhancement';
  enhancement?: { before: ImageQuality; after: ImageQuality; steps: { name: string; reason: string }[] };
  enhanced_image_url?: string;
  inference_input?: 'original' | 'enhanced';
  resolution_warning?: string | null;
  pipeline_version?: string;
  quality_duration_ms?: number;
  processing_duration_ms?: number;
}

export interface ScreeningPrediction {
  model_version?: string;
  dr: { state: string; grade: number | null; score: number | null; probabilities: number[] | null; label: string };
  glaucoma: { state: string };
  amd: { state: string };
  heatmap: { image_url: string; overlay_url: string } | null;
  lesions: { image_url: string; categories: string[] } | null;
  explanation: string;
}

export interface Screening {
  id: string;
  created_at: string;
  eye: 'left' | 'right';
  demo: boolean;
  image_url: string | null;
  processing_status: Processing;
  error: string | null;
  quality: ImageQuality;
  prediction: ScreeningPrediction & { dinov2?: ScreeningPrediction; efficientnet_b1?: ScreeningPrediction };
  limitations: string;
  guidance: string;
}

export interface Operation {
  id: string;
  created_at: string;
  demo: boolean;
  processing_status: Processing;
  quality_status: Quality;
  error: string | null;
  flags?: string[];
}

export type AdminScreening = Screening & Operation & { owner: Pick<Account, 'id' | 'name' | 'email'> };

export interface AuditEvent {
  id: number;
  actor_id: number;
  action: string;
  target: string;
  created_at: string;
}

export interface Feedback {
  id: number;
  message: string;
  reviewed: boolean;
  created_at: string;
}

export interface ModelEvaluation {
  name: string;
  task: string;
  dataset: string | null;
  split: string | null;
  sensitivity: number | null;
  specificity: number | null;
  auc: number | null;
  kappa: number | null;
  inference_ms: number | null;
  macro_f1?: number | null;
  coverage?: number | null;
  accepted_accuracy?: number | null;
  accuracy?: number;
  balanced_accuracy?: number;
  status: string;
}

export class ApiError extends Error {
  constructor(readonly status: number, message: string) {
    super(message);
  }
}

async function request<T>(path: string, options?: RequestInit): Promise<T> {
  const response = await fetch('/api' + path, options);
  if (!response.ok) {
    const data = await response.json().catch(() => ({}));
    const detail = data.detail;
    const message = typeof detail === 'string' ? detail :
      Array.isArray(detail) && typeof detail[0]?.msg === 'string' ? detail[0].msg :
      'The request could not be completed. Please try again.';
    throw new ApiError(response.status, message);
  }
  if (response.status === 204) return undefined as T;
  return response.json();
}

function json(method: string, body?: object): RequestInit {
  return { method, body: body ? JSON.stringify(body) : undefined,
    headers: body ? { 'Content-Type': 'application/json' } : undefined };
}

export const api = {
  me: () => request<Account>('/me'),
  config: () => request<Config>('/config'),
  login: (email: string, password: string, role?: Account['role']) => request<Account>('/auth/login', json('POST', { email, password, role })),
  register: (name: string, email: string, password: string) =>
    request<Account>('/auth/register', json('POST', { name, email, password })),
  logout: () => request<void>('/auth/logout', json('POST')),
  forgot: (email: string) => request<{ message: string; token?: string }>('/auth/forgot', json('POST', { email })),
  reset: (token: string, password: string) => request<void>('/auth/reset', json('POST', { token, password })),
  profile: (name: string) => request<Account>('/me', json('PATCH', { name })),
  feedback: (message: string) => request<{ message: string }>('/feedback', json('POST', { message })),
  history: () => request<Screening[]>('/screenings'),
  screening: (id: string) => request<Screening>('/screenings/' + encodeURIComponent(id)),
  checkQuality: (file: File, signal: AbortSignal) => {
    const body = new FormData();
    body.set('file', file);
    return request<ImageQuality>('/screenings/quality', { method: 'POST', body, signal });
  },
  upload: (file: File, eye: string, consent: boolean) => {
    const body = new FormData();
    body.set('file', file);
    body.set('eye', eye);
    body.set('consent', String(consent));
    return request<Screening>('/screenings', { method: 'POST', body });
  },
  demo: () => request<Screening>('/screenings/demo', json('POST')),
  retry: (id: string) => request<Screening>('/screenings/' + encodeURIComponent(id) + '/retry', json('POST')),
  accounts: () => request<Account[]>('/admin/users'),
  account: (id: string) => request<Account>('/admin/users/' + encodeURIComponent(id)),
  editAccount: (id: string, changes: Pick<Account, 'name' | 'active'>) =>
    request<Account>('/admin/users/' + encodeURIComponent(id), json('PATCH', changes)),
  operations: () => request<Operation[]>('/admin/screenings'),
  operation: (id: string) => request<AdminScreening>('/admin/screenings/' + encodeURIComponent(id)),
  feedbackList: () => request<Feedback[]>('/admin/feedback'),
  reviewFeedback: (id: number) => request<void>('/admin/feedback/' + id, json('PATCH')),
  models: () => request<ModelEvaluation[]>('/admin/models'),
  audit: () => request<AuditEvent[]>('/admin/audit'),
  setUploads: (uploads_enabled: boolean) => request<Config>('/admin/settings', json('PUT', { uploads_enabled })),
};

export function errorMessage(error: unknown): string {
  return error instanceof ApiError ? error.message : 'Cannot reach RetinaCare. Check that the local server is running.';
}
