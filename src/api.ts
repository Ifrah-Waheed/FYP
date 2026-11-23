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
  max_pixels: number;
}

export type Processing = 'processing' | 'completed' | 'rejected' | 'model_unavailable' | 'uncertain' | 'failed';
export type Quality = 'suitable' | 'needs_attention' | 'unsuitable' | 'not_checked';

export interface ScreeningPrediction {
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
  quality: { status: Quality; issues: string[]; method: string; width: number | null; height: number | null };
  prediction: ScreeningPrediction & { dinov2?: ScreeningPrediction };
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
  login: (email: string, password: string) => request<Account>('/auth/login', json('POST', { email, password })),
  register: (name: string, email: string, password: string) =>
    request<Account>('/auth/register', json('POST', { name, email, password })),
  logout: () => request<void>('/auth/logout', json('POST')),
  forgot: (email: string) => request<{ message: string; token?: string }>('/auth/forgot', json('POST', { email })),
  reset: (token: string, password: string) => request<void>('/auth/reset', json('POST', { token, password })),
  profile: (name: string) => request<Account>('/me', json('PATCH', { name })),
  feedback: (message: string) => request<{ message: string }>('/feedback', json('POST', { message })),
  history: () => request<Screening[]>('/screenings'),
  screening: (id: string) => request<Screening>('/screenings/' + encodeURIComponent(id)),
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
  editAccount: (id: string, changes: Pick<Account, 'name' | 'role' | 'active'>) =>
    request<Account>('/admin/users/' + encodeURIComponent(id), json('PATCH', changes)),
  operations: () => request<Operation[]>('/admin/screenings'),
  operation: (id: string) => request<Operation>('/admin/screenings/' + encodeURIComponent(id)),
  feedbackList: () => request<Feedback[]>('/admin/feedback'),
  reviewFeedback: (id: number) => request<void>('/admin/feedback/' + id, json('PATCH')),
  models: () => request<ModelEvaluation[]>('/admin/models'),
  setUploads: (uploads_enabled: boolean) => request<Config>('/admin/settings', json('PUT', { uploads_enabled })),
};

export function errorMessage(error: unknown): string {
  return error instanceof ApiError ? error.message : 'Cannot reach RetinaCare. Check that the local server is running.';
}
