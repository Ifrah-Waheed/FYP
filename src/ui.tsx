import { useEffect, useState, type ReactNode } from 'react';
import { Link } from 'react-router-dom';
import { errorMessage } from './api';

export function Brand() {
  return <Link className="brand" to="/" aria-label="RetinaCare home">
    <span className="brand-wordmark">RetinaCare</span>
  </Link>;
}

export function Notice({ children, tone = 'info' }: { children: ReactNode; tone?: 'info' | 'warning' | 'error' }) {
  return <div role={tone === 'error' ? 'alert' : 'status'} className={'notice ' + tone}>{children}</div>;
}

export function PageTitle({ title, description, action }: { title: string; description?: string; action?: ReactNode }) {
  return <header className="page-title"><div><h1>{title}</h1>{description && <p>{description}</p>}</div>{action}</header>;
}

export const labels: Record<string, string> = {
  processing: 'Processing', completed: 'Completed', rejected: 'Rejected', model_unavailable: 'Model unavailable',
  uncertain: 'Unable to assess confidently', failed: 'Failed', suitable: 'Suitable', needs_attention: 'Needs attention',
  unsuitable: 'Unsuitable', not_checked: 'Not checked', left: 'Left eye', right: 'Right eye',
};

export function Status({ value }: { value: string }) {
  return <span className={'pill ' + value}>{labels[value] ?? value}</span>;
}

export const date = (value: string) => new Date(value).toLocaleDateString(undefined, { dateStyle: 'medium' });
export const shortId = (value: string) => value.startsWith('demo-') ? 'Demo sample' : value.slice(0, 8).toUpperCase();
export const percent = (value: number) => new Intl.NumberFormat(undefined, { style: 'percent', maximumFractionDigits: 1 }).format(value);

export function useResource<T>(load: () => Promise<T>) {
  const [data, setData] = useState<T>();
  const [error, setError] = useState('');
  const [revision, setRevision] = useState(0);
  useEffect(() => {
    let active = true;
    load().then(value => { if (active) setData(value); }).catch(reason => { if (active) setError(errorMessage(reason)); });
    return () => { active = false; };
  }, [load, revision]);
  return { data, setData, error, reload: () => { setData(undefined); setError(''); setRevision(value => value + 1); } };
}

export function Loading({ children = 'Loading…' }: { children?: ReactNode }) {
  return <p className="loading" role="status">{children}</p>;
}

export function Table({ headers, children }: { headers: string[]; children: ReactNode }) {
  return <div className="table-frame" tabIndex={0} role="region" aria-label="Records table">
    <table><thead><tr>{headers.map(label => <th key={label} scope="col">{label}</th>)}</tr></thead><tbody>{children}</tbody></table>
  </div>;
}
