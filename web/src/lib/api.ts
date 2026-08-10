import { supabase } from './supabase';

export const API_BASE = (
  process.env.NEXT_PUBLIC_API_BASE_URL || 'http://localhost:8000/api'
).replace(/\/$/, '');

export const IS_WEB_DEPLOYMENT = process.env.NEXT_PUBLIC_DEPLOYMENT_MODE === 'web';

export async function apiFetch(path: string, init: RequestInit = {}): Promise<Response> {
  const { data } = await supabase.auth.getSession();
  const headers = new Headers(init.headers);
  if (!headers.has('Content-Type') && init.body) headers.set('Content-Type', 'application/json');
  if (data.session?.access_token) headers.set('Authorization', `Bearer ${data.session.access_token}`);
  const response = await fetch(`${API_BASE}${path.startsWith('/') ? path : `/${path}`}`, {
    ...init,
    headers,
  });
  if (response.status === 401) {
    await supabase.auth.signOut();
  }
  return response;
}

export async function responseError(response: Response, fallback: string): Promise<string> {
  try {
    const body = await response.json();
    return body.detail || body.error || fallback;
  } catch {
    return fallback;
  }
}
