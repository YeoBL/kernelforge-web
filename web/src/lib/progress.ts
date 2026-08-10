import { apiFetch, IS_WEB_DEPLOYMENT } from './api';
import { isSupabaseConfigured, supabase } from './supabase';

export type ProgressRow = {
  track: 'pytorch' | 'gpu';
  task_id: string;
  status: 'in_progress' | 'solved';
  draft_code?: string | null;
  runtime_id?: string | null;
  solved_at?: string | null;
  updated_at: string;
};

export async function loadProgress(): Promise<ProgressRow[]> {
  if (IS_WEB_DEPLOYMENT && isSupabaseConfigured) {
    const { data, error } = await supabase
      .from('user_progress')
      .select('track,task_id,status,draft_code,runtime_id,solved_at,updated_at')
      .order('updated_at', { ascending: false });
    if (!error) return (data ?? []) as ProgressRow[];
  }
  const response = await apiFetch('/progress');
  if (!response.ok) return [];
  const payload = await response.json();
  return Array.isArray(payload.progress) ? payload.progress : [];
}

export async function saveProgress(
  track: 'pytorch' | 'gpu',
  taskId: string,
  draftCode: string | null,
  status: 'in_progress' | 'solved' = 'in_progress',
  runtimeId?: string | null,
): Promise<void> {
  if (IS_WEB_DEPLOYMENT && isSupabaseConfigured) {
    const { data: sessionData } = await supabase.auth.getSession();
    const userId = sessionData.session?.user.id;
    if (userId) {
      const now = new Date().toISOString();
      const { error } = await supabase.from('user_progress').upsert({
        user_id: userId,
        track,
        task_id: taskId,
        status,
        draft_code: draftCode,
        runtime_id: runtimeId ?? null,
        solved_at: status === 'solved' ? now : null,
        updated_at: now,
      }, { onConflict: 'user_id,track,task_id' });
      if (!error) return;
    }
  }
  await apiFetch(`/progress/${track}/${encodeURIComponent(taskId)}`, {
    method: 'PUT',
    body: JSON.stringify({ status, draft_code: draftCode, runtime_id: runtimeId ?? null }),
  });
}

export function rowsByTask(rows: ProgressRow[], track: 'pytorch' | 'gpu'): Record<string, ProgressRow> {
  return Object.fromEntries(rows.filter(row => row.track === track).map(row => [row.task_id, row]));
}
