"use client";

import Link from 'next/link';
import { AlertCircle, CheckCircle2, ChevronLeft, ChevronRight, Clock3, Cloud, Code2, ExternalLink, LoaderCircle, Search, XCircle } from 'lucide-react';
import { useEffect, useRef, useState } from 'react';
import { apiFetch } from '../../../lib/api';
import { isSupabaseConfigured, supabase } from '../../../lib/supabase';
import { useAuth } from '../../AuthProvider';

export type CloudSubmission = {
  id: string;
  modal_job_id: string | null;
  task_id: string;
  task_title: string;
  difficulty: string;
  runtime_id: string;
  track: 'pytorch' | 'gpu';
  owner_username?: string;
  topic: string;
  sanitizer_mode: string;
  status: 'queued' | 'running' | 'completed' | 'failed';
  verdict: 'pending' | 'accepted' | 'wrong_answer' | 'time_limit_exceeded' | 'runtime_error' | 'system_error';
  submitted_at: string;
  started_at?: string | null;
  completed_at?: string | null;
  passed?: number | null;
  total?: number | null;
  gpu_time_ms?: number | null;
  run_time_ms?: number | null;
  gpu_time_basis?: string | null;
  time_limit_ms?: number | null;
  device?: string | null;
  error?: string | null;
  cost_estimate?: {
    estimated_billable_seconds: number;
    estimated_cost_usd: number;
    gpu_usd: number;
    cpu_usd: number;
    memory_usd: number;
    basis: string;
  } | null;
};

type PaginationState = { page: number; page_size: number; total: number; page_count: number };


type SubmissionDetail = CloudSubmission & {
  source_code: string;
  result?: {
    success: boolean;
    error?: string;
    compiler_output?: string;
    stderr?: string;
    passed: number;
    total: number;
    total_time_ms: number;
    compile_time_ms?: number;
    tests?: Array<{
      name: string;
      category: string;
      passed: boolean;
      time_ms: number;
      error_msg?: string | null;
    }>;
    cloud?: {
      device: string;
      compute_capability: string;
      sanitizers?: Array<{ tool: string; passed: boolean; time_ms: number; output?: string }>;
    };
    benchmark?: {
      workload: string;
      attempts: number;
      timings_ms: number[];
      worst_time_ms: number;
      aggregation: string;
      time_limit_ms: number;
      within_limit: boolean;
      expected_complexity: string;
      preferred_unit: string;
      basis: string;
    } | null;
  } | null;
};

const terminalStatuses = new Set(['completed', 'failed']);

function verdictLabel(submission: CloudSubmission) {
  if (submission.status === 'queued') return 'Queued';
  if (submission.status === 'running') return 'Grading';
  const labels: Record<string, string> = {
    accepted: 'Accepted',
    wrong_answer: 'Wrong answer',
    time_limit_exceeded: 'Time limit',
    runtime_error: 'Runtime error',
    system_error: 'System error',
  };
  return labels[submission.verdict] ?? submission.verdict;
}

function Verdict({ submission }: { submission: CloudSubmission }) {
  if (submission.status === 'queued' || submission.status === 'running') {
    return <span className="inline-flex items-center rounded-full border border-violet-500/30 bg-violet-500/10 px-2.5 py-1 text-xs font-semibold text-violet-200"><LoaderCircle className="mr-1.5 h-3.5 w-3.5 animate-spin" />{verdictLabel(submission)}</span>;
  }
  if (submission.verdict === 'accepted') {
    return <span className="inline-flex items-center rounded-full border border-emerald-500/30 bg-emerald-500/10 px-2.5 py-1 text-xs font-semibold text-emerald-300"><CheckCircle2 className="mr-1.5 h-3.5 w-3.5" />Accepted</span>;
  }
  return <span className="inline-flex items-center rounded-full border border-rose-500/30 bg-rose-500/10 px-2.5 py-1 text-xs font-semibold text-rose-300"><XCircle className="mr-1.5 h-3.5 w-3.5" />{verdictLabel(submission)}</span>;
}

function localDate(value: string) {
  return new Intl.DateTimeFormat(undefined, {
    month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit', second: '2-digit',
  }).format(new Date(value));
}

function gradedDate(submission: CloudSubmission) {
  if (submission.completed_at) return localDate(submission.completed_at);
  return terminalStatuses.has(submission.status) ? 'Time unavailable' : 'Not graded yet';
}

function formatGpuTime(milliseconds: number) {
  return milliseconds < 1
    ? `${(milliseconds * 1000).toFixed(3)} µs`
    : `${milliseconds.toFixed(3)} ms`;
}

function formatTimeLimit(milliseconds?: number | null) {
  if (milliseconds == null) return '—';
  return milliseconds < 1
    ? `${Number((milliseconds * 1000).toFixed(3))} µs`
    : `${Number(milliseconds.toFixed(3))} ms`;
}

function submissionHref(submission: CloudSubmission) {
  return submission.track === 'pytorch'
    ? `/pytorch/submissions?task=${encodeURIComponent(submission.task_id)}`
    : `/gpu/submissions?task=${encodeURIComponent(submission.task_id)}`;
}

function submissionTime(submission: CloudSubmission) {
  const value = submission.track === 'pytorch' ? submission.run_time_ms : submission.gpu_time_ms;
  return value == null ? '—' : formatGpuTime(value);
}

const runtimeLabels: Record<string, string> = {
  torch: 'PyTorch',
  cuda: 'CUDA C++',
  triton: 'Triton',
  pytorch: 'PyTorch',
  jax: 'JAX',
  mojo: 'Mojo',
  cute: 'CuTe DSL',
};

const gpuLanguageOptions = ['cuda', 'triton', 'pytorch', 'jax', 'mojo', 'cute'] as const;

export default function SubmissionList({
  taskId,
  trackFilter,
  refreshKey = 0,
  showFilters = false,
  onLoadSource,
  onAccepted,
  showOwners = false,
  requestAll = false,
}: {
  taskId?: string;
  trackFilter?: 'pytorch' | 'gpu';
  refreshKey?: number;
  showFilters?: boolean;
  onLoadSource?: (sourceCode: string, taskId: string, submissionId: string, runtimeId: string) => void;
  onAccepted?: (taskId: string) => void;
  showOwners?: boolean;
  requestAll?: boolean;
}) {
  const { user } = useAuth();
  const [submissions, setSubmissions] = useState<CloudSubmission[]>([]);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [detail, setDetail] = useState<SubmissionDetail | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const [query, setQuery] = useState('');
  const [verdictFilter, setVerdictFilter] = useState('all');
  const [track, setTrack] = useState<'all' | 'pytorch' | 'gpu'>(trackFilter ?? 'all');
  const [language, setLanguage] = useState('all');
  const [realtimeRefreshKey, setRealtimeRefreshKey] = useState(0);
  const [pagination, setPagination] = useState<PaginationState>({ page: 1, page_size: taskId ? 5 : showFilters ? 15 : 10, total: 0, page_count: 1 });
  const detailRef = useRef<HTMLDivElement | null>(null);
  const reportedAcceptedIds = useRef(new Set<string>());
  const pageSize = taskId ? 5 : showFilters ? 15 : 10;

  useEffect(() => {
    if (trackFilter) {
      setTrack(trackFilter);
      return;
    }
    const requested = new URLSearchParams(window.location.search).get('track');
    if (requested === 'pytorch' || requested === 'gpu') setTrack(requested);
  }, [trackFilter]);

  const loadSource = (submission: SubmissionDetail) => {
    if (onLoadSource) {
      onLoadSource(submission.source_code, submission.task_id, submission.id, submission.runtime_id);
      return;
    }
    const storageScope = user?.id ?? 'anonymous';
    if (submission.track === 'pytorch') {
      localStorage.setItem(`kernelforge:${storageScope}:pytorch:source:${submission.task_id}`, submission.source_code);
      localStorage.setItem('torchcode_last_task', submission.task_id);
      window.location.assign(`/pytorch/submissions?task=${encodeURIComponent(submission.task_id)}`);
      return;
    }
    localStorage.setItem(`kernelforge:${storageScope}:gpu:source:${submission.task_id}:${submission.runtime_id}`, submission.source_code);
    localStorage.setItem(`kernelforge:${storageScope}:gpu:last-runtime`, submission.runtime_id);
    localStorage.setItem(`kernelforge:${storageScope}:gpu:last-task`, submission.task_id);
    window.location.assign(`/gpu/submissions?task=${encodeURIComponent(submission.task_id)}`);
  };

  useEffect(() => {
    let cancelled = false;
    let timer: number | undefined;
    let retries = 0;
    const load = async () => {
      if (timer) window.clearTimeout(timer);
      timer = undefined;
      try {
        const parameters = new URLSearchParams({ page: String(pagination.page), page_size: String(pageSize) });
        if (taskId) parameters.set('task_id', taskId);
        if (query.trim()) parameters.set('q', query.trim());
        if (verdictFilter !== 'all') parameters.set('verdict', verdictFilter);
        if (track !== 'all') parameters.set('track', track);
        if (language !== 'all') parameters.set('runtime_id', language);
        if (user?.is_admin && requestAll) parameters.set('request_all', 'true');
        const response = await apiFetch(`/gpu/cloud/modal/submissions?${parameters}`);
        const payload = await response.json();
        if (!response.ok) throw new Error(payload.detail ?? 'Could not load submissions.');
        if (cancelled) return;
        const loaded = payload.submissions as CloudSubmission[];
        setSubmissions(loaded);
        if (onAccepted) {
          loaded.forEach(submission => {
            if (submission.verdict !== 'accepted' || reportedAcceptedIds.current.has(submission.id)) return;
            reportedAcceptedIds.current.add(submission.id);
            onAccepted(submission.task_id);
          });
        }
        setPagination(payload.pagination as PaginationState);
        setError('');
        setLoading(false);
        retries = 0;
        const hasActive = loaded.some(item => !terminalStatuses.has(item.status));
        if (hasActive && !document.hidden) timer = window.setTimeout(load, 15000);
      } catch (caught) {
        if (cancelled) return;
        setError(caught instanceof Error ? caught.message : 'Could not load submissions.');
        setLoading(false);
        retries += 1;
        if (retries <= 2 && !document.hidden) timer = window.setTimeout(load, 15000);
      }
    };
    const resumeWhenVisible = () => {
      if (document.hidden) {
        if (timer) window.clearTimeout(timer);
      } else {
        void load();
      }
    };
    document.addEventListener('visibilitychange', resumeWhenVisible);
    void load();
    return () => {
      cancelled = true;
      if (timer) window.clearTimeout(timer);
      document.removeEventListener('visibilitychange', resumeWhenVisible);
    };
  }, [language, onAccepted, pageSize, pagination.page, query, realtimeRefreshKey, refreshKey, requestAll, taskId, track, user?.is_admin, verdictFilter]);

  useEffect(() => {
    if (!isSupabaseConfigured || !user?.id) return;
    const channel = supabase
      .channel(`submission-updates:${requestAll ? 'all' : user.id}:${taskId ?? 'all'}`)
      .on(
        'postgres_changes',
        {
          event: '*',
          schema: 'public',
          table: 'submissions',
          ...(requestAll ? {} : { filter: `user_id=eq.${user.id}` }),
        },
        () => setRealtimeRefreshKey(value => value + 1),
      )
      .subscribe();
    return () => { void supabase.removeChannel(channel); };
  }, [requestAll, taskId, user?.id]);

  useEffect(() => {
    setPagination(current => ({ ...current, page: 1 }));
  }, [language, query, taskId, track, verdictFilter]);

  useEffect(() => {
    if (!selectedId) {
      setDetail(null);
      return;
    }
    let cancelled = false;
    apiFetch(`/gpu/cloud/modal/submissions/${encodeURIComponent(selectedId)}`)
      .then(async response => {
        const payload = await response.json();
        if (!response.ok) throw new Error(payload.detail ?? 'Could not load submission.');
        return payload as SubmissionDetail;
      })
      .then(payload => { if (!cancelled) setDetail(payload); })
      .catch(caught => { if (!cancelled) setError(caught instanceof Error ? caught.message : 'Could not load submission.'); });
    return () => { cancelled = true; };
  }, [selectedId]);

  useEffect(() => {
    if (!selectedId) return;
    const frame = window.requestAnimationFrame(() => {
      detailRef.current?.scrollIntoView({ behavior: 'smooth', block: 'start' });
    });
    return () => window.cancelAnimationFrame(frame);
  }, [selectedId]);

  return (
    <div className="space-y-5">
      {showFilters && (
        <div className="grid gap-3 rounded-xl border border-[#3d3d3d] bg-[#202020] p-4 md:grid-cols-2 xl:grid-cols-[minmax(18rem,1fr)_11rem_11rem_14rem]">
          <label className="flex flex-col gap-1.5"><span className="text-xs font-medium text-gray-400">Search</span><span className="relative"><Search className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-gray-500" /><input value={query} onChange={event => setQuery(event.target.value)} placeholder="Problem or submission ID…" className="h-11 w-full rounded-lg border border-[#494949] bg-[#151515] pl-9 pr-3 text-sm outline-none placeholder:text-gray-600 focus:border-cyan-500" /></span></label>
          <label className="flex flex-col gap-1.5"><span className="text-xs font-medium text-gray-400">Track</span><select value={track} onChange={event => { setTrack(event.target.value as 'all' | 'pytorch' | 'gpu'); setLanguage('all'); }} className="h-11 w-full rounded-lg border border-[#494949] bg-[#151515] px-3 text-sm outline-none focus:border-cyan-500"><option value="all">All tracks</option><option value="pytorch">PyTorch track</option><option value="gpu">GPU Kernel track</option></select></label>
          <label className="flex flex-col gap-1.5"><span className="text-xs font-medium text-gray-400">Language</span><select value={language} onChange={event => setLanguage(event.target.value)} className="h-11 w-full rounded-lg border border-[#494949] bg-[#151515] px-3 text-sm outline-none focus:border-cyan-500"><option value="all">All languages</option>{track !== 'gpu' && <option value="torch">PyTorch</option>}{track !== 'pytorch' && gpuLanguageOptions.map(runtimeId => <option key={runtimeId} value={runtimeId}>{runtimeLabels[runtimeId]}</option>)}</select></label>
          <label className="flex flex-col gap-1.5"><span className="text-xs font-medium text-gray-400">Verdict</span><select value={verdictFilter} onChange={event => setVerdictFilter(event.target.value)} className="h-11 w-full rounded-lg border border-[#494949] bg-[#151515] px-3 text-sm outline-none focus:border-cyan-500"><option value="all">All verdicts</option><option value="active">Queued / grading</option><option value="accepted">Accepted</option><option value="wrong_answer">Wrong answer</option><option value="time_limit_exceeded">Time limit exceeded</option><option value="runtime_error">Runtime error</option><option value="system_error">System error</option></select></label>
        </div>
      )}

      {taskId && (
        <div className="flex items-end justify-between gap-4 rounded-xl border border-[#3d3d3d] bg-[#202020] px-4 py-3">
          <div><p className="text-sm font-medium text-gray-200">Submission history</p><p className="mt-0.5 text-xs text-gray-500">Filter this problem by the language used.</p></div>
          <label className="w-44 shrink-0"><span className="sr-only">Language</span><select aria-label="Language" value={language} onChange={event => setLanguage(event.target.value)} className="h-10 w-full rounded-lg border border-[#494949] bg-[#151515] px-3 text-sm outline-none focus:border-cyan-500"><option value="all">All languages</option>{trackFilter === 'pytorch' ? <option value="torch">PyTorch</option> : gpuLanguageOptions.map(runtimeId => <option key={runtimeId} value={runtimeId}>{runtimeLabels[runtimeId]}</option>)}</select></label>
        </div>
      )}

      {error && <div className="rounded-lg border border-rose-800 bg-rose-950/30 p-4 text-sm text-rose-200"><AlertCircle className="mr-2 inline h-4 w-4" />{error}</div>}
      {loading ? (
        <div className="flex min-h-48 items-center justify-center text-gray-500"><LoaderCircle className="mr-2 h-5 w-5 animate-spin" />Loading submissions…</div>
      ) : submissions.length === 0 ? (
        <div className="flex min-h-56 flex-col items-center justify-center rounded-xl border border-dashed border-[#454545] bg-[#1c1c1c] p-8 text-center"><Cloud className="h-9 w-9 text-gray-600" /><h3 className="mt-3 font-semibold text-gray-300">No matching submissions</h3><p className="mt-2 max-w-md text-sm leading-6 text-gray-500">Run a PyTorch test suite or submit a GPU kernel. Its immutable source and result will appear here for your account.</p></div>
      ) : (
        <div className="overflow-hidden rounded-xl border border-[#3d3d3d] bg-[#202020] shadow-[0_18px_55px_rgba(0,0,0,0.12)]">
          {taskId ? (
            <div className="divide-y divide-[#343638]">
              {submissions.map(submission => (
                <article key={submission.id} className={`p-4 transition-colors ${selectedId === submission.id ? 'bg-cyan-500/[0.06]' : 'hover:bg-white/[0.025]'}`}>
                  <div className="flex items-start justify-between gap-3">
                    <div className="min-w-0">
                      <button type="button" onClick={() => setSelectedId(current => current === submission.id ? null : submission.id)} className="font-mono text-xs text-cyan-300 underline decoration-cyan-300/40 underline-offset-4 transition hover:text-cyan-200" aria-label={`View details for submission ${submission.id}`}>{submission.id}</button>
                      <p className="mt-1.5 text-xs text-gray-500">Submitted · {localDate(submission.submitted_at)}</p>
                      <p className="mt-1 text-xs text-gray-600">Graded · {gradedDate(submission)}</p>
                    </div>
                    <Verdict submission={submission} />
                  </div>
                  <dl className="mt-3 grid grid-cols-2 gap-2 border-t border-[#343638] pt-3 text-xs sm:grid-cols-3">
                    <div className="min-w-0"><dt className="text-gray-600">Tests</dt><dd className="mt-1 truncate font-mono text-gray-300">{submission.total == null ? '—' : `${submission.passed}/${submission.total}`}</dd></div>
                    <div className="min-w-0"><dt className="text-gray-600">Language</dt><dd className="mt-1 truncate text-gray-300">{runtimeLabels[submission.runtime_id] ?? submission.runtime_id}</dd></div>
                    <div className="min-w-0"><dt className="text-gray-600">{submission.track === 'pytorch' ? 'Checker time' : 'GPU time'}</dt><dd className="mt-1 truncate font-mono text-gray-300" title={submission.gpu_time_basis ?? undefined}>{submissionTime(submission)}{submission.track === 'gpu' && <span className="block text-[10px] text-gray-600">limit {formatTimeLimit(submission.time_limit_ms)}</span>}</dd></div>
                  </dl>
                </article>
              ))}
            </div>
          ) : (
          <>
          <div className="divide-y divide-[#343638] md:hidden">
            {submissions.map(submission => (
              <article key={submission.id} className={`p-4 ${selectedId === submission.id ? 'bg-cyan-500/[0.06]' : ''}`}>
                <div className="flex items-start justify-between gap-3">
                  <div className="min-w-0">
                    <button type="button" onClick={() => setSelectedId(current => current === submission.id ? null : submission.id)} className="font-mono text-xs text-cyan-300 underline decoration-cyan-300/40 underline-offset-4" aria-label={`View details for submission ${submission.id}`}>{submission.id}</button>
                    <Link href={submissionHref(submission)} className="mt-2 block truncate font-medium text-gray-100 hover:text-cyan-200">{submission.task_title}</Link>
                    <p className="mt-1 text-xs text-gray-500">{submission.difficulty} · {submission.topic} · {submission.track === 'pytorch' ? 'PyTorch track' : 'GPU Kernel track'}</p>
                    {showOwners && <p className="mt-1 text-xs font-medium text-amber-300">Owner · <Link href={`/profile?username=${encodeURIComponent(submission.owner_username ?? 'unknown')}`} className="underline decoration-amber-300/40 underline-offset-2 hover:text-amber-200">{submission.owner_username ?? 'unknown'}</Link></p>}
                  </div>
                  <Verdict submission={submission} />
                </div>
                <dl className="mt-4 grid grid-cols-2 gap-x-4 gap-y-3 border-t border-[#343638] pt-4 text-xs">
                  <div><dt className="text-gray-600">Submitted</dt><dd className="mt-1 text-gray-300">{localDate(submission.submitted_at)}</dd></div>
                  <div><dt className="text-gray-600">Graded</dt><dd className="mt-1 text-gray-300">{gradedDate(submission)}</dd></div>
                  <div><dt className="text-gray-600">Language</dt><dd className="mt-1 text-gray-300">{runtimeLabels[submission.runtime_id] ?? submission.runtime_id}</dd></div>
                  <div><dt className="text-gray-600">Tests</dt><dd className="mt-1 font-mono text-gray-300">{submission.total == null ? '—' : `${submission.passed}/${submission.total}`}</dd></div>
                  <div><dt className="text-gray-600">{submission.track === 'pytorch' ? 'Checker time' : 'GPU time'}</dt><dd className="mt-1 font-mono text-gray-300" title={submission.gpu_time_basis ?? undefined}>{submissionTime(submission)}{submission.track === 'gpu' && <span className="block text-[10px] text-gray-600">limit {formatTimeLimit(submission.time_limit_ms)}</span>}</dd></div>
                </dl>
              </article>
            ))}
          </div>
          <div className="hidden overflow-x-auto md:block">
            <table className={`w-full text-left text-sm ${showOwners ? 'min-w-[80rem]' : 'min-w-[72rem]'}`}>
              <thead className="border-b border-[#3d3d3d] bg-[#292929] text-xs uppercase tracking-wide text-gray-500"><tr><th className="px-4 py-3">ID</th><th className="px-4 py-3">Verdict</th>{showOwners && <th className="px-4 py-3">User</th>}<th className="px-4 py-3">Problem</th><th className="px-4 py-3">Track</th><th className="px-4 py-3">Submitted</th><th className="px-4 py-3">Graded</th><th className="px-4 py-3">Language</th><th className="px-4 py-3">Tests</th><th className="px-4 py-3">Time</th></tr></thead>
              <tbody className="divide-y divide-[#343434]">
                {submissions.map(submission => (
                  <tr key={submission.id} className={selectedId === submission.id ? 'bg-cyan-500/5' : 'hover:bg-white/[0.025]'}>
                    <td className="px-4 py-3 font-mono text-xs">
                      <button
                        type="button"
                        onClick={() => setSelectedId(current => current === submission.id ? null : submission.id)}
                        className="text-cyan-300 underline decoration-cyan-300/50 underline-offset-2 transition hover:text-cyan-200"
                        aria-label={`View details for submission ${submission.id}`}
                        title="Click to view details"
                      >
                        {submission.id}
                      </button>
                    </td>
                    <td className="px-4 py-3"><Verdict submission={submission} /></td>
                    {showOwners && <td className="px-4 py-3 font-medium text-amber-200"><Link href={`/profile?username=${encodeURIComponent(submission.owner_username ?? 'unknown')}`} className="underline decoration-amber-300/30 underline-offset-2 hover:text-amber-100">{submission.owner_username ?? 'unknown'}</Link></td>}
                    <td className="px-4 py-3"><Link href={submissionHref(submission)} className="font-medium text-gray-100 hover:text-cyan-300">{submission.task_title}</Link><div className="mt-0.5 text-xs text-gray-600">{submission.difficulty} · {submission.topic}</div></td>
                    <td className="px-4 py-3 text-xs text-gray-300">{submission.track === 'pytorch' ? 'PyTorch' : 'GPU Kernel'}</td>
                    <td className="whitespace-nowrap px-4 py-3 text-xs text-gray-400">{localDate(submission.submitted_at)}</td>
                    <td className="whitespace-nowrap px-4 py-3 text-xs text-gray-400">{gradedDate(submission)}</td>
                    <td className="px-4 py-3 text-gray-300">{runtimeLabels[submission.runtime_id] ?? submission.runtime_id}<div className="mt-0.5 text-xs text-gray-600">Modal{submission.runtime_id === 'cuda' ? ` · ${submission.sanitizer_mode}` : ''}</div></td>
                    <td className="px-4 py-3 font-mono text-xs text-gray-300">{submission.total == null ? '—' : `${submission.passed}/${submission.total}`}</td>
                    <td className="px-4 py-3 font-mono text-xs text-gray-300" title={submission.gpu_time_basis ?? undefined}>{submissionTime(submission)}{submission.track === 'gpu' && <div className="mt-0.5 text-[10px] text-gray-600">limit {formatTimeLimit(submission.time_limit_ms)}</div>}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          </>
          )}
          <Pagination pagination={pagination} onPage={page => setPagination(current => ({ ...current, page }))} />
        </div>
      )}

      {selectedId && (
        <div ref={detailRef} className="scroll-mt-20"><SubmissionDetails submission={detail} onClose={() => setSelectedId(null)} onLoadSource={loadSource} /></div>
      )}
    </div>
  );
}

function Pagination({ pagination, onPage }: { pagination: PaginationState; onPage: (page: number) => void }) {
  if (pagination.page_count <= 1) return null;
  const candidates = new Set([1, pagination.page_count]);
  for (let page = Math.max(1, pagination.page - 2); page <= Math.min(pagination.page_count, pagination.page + 2); page += 1) candidates.add(page);
  const pages = Array.from(candidates).sort((left, right) => left - right);
  const controls: React.ReactNode[] = [];
  pages.forEach((page, index) => {
    if (index > 0 && page - pages[index - 1] > 1) controls.push(<span key={`gap-${page}`} className="px-1 text-gray-600">…</span>);
    controls.push(
      <button key={page} type="button" onClick={() => onPage(page)} aria-current={page === pagination.page ? 'page' : undefined} className={`min-w-9 rounded-md px-3 py-2 text-sm ${page === pagination.page ? 'bg-cyan-500 font-semibold text-[#071315]' : 'border border-[#454545] bg-[#252525] text-gray-300 hover:bg-[#303030]'}`}>{page}</button>,
    );
  });
  const first = (pagination.page - 1) * pagination.page_size + 1;
  const last = Math.min(pagination.total, pagination.page * pagination.page_size);
  return (
    <div className="flex flex-wrap items-center justify-between gap-3 border-t border-[#3d3d3d] px-4 py-3">
      <span className="text-xs text-gray-500">Showing {first}–{last} of {pagination.total}</span>
      <nav className="flex items-center gap-1.5" aria-label="Submission pages">
        <button type="button" disabled={pagination.page === 1} onClick={() => onPage(pagination.page - 1)} className="rounded-md border border-[#454545] bg-[#252525] p-2 text-gray-300 hover:bg-[#303030] disabled:cursor-not-allowed disabled:opacity-35" aria-label="Previous page"><ChevronLeft className="h-4 w-4" /></button>
        {controls}
        <button type="button" disabled={pagination.page === pagination.page_count} onClick={() => onPage(pagination.page + 1)} className="rounded-md border border-[#454545] bg-[#252525] p-2 text-gray-300 hover:bg-[#303030] disabled:cursor-not-allowed disabled:opacity-35" aria-label="Next page"><ChevronRight className="h-4 w-4" /></button>
      </nav>
    </div>
  );
}

function SubmissionDetails({ submission, onClose, onLoadSource }: { submission: SubmissionDetail | null; onClose: () => void; onLoadSource: (submission: SubmissionDetail) => void }) {
  const [loadedId, setLoadedId] = useState<string | null>(null);
  if (!submission) return <div className="flex min-h-48 items-center justify-center rounded-xl border border-[#3d3d3d] bg-[#202020] text-gray-500"><LoaderCircle className="mr-2 h-5 w-5 animate-spin" />Loading details…</div>;
  const result = submission.result;
  return (
    <section className="overflow-hidden rounded-xl border border-cyan-500/25 bg-[#1d1d1d]">
      <header className="flex items-start justify-between gap-4 border-b border-[#3b3b3b] bg-[#242424] p-4">
        <div><div className="flex flex-wrap items-center gap-3"><h3 className="font-semibold">Submission {submission.id}</h3><Verdict submission={submission} /></div><p className="mt-1 text-xs text-gray-500">{submission.modal_job_id ? `Modal call ${submission.modal_job_id}` : submission.track === 'pytorch' ? 'PyTorch checker' : 'Cloud grader'} · submitted {localDate(submission.submitted_at)} · graded {gradedDate(submission)}</p></div>
        <button type="button" onClick={onClose} aria-label="Close submission details" className="rounded-md p-2 text-gray-500 hover:bg-white/5 hover:text-white"><XCircle className="h-4 w-4" /></button>
      </header>
      <div className="grid gap-5 p-4 xl:grid-cols-2">
        <div>
          <div className="mb-2 flex flex-wrap items-center justify-between gap-2"><h4 className="text-sm font-semibold text-gray-300">Submitted source</h4><div className="flex flex-wrap items-center gap-2"><button type="button" onClick={() => { onLoadSource(submission); setLoadedId(submission.id); }} className="inline-flex items-center rounded-md border border-cyan-500/30 bg-cyan-500/10 px-2.5 py-1.5 text-xs font-medium text-cyan-200 hover:bg-cyan-500/20"><Code2 className="mr-1.5 h-3.5 w-3.5" />{loadedId === submission.id ? 'Loaded into editor' : 'Load into editor'}</button><Link href={submissionHref(submission)} className="inline-flex items-center text-xs text-cyan-300 hover:text-cyan-200">Open problem<ExternalLink className="ml-1 h-3 w-3" /></Link></div></div>
          <pre className="max-h-[28rem] overflow-auto rounded-lg border border-[#363636] bg-[#111] p-4 text-xs leading-5 text-gray-300"><code>{submission.source_code}</code></pre>
        </div>
        <div className="space-y-4">
          <div className="grid grid-cols-2 gap-3"><InfoCard label="Status" value={verdictLabel(submission)} /><InfoCard label="Tests" value={submission.total == null ? 'Pending' : `${submission.passed}/${submission.total}`} /><InfoCard label={submission.track === 'pytorch' ? 'Checker' : 'GPU'} value={submission.device ?? (submission.track === 'pytorch' ? 'Modal CPU' : 'Pending')} />{submission.runtime_id === 'cuda' ? <><InfoCard label="Worst GPU time" value={submission.gpu_time_ms == null ? 'Pending' : formatGpuTime(submission.gpu_time_ms)} /><InfoCard label="Time limit" value={formatTimeLimit(submission.time_limit_ms)} /></> : submission.track === 'pytorch' ? <InfoCard label="Checker time" value={submissionTime(submission)} /> : <InfoCard label="Grading mode" value="Correctness only" />}</div>
          {result?.benchmark && <div className={`rounded-lg border p-4 text-sm ${result.benchmark.within_limit ? 'border-cyan-500/20 bg-cyan-500/5 text-cyan-100' : 'border-rose-500/25 bg-rose-500/5 text-rose-100'}`}><p className="font-semibold">Benchmark · {result.benchmark.workload}</p><p className="mt-1 text-xs leading-5 text-gray-400">Expected work {result.benchmark.expected_complexity}. Reported value is the slowest of {result.benchmark.attempts} warmed-up attempts against a {formatTimeLimit(result.benchmark.time_limit_ms)} limit. Attempt times: {result.benchmark.timings_ms.map(formatGpuTime).join(', ')}.</p></div>}
          {result?.tests?.length ? <details className="group overflow-hidden rounded-lg border border-[#3d3d3d] bg-[#202020]">
            <summary className="flex cursor-pointer list-none items-center justify-between gap-3 px-4 py-3 text-sm font-semibold text-gray-200"><span>All {result.tests.length} case timings</span><span className="text-xs font-normal text-gray-500 group-open:hidden">Expand</span><span className="hidden text-xs font-normal text-gray-500 group-open:inline">Collapse</span></summary>
            <div className="max-h-80 overflow-auto border-t border-[#3d3d3d]">
              <table className="w-full text-left text-xs"><thead className="sticky top-0 bg-[#292929] text-gray-500"><tr><th className="px-3 py-2">Case</th><th className="px-3 py-2">Category</th><th className="px-3 py-2">Result</th><th className="px-3 py-2 text-right">{submission.runtime_id === 'cuda' ? 'GPU time' : 'Case time'}</th></tr></thead><tbody className="divide-y divide-[#343434]">{result.tests.map((test, index) => <tr key={`${test.name}-${index}`}><td className="px-3 py-2 text-gray-300">{test.name}</td><td className="px-3 py-2 text-gray-500">{test.category || 'Correctness'}</td><td className={`px-3 py-2 ${test.passed ? 'text-emerald-300' : 'text-rose-300'}`}>{test.passed ? 'Passed' : test.error_msg || 'Failed'}</td><td className="px-3 py-2 text-right font-mono text-gray-300">{formatGpuTime(test.time_ms)}</td></tr>)}</tbody></table>
            </div>
          </details> : null}
          {!terminalStatuses.has(submission.status) && <div className="rounded-lg border border-violet-500/25 bg-violet-500/5 p-4 text-sm text-violet-100"><Clock3 className="mr-2 inline h-4 w-4" />{submission.status === 'queued' ? 'This call is waiting in Modal’s queue; no GPU container has started, so it is not accumulating GPU runtime.' : 'This job is grading on Modal independently.'} You can edit and submit another draft now.</div>}
          {(submission.error || result?.error) && <div className="rounded-lg border border-rose-500/25 bg-rose-500/5 p-4 text-sm text-rose-200"><p className="font-semibold">{submission.error || result?.error}</p>{(result?.compiler_output || result?.stderr) && <pre className="mt-3 max-h-56 overflow-auto whitespace-pre-wrap rounded bg-black/20 p-3 text-xs">{result.compiler_output || result.stderr}</pre>}</div>}
          {result?.cloud?.sanitizers?.length ? <div className="rounded-lg border border-[#3d3d3d] bg-[#202020] p-4"><h4 className="text-sm font-semibold">Compute Sanitizer</h4><div className="mt-3 space-y-2">{result.cloud.sanitizers.map(report => <div key={report.tool} className="flex items-center justify-between rounded-md bg-[#171717] px-3 py-2 text-sm"><span>{report.tool}</span><span className={report.passed ? 'text-emerald-300' : 'text-rose-300'}>{report.passed ? 'Passed' : 'Failed'} · {report.time_ms.toFixed(0)} ms</span></div>)}</div></div> : null}
        </div>
      </div>
    </section>
  );
}

function InfoCard({ label, value }: { label: string; value: string }) {
  return <div className="rounded-lg border border-[#3d3d3d] bg-[#202020] p-3"><div className="text-[11px] uppercase tracking-wide text-gray-600">{label}</div><div className="mt-1 truncate text-sm font-medium text-gray-200" title={value}>{value}</div></div>;
}
