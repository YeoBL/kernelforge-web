"use client";

import Editor, { OnMount } from '@monaco-editor/react';
import type { editor } from 'monaco-editor';
import { Allotment } from 'allotment';
import 'allotment/dist/style.css';
import Link from 'next/link';
import { useCallback, useEffect, useRef, useState } from 'react';
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import { AlertCircle, Check, ChevronDown, Cloud, Code2, Info, Laptop, ListChecks, Lock, RotateCcw, X } from 'lucide-react';
import ShutdownButton from '../ShutdownButton';
import SubmissionList from './submissions/SubmissionList';
import { apiFetch } from '../../lib/api';
import { loadProgress, rowsByTask, saveProgress, type ProgressRow } from '../../lib/progress';
import { GPU_RUNTIMES, GPU_TASKS, loadGpuTask, preloadGpuTask } from '../../lib/curriculum';
import { useAuth } from '../AuthProvider';
import { CompactPaneToggle, WorkspaceHeader, WorkspaceTabs, type SharedWorkspaceTab } from '../WorkspaceChrome';
import { pushWorkspacePath, replaceWorkspacePath, workspaceTabFromLocation } from '../../lib/workspaceRoutes';
import ProblemMarkdown from '../ProblemMarkdown';

type Task = {
  id: string;
  title: string;
  difficulty: string;
  category: string;
  test_count: number;
  hint_count: number;
};

type WorkedExample = {
  title: string;
  input: string;
  output: string;
  explanation: string;
  input_markdown?: string;
  output_markdown?: string;
};

type TaskDetails = Task & {
  description: string;
  initial_code: string;
  solution: string;
  hints: string[];
  examples: WorkedExample[];
  variant: {
    runtime_id: string;
    status: string;
    editor_language: string;
    initial_code: string;
    solution: string;
    solution_status: string;
    disclosure: string;
    limitations: string[];
  };
};

type RuntimeCapability = {
  id: string;
  display_name: string;
  editor_language: string;
  availability: string;
  execution_mode: string;
  status_label: string;
  performance_valid: boolean;
  features: string[];
  limitations: string[];
  disclosure: string;
  cloud_available?: boolean;
  cloud_status_label?: string;
};

type ModalStatus = {
  installed: boolean;
  authenticated: boolean;
  ready_to_submit: boolean;
  setup_step: string;
};

const difficultyStyle: Record<string, string> = {
  Easy: 'bg-emerald-500/10 text-emerald-300 border-emerald-500/30',
  Medium: 'bg-amber-500/10 text-amber-300 border-amber-500/30',
  Hard: 'bg-rose-500/10 text-rose-300 border-rose-500/30',
};

const STATIC_TASKS = GPU_TASKS as Task[];
const STATIC_RUNTIMES = (GPU_RUNTIMES as RuntimeCapability[]).filter(runtime => runtime.cloud_available);

export default function GpuWorkspace() {
  const { session, user, refreshUser } = useAuth();
  const storageScope = user?.id ?? session?.user.id ?? 'anonymous';
  const tasks = STATIC_TASKS;
  const [selectedTaskId, setSelectedTaskId] = useState<string | null>(null);
  const [taskDetails, setTaskDetails] = useState<TaskDetails | null>(null);
  const [code, setCode] = useState('');
  const [activeTab, setActiveTab] = useState<SharedWorkspaceTab>('problem');
  const [isCloudQueueing, setIsCloudQueueing] = useState(false);
  const [submissionError, setSubmissionError] = useState('');
  const [submissionRefreshKey, setSubmissionRefreshKey] = useState(0);
  const [modalStatus, setModalStatus] = useState<ModalStatus | null>(null);
  const [isDropdownOpen, setIsDropdownOpen] = useState(false);
  const [isRuntimeOpen, setIsRuntimeOpen] = useState(false);
  const [runtimes] = useState<RuntimeCapability[]>(STATIC_RUNTIMES);
  const [selectedRuntime, setSelectedRuntime] = useState('cuda');
  const [isCompact, setIsCompact] = useState(false);
  const [compactPane, setCompactPane] = useState<'lesson' | 'code'>('lesson');
  const [taskQuery, setTaskQuery] = useState('');
  const [solvedTasks, setSolvedTasks] = useState<Record<string, boolean>>({});
  const [accountProgress, setAccountProgress] = useState<Record<string, ProgressRow>>({});
  const [draftReady, setDraftReady] = useState(false);
  const editorRef = useRef<editor.IStandaloneCodeEditor | null>(null);
  const lastActivityPingRef = useRef(0);

  const changeTab = useCallback((tab: SharedWorkspaceTab) => {
    setActiveTab(tab);
    pushWorkspacePath('gpu', tab);
  }, []);

  const reportActivity = useCallback(() => {
    const now = Date.now();
    if (now - lastActivityPingRef.current < 60_000) return;
    lastActivityPingRef.current = now;
    void apiFetch('/activity', { method: 'POST', keepalive: true }).catch(() => undefined);
  }, []);

  const markSolvedFromSubmission = useCallback((taskId: string) => {
    setSolvedTasks(previous => {
      if (previous[taskId]) return previous;
      const updated = { ...previous, [taskId]: true };
      localStorage.setItem(`kernelforge:${storageScope}:gpu:solved`, JSON.stringify(updated));
      return updated;
    });
  }, [storageScope]);

  useEffect(() => {
    const requested = workspaceTabFromLocation('gpu');
    const saved = localStorage.getItem(`kernelforge:${storageScope}:gpu:last-tab`);
    const next = requested ?? saved;
    const resolved = next === 'problem' || next === 'submissions' || next === 'solution' ? next : 'problem';
    setActiveTab(resolved);
    replaceWorkspacePath('gpu', resolved);

    const handleHistoryNavigation = () => {
      const historyTab = workspaceTabFromLocation('gpu');
      if (historyTab) setActiveTab(historyTab);
    };
    window.addEventListener('popstate', handleHistoryNavigation);
    return () => window.removeEventListener('popstate', handleHistoryNavigation);
  }, [storageScope]);

  useEffect(() => {
    if (activeTab === 'problem' || activeTab === 'submissions' || activeTab === 'solution') {
      localStorage.setItem(`kernelforge:${storageScope}:gpu:last-tab`, activeTab);
    }
  }, [activeTab, storageScope]);

  useEffect(() => {
    reportActivity();
    const events = ['pointerdown', 'keydown', 'scroll'];
    events.forEach(event => window.addEventListener(event, reportActivity, { passive: true }));
    return () => events.forEach(event => window.removeEventListener(event, reportActivity));
  }, [reportActivity]);

  useEffect(() => {
    const media = window.matchMedia('(max-width: 1023px)');
    const update = () => setIsCompact(media.matches);
    update();
    media.addEventListener('change', update);
    return () => media.removeEventListener('change', update);
  }, []);

  useEffect(() => {
    const closeOnEscape = (event: KeyboardEvent) => {
      if (event.key !== 'Escape') return;
      setIsDropdownOpen(false);
      setIsRuntimeOpen(false);
    };
    window.addEventListener('keydown', closeOnEscape);
    return () => window.removeEventListener('keydown', closeOnEscape);
  }, []);

  useEffect(() => {
    try {
      const saved = localStorage.getItem(`kernelforge:${storageScope}:gpu:solved`);
      if (saved) setSolvedTasks(JSON.parse(saved));
      const savedRuntime = localStorage.getItem(`kernelforge:${storageScope}:gpu:last-runtime`);
      setSelectedRuntime(STATIC_RUNTIMES.some(runtime => runtime.id === savedRuntime) ? savedRuntime! : 'cuda');
    } catch {
      // Ignore invalid local progress and start fresh.
    }

    apiFetch('/gpu/cloud/modal/status')
      .then(response => response.json())
      .then((status: ModalStatus) => setModalStatus(status))
      .catch(() => setModalStatus(null));

    const requested = new URLSearchParams(window.location.search).get('task');
    const previous = localStorage.getItem(`kernelforge:${storageScope}:gpu:last-task`);
    setSelectedTaskId(tasks.find(task => task.id === requested)?.id
      ?? tasks.find(task => task.id === previous)?.id
      ?? tasks[0]?.id
      ?? null);

    loadProgress().then(rows => {
      const progress = rowsByTask(rows, 'gpu');
      setAccountProgress(progress);
      setSolvedTasks(previous => ({
        ...previous,
        ...Object.fromEntries(Object.values(progress).filter(row => row.status === 'solved').map(row => [row.task_id, true])),
      }));
    }).catch(() => undefined);
  }, [storageScope, tasks]);

  useEffect(() => {
    if (!selectedTaskId) return;
    setDraftReady(false);
    localStorage.setItem(`kernelforge:${storageScope}:gpu:last-task`, selectedTaskId);
    localStorage.setItem(`kernelforge:${storageScope}:gpu:last-runtime`, selectedRuntime);
    let cancelled = false;
    loadGpuTask<TaskDetails>(selectedTaskId, selectedRuntime)
      .then((loaded: TaskDetails) => {
        if (cancelled) return;
        setTaskDetails(loaded);
        const scopedKey = `kernelforge:${storageScope}:gpu:source:${selectedTaskId}:${selectedRuntime}`;
        const savedProgress = accountProgress[selectedTaskId];
        const serverDraft = savedProgress?.runtime_id === selectedRuntime ? savedProgress.draft_code : null;
        setCode(serverDraft ?? localStorage.getItem(scopedKey) ?? loaded.initial_code);
        setDraftReady(true);
        const taskIndex = tasks.findIndex(task => task.id === selectedTaskId);
        const adjacent = [tasks[taskIndex - 1], tasks[taskIndex + 1]].filter((task): task is Task => Boolean(task));
        adjacent.forEach(task => preloadGpuTask(task.id, selectedRuntime));
      })
      .catch(error => console.error(error));
    return () => { cancelled = true; };
  }, [accountProgress, selectedRuntime, selectedTaskId, storageScope, tasks]);

  useEffect(() => {
    if (!draftReady || !selectedTaskId) return;
    const timer = window.setTimeout(() => {
      void saveProgress('gpu', selectedTaskId, code, solvedTasks[selectedTaskId] ? 'solved' : 'in_progress', selectedRuntime).catch(() => undefined);
    }, 800);
    return () => window.clearTimeout(timer);
  }, [code, draftReady, selectedRuntime, selectedTaskId, solvedTasks]);

  const verifyOnCloud = async () => {
    if (!selectedTaskId || !currentRuntime?.cloud_available) return;
    setIsCloudQueueing(true);
    setSubmissionError('');
    setCompactPane('lesson');
    reportActivity();
    try {
      const idempotencyKey = crypto.randomUUID();
      let response: Response | null = null;
      let networkError: unknown = null;
      for (let attempt = 0; attempt < 2; attempt += 1) {
        try {
          response = await apiFetch(`/gpu/cloud/modal/submissions/${selectedTaskId}`, {
            method: 'POST',
            body: JSON.stringify({
              code,
              sanitizer_mode: 'basic',
              runtime_id: selectedRuntime,
              idempotency_key: idempotencyKey,
            }),
          });
          if (response.ok || response.status < 500) break;
        } catch (error) {
          networkError = error;
        }
        if (attempt === 0) await new Promise(resolve => window.setTimeout(resolve, 750));
      }
      if (!response) throw networkError instanceof Error ? networkError : new Error('Could not reach the cloud queue.');
      const payload = await response.json();
      if (!response.ok) throw new Error(payload.detail ?? 'Could not start NVIDIA verification.');
      setSubmissionRefreshKey(previous => previous + 1);
      changeTab('submissions');
      void refreshUser();
    } catch (error) {
      setSubmissionError(error instanceof Error ? error.message : 'Could not start NVIDIA verification.');
      changeTab('submissions');
    } finally {
      setIsCloudQueueing(false);
    }
  };

  const resetCode = () => {
    if (!selectedTaskId || !taskDetails) return;
    localStorage.removeItem(`kernelforge:${storageScope}:gpu:source:${selectedTaskId}:${selectedRuntime}`);
    void saveProgress('gpu', selectedTaskId, null, solvedTasks[selectedTaskId] ? 'solved' : 'in_progress', selectedRuntime).catch(() => undefined);
    setCode(taskDetails.initial_code);
  };

  const loadSubmissionSource = useCallback((sourceCode: string, taskId: string, _submissionId: string, runtimeId = 'cuda') => {
    localStorage.setItem(`kernelforge:${storageScope}:gpu:source:${taskId}:${runtimeId}`, sourceCode);
    localStorage.setItem(`kernelforge:${storageScope}:gpu:last-runtime`, runtimeId);
    localStorage.setItem(`kernelforge:${storageScope}:gpu:last-task`, taskId);
    setSelectedRuntime(runtimeId);
    setSelectedTaskId(taskId);
    setCode(sourceCode);
    setCompactPane('code');
    window.requestAnimationFrame(() => editorRef.current?.focus());
  }, [storageScope]);

  const handleEditorMount: OnMount = instance => {
    editorRef.current = instance;
  };

  const currentRuntime = runtimes.find(runtime => runtime.id === selectedRuntime);

  return (
    <main className="flex h-dvh min-w-0 flex-col overflow-hidden bg-[#1e1e1e] font-sans text-white [font-family:var(--font-geist-sans)]">
      <WorkspaceHeader
        track="gpu"
        activeTab={activeTab}
        selector={(
          <div className="relative order-2 w-full min-w-0 lg:order-none lg:w-auto">
            <button
              type="button"
              onClick={() => setIsDropdownOpen(open => !open)}
              className="flex h-9 w-full items-center justify-between rounded-md border border-[#424242] bg-[#303030] px-3 text-sm font-medium tracking-[-0.01em] transition-colors hover:bg-[#383838] focus:ring-2 focus:ring-cyan-500/30 lg:w-[18rem] xl:w-[20rem] 2xl:w-[22rem]"
              aria-haspopup="menu"
              aria-expanded={isDropdownOpen}
              aria-controls="gpu-challenge-menu"
            >
              <span className="min-w-0 flex-1 truncate pr-4 text-left">{tasks.find(task => task.id === selectedTaskId)?.title ?? 'Select a problem…'}</span>
              <ChevronDown className={`h-4 w-4 shrink-0 text-gray-400 transition-transform ${isDropdownOpen ? 'rotate-180' : ''}`} />
            </button>
            {isDropdownOpen && (
              <>
                <div className="fixed inset-0 z-40" onClick={() => setIsDropdownOpen(false)} />
                <div id="gpu-challenge-menu" role="menu" aria-label="GPU problems" className="fixed inset-x-3 top-[7.4rem] z-50 max-h-[70vh] overflow-y-auto rounded-lg border border-[#444] bg-[#252525] py-2 shadow-2xl lg:absolute lg:inset-x-auto lg:left-0 lg:top-full lg:mt-2 lg:w-[30rem]">
                  <div className="sticky top-0 z-10 border-b border-[#3d3d3d] bg-[#252525] p-3">
                    <input
                      autoFocus
                      value={taskQuery}
                      onChange={event => setTaskQuery(event.target.value)}
                      placeholder={`Search ${tasks.length} problems…`}
                      aria-label="Search GPU problems"
                      className="w-full rounded-md border border-[#454545] bg-[#191919] px-3 py-2 text-sm text-white outline-none placeholder:text-gray-600 focus:border-cyan-500"
                    />
                  </div>
                  {['Easy', 'Medium', 'Hard'].map(difficulty => {
                    const query = taskQuery.trim().toLowerCase();
                    const matchingTasks = tasks.filter(task => task.difficulty === difficulty
                      && (!query || `${task.title} ${task.category}`.toLowerCase().includes(query)));
                    if (!matchingTasks.length) return null;
                    return (
                    <div key={difficulty}>
                      <div className="sticky top-[61px] bg-[#202020] px-4 py-2 text-xs font-bold uppercase tracking-wider text-gray-500">{difficulty} · {matchingTasks.length}</div>
                      {matchingTasks.map(task => (
                        <button
                          key={task.id}
                          role="menuitem"
                          onPointerEnter={() => preloadGpuTask(task.id, selectedRuntime)}
                          onFocus={() => preloadGpuTask(task.id, selectedRuntime)}
                          onClick={() => { setSelectedTaskId(task.id); setIsDropdownOpen(false); }}
                          className={`flex w-full items-center gap-3 px-4 py-2.5 text-left text-sm hover:bg-[#343434] ${selectedTaskId === task.id ? 'bg-cyan-500/10 text-cyan-300' : 'text-gray-200'}`}
                        >
                          {solvedTasks[task.id] ? <Check className="h-4 w-4 shrink-0 text-emerald-400" /> : <span className="h-4 w-4 shrink-0 rounded-full border border-gray-600" />}
                          <span className="min-w-0 flex-1 truncate">{task.title}</span>
                          <span className="text-xs text-gray-400">{task.category}</span>
                        </button>
                      ))}
                    </div>
                  );})}
                </div>
              </>
            )}
          </div>
        )}
        actions={(
          <>
          <ShutdownButton compact={isCompact} />
          <button type="button" onClick={resetCode} className="flex h-9 items-center rounded-md border border-[#444] bg-[#303030] p-2 text-sm font-medium text-gray-200 transition-colors hover:bg-[#3a3a3a] lg:px-3" title="Reset code" aria-label="Reset code"><RotateCcw className="h-4 w-4 lg:mr-2" /><span className="hidden lg:inline">Reset</span></button>
          <button
            type="button"
            onClick={verifyOnCloud}
            disabled={isCloudQueueing || !currentRuntime?.cloud_available}
            title={!currentRuntime?.cloud_available ? `${currentRuntime?.display_name ?? 'This dialect'} does not have a native cloud checker` : currentRuntime.cloud_status_label ?? modalStatus?.setup_step ?? 'Queue all 30 cases on an NVIDIA GPU'}
            className="flex h-9 items-center rounded-md bg-cyan-600 px-3 text-sm font-semibold tracking-[-0.01em] shadow-sm shadow-cyan-950/40 transition-colors hover:bg-cyan-500 disabled:cursor-not-allowed disabled:opacity-50 lg:px-5"
          >
            <Cloud className="mr-2 h-4 w-4" /><span>{isCloudQueueing ? 'Submitting…' : 'Submit'}</span>
          </button>
          </>
        )}
      />

      {isCompact && (
        <CompactPaneToggle track="gpu" pane={compactPane} onChange={setCompactPane} />
      )}

      <div className="min-h-0 min-w-0 flex-1 overflow-hidden">
        <Allotment key={isCompact ? 'gpu-compact' : 'gpu-wide'} vertical={isCompact} defaultSizes={[100, 100]} minSize={isCompact ? 0 : 320} onChange={() => editorRef.current?.layout()}>
          <Allotment.Pane visible={!isCompact || compactPane === 'lesson'} minSize={isCompact ? 0 : 320}>
          <section className="flex h-full min-h-0 min-w-0 flex-col overflow-hidden border-r border-[#404040] bg-[#1e1e1e]">
            <WorkspaceTabs track="gpu" activeTab={activeTab} onChange={changeTab} />

            <div id="gpu-workspace-panel" aria-labelledby={`gpu-tab-${activeTab}`} className="min-h-0 min-w-0 flex-1 overflow-y-auto overflow-x-hidden p-4 lg:p-6" role="tabpanel">
              {activeTab === 'problem' && (
                taskDetails ? (
                  <div className="markdown-body">
                    <div className="mb-5 flex flex-wrap items-center gap-3">
                      <h1 className="!m-0 text-2xl font-semibold">{taskDetails.title}</h1>
                      <span className={`rounded border px-2 py-1 text-xs ${difficultyStyle[taskDetails.difficulty]}`}>{taskDetails.difficulty}</span>
                      <span className="rounded border border-cyan-500/20 bg-cyan-500/10 px-2 py-1 text-xs text-cyan-300">{taskDetails.category}</span>
                      {selectedTaskId && solvedTasks[selectedTaskId] && <div className="flex items-center text-sm font-medium text-emerald-400"><Check className="mr-1 h-4 w-4" strokeWidth={3} />Solved</div>}
                    </div>
                    <section className="mb-6 rounded-xl border border-cyan-500/25 bg-cyan-500/5 p-4">
                      <div className="flex items-start gap-3">
                        <Laptop className="mt-0.5 h-5 w-5 shrink-0 text-cyan-300" />
                        <div>
                          <h2 className="!m-0 text-base">Write in {currentRuntime?.display_name ?? 'your chosen dialect'}</h2>
                          <p className="!mb-0 mt-1 text-sm text-gray-300">Every submission is compiled by the selected real toolchain and graded asynchronously on an NVIDIA GPU across all 30 targeted cases. CUDA submissions also receive native CUDA-event performance timing.</p>
                          <button type="button" onClick={() => setIsRuntimeOpen(true)} className="mt-3 inline-flex items-center text-sm font-semibold text-cyan-300 hover:text-cyan-200"><Info className="mr-1.5 h-4 w-4" />Choose a language and inspect its cloud runner</button>
                        </div>
                      </div>
                    </section>
                    <ProblemMarkdown className="markdown-rendered">{taskDetails.description}</ProblemMarkdown>
                    <section className="mt-8 border-t border-[#3d3d3d] pt-6">
                      <h2 className="!mt-0">Examples</h2>
                      <div className="space-y-4">
                        {taskDetails.examples.map((example, index) => (
                          <article key={`${taskDetails.id}-example-${index}`} className="overflow-hidden rounded-lg border border-[#404040] bg-[#212121]">
                            <div className="border-b border-[#3c3c3c] bg-[#292929] px-4 py-3"><span className="text-xs font-semibold uppercase tracking-wide text-cyan-400">Example {index + 1}</span><h3 className="!m-0 mt-1">{example.title}</h3></div>
                            <div className="grid gap-px bg-[#404040] xl:grid-cols-2">
                              <div className="min-w-0 bg-[#191919] p-4"><span className="text-xs uppercase text-gray-500">Input</span>{example.input_markdown ? <ProblemMarkdown className="example-math mt-3 text-sm text-blue-100">{example.input_markdown}</ProblemMarkdown> : <pre className="mt-2 whitespace-pre-wrap text-xs text-blue-200"><code>{example.input}</code></pre>}</div>
                              <div className="min-w-0 bg-[#191919] p-4"><span className="text-xs uppercase text-gray-500">Output</span>{example.output_markdown ? <ProblemMarkdown className="example-math mt-3 text-sm text-emerald-100">{example.output_markdown}</ProblemMarkdown> : <pre className="mt-2 whitespace-pre-wrap text-xs text-emerald-200"><code>{example.output}</code></pre>}</div>
                            </div>
                            <ProblemMarkdown className="px-4 py-3 text-sm text-gray-300 [&>p:last-child]:mb-0">{example.explanation}</ProblemMarkdown>
                          </article>
                        ))}
                      </div>
                    </section>
                    <section className="mt-8 space-y-3 border-t border-[#3d3d3d] pt-6">
                      <h2 className="!mt-0">Progressive hints</h2>
                      {taskDetails.hints.map((hint, index) => (
                        <details key={`${taskDetails.id}-hint-${index}`} className="group rounded-lg border border-[#404040] bg-[#222]">
                          <summary className="flex cursor-pointer list-none items-center p-4 font-medium text-gray-300">Hint {index + 1}<ChevronDown className="ml-auto h-4 w-4 group-open:rotate-180" /></summary>
                          <div className="px-4 pb-4 text-sm text-gray-300"><ReactMarkdown remarkPlugins={[remarkGfm]}>{hint}</ReactMarkdown></div>
                        </details>
                      ))}
                    </section>
                  </div>
                ) : <p className="text-gray-500">Loading kernel challenge…</p>
              )}

              {activeTab === 'submissions' && selectedTaskId && (
                <div className="space-y-5">
                  <div className="flex flex-wrap items-start justify-between gap-4"><div><h2 className="text-xl font-semibold">GPU submissions</h2><p className="mt-1 max-w-2xl text-sm leading-6 text-gray-400">Each submission runs all 30 correctness cases on the real selected backend. Jobs continue independently, so you can edit and submit another draft without cancelling work already queued.</p></div><Link href="/submissions?track=gpu" className="inline-flex items-center rounded-md border border-violet-500/30 bg-violet-500/10 px-3 py-2 text-sm font-medium text-violet-200 hover:bg-violet-500/20"><ListChecks className="mr-2 h-4 w-4" />All submissions</Link></div>
                  {submissionError && <div className="rounded-lg border border-rose-800 bg-rose-950/30 p-4 text-sm text-rose-200"><AlertCircle className="mr-2 inline h-4 w-4" />{submissionError}</div>}
                  <SubmissionList taskId={selectedTaskId} trackFilter="gpu" refreshKey={submissionRefreshKey} onLoadSource={loadSubmissionSource} onAccepted={markSolvedFromSubmission} />
                </div>
              )}

              {activeTab === 'solution' && (
                <div className="flex h-full flex-col"><div className="mb-4 flex flex-wrap items-start justify-between gap-3"><div><h2 className="text-xl font-semibold">Model solution · {currentRuntime?.display_name}</h2><p className="mt-1 text-sm text-gray-400">A reference candidate for the selected language. Native Modal audit status—not local compatibility tests—determines release readiness.</p></div>{taskDetails?.solution && <button type="button" onClick={() => { setCode(taskDetails.solution); changeTab('problem'); setCompactPane('code'); }} className="inline-flex items-center rounded-md border border-cyan-500/35 bg-cyan-500/10 px-3 py-2 text-sm font-medium text-cyan-100 hover:bg-cyan-500/20"><Code2 className="mr-2 h-4 w-4" />Load into editor</button>}</div><div className="min-h-[30rem] flex-1 overflow-hidden rounded-lg border border-cyan-500/30 bg-[#111]">{taskDetails?.solution ? <Editor height="100%" language={taskDetails.variant.editor_language} theme="vs-dark" value={taskDetails.solution} options={{ readOnly: true, domReadOnly: true, minimap: { enabled: false }, fontSize: 14, lineHeight: 24, padding: { top: 16 }, scrollBeyondLastLine: false }} /> : <div className="flex h-full min-h-[30rem] items-center justify-center p-8 text-center"><div><Code2 className="mx-auto h-10 w-10 text-gray-600" /><h3 className="mt-4 font-semibold text-gray-200">Reference unavailable</h3><p className="mt-2 max-w-sm text-sm leading-6 text-gray-400">The selected language does not yet have a reference candidate for this challenge.</p></div></div>}</div></div>
              )}
            </div>
          </section>
          </Allotment.Pane>

          <Allotment.Pane visible={!isCompact || compactPane === 'code'} minSize={isCompact ? 0 : 320}>
          <section className="flex h-full min-w-0 flex-col bg-[#1e1e1e]">
            <div className="flex min-h-[58px] shrink-0 items-center justify-between gap-3 border-b border-[#404040] bg-[#252526] px-3 lg:px-5">
              <button type="button" onClick={() => setIsRuntimeOpen(true)} className="flex min-w-0 items-center rounded-md px-2 py-1.5 text-left hover:bg-white/5" aria-haspopup="dialog">
                <span className="mr-2 h-2.5 w-2.5 shrink-0 rounded-full bg-cyan-400" />
                <span className="min-w-0"><span className="block truncate text-sm font-medium text-gray-200">Write in: {currentRuntime?.display_name ?? 'Loading…'}</span><span className="block truncate text-xs text-gray-400">Runs on: {currentRuntime?.cloud_status_label ?? 'Modal NVIDIA GPU'}</span></span>
                <ChevronDown className="ml-2 h-4 w-4 shrink-0 text-gray-400" />
              </button>
              <span className="hidden text-xs text-gray-400 xl:inline">30 cases · native cloud grading · draft saved in this browser</span>
            </div>
            <div className="min-h-0 flex-1">
              <Editor
                height="100%"
                language={taskDetails?.variant.editor_language ?? 'python'}
                theme="vs-dark"
                value={code}
                onMount={handleEditorMount}
                onChange={value => {
                  const next = value ?? '';
                  setCode(next);
                  if (selectedTaskId) localStorage.setItem(`kernelforge:${storageScope}:gpu:source:${selectedTaskId}:${selectedRuntime}`, next);
                }}
                options={{ minimap: { enabled: false }, fontSize: 14, lineHeight: 24, padding: { top: 16 }, automaticLayout: true, scrollBeyondLastLine: false, tabSize: 4 }}
              />
            </div>
          </section>
          </Allotment.Pane>
        </Allotment>
      </div>

      {isRuntimeOpen && (
        <div className="fixed inset-0 z-[90] flex items-center justify-center bg-black/70 p-4" role="dialog" aria-modal="true" aria-labelledby="runtime-title" onMouseDown={event => { if (event.currentTarget === event.target) setIsRuntimeOpen(false); }}>
          <div className="max-h-[88dvh] w-full max-w-2xl overflow-y-auto rounded-2xl border border-[#4a4a4a] bg-[#202020] shadow-2xl">
            <div className="flex items-start justify-between border-b border-[#3d3d3d] p-5">
              <div><p className="text-xs font-semibold uppercase tracking-[0.18em] text-cyan-400">Dialect & checker</p><h2 id="runtime-title" className="mt-1 text-xl font-semibold">Choose what you want to write</h2></div>
              <button type="button" onClick={() => setIsRuntimeOpen(false)} aria-label="Close runtime details" className="rounded-md p-2 text-gray-400 hover:bg-white/5 hover:text-white"><X className="h-5 w-5" /></button>
            </div>
            <div className="space-y-5 p-5">
              <p className="text-sm leading-6 text-gray-300">The language changes the source contract and native toolchain. Every available option submits directly to its real compiler or framework on an isolated NVIDIA GPU and runs the same 30 targeted cases.</p>
              <div className="grid gap-3 sm:grid-cols-2">
                {runtimes.map(runtime => {
                  const selected = runtime.id === selectedRuntime;
                  return (
                    <button key={runtime.id} type="button" onClick={() => { setSelectedRuntime(runtime.id); setIsRuntimeOpen(false); }} className={`rounded-xl border p-4 text-left transition-colors ${selected ? 'border-cyan-400 bg-cyan-500/10' : 'border-[#404040] bg-[#252525] hover:border-cyan-500/50'}`}>
                      <div className="flex items-start gap-3"><span className={`flex h-10 w-10 shrink-0 items-center justify-center rounded-lg ${selected ? 'bg-cyan-500/20 text-cyan-200' : 'bg-white/5 text-gray-300'}`}><Code2 className="h-5 w-5" /></span><div className="min-w-0 flex-1"><div className="flex flex-wrap items-center justify-between gap-2"><h3 className="font-semibold text-white">{runtime.display_name}</h3><span className="text-[11px] font-semibold uppercase tracking-wide text-emerald-300">{selected ? 'Selected' : 'Available'}</span></div><p className="mt-1 text-xs text-cyan-300">{runtime.cloud_status_label}</p><p className="mt-2 text-sm leading-5 text-gray-300">Runs the real selected compiler or framework against the complete 30-case suite in an isolated cloud job.</p></div></div>
                    </button>
                  );
                })}
              </div>
              {currentRuntime && <div className="rounded-xl border border-[#404040] bg-[#181818] p-4"><h3 className="font-semibold">What the {currentRuntime.display_name} submission does</h3><ul className="mt-3 list-disc space-y-2 pl-5 text-sm leading-5 text-gray-300"><li>Compiles or loads the immutable source snapshot with the real toolchain.</li><li>Runs all 30 targeted correctness cases on an NVIDIA GPU.</li><li>Records each case result and timing; CUDA additionally receives repeated CUDA-event benchmarking and its configured time limit.</li><li>Continues independently while you edit or leave the page.</li></ul></div>}
              <p className="flex items-start text-xs leading-5 text-gray-400"><Lock className="mr-2 mt-0.5 h-3.5 w-3.5 shrink-0" />Submit queues an immutable source snapshot immediately. The job runs independently on Modal, and you can return to its verdict and timing from the Submissions tab.</p>
            </div>
          </div>
        </div>
      )}
    </main>
  );
}
