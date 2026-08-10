"use client";

import React, { useState, useEffect, useRef, useCallback } from 'react';
import Link from 'next/link';
import Editor, { OnMount } from '@monaco-editor/react';
import type { editor } from 'monaco-editor';
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import remarkMath from 'remark-math';
import rehypeKatex from 'rehype-katex';
import { Play, RotateCcw, ChevronDown, Check, X, AlertCircle, Cloud, ListChecks } from 'lucide-react';
import { Allotment } from "allotment";
import "allotment/dist/style.css";
import ShutdownButton from './ShutdownButton';
import { apiFetch, responseError } from '../lib/api';
import { loadProgress, rowsByTask, saveProgress, type ProgressRow } from '../lib/progress';
import { loadPytorchTask, preloadPytorchTask, PYTORCH_TASKS } from '../lib/curriculum';
import { useAuth } from './AuthProvider';
import { CompactPaneToggle, WorkspaceHeader, WorkspaceTabs, type SharedWorkspaceTab } from './WorkspaceChrome';
import SubmissionList from './gpu/submissions/SubmissionList';
import { pushWorkspacePath, replaceWorkspacePath, workspaceTabFromLocation } from '../lib/workspaceRoutes';
import ProblemMarkdown from './ProblemMarkdown';

type Task = {
  id: string;
  title: string;
  difficulty: string;
  category?: string;
  test_count: number;
};

type TaskDetails = Task & {
  hint?: string;
  hints: string[];
  examples?: WorkedExample[];
  description: string;
  initial_code: string;
  solution: string;
};

type WorkedExample = {
  title: string;
  input: string;
  output: string;
  explanation: string;
};

type TestResult = {
  name: string;
  category: string;
  code: string;
  passed: boolean;
  time_ms: number;
  error_msg: string | null;
  error_traceback: string | null;
  stdout: string;
  stderr: string;
};

const TEST_CATEGORY_ORDER = [
  'Correctness',
  'Shapes, dtypes, and devices',
  'Gradients',
  'Numerical stability',
  'Edge cases',
  'Performance',
];

const difficultyStyle: Record<string, string> = {
  Easy: 'bg-emerald-500/10 text-emerald-300 border-emerald-500/30',
  Medium: 'bg-amber-500/10 text-amber-300 border-amber-500/30',
  Hard: 'bg-rose-500/10 text-rose-300 border-rose-500/30',
};

type SubmissionResponse = {
  success: boolean;
  error?: string;
  traceback?: string;
  passed: number;
  total: number;
  total_time_ms: number;
  tests: TestResult[];
  stdout: string;
  stderr: string;
  submission_id?: string;
};

const STATIC_TASKS = PYTORCH_TASKS as Task[];

export default function Home() {
  const { session, user, refreshUser } = useAuth();
  const storageScope = user?.id ?? session?.user.id ?? 'anonymous';
  const tasks = STATIC_TASKS;
  const [selectedTaskId, setSelectedTaskId] = useState<string | null>(null);
  const [taskDetails, setTaskDetails] = useState<TaskDetails | null>(null);
  const [code, setCode] = useState<string>("");
  const [isSubmitting, setIsSubmitting] = useState(false);
  const [results, setResults] = useState<SubmissionResponse | null>(null);
  const [submissionRefreshKey, setSubmissionRefreshKey] = useState(0);
  const [activeTab, setActiveTab] = useState<SharedWorkspaceTab>('problem');
  const [solvedTasks, setSolvedTasks] = useState<Record<string, boolean>>({});
  const [accountProgress, setAccountProgress] = useState<Record<string, ProgressRow>>({});
  const [draftReady, setDraftReady] = useState(false);
  const [isDropdownOpen, setIsDropdownOpen] = useState(false);
  const [taskQuery, setTaskQuery] = useState('');
  const [isCompact, setIsCompact] = useState(false);
  const [compactPane, setCompactPane] = useState<'lesson' | 'code'>('lesson');
  const editorRef = useRef<editor.IStandaloneCodeEditor | null>(null);

  const markSolvedFromSubmission = useCallback((taskId: string) => {
    setSolvedTasks(previous => {
      if (previous[taskId]) return previous;
      const updated = { ...previous, [taskId]: true };
      localStorage.setItem(`kernelforge:${storageScope}:pytorch:solved`, JSON.stringify(updated));
      return updated;
    });
  }, [storageScope]);
  const lastActivityPingRef = useRef(0);

  const changeTab = useCallback((tab: SharedWorkspaceTab) => {
    setActiveTab(tab);
    pushWorkspacePath('pytorch', tab);
  }, []);

  const reportActivity = useCallback(() => {
    const now = Date.now();
    if (now - lastActivityPingRef.current < 60_000) return;

    lastActivityPingRef.current = now;
    void apiFetch('/activity', { method: 'POST', keepalive: true }).catch(() => {
      // The backend may be starting or already stopped after an idle timeout.
    });
  }, []);

  useEffect(() => {
    const requested = workspaceTabFromLocation('pytorch');
    const saved = localStorage.getItem(`kernelforge:${storageScope}:pytorch:last-tab`);
    const next = requested ?? saved;
    const resolved = next === 'problem' || next === 'submissions' || next === 'solution'
      ? next
      : next === 'results' ? 'submissions' : 'problem';
    setActiveTab(resolved);
    replaceWorkspacePath('pytorch', resolved);

    const handleHistoryNavigation = () => {
      const historyTab = workspaceTabFromLocation('pytorch');
      if (historyTab) setActiveTab(historyTab);
    };
    window.addEventListener('popstate', handleHistoryNavigation);
    return () => window.removeEventListener('popstate', handleHistoryNavigation);
  }, [storageScope]);

  useEffect(() => {
    localStorage.setItem(`kernelforge:${storageScope}:pytorch:last-tab`, activeTab);
  }, [activeTab, storageScope]);

  useEffect(() => {
    const activityEvents = ['keydown', 'pointerdown', 'pointermove', 'scroll', 'touchstart'] as const;
    const handleActivity = () => reportActivity();
    const handleVisibilityChange = () => {
      if (document.visibilityState === 'visible') reportActivity();
    };

    reportActivity();
    activityEvents.forEach((event) => window.addEventListener(event, handleActivity, { passive: true }));
    document.addEventListener('visibilitychange', handleVisibilityChange);

    return () => {
      activityEvents.forEach((event) => window.removeEventListener(event, handleActivity));
      document.removeEventListener('visibilitychange', handleVisibilityChange);
    };
  }, [reportActivity]);

  useEffect(() => {
    const media = window.matchMedia('(max-width: 1023px)');
    const update = () => setIsCompact(media.matches);
    update();
    media.addEventListener('change', update);
    return () => media.removeEventListener('change', update);
  }, []);

  const handleEditorMount: OnMount = (editorInstance) => {
    editorRef.current = editorInstance;
  };

  // Fallback for Allotment sash drags: re-measure Monaco's layout in case the
  // container size changes in a way automaticLayout's ResizeObserver misses.
  const handlePaneSizesChange = () => {
    editorRef.current?.layout();
  };

  useEffect(() => {
    // Load solved tasks from local storage
    const savedSolved = localStorage.getItem(`kernelforge:${storageScope}:pytorch:solved`);
    if (savedSolved) {
      try {
        setSolvedTasks(JSON.parse(savedSolved));
      } catch (e) {
        console.error("Failed to parse solved tasks", e);
      }
    }

    const requestedTaskId = new URLSearchParams(window.location.search).get('task');
    const lastTaskId = localStorage.getItem('torchcode_last_task');
    const defaultTask = tasks.find(t => t.id === requestedTaskId)
      || tasks.find(t => t.id === lastTaskId)
      || tasks.find(t => t.id === 'relu')
      || tasks[0];
    if (defaultTask) setSelectedTaskId(defaultTask.id);

    loadProgress().then(rows => {
      const progress = rowsByTask(rows, 'pytorch');
      setAccountProgress(progress);
      setSolvedTasks(previous => ({
        ...previous,
        ...Object.fromEntries(Object.values(progress).filter(row => row.status === 'solved').map(row => [row.task_id, true])),
      }));
    }).catch(() => undefined);
  }, [storageScope, tasks]);

  useEffect(() => {
    if (selectedTaskId) {
      setDraftReady(false);
      localStorage.setItem('torchcode_last_task', selectedTaskId);
      let cancelled = false;
      loadPytorchTask<TaskDetails>(selectedTaskId)
        .then((data: TaskDetails) => {
          if (cancelled) return;
          setTaskDetails(data);
          const serverDraft = accountProgress[selectedTaskId]?.draft_code;
          const savedCode = localStorage.getItem(`kernelforge:${storageScope}:pytorch:source:${selectedTaskId}`);
          setCode(serverDraft ?? savedCode ?? data.initial_code);
          setResults(null);
          setDraftReady(true);
          const taskIndex = tasks.findIndex(task => task.id === selectedTaskId);
          const adjacent = [tasks[taskIndex - 1], tasks[taskIndex + 1]].filter((task): task is Task => Boolean(task));
          adjacent.forEach(task => preloadPytorchTask(task.id));
        })
        .catch(err => console.error("Failed to load task details", err));
      return () => { cancelled = true; };
    }
  }, [accountProgress, selectedTaskId, storageScope, tasks]);

  useEffect(() => {
    if (!draftReady || !selectedTaskId) return;
    const timer = window.setTimeout(() => {
      void saveProgress('pytorch', selectedTaskId, code, solvedTasks[selectedTaskId] ? 'solved' : 'in_progress').catch(() => undefined);
    }, 800);
    return () => window.clearTimeout(timer);
  }, [code, draftReady, selectedTaskId, solvedTasks]);

  const handleRunCode = async () => {
    if (!selectedTaskId) return;

    setIsSubmitting(true);
    setResults(null);
    changeTab('submissions');

    try {
      const res = await apiFetch(`/submit/${selectedTaskId}`, {
        method: "POST",
        body: JSON.stringify({ code, idempotency_key: crypto.randomUUID() }),
      });
      if (!res.ok) throw new Error(await responseError(res, 'Submission failed.'));
      const data: SubmissionResponse = await res.json();
      setResults(data);
      setSubmissionRefreshKey(current => current + 1);
      void refreshUser();

      if (data.success) {
        void saveProgress('pytorch', selectedTaskId, code, 'solved').catch(() => undefined);
        setSolvedTasks(prev => {
          const updated = { ...prev, [selectedTaskId]: true };
          localStorage.setItem(`kernelforge:${storageScope}:pytorch:solved`, JSON.stringify(updated));
          return updated;
        });
      }
    } catch (err) {
      console.error("Submission failed", err);
      setResults({
        success: false,
        error: err instanceof Error ? err.message : "Failed to connect to backend engine.",
        passed: 0,
        total: 0,
        total_time_ms: 0,
        tests: [],
        stdout: "",
        stderr: ""
      });
    } finally {
      setIsSubmitting(false);
    }
  };

  const handleReset = () => {
    if (taskDetails && selectedTaskId) {
      localStorage.removeItem(`kernelforge:${storageScope}:pytorch:source:${selectedTaskId}`);
      void saveProgress('pytorch', selectedTaskId, null, solvedTasks[selectedTaskId] ? 'solved' : 'in_progress').catch(() => undefined);
      setCode(taskDetails.initial_code);
      setResults(null);
    }
  };

  const groupedTests = (results?.tests ?? []).reduce<Record<string, TestResult[]>>((groups, test) => {
    const category = test.category || 'Correctness';
    (groups[category] ??= []).push(test);
    return groups;
  }, {});

  const orderedTestGroups = Object.entries(groupedTests).sort(([left], [right]) => {
    const leftIndex = TEST_CATEGORY_ORDER.indexOf(left);
    const rightIndex = TEST_CATEGORY_ORDER.indexOf(right);
    return (leftIndex === -1 ? TEST_CATEGORY_ORDER.length : leftIndex)
      - (rightIndex === -1 ? TEST_CATEGORY_ORDER.length : rightIndex);
  });

  const resultHeading = results?.success
    ? 'Accepted'
    : results?.error
      ? "Couldn't run"
      : 'Tests failed';

  return (
    <main className="flex h-dvh min-w-0 flex-col overflow-hidden bg-[#1e1e1e] font-sans text-white [font-family:var(--font-geist-sans)]">
      <WorkspaceHeader
        track="pytorch"
        activeTab={activeTab}
        selector={(
          <div className="relative order-2 w-full min-w-0 lg:order-none lg:w-auto">
            <button
              onClick={() => setIsDropdownOpen(!isDropdownOpen)}
              aria-expanded={isDropdownOpen}
              aria-haspopup="menu"
              className="flex h-9 w-full items-center justify-between rounded-md border border-[#424242] bg-[#303030] px-3 text-sm font-medium tracking-[-0.01em] text-white outline-none transition-colors hover:bg-[#383838] focus:ring-2 focus:ring-orange-500/30 lg:w-[18rem] xl:w-[20rem] 2xl:w-[22rem]"
            >
              <span className="min-w-0 flex-1 truncate pr-4 text-left">
                {selectedTaskId ? (() => {
                  const selected = tasks.find(task => task.id === selectedTaskId);
                  return selected ? selected.title : 'Select a problem…';
                })() : 'Select a problem...'}
              </span>
              <ChevronDown className={`h-4 w-4 shrink-0 text-gray-400 transition-transform ${isDropdownOpen ? 'rotate-180' : ''}`} />
            </button>

            {isDropdownOpen && (
              <>
                <div
                  className="fixed inset-0 z-40"
                  onClick={() => setIsDropdownOpen(false)}
                ></div>
                <div role="menu" aria-label="PyTorch problems" className="fixed inset-x-3 top-[7.4rem] z-50 max-h-[70vh] overflow-y-auto rounded-lg border border-[#444] bg-[#252525] py-2 shadow-2xl lg:absolute lg:inset-x-auto lg:left-0 lg:top-full lg:mt-2 lg:w-[30rem]">
                  <div className="sticky top-0 z-10 border-b border-[#3d3d3d] bg-[#252525] p-3">
                    <input autoFocus value={taskQuery} onChange={event => setTaskQuery(event.target.value)} placeholder={`Search ${tasks.length} problems…`} aria-label="Search PyTorch problems" className="w-full rounded-md border border-[#454545] bg-[#191919] px-3 py-2 text-sm text-white outline-none placeholder:text-gray-600 focus:border-orange-500" />
                  </div>
                  {['Easy', 'Medium', 'Hard'].map((difficulty) => {
                    const query = taskQuery.trim().toLowerCase();
                    const groupTasks = tasks.filter(task => task.difficulty === difficulty && (!query || `${task.title} ${task.category ?? ''}`.toLowerCase().includes(query)));
                    if (groupTasks.length === 0) return null;
                    return (
                      <div key={difficulty}>
                        <div className="sticky top-[61px] bg-[#202020] px-4 py-2 text-xs font-bold uppercase tracking-wider text-gray-500">{difficulty} · {groupTasks.length}</div>
                        {groupTasks.map(t => (
                          <button
                            key={t.id}
                            role="menuitem"
                            onPointerEnter={() => preloadPytorchTask(t.id)}
                            onFocus={() => preloadPytorchTask(t.id)}
                            onClick={() => {
                              setSelectedTaskId(t.id);
                              setIsDropdownOpen(false);
                            }}
                            className={`flex w-full items-center gap-3 px-4 py-2.5 text-left text-sm transition-colors hover:bg-[#343434] ${selectedTaskId === t.id ? 'bg-orange-500/10 text-orange-300' : 'text-gray-200'}`}
                          >
                            {solvedTasks[t.id] ? <Check className="h-4 w-4 shrink-0 text-emerald-400" /> : <span className="h-4 w-4 shrink-0 rounded-full border border-gray-600" />}
                            <span className="min-w-0 flex-1 truncate">{t.title}</span>
                            <span className="shrink-0 text-xs text-gray-500">{t.category ?? 'General'}</span>
                          </button>
                        ))}
                      </div>
                    );
                  })}
                </div>
              </>
            )}
          </div>
        )}
        actions={(
          <>
          <ShutdownButton compact={isCompact} />
          <button
            onClick={handleReset}
            className="flex h-9 items-center rounded-md border border-[#444] bg-[#303030] p-2 text-sm font-medium hover:bg-[#3a3a3a] lg:px-3"
            aria-label="Reset code"
            title="Reset code"
          >
            <RotateCcw className="h-4 w-4 lg:mr-2" />
            <span className="hidden lg:inline">Reset</span>
          </button>
          <button
            onClick={handleRunCode}
            disabled={isSubmitting}
            title="Submit this source to the PyTorch checker"
            className="flex h-9 items-center rounded-md bg-orange-600 px-3 text-sm font-semibold transition-colors hover:bg-orange-500 disabled:opacity-50 lg:px-5"
          >
            {isSubmitting ? (
              <span className="animate-spin mr-2">⏳</span>
            ) : (
              <Cloud className="mr-2 h-4 w-4" />
            )}
            <span>{isSubmitting ? 'Submitting…' : 'Submit'}</span>
          </button>
          </>
        )}
      />

      {isCompact && (
        <CompactPaneToggle track="pytorch" pane={compactPane} onChange={setCompactPane} />
      )}

      {/* Main Split Content */}
      <div className="flex min-h-0 min-w-0 flex-1 overflow-hidden">
        <Allotment
          key={isCompact ? 'pytorch-compact' : 'pytorch-wide'}
          vertical={isCompact}
          defaultSizes={[100, 100]}
          minSize={isCompact ? 0 : 320}
          onChange={handlePaneSizesChange}
        >
          {/* Left Pane: Problem Description / Results Tab */}
          <Allotment.Pane visible={!isCompact || compactPane === 'lesson'} minSize={isCompact ? 0 : 320}>
          <section className="flex h-full min-h-0 min-w-0 flex-col overflow-hidden border-r border-[#404040] bg-[#1e1e1e]">
            {/* Tabs */}
          <WorkspaceTabs
            track="pytorch"
            activeTab={activeTab}
            onChange={changeTab}
            submissionBadge={results ? (
              <span className={`ml-2 rounded-full px-2 py-0.5 text-xs ${results.success ? 'bg-green-600/20 text-green-400' : 'bg-red-600/20 text-red-400'}`}>
                {results.passed}/{results.total}
              </span>
            ) : undefined}
          />

          <div id="pytorch-workspace-panel" aria-labelledby={`pytorch-tab-${activeTab}`} className="min-h-0 min-w-0 flex-1 overflow-y-auto overflow-x-hidden p-4 lg:p-6" role="tabpanel">
            {activeTab === 'problem' ? (
              <div className="markdown-body">
                {taskDetails ? (
                  <>
                    <div className="mb-5 flex flex-wrap items-center gap-3">
                      <h1 className="!m-0 text-2xl font-semibold text-white">{taskDetails.title}</h1>
                      <span className={`rounded border px-2 py-1 text-xs ${difficultyStyle[taskDetails.difficulty]}`}>{taskDetails.difficulty}</span>
                      <span className="rounded border border-orange-500/20 bg-orange-500/10 px-2 py-1 text-xs text-orange-300">{taskDetails.category ?? 'General'}</span>
                      {selectedTaskId && solvedTasks[selectedTaskId] && (
                        <div className="flex items-center text-emerald-400 text-sm font-medium">
                          <Check className="w-4 h-4 mr-1" strokeWidth={3} />
                          Solved
                        </div>
                      )}
                    </div>
                    <ProblemMarkdown className="markdown-rendered">{taskDetails.description}</ProblemMarkdown>
                    {(taskDetails.examples?.length ?? 0) > 0 && (
                      <section className="mt-8 border-t border-[#404040] pt-6" aria-labelledby="worked-examples-heading">
                        <h2 id="worked-examples-heading" className="text-xl font-semibold text-white">Worked examples</h2>
                        <p className="mt-2 mb-4 text-sm text-gray-400">
                          Trace the values and shapes through these examples before you start coding.
                        </p>
                        <div className="space-y-4">
                          {taskDetails.examples?.map((example, index) => (
                            <article key={`${taskDetails.id}-example-${index}`} className="rounded-lg border border-[#404040] bg-[#242424] overflow-hidden">
                              <div className="px-4 py-3 border-b border-[#404040] bg-[#2b2b2b]">
                                <span className="text-xs font-semibold uppercase tracking-wide text-orange-400">Example {index + 1}</span>
                                <h3 className="mt-1 font-medium text-gray-100">{example.title}</h3>
                              </div>
                              <div className="grid xl:grid-cols-2 gap-px bg-[#404040]">
                                <div className="bg-[#1b1b1b] p-4 min-w-0">
                                  <div className="mb-2 text-xs font-semibold uppercase tracking-wide text-gray-500">Input</div>
                                  <pre className="overflow-x-auto whitespace-pre-wrap text-xs leading-5 text-blue-200 font-mono"><code>{example.input}</code></pre>
                                </div>
                                <div className="bg-[#1b1b1b] p-4 min-w-0">
                                  <div className="mb-2 text-xs font-semibold uppercase tracking-wide text-gray-500">Output</div>
                                  <pre className="overflow-x-auto whitespace-pre-wrap text-xs leading-5 text-green-200 font-mono"><code>{example.output}</code></pre>
                                </div>
                              </div>
                              <ProblemMarkdown className="px-4 py-3 text-sm text-gray-300 markdown-body bg-transparent [&>p:last-child]:mb-0">{example.explanation}</ProblemMarkdown>
                            </article>
                          ))}
                        </div>
                      </section>
                    )}
                    <div className="mt-8 border-t border-[#404040] pt-6 space-y-3">
                      <h2 className="text-sm font-semibold uppercase tracking-wide text-gray-400">Need a nudge?</h2>
                      {taskDetails.hints.map((hint, index) => (
                        <details key={`${taskDetails.id}-hint-${index}`} className="group rounded-md border border-[#404040] bg-[#252526]">
                          <summary className="flex items-center cursor-pointer list-none font-medium text-gray-300 hover:text-white transition-colors p-4">
                            <span className="mr-2">💡</span> Hint {index + 1}
                            <ChevronDown className="w-4 h-4 ml-auto group-open:rotate-180 transition-transform" />
                          </summary>
                          <div className="px-4 pb-4 text-gray-300 text-sm markdown-body bg-transparent">
                            <ReactMarkdown remarkPlugins={[remarkGfm, remarkMath]} rehypePlugins={[rehypeKatex]}>
                              {hint}
                            </ReactMarkdown>
                          </div>
                        </details>
                      ))}

                    </div>
                  </>
                ) : (
                  <div className="text-gray-500">Loading problem...</div>
                )}
              </div>
            ) : activeTab === 'solution' ? (
              <div className="h-full flex flex-col">
                <div className="mb-4">
                  <h2 className="text-xl font-semibold text-white">Model solution</h2>
                  <p className="mt-1 text-sm text-gray-400">
                    A clean reference implementation. Your editor code is left unchanged.
                  </p>
                </div>
                {taskDetails?.solution ? (
                  <div className="flex-1 min-h-[28rem] rounded-lg border border-orange-500/30 bg-[#171717] overflow-hidden">
                    <Editor
                      height="100%"
                      language="python"
                      theme="vs-dark"
                      value={taskDetails.solution}
                      options={{
                        readOnly: true,
                        domReadOnly: true,
                        minimap: { enabled: false },
                        fontSize: 14,
                        fontFamily: "'JetBrains Mono', 'Menlo', 'Monaco', 'Courier New', monospace",
                        lineHeight: 24,
                        padding: { top: 16 },
                        scrollBeyondLastLine: false,
                        renderLineHighlight: 'none',
                      }}
                    />
                  </div>
                ) : (
                  <div className="text-gray-500">Loading model solution...</div>
                )}
              </div>
            ) : (
              <div className="results-pane">
                <div className="mb-6 flex flex-wrap items-start justify-between gap-4">
                  <div><h2 className="text-xl font-semibold">PyTorch submissions</h2><p className="mt-1 max-w-2xl text-sm leading-6 text-gray-400">Review the latest checker result and completed runs for this problem. Each source snapshot is saved privately to your account.</p></div>
                  <Link href="/submissions?track=pytorch" className="inline-flex items-center rounded-md border border-violet-500/30 bg-violet-500/10 px-3 py-2 text-sm font-medium text-violet-200 hover:bg-violet-500/20"><ListChecks className="mr-2 h-4 w-4" />All submissions</Link>
                </div>
                {isSubmitting ? (
                  <div className="flex items-center justify-center h-full text-gray-400">
                    Submitting to the PyTorch checker…
                  </div>
                ) : results ? (
                  <div className="space-y-6" aria-live="polite">
                    <div className={`text-2xl font-bold ${results.success ? 'text-green-400' : 'text-red-400'}`}>
                      {resultHeading}
                    </div>
                    <div className="flex flex-wrap items-center justify-between gap-3 text-sm text-gray-400">
                      <span>{results.passed} of {results.total} tests passed · {results.total_time_ms.toFixed(1)}ms total</span>
                      {results.submission_id && <Link href="/submissions?track=pytorch" className="font-medium text-orange-300 hover:text-orange-200">View submission history</Link>}
                    </div>

                    {results.error && (
                      <div className="p-4 bg-red-900/30 border border-red-900 rounded-lg text-red-300">
                        <div className="font-semibold mb-2 flex items-center">
                          <AlertCircle className="w-5 h-5 mr-2" /> Error
                        </div>
                        <pre className="overflow-x-auto whitespace-pre-wrap break-words text-sm">{results.error}</pre>
                        {results.traceback && (
                          <pre className="mt-2 overflow-x-auto whitespace-pre-wrap break-words text-xs text-red-400/80">{results.traceback}</pre>
                        )}
                      </div>
                    )}

                    {results.tests && results.tests.length > 0 && (
                      <div className="space-y-4">
                        <h3 className="text-lg font-medium text-gray-200 border-b border-gray-700 pb-2">Test coverage</h3>
                        {orderedTestGroups.map(([category, tests]) => {
                          const passedInGroup = tests.filter(test => test.passed).length;
                          const hasFailure = passedInGroup !== tests.length;
                          return (
                          <details key={`${selectedTaskId}-${category}`} open={hasFailure} className="group rounded-lg border border-[#404040] bg-[#252526] overflow-hidden">
                            <summary className="flex items-center cursor-pointer list-none px-4 py-3 bg-[#2d2d2d] hover:bg-[#333333] transition-colors">
                              {hasFailure ? <X className="w-4 h-4 text-red-500 mr-3" /> : <Check className="w-4 h-4 text-green-500 mr-3" />}
                              <span className="font-medium text-gray-200">{category}</span>
                              <span className={`ml-3 px-2 py-0.5 rounded-full text-xs ${hasFailure ? 'bg-red-600/20 text-red-300' : 'bg-green-600/20 text-green-300'}`}>
                                {passedInGroup}/{tests.length}
                              </span>
                              <ChevronDown className="w-4 h-4 ml-auto text-gray-400 group-open:rotate-180 transition-transform" />
                            </summary>
                            <div className="space-y-3 p-3 border-t border-[#404040]">
                            {tests.map((test, idx) => (
                          <div key={`${category}-${idx}-${test.name}`} className="bg-[#2d2d2d] rounded-lg border border-[#404040] overflow-hidden">
                            <div className="flex flex-wrap items-center justify-between gap-2 bg-[#333333] p-4">
                              <div className="flex min-w-0 flex-wrap items-center gap-x-3 gap-y-1">
                                {test.passed ? (
                                  <Check className="w-5 h-5 text-green-500" />
                                ) : (
                                  <X className="w-5 h-5 text-red-500" />
                                )}
                                <span className="min-w-0 break-words font-medium text-gray-200">{test.name}</span>
                                <span className={`text-xs font-medium ${test.passed ? 'text-green-400' : 'text-red-400'}`}>
                                  {test.passed ? 'Passed' : 'Failed'}
                                </span>
                              </div>
                              <span className="ml-auto shrink-0 text-xs text-gray-500">{test.time_ms.toFixed(1)}ms</span>
                            </div>

                            {/* Test Code Viewer */}
                            {test.code && (
                              <div className="border-t border-[#404040]">
                                <details className="group">
                                  <summary className="flex items-center cursor-pointer list-none text-xs font-medium text-gray-400 hover:text-gray-200 px-4 py-2 bg-[#2a2a2a] transition-colors">
                                    <ChevronDown className="w-3 h-3 mr-2 group-open:rotate-180 transition-transform" />
                                    Test Source Code
                                  </summary>
                                  <div className="bg-[#1e1e1e] p-4 text-xs font-mono text-gray-300 overflow-x-auto">
                                    <pre>{test.code}</pre>
                                  </div>
                                </details>
                              </div>
                            )}

                            {/* Failed Assertions */}
                            {!test.passed && test.error_msg && (
                              <div className="p-4 border-t border-[#404040] bg-red-900/10">
                                <code className="text-xs text-red-300 bg-red-950/50 px-2 py-1 rounded block whitespace-pre-wrap">
                                  {test.error_msg}
                                </code>
                                {test.error_traceback && (
                                   <pre className="text-xs text-gray-400 mt-3 overflow-x-auto whitespace-pre-wrap font-mono leading-relaxed">{test.error_traceback}</pre>
                                )}
                              </div>
                            )}

                            {/* Stdout / Stderr for specific test if any */}
                            {test.stdout && (
                              <div className="p-4 border-t border-[#404040]">
                                <div className="text-xs text-gray-400 mb-1">Standard Output</div>
                                <pre className="overflow-x-auto whitespace-pre-wrap break-words rounded bg-[#1e1e1e] p-2 text-xs text-gray-300">{test.stdout}</pre>
                              </div>
                            )}
                          </div>
                            ))}
                            </div>
                          </details>
                          );
                        })}
                      </div>
                    )}

                    {/* Global Stdout */}
                    {results.stdout && (
                      <div>
                        <h3 className="text-lg font-medium text-gray-200 border-b border-gray-700 pb-2 mb-3">Global Output</h3>
                        <pre className="p-4 bg-[#2d2d2d] rounded-lg text-sm font-mono overflow-x-auto border border-[#404040]">
                          {results.stdout}
                        </pre>
                      </div>
                    )}

                    {results.stderr && (
                      <div>
                        <h3 className="text-lg font-medium text-gray-200 border-b border-gray-700 pb-2 mb-3">Standard error</h3>
                        <pre className="p-4 bg-red-950/20 rounded-lg text-sm text-red-300 font-mono overflow-x-auto border border-red-900/50 whitespace-pre-wrap">
                          {results.stderr}
                        </pre>
                      </div>
                    )}
                  </div>
                ) : (
                  <div className="flex flex-col items-center justify-center h-full text-gray-500 space-y-4 mt-20">
                    <Play className="w-16 h-16 text-[#333333]" />
                    <p>Submit your code to see its result here.</p>
                  </div>
                )}
                {selectedTaskId && (
                  <section className="mt-8 border-t border-[#404040] pt-6">
                    <h3 className="mb-4 text-sm font-semibold uppercase tracking-[0.14em] text-gray-500">Recent submissions</h3>
                    <SubmissionList taskId={selectedTaskId} trackFilter="pytorch" refreshKey={submissionRefreshKey} onAccepted={markSolvedFromSubmission} />
                  </section>
                )}
              </div>
            )}
          </div>
          </section>
          </Allotment.Pane>

          {/* Right Pane: Code Editor */}
          <Allotment.Pane visible={!isCompact || compactPane === 'code'} minSize={isCompact ? 0 : 320}>
          <section className="flex h-full min-h-0 min-w-0 flex-col overflow-hidden bg-[#1e1e1e]">
            <div className="flex min-h-[58px] shrink-0 items-center justify-between gap-3 border-b border-[#404040] bg-[#252526] px-3 lg:px-5">
              <div className="flex min-w-0 items-center rounded-md px-2 py-1.5">
                <span className="mr-2 h-2.5 w-2.5 shrink-0 rounded-full bg-orange-400" />
                <span className="min-w-0"><span className="block truncate text-sm font-medium text-gray-200">Write in: PyTorch</span><span className="block truncate text-xs text-gray-400">Runs on: Modal CPU checker</span></span>
              </div>
              <span className="hidden text-xs text-gray-400 xl:inline">{tasks.find(task => task.id === selectedTaskId)?.test_count ?? '—'} cases · cloud grading · draft saved in this browser</span>
            </div>
            <div className="flex-1 min-h-0 min-w-0">
              <Editor
                height="100%"
                language="python"
                theme="vs-dark"
                value={code}
                onMount={handleEditorMount}
                onChange={(value) => {
                  const newCode = value || "";
                  setCode(newCode);
                  if (selectedTaskId) {
                    localStorage.setItem(`kernelforge:${storageScope}:pytorch:source:${selectedTaskId}`, newCode);
                  }
                }}
                options={{
                  minimap: { enabled: false },
                  fontSize: 14,
                  fontFamily: "'JetBrains Mono', 'Menlo', 'Monaco', 'Courier New', monospace",
                  lineHeight: 24,
                  padding: { top: 16 },
                  automaticLayout: true,
                  scrollBeyondLastLine: false,
                  smoothScrolling: true,
                  cursorBlinking: "smooth",
                  cursorSmoothCaretAnimation: "on",
                  formatOnPaste: true,
                }}
              />
            </div>
          </section>
          </Allotment.Pane>
        </Allotment>
      </div>
    </main>
  );
}
