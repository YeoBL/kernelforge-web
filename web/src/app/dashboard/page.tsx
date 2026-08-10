"use client";

import Link from 'next/link';
import { useRouter } from 'next/navigation';
import { useEffect, useMemo, useState } from 'react';
import { ArrowRight, BookOpen, Check, ChevronDown, Circle, Code2, Cpu, Flame, FolderKanban, Gauge, Lightbulb, ListChecks, Search, Trophy, Zap } from 'lucide-react';
import ShutdownButton from '../ShutdownButton';
import { loadProgress, type ProgressRow } from '../../lib/progress';
import { GPU_TASKS, PYTORCH_TASKS } from '../../lib/curriculum';
import { useAuth } from '../AuthProvider';
const DIFFICULTIES = ['Easy', 'Medium', 'Hard'];

type Track = 'pytorch' | 'gpu';
type DashboardView = 'overview' | 'library';
type LibraryGrouping = 'difficulty' | 'topic';
type Task = {
  id: string;
  title: string;
  difficulty: string;
  category?: string;
  test_count: number;
  hint_count: number;
};

const difficultyStyle: Record<string, string> = {
  Easy: 'bg-emerald-500/10 text-emerald-300 border-emerald-500/25',
  Medium: 'bg-amber-500/10 text-amber-300 border-amber-500/25',
  Hard: 'bg-rose-500/10 text-rose-300 border-rose-500/25',
};

const difficultyBar: Record<string, string> = {
  Easy: 'bg-emerald-500',
  Medium: 'bg-amber-500',
  Hard: 'bg-rose-500',
};

function readProgress(key: string): Record<string, boolean> {
  if (typeof window === 'undefined') return {};
  try {
    const saved = localStorage.getItem(key);
    return saved ? JSON.parse(saved) : {};
  } catch {
    return {};
  }
}

function readTrack(): Track {
  if (typeof window === 'undefined') return 'pytorch';
  return localStorage.getItem('kernelforge_dashboard_track') === 'gpu' ? 'gpu' : 'pytorch';
}

const FOUNDATION_TASKS: Record<Track, string[]> = {
  pytorch: ['relu', 'softmax', 'cross_entropy', 'dropout', 'embedding', 'linear'],
  gpu: ['vector_copy', 'vector_add', 'saxpy', 'matrix_add', 'matrix_transpose', 'matrix_multiply'],
};
const RUNTIME_DRAFT_PREFIXES = ['cuda', 'triton', 'pytorch', 'jax', 'mojo', 'cute'];
const STATIC_TORCH_TASKS = PYTORCH_TASKS as Task[];
const STATIC_GPU_TASKS = GPU_TASKS as Task[];

export default function Dashboard() {
  const { session, user } = useAuth();
  const storageScope = user?.id ?? session?.user.id ?? 'anonymous';
  const torchTasks = STATIC_TORCH_TASKS;
  const gpuTasks = STATIC_GPU_TASKS;
  const [track, setTrack] = useState<Track>('pytorch');
  const [trackReady, setTrackReady] = useState(false);
  const [view, setView] = useState<DashboardView>('overview');
  const [libraryGrouping, setLibraryGrouping] = useState<LibraryGrouping>('difficulty');
  const [torchSolved, setTorchSolved] = useState<Record<string, boolean>>({});
  const [gpuSolved, setGpuSolved] = useState<Record<string, boolean>>({});
  const [drafts, setDrafts] = useState<Record<string, boolean>>({});
  const [loadError, setLoadError] = useState('');
  const [query, setQuery] = useState('');
  const [difficultyFilter, setDifficultyFilter] = useState('All');
  const [categoryFilter, setCategoryFilter] = useState('All');
  const [statusFilter, setStatusFilter] = useState('All');

  const selectTrack = (nextTrack: Track) => {
    setTrack(nextTrack);
    setQuery('');
    setDifficultyFilter('All');
    setCategoryFilter('All');
    setStatusFilter('All');
  };

  useEffect(() => {
    const frame = window.requestAnimationFrame(() => {
      setTrack(readTrack());
      setTorchSolved(readProgress(`kernelforge:${storageScope}:pytorch:solved`));
      setGpuSolved(readProgress(`kernelforge:${storageScope}:gpu:solved`));
      setDrafts(Object.fromEntries([
        ...torchTasks.map(task => [`pytorch:${task.id}`, localStorage.getItem(`kernelforge:${storageScope}:pytorch:source:${task.id}`) !== null]),
        ...gpuTasks.map(task => [`gpu:${task.id}`, RUNTIME_DRAFT_PREFIXES.some(runtime => localStorage.getItem(`kernelforge:${storageScope}:gpu:source:${task.id}:${runtime}`) !== null)]),
      ]));
      setTrackReady(true);
    });
    return () => window.cancelAnimationFrame(frame);
  }, [gpuTasks, storageScope, torchTasks]);

  useEffect(() => {
    if (trackReady) localStorage.setItem('kernelforge_dashboard_track', track);
  }, [track, trackReady]);

  useEffect(() => {
    loadProgress()
      .then((progress: ProgressRow[]) => {
        setTorchSolved(previous => ({
          ...previous,
          ...Object.fromEntries(progress.filter(row => row.track === 'pytorch' && row.status === 'solved').map(row => [row.task_id, true])),
        }));
        setGpuSolved(previous => ({
          ...previous,
          ...Object.fromEntries(progress.filter(row => row.track === 'gpu' && row.status === 'solved').map(row => [row.task_id, true])),
        }));
        setDrafts(previous => ({
          ...previous,
          ...Object.fromEntries(progress.filter(row => Boolean(row.draft_code)).map(row => [`${row.track}:${row.task_id}`, true])),
        }));
      })
      .catch(() => setLoadError('Your local progress is ready, but account progress could not be synchronized yet.'));
  }, [storageScope]);

  const tasks = track === 'pytorch' ? torchTasks : gpuTasks;
  const solved = track === 'pytorch' ? torchSolved : gpuSolved;
  const route = track === 'pytorch' ? '/pytorch/problem' : '/gpu/problem';
  const solvedCount = tasks.filter(task => solved[task.id]).length;
  const totalTests = tasks.reduce((sum, task) => sum + task.test_count, 0);
  const totalHints = tasks.reduce((sum, task) => sum + task.hint_count, 0);
  const progress = tasks.length ? Math.round((solvedCount / tasks.length) * 100) : 0;
  const draftTask = useMemo(() => tasks.find(task => drafts[`${track}:${task.id}`] && !solved[task.id]), [drafts, solved, tasks, track]);
  const nextTask = useMemo(() => tasks.find(task => !solved[task.id]) ?? tasks[0], [tasks, solved]);
  const resumeTask = draftTask ?? nextTask;
  const recommendedTasks = useMemo(() => {
    const byId = new Map(tasks.map(task => [task.id, task]));
    const pathTasks = FOUNDATION_TASKS[track].map(id => byId.get(id)).filter((task): task is Task => Boolean(task));
    const remaining = pathTasks.filter(task => !solved[task.id]);
    return (remaining.length ? remaining : tasks.filter(task => !solved[task.id])).slice(0, 3);
  }, [solved, tasks, track]);
  const categories = useMemo(() => Array.from(new Set(tasks.map(task => task.category || 'General'))).sort(), [tasks]);
  const categorySummary = useMemo(() => categories
    .map(category => {
      const group = tasks.filter(task => (task.category || 'General') === category);
      return { category, total: group.length, solved: group.filter(task => solved[task.id]).length };
    })
    .sort((left, right) => right.total - left.total || left.category.localeCompare(right.category)), [categories, solved, tasks]);
  const filteredTasks = useMemo(() => {
    const normalizedQuery = query.trim().toLowerCase();
    return tasks.filter(task => {
      const isSolved = Boolean(solved[task.id]);
      const isDraft = Boolean(drafts[`${track}:${task.id}`]) && !isSolved;
      const matchesStatus = statusFilter === 'All'
        || (statusFilter === 'Solved' && isSolved)
        || (statusFilter === 'In progress' && isDraft)
        || (statusFilter === 'Not started' && !isSolved && !isDraft);
      return (difficultyFilter === 'All' || task.difficulty === difficultyFilter)
        && (categoryFilter === 'All' || (task.category || 'General') === categoryFilter)
        && matchesStatus
        && (!normalizedQuery || `${task.title} ${task.category || ''}`.toLowerCase().includes(normalizedQuery));
    });
  }, [categoryFilter, difficultyFilter, drafts, query, solved, statusFilter, tasks, track]);

  const torchSolvedCount = torchTasks.filter(task => torchSolved[task.id]).length;
  const gpuSolvedCount = gpuTasks.filter(task => gpuSolved[task.id]).length;

  return (
    <main className="h-dvh overflow-y-auto bg-[#151515] font-sans text-white [font-family:var(--font-geist-sans)]">
      <nav className="sticky top-0 z-30 flex items-center justify-between gap-3 border-b border-[#353739] bg-[#202122]/95 px-4 py-3 backdrop-blur sm:px-6">
        <Link href="/dashboard" aria-current="page" className="shrink-0 bg-gradient-to-r from-orange-400 to-cyan-400 bg-clip-text text-lg font-semibold tracking-[-0.02em] text-transparent sm:text-xl">
          KernelForge
        </Link>
        <div className="flex items-center gap-2">
          <ShutdownButton />
          <Link href="/leaderboard" aria-label="Leaderboard" title="Leaderboard" className="flex h-9 items-center justify-center rounded-md border border-amber-500/20 bg-amber-500/10 px-2.5 text-sm text-amber-200 hover:bg-amber-500/20 sm:px-3"><Trophy className="h-4 w-4 sm:mr-2" /><span className="hidden sm:inline">Leaderboard</span></Link>
          <Link href="/submissions" aria-label="Submissions" title="Submissions" className="flex h-9 items-center justify-center rounded-md border border-violet-500/20 bg-violet-500/10 px-2.5 text-sm text-violet-200 hover:bg-violet-500/20 sm:px-3"><ListChecks className="h-4 w-4 sm:mr-2" /><span className="hidden sm:inline">Submissions</span></Link>
          <Link href="/pytorch/problem" aria-label="PyTorch workspace" title="PyTorch workspace" className="flex h-9 items-center justify-center rounded-md border border-orange-500/20 bg-orange-500/10 px-2.5 text-sm text-orange-300 hover:bg-orange-500/20 sm:px-3"><Cpu className="h-4 w-4 sm:mr-2" /><span className="hidden sm:inline">PyTorch</span></Link>
          <Link href="/gpu/problem" aria-label="GPU Kernel workspace" title="GPU Kernel workspace" className="flex h-9 items-center justify-center rounded-md border border-cyan-500/20 bg-cyan-500/10 px-2.5 text-sm text-cyan-300 hover:bg-cyan-500/20 sm:px-3"><Zap className="h-4 w-4 sm:mr-2" /><span className="hidden sm:inline">GPU Kernels</span></Link>
        </div>
      </nav>

      <div className="mx-auto max-w-7xl px-4 py-8 sm:px-6 sm:py-10">
        <header className="mb-9 max-w-4xl">
          <p className="text-sm font-semibold uppercase tracking-[0.22em] text-orange-400">Learning dashboard</p>
          <h1 className="mt-3 text-4xl font-bold tracking-tight md:text-5xl">Build the model. Then build the kernel.</h1>
          <p className="mt-4 max-w-3xl text-lg leading-8 text-gray-400">
            Learn high-level PyTorch behavior and low-level GPU programming models in one secure workspace. Drafts stay in this browser; grading history follows your account.
          </p>
        </header>

        {loadError && <div className="mb-6 rounded-lg border border-rose-800 bg-rose-950/30 p-4 text-rose-300">{loadError}</div>}

        <section className="mb-10 grid gap-5 lg:grid-cols-2" aria-label="Learning tracks">
          <TrackCard
            active={track === 'pytorch'}
            accent="orange"
            icon={<Cpu className="h-7 w-7" />}
            title="PyTorch Track"
            description="Implement tensors, layers, attention, losses, training utilities, and decoding algorithms."
            tasks={torchTasks.length}
            solved={torchSolvedCount}
            tests={torchTasks.reduce((sum, task) => sum + task.test_count, 0)}
            onSelect={() => selectTrack('pytorch')}
            href="/pytorch/problem"
          />
          <TrackCard
            active={track === 'gpu'}
            accent="cyan"
            icon={<Zap className="h-7 w-7" />}
            title="GPU Kernel Track"
            description="Compile and grade kernels in CUDA, Triton, PyTorch, JAX, Mojo, and CuTe DSL on native cloud GPU runners."
            tasks={gpuTasks.length}
            solved={gpuSolvedCount}
            tests={gpuTasks.reduce((sum, task) => sum + task.test_count, 0)}
            onSelect={() => selectTrack('gpu')}
            href="/gpu/problem"
          />
        </section>

        <div className="mb-7 flex flex-col gap-4 border-b border-[#3d3d3d] pb-5 sm:flex-row sm:items-end sm:justify-between">
          <div>
            <p className={`text-sm font-semibold uppercase tracking-wider ${track === 'pytorch' ? 'text-orange-400' : 'text-cyan-400'}`}>{track === 'pytorch' ? 'PyTorch track' : 'GPU Kernel track'}</p>
            <h2 className="mt-1 text-3xl font-bold">Your learning space</h2>
          </div>
          <div className="flex rounded-lg border border-[#454545] bg-[#202020] p-1" role="tablist" aria-label="Dashboard view">
            <button type="button" role="tab" aria-selected={view === 'overview'} onClick={() => setView('overview')} className={`rounded-md px-4 py-2 text-sm font-medium ${view === 'overview' ? 'bg-[#3a3a3a] text-white' : 'text-gray-400 hover:text-white'}`}>Overview</button>
            <button type="button" role="tab" aria-selected={view === 'library'} onClick={() => setView('library')} className={`rounded-md px-4 py-2 text-sm font-medium ${view === 'library' ? 'bg-[#3a3a3a] text-white' : 'text-gray-400 hover:text-white'}`}>Library <span className="ml-1 text-xs text-gray-500">{tasks.length}</span></button>
          </div>
        </div>

        {view === 'overview' ? (
          <>
            <section className="mb-8 grid gap-4 sm:grid-cols-2 lg:grid-cols-4" aria-label="Progress summary">
              <StatCard icon={<Flame className="h-5 w-5 text-orange-400" />} label="Completed" value={`${solvedCount} / ${tasks.length || '—'}`} />
              <StatCard icon={<Circle className="h-5 w-5 text-emerald-400" />} label="Progress" value={`${progress}%`} />
              <StatCard icon={<Code2 className="h-5 w-5 text-blue-400" />} label="Test cases" value={totalTests || '—'} />
              <StatCard icon={<Lightbulb className="h-5 w-5 text-amber-300" />} label="Progressive hints" value={totalHints || '—'} />
            </section>

            <section className="mb-8 grid gap-5 lg:grid-cols-[1.25fr_0.75fr]">
              <article className={`rounded-2xl border p-6 ${track === 'pytorch' ? 'border-orange-500/25 bg-orange-500/5' : 'border-cyan-500/25 bg-cyan-500/5'}`}>
                <p className={`text-sm font-semibold uppercase tracking-wider ${track === 'pytorch' ? 'text-orange-300' : 'text-cyan-300'}`}>{draftTask ? 'Resume your work' : 'Recommended next'}</p>
                <h3 className="mt-2 text-2xl font-bold">{resumeTask?.title ?? 'Loading your curriculum…'}</h3>
                <p className="mt-2 text-sm text-gray-400">{resumeTask ? `${resumeTask.difficulty}${resumeTask.category ? ` · ${resumeTask.category}` : ''} · ${resumeTask.test_count} checks` : 'Your first task will appear once the grading API responds.'}</p>
                {resumeTask && <Link href={`${route}?task=${encodeURIComponent(resumeTask.id)}`} className={`mt-6 inline-flex items-center rounded-lg px-4 py-2.5 font-semibold ${track === 'pytorch' ? 'bg-orange-600 hover:bg-orange-500' : 'bg-cyan-600 hover:bg-cyan-500'}`}>{draftTask ? 'Continue task' : 'Start task'}<ArrowRight className="ml-2 h-4 w-4" /></Link>}
              </article>
              <article className="rounded-2xl border border-[#3d3d3d] bg-[#212121] p-6">
                <div className="flex items-center gap-2"><FolderKanban className={`h-5 w-5 ${track === 'pytorch' ? 'text-orange-300' : 'text-cyan-300'}`} /><h3 className="font-semibold">Explore intentionally</h3></div>
                <p className="mt-3 text-sm leading-6 text-gray-400">Use the library when you want a specific concept. It has search plus difficulty, topic, and progress filters.</p>
                <button type="button" onClick={() => setView('library')} className="mt-5 inline-flex items-center text-sm font-semibold text-white hover:text-cyan-300">Browse the full library <ArrowRight className="ml-2 h-4 w-4" /></button>
              </article>
            </section>

            <section className="mb-8 rounded-xl border border-[#3d3d3d] bg-[#212121] p-6">
              <div className="mb-3 flex items-center justify-between"><h3 className="font-semibold">Overall progress</h3><span className="text-sm text-gray-400">{solvedCount} problems solved</span></div>
              <div className="h-3 overflow-hidden rounded-full bg-[#373737]" aria-label={`${progress}% complete`}><div className={`h-full rounded-full transition-all ${track === 'pytorch' ? 'bg-gradient-to-r from-orange-500 to-rose-500' : 'bg-gradient-to-r from-cyan-500 to-blue-500'}`} style={{ width: `${progress}%` }} /></div>
            </section>

            <section className="mb-8 grid gap-4 md:grid-cols-3" aria-label={`${track} progress by difficulty`}>
              {DIFFICULTIES.map(difficulty => {
                const group = tasks.filter(task => task.difficulty === difficulty);
                const complete = group.filter(task => solved[task.id]).length;
                const percentage = group.length ? Math.round((complete / group.length) * 100) : 0;
                return <button key={difficulty} type="button" onClick={() => { setDifficultyFilter(difficulty); setLibraryGrouping('difficulty'); setView('library'); }} className="rounded-xl border border-[#3d3d3d] bg-[#212121] p-5 text-left transition-colors hover:border-cyan-500/50 hover:bg-[#262626]">
                  <div className="flex items-center justify-between"><span className={`rounded border px-2.5 py-1 text-sm font-medium ${difficultyStyle[difficulty]}`}>{difficulty}</span><span className="text-sm text-gray-400">{complete}/{group.length} complete</span></div>
                  <div className="mt-4 flex items-end justify-between"><span className="text-3xl font-bold">{percentage}%</span><span className="text-xs text-gray-500">{group.reduce((sum, task) => sum + task.test_count, 0)} tests</span></div>
                  <div className="mt-3 h-2 overflow-hidden rounded-full bg-[#373737]"><div className={`h-full rounded-full ${difficultyBar[difficulty]}`} style={{ width: `${percentage}%` }} /></div>
                </button>;
              })}
            </section>

            <section className="grid gap-8 lg:grid-cols-[1fr_20rem]">
              <div>
                <div className="mb-4 flex items-end justify-between gap-4"><div><p className={`text-sm font-semibold uppercase tracking-wider ${track === 'pytorch' ? 'text-orange-400' : 'text-cyan-400'}`}>Suggested starting sequence</p><h2 className="mt-1 text-2xl font-semibold">Build the foundations first</h2></div><button type="button" onClick={() => setView('library')} className="shrink-0 text-sm font-semibold text-gray-300 hover:text-white">View all {tasks.length}</button></div>
                <div className="grid gap-3 md:grid-cols-3">
                  {recommendedTasks.map((task, index) => <Link key={task.id} href={`${route}?task=${encodeURIComponent(task.id)}`} className="group rounded-xl border border-[#3d3d3d] bg-[#202020] p-5 transition-colors hover:border-cyan-500/50 hover:bg-[#252525]">
                    <span className="text-xs font-semibold uppercase tracking-wider text-gray-500">Step {index + 1}</span>
                    <h3 className="mt-2 font-semibold text-gray-100 group-hover:text-cyan-200">{task.title}</h3>
                    <p className="mt-2 text-xs text-gray-500">{task.difficulty}{task.category ? ` · ${task.category}` : ''}</p>
                    <span className="mt-5 inline-flex items-center text-sm text-gray-300 group-hover:text-white">Start <ArrowRight className="ml-1.5 h-4 w-4" /></span>
                  </Link>)}
                </div>

                <div className="mt-8"><div className="mb-4 flex items-end justify-between"><div><p className="text-sm font-semibold uppercase tracking-wider text-gray-500">Topics</p><h2 className="mt-1 text-2xl font-semibold">Learn by category</h2></div><span className="text-sm text-gray-500">{categories.length} categories</span></div>
                  <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-3">
                    {categorySummary.slice(0, 12).map(item => <button key={item.category} type="button" onClick={() => { setCategoryFilter(item.category); setLibraryGrouping('topic'); setView('library'); }} className="rounded-lg border border-[#3d3d3d] bg-[#202020] p-4 text-left hover:border-cyan-500/50 hover:bg-[#252525]">
                      <div className="flex items-center justify-between gap-3"><span className="truncate font-medium">{item.category}</span><span className="shrink-0 text-xs text-gray-500">{item.solved}/{item.total}</span></div>
                      <div className="mt-3 h-1.5 overflow-hidden rounded-full bg-[#393939]"><div className="h-full rounded-full bg-cyan-500" style={{ width: `${item.total ? (item.solved / item.total) * 100 : 0}%` }} /></div>
                    </button>)}
                  </div>
                </div>
              </div>
              <LearningRhythm track={track} />
            </section>
          </>
        ) : (
          <section className="grid items-start gap-8 lg:grid-cols-[1fr_20rem]">
            <div>
              <div className="mb-5 flex flex-col gap-4 sm:flex-row sm:items-end sm:justify-between">
                <div><p className={`text-sm font-semibold uppercase tracking-wider ${track === 'pytorch' ? 'text-orange-400' : 'text-cyan-400'}`}>Full catalogue</p><h2 className="mt-1 text-3xl font-bold">Find the right exercise</h2></div>
                <div className="flex flex-wrap items-center gap-3">
                  <span className="text-sm text-gray-500">{filteredTasks.length} of {tasks.length} exercises</span>
                  <div className="flex rounded-lg border border-[#454545] bg-[#202020] p-1" role="group" aria-label="Group exercises by">
                    <button type="button" aria-pressed={libraryGrouping === 'difficulty'} onClick={() => setLibraryGrouping('difficulty')} className={`rounded-md px-3 py-1.5 text-sm font-medium transition-colors ${libraryGrouping === 'difficulty' ? 'bg-[#3a3a3a] text-white' : 'text-gray-400 hover:text-white'}`}>Difficulty</button>
                    <button type="button" aria-pressed={libraryGrouping === 'topic'} onClick={() => setLibraryGrouping('topic')} className={`rounded-md px-3 py-1.5 text-sm font-medium transition-colors ${libraryGrouping === 'topic' ? 'bg-[#3a3a3a] text-white' : 'text-gray-400 hover:text-white'}`}>Topic</button>
                  </div>
                </div>
              </div>
              <div className="mb-6 rounded-xl border border-[#3d3d3d] bg-[#212121] p-4">
                <div className="grid gap-3 md:grid-cols-2 xl:grid-cols-[minmax(18rem,1fr)_11rem_14rem_12rem]">
                  <label className="relative flex flex-col gap-1.5"><span className="text-xs font-medium text-gray-400">Search</span><span className="relative"><Search className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-gray-500" /><input value={query} onChange={event => setQuery(event.target.value)} placeholder="Title or topic…" className="h-11 w-full rounded-lg border border-[#4a4a4a] bg-[#171717] py-2 pl-9 pr-3 text-sm outline-none transition-colors placeholder:text-gray-600 hover:border-[#5a5a5a] focus:border-cyan-500 focus:ring-2 focus:ring-cyan-500/15" /></span></label>
                  <FilterSelect label="Difficulty" value={difficultyFilter} onChange={setDifficultyFilter} options={DIFFICULTIES} allLabel="All levels" />
                  <FilterSelect label="Topic" value={categoryFilter} onChange={setCategoryFilter} options={categories} allLabel="All topics" />
                  <FilterSelect label="Progress" value={statusFilter} onChange={setStatusFilter} options={['Solved', 'In progress', 'Not started']} allLabel="Any status" />
                </div>
              </div>
              <div className="space-y-6">
                {(libraryGrouping === 'difficulty' ? DIFFICULTIES : categories).map(groupName => {
                  const group = filteredTasks.filter(task => libraryGrouping === 'difficulty'
                    ? task.difficulty === groupName
                    : (task.category || 'General') === groupName);
                  if (!group.length) return null;
                  return <div key={groupName} className="overflow-hidden rounded-xl border border-[#3d3d3d] bg-[#202020]">
                    <div className="flex items-center justify-between border-b border-[#3d3d3d] bg-[#272727] px-5 py-4"><h3 className="font-semibold">{groupName}</h3><span className="text-xs text-gray-400">{group.length} matching</span></div>
                    <div className="divide-y divide-[#343434]">{group.map(task => <TaskRow key={task.id} task={task} route={route} solved={Boolean(solved[task.id])} draft={Boolean(drafts[`${track}:${task.id}`])} />)}</div>
                  </div>;
                })}
                {!filteredTasks.length && <div className="rounded-xl border border-dashed border-[#4a4a4a] p-10 text-center text-gray-400">No exercises match these filters. Try clearing a filter or searching a broader topic.</div>}
              </div>
            </div>
            <LearningRhythm track={track} />
          </section>
        )}
      </div>
    </main>
  );
}

function TrackCard({ active, accent, icon, title, description, tasks, solved, tests, onSelect, href }: { active: boolean; accent: 'orange' | 'cyan'; icon: React.ReactNode; title: string; description: string; tasks: number; solved: number; tests: number; onSelect: () => void; href: string }) {
  const router = useRouter();
  const colors = accent === 'orange' ? 'border-orange-500/35 bg-orange-500/5 text-orange-300' : 'border-cyan-500/35 bg-cyan-500/5 text-cyan-300';
  return (
    <article className={`group relative rounded-2xl border p-6 transition-all hover:-translate-y-0.5 hover:border-current ${active ? colors : 'border-[#3d3d3d] bg-[#202020] text-gray-300'}`}>
      <button type="button" aria-label={active ? `Open ${title} workspace` : `View ${title} dashboard`} aria-pressed={active} onClick={() => active ? router.push(href) : onSelect()} className="absolute inset-0 z-0 cursor-pointer rounded-2xl focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-cyan-400/60" />
      <div className="pointer-events-none relative z-10">
        <div className="flex items-start justify-between"><span className={`flex h-12 w-12 items-center justify-center rounded-xl ${accent === 'orange' ? 'bg-orange-500/15 text-orange-300' : 'bg-cyan-500/15 text-cyan-300'}`}>{icon}</span>{active && <span className="rounded-full border border-current px-2.5 py-1 text-xs">Viewing</span>}</div>
        <h2 className="mt-5 text-2xl font-bold text-white">{title}</h2><p className="mt-2 min-h-12 text-sm leading-6 text-gray-400">{description}</p>
        <div className="mt-5 flex flex-wrap gap-x-5 gap-y-2 text-sm"><span><b className="text-white">{tasks || '—'}</b> problems</span><span><b className="text-white">{solved}</b> solved</span><span><b className="text-white">{tests || '—'}</b> tests</span></div>
        <div className="mt-5 flex flex-wrap gap-4"><span className="text-sm font-semibold text-gray-200 group-hover:text-white">{active ? 'Click card to open workspace' : 'View dashboard'}</span><Link href={href} className={`pointer-events-auto inline-flex items-center text-sm font-semibold ${accent === 'orange' ? 'text-orange-300' : 'text-cyan-300'}`}>Open workspace<ArrowRight className="ml-2 h-4 w-4" /></Link></div>
      </div>
    </article>
  );
}

function FilterSelect({ label, value, onChange, options, allLabel }: { label: string; value: string; onChange: (value: string) => void; options: string[]; allLabel: string }) {
  return (
    <label className="flex min-w-0 flex-col gap-1.5">
      <span className="text-xs font-medium text-gray-400">{label}</span>
      <span className="relative">
        <select
          value={value}
          onChange={event => onChange(event.target.value)}
          className="h-11 w-full appearance-none truncate rounded-lg border border-[#4a4a4a] bg-[#171717] px-3 pr-9 text-sm text-gray-100 outline-none transition-colors hover:border-[#5a5a5a] focus:border-cyan-500 focus:ring-2 focus:ring-cyan-500/15"
        >
          <option value="All">{allLabel}</option>
          {options.map(option => <option key={option} value={option}>{option}</option>)}
        </select>
        <ChevronDown className="pointer-events-none absolute right-3 top-1/2 h-4 w-4 -translate-y-1/2 text-gray-500" />
      </span>
    </label>
  );
}

function TaskRow({ task, route, solved, draft }: { task: Task; route: string; solved: boolean; draft: boolean }) {
  return <Link href={`${route}?task=${encodeURIComponent(task.id)}`} className="group flex items-center gap-4 px-5 py-4 hover:bg-[#292929]">
    {solved ? <span className="flex h-7 w-7 shrink-0 items-center justify-center rounded-full bg-emerald-500/15"><Check className="h-4 w-4 text-emerald-400" /></span> : <span className={`h-7 w-7 shrink-0 rounded-full border ${draft ? 'border-amber-400 bg-amber-500/10' : 'border-gray-600'}`} />}
    <div className="min-w-0 flex-1"><div className="truncate font-medium text-gray-100">{task.title}</div><div className="mt-1 text-xs text-gray-500">{task.category ? `${task.category} · ` : ''}{task.test_count} tests · {task.hint_count} hints</div></div>
    <span className="text-sm text-gray-400 group-hover:text-white">{solved ? 'Review' : draft ? 'Continue' : 'Start'}</span><ArrowRight className="h-4 w-4 shrink-0 text-gray-600 group-hover:text-cyan-400" />
  </Link>;
}

function LearningRhythm({ track }: { track: Track }) {
  return <aside className="rounded-xl border border-[#3d3d3d] bg-[#212121] p-6 lg:sticky lg:top-24">
    {track === 'gpu' ? <Gauge className="mb-4 h-7 w-7 text-cyan-400" /> : <BookOpen className="mb-4 h-7 w-7 text-orange-400" />}
    <h2 className="text-lg font-semibold">{track === 'gpu' ? 'Read the launch' : 'A useful rhythm'}</h2>
    <ol className="mt-4 space-y-4 text-sm text-gray-400">
      {track === 'gpu' ? <><li><span className="font-medium text-white">1. Map IDs.</span><br />Choose which output each work item owns.</li><li><span className="font-medium text-white">2. Guard bounds.</span><br />Rounded blocks include padding threads.</li><li><span className="font-medium text-white">3. Inspect memory.</span><br />Use the trace to find addressing mistakes and races.</li><li><span className="font-medium text-white">4. Compare afterward.</span><br />Reveal the model kernel once you have tried.</li></> : <><li><span className="font-medium text-white">1. Read the contract.</span><br />Trace input and output shapes before coding.</li><li><span className="font-medium text-white">2. Run early.</span><br />Use grouped failures to locate missing behavior.</li><li><span className="font-medium text-white">3. Reveal hints gradually.</span><br />Open only the next hint you need.</li><li><span className="font-medium text-white">4. Compare afterward.</span><br />Use the model solution tab once yours works.</li></>}
    </ol>
  </aside>;
}

function StatCard({ icon, label, value }: { icon: React.ReactNode; label: string; value: React.ReactNode }) {
  return <div className="rounded-xl border border-[#3d3d3d] bg-[#212121] p-5"><div className="flex items-center gap-2 text-sm text-gray-400">{icon}{label}</div><div className="mt-3 text-2xl font-bold">{value}</div></div>;
}
