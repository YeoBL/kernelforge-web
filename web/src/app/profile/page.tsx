"use client";

import Link from 'next/link';
import { ArrowLeft, CheckCircle2, Cpu, LoaderCircle, Trophy, UserRound, Zap } from 'lucide-react';
import { Suspense, useEffect, useState } from 'react';
import { useSearchParams } from 'next/navigation';
import { apiFetch, responseError } from '../../lib/api';

type Solve = {
  task_id: string;
  title: string;
  difficulty: string;
  topic: string;
  track: 'pytorch' | 'gpu';
  runtime_id?: string | null;
  solved_at?: string | null;
};

type Profile = {
  username: string;
  joined_at?: string | null;
  total_solved: number;
  by_difficulty: Record<string, number>;
  by_track: Record<string, number>;
  last_solved_at?: string | null;
  history: Solve[];
};

export default function ProfilePage() {
  return <Suspense fallback={<PageLoading />}><ProfileContent /></Suspense>;
}

function ProfileContent() {
  const searchParams = useSearchParams();
  const username = (searchParams.get('username') ?? '').trim().toLowerCase();
  const [profile, setProfile] = useState<Profile | null>(null);
  const [error, setError] = useState('');

  useEffect(() => {
    if (!username) return;
    let cancelled = false;
    void apiFetch(`/profiles/${encodeURIComponent(username)}`).then(async response => {
      if (!response.ok) throw new Error(await responseError(response, 'Profile could not be loaded.'));
      return response.json();
    }).then(payload => { if (!cancelled) setProfile(payload as Profile); })
      .catch(caught => { if (!cancelled) setError(caught instanceof Error ? caught.message : 'Profile could not be loaded.'); });
    return () => { cancelled = true; };
  }, [username]);

  if (!username) return <ProfileMessage title="No username selected" detail="Open a profile by clicking a username elsewhere in KernelForge." />;
  if (error) return <ProfileMessage title="Profile unavailable" detail={error} />;
  if (!profile) return <PageLoading />;

  return (
    <main className="h-dvh overflow-y-auto bg-[#151515] text-white">
      <nav className="sticky top-0 z-20 flex min-h-16 items-center justify-between border-b border-[#353739] bg-[#202122]/95 px-5 py-3 backdrop-blur"><Link href="/dashboard" className="bg-gradient-to-r from-orange-400 to-cyan-400 bg-clip-text text-xl font-semibold text-transparent">KernelForge</Link><Link href="/leaderboard" className="inline-flex items-center text-sm text-gray-400 hover:text-white"><ArrowLeft className="mr-2 h-4 w-4" />Leaderboard</Link></nav>
      <div className="mx-auto max-w-6xl px-5 py-9">
        <header className="rounded-2xl border border-cyan-500/20 bg-[linear-gradient(135deg,rgba(34,211,238,0.10),rgba(249,115,22,0.05)_70%)] p-6 sm:p-8">
          <div className="flex flex-wrap items-center gap-5"><div className="flex h-16 w-16 items-center justify-center rounded-2xl border border-cyan-500/25 bg-cyan-500/10"><UserRound className="h-8 w-8 text-cyan-300" /></div><div><p className="text-xs font-semibold uppercase tracking-[0.2em] text-cyan-300">KernelForge profile</p><h1 className="mt-1 text-3xl font-semibold tracking-tight sm:text-4xl">{profile.username}</h1><p className="mt-2 text-sm text-gray-500">{profile.joined_at ? `Joined ${new Date(profile.joined_at).toLocaleDateString(undefined, { month: 'long', year: 'numeric' })}` : 'KernelForge member'}</p></div></div>
        </header>

        <section className="mt-6 grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
          <Stat label="Total solved" value={profile.total_solved} icon={<Trophy className="text-amber-300" />} />
          <Stat label="Hard" value={profile.by_difficulty.Hard ?? 0} accent="text-rose-300" />
          <Stat label="Medium" value={profile.by_difficulty.Medium ?? 0} accent="text-amber-300" />
          <Stat label="Easy" value={profile.by_difficulty.Easy ?? 0} accent="text-emerald-300" />
        </section>

        <section className="mt-6 grid gap-4 sm:grid-cols-2">
          <div className="rounded-xl border border-orange-500/20 bg-orange-500/[0.06] p-5"><div className="flex items-center text-sm text-orange-200"><Cpu className="mr-2 h-4 w-4" />PyTorch track</div><p className="mt-3 text-3xl font-semibold">{profile.by_track.pytorch ?? 0}</p><p className="mt-1 text-xs text-gray-500">problems solved</p></div>
          <div className="rounded-xl border border-cyan-500/20 bg-cyan-500/[0.06] p-5"><div className="flex items-center text-sm text-cyan-200"><Zap className="mr-2 h-4 w-4" />GPU Kernel track</div><p className="mt-3 text-3xl font-semibold">{profile.by_track.gpu ?? 0}</p><p className="mt-1 text-xs text-gray-500">problems solved</p></div>
        </section>

        <section className="mt-8 overflow-hidden rounded-xl border border-[#3d3d3d] bg-[#202020]">
          <div className="border-b border-[#3d3d3d] p-5"><h2 className="text-xl font-semibold">Solve history</h2><p className="mt-1 text-sm text-gray-500">Most recently solved problems appear first.</p></div>
          {profile.history.length ? <div className="divide-y divide-[#353535]">{profile.history.map(solve => <Link key={`${solve.track}:${solve.task_id}`} href={`/${solve.track}/problem?task=${encodeURIComponent(solve.task_id)}`} className="flex flex-wrap items-center justify-between gap-4 px-5 py-4 hover:bg-white/[0.025]"><div className="flex min-w-0 items-center gap-3"><CheckCircle2 className="h-5 w-5 shrink-0 text-emerald-400" /><div className="min-w-0"><p className="truncate font-medium text-gray-100">{solve.title}</p><p className="mt-1 text-xs text-gray-500">{solve.track === 'pytorch' ? 'PyTorch' : 'GPU Kernel'} · {solve.topic}</p></div></div><div className="text-right"><span className={`text-xs font-medium ${difficultyColor(solve.difficulty)}`}>{solve.difficulty}</span><p className="mt-1 text-xs text-gray-600">{solve.solved_at ? new Date(solve.solved_at).toLocaleString() : 'Solved'}</p></div></Link>)}</div> : <div className="p-10 text-center text-sm text-gray-500">No solved problems yet.</div>}
        </section>
      </div>
    </main>
  );
}

function Stat({ label, value, icon, accent = 'text-white' }: { label: string; value: number; icon?: React.ReactNode; accent?: string }) {
  return <article className="rounded-xl border border-[#3d3d3d] bg-[#202020] p-5"><div className="flex items-center justify-between text-xs font-semibold uppercase tracking-wide text-gray-500"><span>{label}</span>{icon}</div><p className={`mt-3 text-3xl font-semibold ${accent}`}>{value}</p></article>;
}

function difficultyColor(difficulty: string) {
  if (difficulty === 'Hard') return 'text-rose-300';
  if (difficulty === 'Medium') return 'text-amber-300';
  return 'text-emerald-300';
}

function PageLoading() {
  return <main className="flex h-dvh items-center justify-center bg-[#151515] text-gray-400"><LoaderCircle className="mr-2 h-5 w-5 animate-spin" />Loading profile…</main>;
}

function ProfileMessage({ title, detail }: { title: string; detail: string }) {
  return <main className="flex h-dvh items-center justify-center bg-[#151515] p-6 text-white"><div className="max-w-md rounded-xl border border-[#3d3d3d] bg-[#202020] p-7 text-center"><UserRound className="mx-auto h-9 w-9 text-gray-600" /><h1 className="mt-4 text-xl font-semibold">{title}</h1><p className="mt-2 text-sm leading-6 text-gray-500">{detail}</p><Link href="/leaderboard" className="mt-5 inline-flex text-sm text-cyan-300">Return to leaderboard</Link></div></main>;
}
