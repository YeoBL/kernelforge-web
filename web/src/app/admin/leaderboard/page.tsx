"use client";

import Link from 'next/link';
import { ArrowLeft, Award, LoaderCircle, Trophy } from 'lucide-react';
import { useEffect, useState } from 'react';
import { apiFetch, responseError } from '../../../lib/api';

type Leader = {
  rank: number;
  username: string;
  total_solved: number;
  by_difficulty: Record<string, number>;
  by_track: Record<string, number>;
  last_solved_at?: string | null;
};

export default function SolveLeaderboardPage() {
  const [ranking, setRanking] = useState<Leader[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');

  useEffect(() => {
    let cancelled = false;
    void apiFetch('/leaderboard').then(async response => {
      if (!response.ok) throw new Error(await responseError(response, 'Leaderboard could not be loaded.'));
      return response.json();
    }).then(payload => { if (!cancelled) setRanking((payload.ranking ?? []) as Leader[]); })
      .catch(caught => { if (!cancelled) setError(caught instanceof Error ? caught.message : 'Leaderboard could not be loaded.'); })
      .finally(() => { if (!cancelled) setLoading(false); });
    return () => { cancelled = true; };
  }, []);

  return (
    <main className="h-dvh overflow-y-auto bg-[#151515] text-white">
      <nav className="sticky top-0 z-20 flex min-h-16 items-center justify-between border-b border-[#353739] bg-[#202122]/95 px-5 py-3 backdrop-blur"><Link href="/dashboard" className="bg-gradient-to-r from-orange-400 to-cyan-400 bg-clip-text text-xl font-semibold text-transparent">KernelForge</Link><Link href="/dashboard" className="inline-flex items-center text-sm text-gray-400 hover:text-white"><ArrowLeft className="mr-2 h-4 w-4" />Dashboard</Link></nav>
      <div className="mx-auto max-w-6xl px-5 py-9">
        <header className="rounded-2xl border border-cyan-500/20 bg-[linear-gradient(135deg,rgba(34,211,238,0.11),rgba(249,115,22,0.07)_65%)] p-6 sm:p-8"><p className="text-xs font-semibold uppercase tracking-[0.2em] text-cyan-300">Community progress</p><h1 className="mt-2 text-3xl font-semibold tracking-tight sm:text-4xl">Overall solve rankings</h1><p className="mt-3 max-w-3xl text-sm leading-6 text-gray-400">Ranked by total solved, then Hard, Medium, and Easy solves. Users with identical results share the same rank.</p></header>
        {error && <div className="mt-6 rounded-xl border border-rose-500/25 bg-rose-500/10 p-4 text-rose-200">{error}</div>}
        {loading ? <div className="flex min-h-64 items-center justify-center text-gray-500"><LoaderCircle className="mr-2 h-5 w-5 animate-spin" />Loading rankings…</div> : <section className="mt-6 overflow-hidden rounded-xl border border-[#3d3d3d] bg-[#202020]"><div className="hidden grid-cols-[5rem_1fr_repeat(4,7rem)_10rem] gap-3 border-b border-[#3d3d3d] bg-[#191919] px-5 py-3 text-xs font-semibold uppercase tracking-wide text-gray-500 md:grid"><span>Rank</span><span>User</span><span>Total</span><span>Hard</span><span>Medium</span><span>Easy</span><span>Tracks</span></div><div className="divide-y divide-[#353535]">{ranking.map(leader => <article key={leader.username} className="grid gap-3 px-5 py-4 md:grid-cols-[5rem_1fr_repeat(4,7rem)_10rem] md:items-center"><div className="flex items-center"><RankIcon rank={leader.rank} /><span className="ml-2 font-mono text-sm text-gray-400">#{leader.rank}</span></div><Link href={`/profile?username=${encodeURIComponent(leader.username)}`} className="font-semibold text-gray-100 hover:text-cyan-300">{leader.username}</Link><Metric label="Total" value={leader.total_solved} strong /><Metric label="Hard" value={leader.by_difficulty.Hard ?? 0} tone="text-rose-300" /><Metric label="Medium" value={leader.by_difficulty.Medium ?? 0} tone="text-amber-300" /><Metric label="Easy" value={leader.by_difficulty.Easy ?? 0} tone="text-emerald-300" /><div className="text-xs text-gray-500"><span className="text-orange-300">{leader.by_track.pytorch ?? 0} PT</span><span className="mx-1.5">·</span><span className="text-cyan-300">{leader.by_track.gpu ?? 0} GPU</span></div></article>)}</div>{!ranking.length && <div className="p-10 text-center text-gray-500">No accounts found.</div>}</section>}
      </div>
    </main>
  );
}

function Metric({ label, value, tone = 'text-gray-200', strong = false }: { label: string; value: number; tone?: string; strong?: boolean }) {
  return <div><span className="mr-2 text-[10px] uppercase text-gray-600 md:hidden">{label}</span><span className={`${tone} ${strong ? 'text-lg font-semibold' : 'font-mono text-sm'}`}>{value}</span></div>;
}

function RankIcon({ rank }: { rank: number }) {
  if (rank === 1) return <Trophy className="h-5 w-5 text-amber-300" />;
  if (rank <= 3) return <Award className={`h-5 w-5 ${rank === 2 ? 'text-slate-300' : 'text-orange-400'}`} />;
  return <span className="h-5 w-5" />;
}
