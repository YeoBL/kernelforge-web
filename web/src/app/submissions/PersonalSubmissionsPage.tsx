"use client";

import Link from 'next/link';
import { Cloud, Cpu, LayoutDashboard, ListChecks, Zap } from 'lucide-react';
import ShutdownButton from '../ShutdownButton';
import SubmissionList from '../gpu/submissions/SubmissionList';

export default function PersonalSubmissionsPage() {
  return (
    <main className="h-dvh overflow-y-auto bg-[#151515] font-sans text-white [font-family:var(--font-geist-sans)]">
      <nav className="sticky top-0 z-30 flex min-h-16 items-center justify-between gap-3 border-b border-[#353739] bg-[#202122]/95 px-4 py-3 backdrop-blur lg:px-6">
        <div className="flex min-w-0 items-center gap-3">
          <Link href="/dashboard" className="shrink-0 bg-gradient-to-r from-orange-400 to-cyan-400 bg-clip-text text-lg font-semibold tracking-[-0.02em] text-transparent sm:text-xl">KernelForge</Link>
          <span className="hidden h-6 w-px bg-[#444] sm:block" />
          <span className="hidden items-center text-sm font-medium text-gray-300 sm:flex"><ListChecks className="mr-2 h-4 w-4 text-violet-300" />Submissions</span>
        </div>
        <div className="flex items-center gap-2">
          <ShutdownButton />
          <Link href="/dashboard" aria-label="Dashboard" title="Dashboard" className="flex h-9 items-center justify-center rounded-md border border-[#454545] bg-[#292a2b] px-2.5 text-sm text-gray-300 hover:bg-[#333537] sm:px-3"><LayoutDashboard className="h-4 w-4 sm:mr-2" /><span className="hidden sm:inline">Dashboard</span></Link>
          <Link href="/pytorch/problem" aria-label="PyTorch workspace" title="PyTorch workspace" className="flex h-9 items-center justify-center rounded-md border border-orange-500/25 bg-orange-500/10 px-2.5 text-sm font-medium text-orange-200 hover:bg-orange-500/20 sm:px-3"><Cpu className="h-4 w-4 sm:mr-2" /><span className="hidden lg:inline">PyTorch</span></Link>
          <Link href="/gpu/problem" aria-label="GPU workspace" title="GPU workspace" className="flex h-9 items-center justify-center rounded-md border border-cyan-500/25 bg-cyan-500/10 px-2.5 text-sm font-medium text-cyan-200 hover:bg-cyan-500/20 sm:px-3"><Zap className="h-4 w-4 sm:mr-2" /><span className="hidden lg:inline">GPU Kernels</span></Link>
        </div>
      </nav>

      <div className="mx-auto max-w-[92rem] px-4 py-6 sm:py-8 lg:px-8">
        <header className="mb-6 grid gap-5 rounded-2xl border border-[#34383a] bg-[linear-gradient(135deg,rgba(34,211,238,0.07),rgba(255,255,255,0.015)_48%)] p-5 sm:p-7 lg:grid-cols-[1fr_24rem] lg:items-center">
          <div><p className="text-xs font-semibold uppercase tracking-[0.2em] text-violet-300">Personal grading history</p><h1 className="mt-2 text-3xl font-semibold tracking-[-0.03em] sm:text-4xl">My submissions</h1><p className="mt-3 max-w-3xl text-sm leading-6 text-gray-400 sm:text-base sm:leading-7">Review your PyTorch test runs and GPU kernel submissions, inspect immutable source snapshots, and reopen the right workspace.</p></div>
          <div className="flex items-start rounded-xl border border-cyan-500/20 bg-[#111719]/70 p-4 text-sm leading-6 text-gray-300"><Cloud className="mr-3 mt-0.5 h-5 w-5 shrink-0 text-cyan-300" /><span>GPU jobs continue after you leave this page. PyTorch results are recorded as soon as their checker finishes.</span></div>
        </header>

        <SubmissionList showFilters />

        <footer className="mt-10 flex flex-wrap items-center justify-between gap-4 border-t border-[#353535] pt-6 text-xs text-gray-600"><span>Your sources and results are visible only to your account.</span><span className="inline-flex items-center"><Cpu className="mr-1.5 h-3.5 w-3.5" />Supabase history · Modal CPU and NVIDIA grading</span></footer>
      </div>
    </main>
  );
}
