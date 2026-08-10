"use client";

import Link from 'next/link';
import { ArrowLeft, Cloud, LayoutDashboard, ShieldCheck } from 'lucide-react';
import { useAuth } from '../../AuthProvider';
import SubmissionList from '../../gpu/submissions/SubmissionList';

export default function AdminSubmissionsPage() {
  const { user } = useAuth();
  if (!user?.is_admin) {
    return <main className="flex h-dvh items-center justify-center bg-[#151515] text-gray-400">Administrator access required.</main>;
  }

  return (
    <main className="h-dvh overflow-y-auto bg-[#17150f] font-sans text-white [font-family:var(--font-geist-sans)]">
      <nav className="sticky top-0 z-30 flex min-h-16 items-center justify-between gap-3 border-b border-amber-500/20 bg-[#211e18]/95 px-4 py-3 backdrop-blur lg:px-6">
        <div className="flex min-w-0 items-center gap-3"><ShieldCheck className="h-5 w-5 text-amber-300" /><span className="font-semibold text-amber-50">All users’ submissions</span></div>
        <div className="flex items-center gap-2"><Link href="/admin" className="inline-flex h-9 items-center rounded-md border border-amber-500/25 bg-amber-500/10 px-3 text-sm text-amber-200 hover:bg-amber-500/20"><ArrowLeft className="mr-2 h-4 w-4" />Admin</Link><Link href="/dashboard" aria-label="Dashboard" className="inline-flex h-9 items-center rounded-md border border-[#4a453b] bg-[#29261f] px-3 text-sm text-gray-300 hover:bg-[#333027]"><LayoutDashboard className="mr-2 h-4 w-4" />Dashboard</Link></div>
      </nav>

      <div className="mx-auto max-w-[96rem] px-4 py-6 sm:py-8 lg:px-8">
        <header className="mb-6 grid gap-5 rounded-2xl border border-amber-500/30 bg-[linear-gradient(135deg,rgba(245,158,11,0.14),rgba(255,255,255,0.015)_52%)] p-5 sm:p-7 lg:grid-cols-[1fr_25rem] lg:items-center">
          <div><p className="text-xs font-semibold uppercase tracking-[0.2em] text-amber-300">Administrator view</p><h1 className="mt-2 text-3xl font-semibold tracking-[-0.03em] sm:text-4xl">All users’ submissions</h1><p className="mt-3 max-w-3xl text-sm leading-6 text-gray-400 sm:text-base sm:leading-7">Review submissions across every account for moderation and support. Owner usernames are shown on every result.</p><Link href="/submissions" className="mt-4 inline-flex rounded-lg border border-[#565047] bg-black/15 px-3 py-2 text-sm font-medium text-gray-200 hover:bg-black/25">Open my submissions instead</Link></div>
          <div className="flex items-start rounded-xl border border-amber-500/20 bg-amber-950/20 p-4 text-sm leading-6 text-gray-300"><Cloud className="mr-3 mt-0.5 h-5 w-5 shrink-0 text-amber-300" /><span>This is a privileged cross-account view. Emails remain confined to the administrator account table.</span></div>
        </header>

        <SubmissionList showFilters showOwners requestAll />
      </div>
    </main>
  );
}
