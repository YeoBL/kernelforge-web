"use client";

import { FormEvent, useState } from 'react';
import Link from 'next/link';
import { Cpu, LockKeyhole, Mail, Trophy, UserRound, Zap } from 'lucide-react';
import { apiFetch, responseError } from '../../lib/api';
import { isSupabaseConfigured, supabase } from '../../lib/supabase';

export default function LoginPage() {
  const [mode, setMode] = useState<'signin' | 'signup'>('signin');
  const [identifier, setIdentifier] = useState('');
  const [username, setUsername] = useState('');
  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [pending, setPending] = useState(false);
  const [message, setMessage] = useState('');

  const submit = async (event: FormEvent) => {
    event.preventDefault();
    setPending(true);
    setMessage('');
    try {
      if (mode === 'signin') {
        const response = await apiFetch('/auth/sign-in', {
          method: 'POST',
          body: JSON.stringify({ identifier, password }),
        });
        if (!response.ok) throw new Error(await responseError(response, 'Sign-in failed.'));
        const session = await response.json();
        const result = await supabase.auth.setSession({
          access_token: session.access_token,
          refresh_token: session.refresh_token,
        });
        if (result.error) throw result.error;
      } else {
        const normalizedUsername = username.trim().toLowerCase();
        const result = await supabase.auth.signUp({
          email: email.trim().toLowerCase(),
          password,
          options: { data: { username: normalizedUsername } },
        });
        if (result.error) throw result.error;
        if (!result.data.session) setMessage('Check your email to confirm your account, then sign in with your email or username.');
      }
    } catch (error) {
      const detail = error instanceof Error ? error.message : 'Authentication failed.';
      setMessage(detail.includes('Database error saving new user') ? 'That email or username is already in use.' : detail);
    } finally {
      setPending(false);
    }
  };

  return (
    <main className="grid min-h-dvh bg-[#121313] text-white lg:grid-cols-[1.1fr_0.9fr]">
      <section className="relative hidden overflow-hidden border-r border-[#303334] p-12 lg:flex lg:flex-col lg:justify-between">
        <div className="absolute inset-0 bg-[radial-gradient(circle_at_18%_20%,rgba(249,115,22,0.18),transparent_36%),radial-gradient(circle_at_78%_72%,rgba(34,211,238,0.16),transparent_38%)]" />
        <div className="relative text-2xl font-semibold"><span className="text-orange-400">Kernel</span><span className="text-cyan-300">Forge</span></div>
        <div className="relative max-w-xl">
          <p className="text-sm font-semibold uppercase tracking-[0.24em] text-cyan-300">Learn by building</p>
          <h1 className="mt-4 text-5xl font-semibold leading-tight tracking-[-0.04em]">From tensor operations to production GPU kernels.</h1>
          <p className="mt-6 max-w-lg text-lg leading-8 text-gray-400">Practice PyTorch fundamentals, explore seven GPU programming dialects, and verify kernels on isolated NVIDIA hardware.</p>
          <div className="mt-9 flex gap-3 text-sm text-gray-300"><span className="inline-flex items-center rounded-lg border border-orange-500/20 bg-orange-500/10 px-3 py-2"><Cpu className="mr-2 h-4 w-4 text-orange-300" />PyTorch track</span><span className="inline-flex items-center rounded-lg border border-cyan-500/20 bg-cyan-500/10 px-3 py-2"><Zap className="mr-2 h-4 w-4 text-cyan-300" />GPU kernels</span></div>
        </div>
        <p className="relative text-xs text-gray-600">Each account includes 100 grading submissions per month.</p>
      </section>
      <section className="flex items-center justify-center p-6 sm:p-10">
        <div className="w-full max-w-md">
          <div className="mb-9 lg:hidden"><span className="text-2xl font-semibold text-orange-400">Kernel</span><span className="text-2xl font-semibold text-cyan-300">Forge</span></div>
          <p className="text-sm font-semibold uppercase tracking-[0.2em] text-cyan-300">{mode === 'signin' ? 'Welcome back' : 'Create your account'}</p>
          <h2 className="mt-3 text-3xl font-semibold tracking-tight">{mode === 'signin' ? 'Sign in to continue' : 'Start forging kernels'}</h2>
          <p className="mt-2 text-sm leading-6 text-gray-500">Your submissions and grading history remain private to your account.</p>
          {!isSupabaseConfigured && <div className="mt-6 rounded-lg border border-rose-500/30 bg-rose-500/10 p-3 text-sm text-rose-200">Authentication environment variables are missing.</div>}
          <form onSubmit={submit} className="mt-8 space-y-4">
            {mode === 'signin' ? (
              <label className="block"><span className="mb-2 block text-sm text-gray-300">Username or email</span><span className="flex items-center rounded-lg border border-[#414445] bg-[#1d1f20] px-3 focus-within:border-cyan-500/60"><UserRound className="h-4 w-4 text-gray-600" /><input required type="text" autoComplete="username" value={identifier} onChange={event => setIdentifier(event.target.value)} className="w-full bg-transparent px-3 py-3 outline-none placeholder:text-gray-700" placeholder="username or you@example.com" /></span></label>
            ) : (
              <>
                <label className="block"><span className="mb-2 block text-sm text-gray-300">Username</span><span className="flex items-center rounded-lg border border-[#414445] bg-[#1d1f20] px-3 focus-within:border-cyan-500/60"><UserRound className="h-4 w-4 text-gray-600" /><input required minLength={3} maxLength={30} pattern="[A-Za-z0-9_]+" type="text" autoComplete="username" value={username} onChange={event => setUsername(event.target.value)} className="w-full bg-transparent px-3 py-3 outline-none placeholder:text-gray-700" placeholder="3–30 letters, numbers, or underscores" /></span></label>
                <label className="block"><span className="mb-2 block text-sm text-gray-300">Email</span><span className="flex items-center rounded-lg border border-[#414445] bg-[#1d1f20] px-3 focus-within:border-cyan-500/60"><Mail className="h-4 w-4 text-gray-600" /><input required type="email" autoComplete="email" value={email} onChange={event => setEmail(event.target.value)} className="w-full bg-transparent px-3 py-3 outline-none placeholder:text-gray-700" placeholder="you@example.com" /></span></label>
              </>
            )}
            <label className="block"><span className="mb-2 block text-sm text-gray-300">Password</span><span className="flex items-center rounded-lg border border-[#414445] bg-[#1d1f20] px-3 focus-within:border-cyan-500/60"><LockKeyhole className="h-4 w-4 text-gray-600" /><input required minLength={8} type="password" autoComplete={mode === 'signin' ? 'current-password' : 'new-password'} value={password} onChange={event => setPassword(event.target.value)} className="w-full bg-transparent px-3 py-3 outline-none placeholder:text-gray-700" placeholder="At least 8 characters" /></span></label>
            {message && <div role="status" className="rounded-lg border border-[#454849] bg-[#1c1e1f] p-3 text-sm text-gray-300">{message}</div>}
            <button disabled={pending || !isSupabaseConfigured} className="w-full rounded-lg bg-cyan-500 px-4 py-3 font-semibold text-[#061316] transition hover:bg-cyan-400 disabled:cursor-not-allowed disabled:opacity-50">{pending ? 'Please wait…' : mode === 'signin' ? 'Sign in' : 'Create account'}</button>
          </form>
          <button type="button" onClick={() => { setMode(value => value === 'signin' ? 'signup' : 'signin'); setMessage(''); }} className="mt-6 text-sm text-gray-400 hover:text-cyan-300">{mode === 'signin' ? 'New to KernelForge? Create an account' : 'Already have an account? Sign in'}</button>
          {mode === 'signin' && <Link href="/forgot-password" className="ml-5 text-sm text-gray-500 hover:text-cyan-300">Forgot password?</Link>}
          <Link href="/leaderboard" className="mt-7 flex w-fit items-center text-sm text-amber-300 hover:text-amber-200"><Trophy className="mr-2 h-4 w-4" />View public leaderboard</Link>
        </div>
      </section>
    </main>
  );
}
