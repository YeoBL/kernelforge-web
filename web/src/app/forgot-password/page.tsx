"use client";

import Link from 'next/link';
import { FormEvent, useState } from 'react';
import { supabase } from '../../lib/supabase';

export default function ForgotPasswordPage() {
  const [email, setEmail] = useState('');
  const [message, setMessage] = useState('');
  const submit = async (event: FormEvent) => {
    event.preventDefault();
    const { error } = await supabase.auth.resetPasswordForEmail(email);
    setMessage(error?.message ?? 'If that account exists, a recovery link has been sent.');
  };
  return <main className="flex min-h-dvh items-center justify-center bg-[#121313] p-6 text-white"><div className="w-full max-w-md rounded-xl border border-[#383b3c] bg-[#1b1d1e] p-7"><p className="text-sm font-semibold uppercase tracking-[0.2em] text-cyan-300">Account recovery</p><h1 className="mt-3 text-3xl font-semibold">Reset your password</h1><p className="mt-2 text-sm leading-6 text-gray-500">We will email a single-use recovery link.</p><form onSubmit={submit} className="mt-7 space-y-4"><input required type="email" autoComplete="email" value={email} onChange={event => setEmail(event.target.value)} placeholder="you@example.com" className="w-full rounded-lg border border-[#414445] bg-[#151617] px-4 py-3 outline-none focus:border-cyan-500/60" /><button className="w-full rounded-lg bg-cyan-500 px-4 py-3 font-semibold text-[#061316] hover:bg-cyan-400">Send recovery link</button></form>{message && <p className="mt-4 rounded-lg border border-[#414445] p-3 text-sm text-gray-300">{message}</p>}<Link href="/login" className="mt-5 inline-block text-sm text-gray-500 hover:text-cyan-300">Back to sign in</Link></div></main>;
}
