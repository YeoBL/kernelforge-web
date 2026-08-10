"use client";

import { FormEvent, useState } from 'react';
import { useRouter } from 'next/navigation';
import { supabase } from '../../lib/supabase';

export default function ResetPasswordPage() {
  const router = useRouter();
  const [password, setPassword] = useState('');
  const [message, setMessage] = useState('');
  const submit = async (event: FormEvent) => {
    event.preventDefault();
    const { error } = await supabase.auth.updateUser({ password });
    if (error) setMessage(error.message);
    else router.replace('/dashboard/');
  };
  return <main className="flex min-h-dvh items-center justify-center bg-[#121313] p-6 text-white"><form onSubmit={submit} className="w-full max-w-md rounded-xl border border-[#383b3c] bg-[#1b1d1e] p-7"><p className="text-sm font-semibold uppercase tracking-[0.2em] text-cyan-300">Account recovery</p><h1 className="mt-3 text-3xl font-semibold">Choose a new password</h1><input required minLength={8} type="password" autoComplete="new-password" value={password} onChange={event => setPassword(event.target.value)} className="mt-7 w-full rounded-lg border border-[#414445] bg-[#151617] px-4 py-3 outline-none focus:border-cyan-500/60" placeholder="At least 8 characters" />{message && <p className="mt-4 text-sm text-rose-300">{message}</p>}<button className="mt-4 w-full rounded-lg bg-cyan-500 px-4 py-3 font-semibold text-[#061316] hover:bg-cyan-400">Update password</button></form></main>;
}
