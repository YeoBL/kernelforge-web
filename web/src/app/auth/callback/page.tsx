"use client";

import { useEffect, useState } from 'react';
import { useRouter } from 'next/navigation';
import { supabase } from '../../../lib/supabase';

export default function AuthCallbackPage() {
  const router = useRouter();
  const [error, setError] = useState('');
  useEffect(() => {
    const complete = async () => {
      const search = new URLSearchParams(window.location.search);
      const code = search.get('code');
      const next = search.get('next') || '/dashboard/';
      if (!code) throw new Error('This sign-in link is incomplete or expired.');
      const { error: authError } = await supabase.auth.exchangeCodeForSession(code);
      if (authError) throw authError;
      router.replace(next.startsWith('/') ? next : '/dashboard/');
    };
    void complete().catch(authError => setError(authError instanceof Error ? authError.message : 'Sign-in failed.'));
  }, [router]);
  return <main className="flex min-h-dvh items-center justify-center bg-[#121313] p-6 text-gray-300">{error || 'Completing secure sign-in…'}</main>;
}
