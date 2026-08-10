"use client";

import type { Session } from '@supabase/supabase-js';
import Link from 'next/link';
import { usePathname, useRouter } from 'next/navigation';
import { createContext, useCallback, useContext, useEffect, useMemo, useState } from 'react';
import { LogOut, Settings, UserRound } from 'lucide-react';
import { apiFetch, IS_WEB_DEPLOYMENT } from '../lib/api';
import { isSupabaseConfigured, supabase } from '../lib/supabase';

type Quota = { used: number; submission_limit: number; remaining: number };
type ApiUser = { id: string; email: string; username: string; is_admin: boolean; is_superadmin: boolean; quota: Quota; mode: 'local' | 'web' };
type AuthContextValue = {
  session: Session | null;
  user: ApiUser | null;
  loading: boolean;
  refreshUser: () => Promise<void>;
  signOut: () => Promise<void>;
};

const AuthContext = createContext<AuthContextValue | null>(null);

export function useAuth() {
  const value = useContext(AuthContext);
  if (!value) throw new Error('useAuth must be used inside AuthProvider');
  return value;
}

export default function AuthProvider({ children }: { children: React.ReactNode }) {
  const pathname = usePathname();
  const normalizedPathname = pathname.length > 1 ? pathname.replace(/\/$/, '') : pathname;
  const router = useRouter();
  const [session, setSession] = useState<Session | null>(null);
  const [user, setUser] = useState<ApiUser | null>(null);
  const [loading, setLoading] = useState(true);
  const authPath = ['/login', '/forgot-password', '/auth/callback', '/reset-password'].includes(normalizedPathname);
  const publicPath = authPath || ['/profile', '/leaderboard'].includes(normalizedPathname);

  const refreshUser = useCallback(async () => {
    try {
      const response = await apiFetch('/me');
      if (!response.ok) throw new Error('Unable to load account');
      setUser(await response.json());
    } catch {
      setUser(null);
    }
  }, []);

  useEffect(() => {
    if (!IS_WEB_DEPLOYMENT) {
      setSession(null);
      void refreshUser().finally(() => setLoading(false));
      return;
    }
    if (!isSupabaseConfigured) {
      setLoading(false);
      return;
    }
    let active = true;
    void supabase.auth.getSession().then(({ data }) => {
      if (!active) return;
      setSession(data.session);
      if (data.session) {
        // The signed Supabase session is enough to render protected pages and
        // authenticate API calls. Hydrate roles/quota in the background so a
        // Modal round trip never blocks the entire application shell.
        setUser({
          id: data.session.user.id,
          email: data.session.user.email ?? '',
          username: String(data.session.user.user_metadata?.username ?? data.session.user.email?.split('@')[0] ?? 'user'),
          is_admin: false,
          is_superadmin: false,
          quota: { used: 0, submission_limit: 0, remaining: 0 },
          mode: 'web',
        });
        setLoading(false);
        void refreshUser();
      } else setLoading(false);
    });
    const { data: listener } = supabase.auth.onAuthStateChange((event, nextSession) => {
      setSession(nextSession);
      if (nextSession) void refreshUser();
      else setUser(null);
      if (event === 'PASSWORD_RECOVERY') router.replace('/reset-password');
    });
    return () => {
      active = false;
      listener.subscription.unsubscribe();
    };
  }, [refreshUser, router]);

  useEffect(() => {
    if (!loading && IS_WEB_DEPLOYMENT && !session && !publicPath) {
      router.replace('/login');
    }
    if (!loading && session && normalizedPathname === '/login') router.replace('/dashboard');
  }, [authPath, loading, normalizedPathname, publicPath, router, session]);

  const signOut = useCallback(async () => {
    await supabase.auth.signOut();
    router.replace('/login');
  }, [router]);

  const value = useMemo(() => ({ session, user, loading, refreshUser, signOut }), [loading, refreshUser, session, signOut, user]);

  if (loading) {
    return <main className="flex h-dvh items-center justify-center bg-[#151515] text-gray-400">Loading KernelForge…</main>;
  }
  if (IS_WEB_DEPLOYMENT && !session && !publicPath) return null;

  return (
    <AuthContext.Provider value={value}>
      {children}
      {!authPath && <AccountDock />}
    </AuthContext.Provider>
  );
}

function AccountDock() {
  const { user, signOut } = useAuth();
  if (!IS_WEB_DEPLOYMENT || !user || user.quota.submission_limit === 0) return null;
  return (
    <div className="fixed bottom-4 right-4 z-[90] flex items-center gap-2 rounded-xl border border-[#454545] bg-[#202122]/95 px-3 py-2 text-xs text-gray-300 shadow-2xl backdrop-blur">
      <UserRound className="h-4 w-4 text-cyan-300" />
      <div className="hidden sm:block">
        <Link href={`/profile?username=${encodeURIComponent(user.username)}`} className="block max-w-48 truncate font-medium text-gray-100 hover:text-cyan-300">{user.username}</Link>
        <div className="text-[10px] text-gray-500">{user.quota.remaining} of {user.quota.submission_limit} submissions left</div>
      </div>
      {user.is_admin && <Link href="/admin" aria-label="Admin panel" title="Admin panel" className="rounded-md p-1.5 text-amber-300 hover:bg-white/5"><Settings className="h-4 w-4" /></Link>}
      <button type="button" onClick={() => void signOut()} aria-label="Sign out" title="Sign out" className="rounded-md p-1.5 text-gray-400 hover:bg-white/5 hover:text-white"><LogOut className="h-4 w-4" /></button>
    </div>
  );
}
