"use client";

import Link from 'next/link';
import { ArrowLeft, Cloud, DollarSign, Gauge, History, ShieldCheck, Users } from 'lucide-react';
import { useEffect, useState } from 'react';
import { useAuth } from '../AuthProvider';
import { apiFetch, responseError } from '../../lib/api';

type Overview = {
  users: number;
  admins: number;
  superadmins: number;
  monthly_quota_used: number;
  monthly_submissions: number;
  active_submissions: number;
  accepted_submissions: number;
  month: string;
};
type Costs = { analytics?: { months?: Array<{ month: string; gross_estimated_usd: number; personal_submission_count: number; gpu_usd: number; cpu_usd: number; memory_usd: number }> } };
type AdminUser = {
  id: string;
  username: string;
  email: string;
  is_admin: boolean;
  is_superadmin: boolean;
  monthly_submission_limit: number;
  suspended_at?: string | null;
  created_at: string;
};
type AuditEvent = {
  id: number;
  action: string;
  target_type: string;
  target_id?: string | null;
  actor_username?: string | null;
  target_username?: string | null;
  details: Record<string, unknown>;
  created_at: string;
};

export default function AdminPage() {
  const { user } = useAuth();
  const [overview, setOverview] = useState<Overview | null>(null);
  const [costs, setCosts] = useState<Costs | null>(null);
  const [users, setUsers] = useState<AdminUser[]>([]);
  const [events, setEvents] = useState<AuditEvent[]>([]);
  const [error, setError] = useState('');

  useEffect(() => {
    if (!user?.is_admin) return;
    let cancelled = false;
    const read = async (path: string) => {
      for (let attempt = 0; attempt < 2; attempt += 1) {
        const response = await apiFetch(path);
        if (response.ok) return response.json();
        if (attempt === 0 && response.status >= 500) await new Promise(resolve => window.setTimeout(resolve, 750));
        else throw new Error(`${path} returned ${response.status}`);
      }
    };
    void (async () => {
      let failed = false;
      const load = async (path: string, apply: (payload: Record<string, unknown>) => void) => {
        try {
          const payload = await read(path);
          if (!cancelled) apply(payload as Record<string, unknown>);
        } catch {
          failed = true;
        }
      };
      await load('/admin/overview', payload => setOverview(payload as unknown as Overview));
      await load('/gpu/cloud/modal/costs', payload => setCosts(payload as unknown as Costs));
      await load('/admin/users', payload => setUsers((payload.users ?? []) as AdminUser[]));
      if (user.is_superadmin) {
        await load('/admin/audit-log?limit=50', payload => setEvents((payload.events ?? []) as AuditEvent[]));
      }
      if (!cancelled) setError(failed ? 'Some administrative data could not be refreshed. The available controls remain usable.' : '');
    })();
    return () => { cancelled = true; };
  }, [user?.is_admin, user?.is_superadmin]);

  const refreshAudit = async () => {
    if (!user?.is_superadmin) return;
    const audit = await apiFetch('/admin/audit-log?limit=50');
    if (audit.ok) setEvents((await audit.json()).events ?? []);
  };

  const updateUser = async (target: AdminUser, changes: Record<string, unknown>) => {
    const response = await apiFetch(`/admin/users/${target.id}`, { method: 'PATCH', body: JSON.stringify(changes) });
    if (!response.ok) {
      setError(await responseError(response, 'The account update was rejected.'));
      return;
    }
    const updated = await response.json();
    setUsers(previous => previous.map(item => item.id === target.id ? updated : item));
    setError('');
    await refreshAudit();
  };

  if (!user?.is_admin) return <main className="flex h-dvh items-center justify-center bg-[#151515] text-gray-400">Administrator access required.</main>;
  const month = costs?.analytics?.months?.[0];

  return (
    <main className="h-dvh overflow-y-auto bg-[#151515] text-white">
      <nav className="sticky top-0 z-20 flex items-center justify-between border-b border-[#353739] bg-[#202122]/95 px-5 py-4 backdrop-blur">
        <div className="flex items-center gap-3"><ShieldCheck className="h-5 w-5 text-amber-300" /><span className="font-semibold">KernelForge administration</span><span className="rounded-full border border-amber-500/25 bg-amber-500/10 px-2 py-0.5 text-[10px] font-semibold uppercase tracking-wide text-amber-200">{user.is_superadmin ? 'Superadmin' : 'Administrator'}</span></div>
        <Link href="/dashboard" className="inline-flex items-center text-sm text-gray-400 hover:text-white"><ArrowLeft className="mr-2 h-4 w-4" />Dashboard</Link>
      </nav>

      <div className="mx-auto max-w-6xl px-5 py-10">
        <p className="text-sm font-semibold uppercase tracking-[0.2em] text-amber-300">Private operations</p>
        <h1 className="mt-2 text-4xl font-semibold tracking-tight">Usage and infrastructure</h1>
        <p className="mt-3 max-w-3xl text-gray-400">Administrators manage usage and ordinary accounts. Superadmins additionally control administrator roles and review the immutable administrative audit trail.</p>
        {error && <div className="mt-6 rounded-lg border border-rose-500/30 bg-rose-500/10 p-4 text-rose-200">{error}</div>}

        <section className="mt-8 grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
          <Card icon={<Users />} label="Users" value={overview ? String(overview.users) : '—'} detail={`${overview?.admins ?? 0} administrators · ${overview?.superadmins ?? 0} superadmin`} />
          <Card icon={<Gauge />} label="Quota used" value={overview ? String(overview.monthly_quota_used) : '—'} detail={overview?.month ?? 'Current month'} />
          <Card icon={<Cloud />} label="Cloud submissions" value={overview ? String(overview.monthly_submissions) : '—'} detail={`${overview?.active_submissions ?? 0} active`} />
          <Card icon={<DollarSign />} label="Estimated Modal cost" value={month ? `$${month.gross_estimated_usd.toFixed(4)}` : '—'} detail={month ? `${month.personal_submission_count} graded runs` : 'Current month'} />
        </section>

        <section className="mt-8 rounded-xl border border-[#3d3d3d] bg-[#202020] p-6">
          <h2 className="text-lg font-semibold">Operational controls</h2>
          <div className="mt-4 grid gap-4 md:grid-cols-3">
            <div className="rounded-lg border border-[#393939] bg-[#181818] p-4"><p className="font-medium">Submission visibility</p><p className="mt-2 text-sm leading-6 text-gray-500">Administrators may inspect the global submissions view for moderation and support.</p><Link href="/admin/submissions" className="mt-3 inline-block text-sm text-amber-300 hover:text-amber-200">Open all users’ submissions</Link></div>
            <div className="rounded-lg border border-[#393939] bg-[#181818] p-4"><p className="font-medium">Solve leaderboard</p><p className="mt-2 text-sm leading-6 text-gray-500">Compare overall progress across accounts, with harder solves used as tiebreakers.</p><Link href="/leaderboard" className="mt-3 inline-block text-sm text-amber-300 hover:text-amber-200">Open public leaderboard</Link></div>
            <div className="rounded-lg border border-[#393939] bg-[#181818] p-4"><p className="font-medium">Role security</p><p className="mt-2 text-sm leading-6 text-gray-500">{user.is_superadmin ? 'You may promote and demote ordinary administrators. The superadmin account remains protected.' : 'Administrator role changes and the audit trail are restricted to superadmins.'}</p></div>
          </div>
        </section>

        <section className="mt-8 overflow-hidden rounded-xl border border-[#3d3d3d] bg-[#202020]">
          <div className="border-b border-[#393939] p-6"><h2 className="text-lg font-semibold">Accounts and quotas</h2><p className="mt-1 text-sm text-gray-500">Server-enforced roles, monthly limits, and suspensions.</p></div>
          <div className="overflow-x-auto">
            <table className="w-full min-w-[760px] text-left text-sm">
              <thead className="bg-[#191919] text-xs uppercase tracking-wide text-gray-500"><tr><th className="px-5 py-3">Account</th><th className="px-5 py-3">Role</th><th className="px-5 py-3">Monthly limit</th><th className="px-5 py-3">Status</th></tr></thead>
              <tbody className="divide-y divide-[#353535]">
                {users.map(account => {
                  const protectedQuota = !user.is_superadmin && account.is_admin;
                  const protectedStatus = account.is_superadmin || (!user.is_superadmin && account.is_admin);
                  return <tr key={account.id}>
                    <td className="px-5 py-4"><Link href={`/profile?username=${encodeURIComponent(account.username)}`} className="font-medium text-gray-100 hover:text-cyan-300">{account.username}</Link><p className="mt-1 text-xs text-gray-500">{account.email}</p><p className="mt-1 font-mono text-[10px] text-gray-700">{account.id.slice(0, 12)}</p></td>
                    <td className="px-5 py-4"><RoleControl account={account} canManageRoles={user.is_superadmin} onChange={isAdmin => void updateUser(account, { is_admin: isAdmin })} /></td>
                    <td className="px-5 py-4"><input aria-label={`Monthly limit for ${account.username}`} disabled={protectedQuota} type="number" min="1" value={account.monthly_submission_limit} onChange={event => setUsers(previous => previous.map(item => item.id === account.id ? { ...item, monthly_submission_limit: Number(event.target.value) } : item))} onBlur={event => void updateUser(account, { monthly_submission_limit: Number(event.currentTarget.value) })} className="w-24 rounded border border-[#484848] bg-[#171717] px-3 py-1.5 disabled:cursor-not-allowed disabled:opacity-40" /></td>
                    <td className="px-5 py-4"><button disabled={protectedStatus} className={`rounded px-3 py-1.5 text-xs disabled:cursor-not-allowed disabled:opacity-40 ${account.suspended_at ? 'bg-rose-500/15 text-rose-200' : 'bg-emerald-500/10 text-emerald-200'}`} onClick={() => void updateUser(account, { suspended: !account.suspended_at })}>{account.suspended_at ? 'Suspended' : 'Active'}</button></td>
                  </tr>;
                })}
              </tbody>
            </table>
          </div>
        </section>

        {user.is_superadmin && (
          <section className="mt-8 rounded-xl border border-amber-500/20 bg-[#202020] p-6">
            <div className="flex items-center gap-2"><History className="h-5 w-5 text-amber-300" /><div><h2 className="text-lg font-semibold">Administrative audit log</h2><p className="mt-1 text-sm text-gray-500">Visible only to superadmins.</p></div></div>
            <div className="mt-4 divide-y divide-[#353535]">
              {events.length ? events.map(event => {
                const description = describeAuditEvent(event);
                return <article key={event.id} className="flex flex-wrap items-start justify-between gap-3 py-4 text-sm"><div><p className="font-medium text-gray-100">{description.title}</p>{description.details.length > 0 && <ul className="mt-1 space-y-0.5 text-xs text-gray-500">{description.details.map(detail => <li key={detail}>{detail}</li>)}</ul>}</div><time className="shrink-0 text-xs text-gray-500">{new Date(event.created_at).toLocaleString()}</time></article>;
              }) : <p className="py-4 text-sm text-gray-500">No administrative changes recorded yet.</p>}
            </div>
          </section>
        )}
      </div>
    </main>
  );
}

function RoleControl({ account, canManageRoles, onChange }: { account: AdminUser; canManageRoles: boolean; onChange: (isAdmin: boolean) => void }) {
  const label = account.is_superadmin ? 'Superadmin' : account.is_admin ? 'Administrator' : 'User';
  if (!canManageRoles || account.is_superadmin) {
    return <span className={`rounded border px-3 py-1.5 text-xs ${account.is_superadmin ? 'border-amber-500/30 bg-amber-500/10 text-amber-200' : 'border-[#484848] text-gray-300'}`}>{label}</span>;
  }
  return (
    <select
      aria-label={`Role for ${account.username}`}
      className="rounded border border-[#484848] bg-[#171717] px-3 py-1.5 text-xs text-gray-200 outline-none focus:border-amber-400 focus:ring-2 focus:ring-amber-400/20"
      value={account.is_admin ? 'administrator' : 'user'}
      onChange={event => {
        const nextIsAdmin = event.target.value === 'administrator';
        if (nextIsAdmin === account.is_admin) return;
        const nextRole = nextIsAdmin ? 'administrator' : 'user';
        if (window.confirm(`Change ${account.username}'s role from ${label.toLowerCase()} to ${nextRole}?`)) {
          onChange(nextIsAdmin);
        } else {
          event.target.value = account.is_admin ? 'administrator' : 'user';
        }
      }}
    >
      <option value="user">User</option>
      <option value="administrator">Administrator</option>
    </select>
  );
}

function describeAuditEvent(event: AuditEvent) {
  const actor = event.actor_username || String(event.details.actor_username || 'An administrator');
  const target = event.target_username || String(event.details.target_username || event.target_id?.slice(0, 12) || 'an account');
  const titles: Record<string, string> = {
    administrator_promoted: `${actor} promoted ${target} to administrator`,
    administrator_demoted: `${actor} demoted ${target} to user`,
    user_quota_updated: `${actor} changed ${target}’s monthly quota`,
    user_suspended: `${actor} suspended ${target}`,
    user_reactivated: `${actor} reactivated ${target}`,
    user_settings_updated: `${actor} updated settings for ${target}`,
  };
  const rawChanges = event.details.changes;
  const changes = rawChanges && typeof rawChanges === 'object' ? rawChanges as Record<string, unknown> : event.details;
  const labels: Record<string, string> = {
    monthly_submission_limit: 'Monthly submission limit',
    role: 'Role',
    status: 'Status',
    is_admin: 'Administrator role',
    suspended_at: 'Suspension',
  };
  const details = Object.entries(changes)
    .filter(([key]) => !['actor_username', 'target_username'].includes(key))
    .map(([key, value]) => {
      if (value && typeof value === 'object' && ('from' in value || 'to' in value)) {
        const change = value as { from?: unknown; to?: unknown };
        return `${labels[key] ?? humanize(key)}: ${formatAuditValue(change.from)} → ${formatAuditValue(change.to)}`;
      }
      return `${labels[key] ?? humanize(key)}: ${formatAuditValue(value)}`;
    });
  return { title: titles[event.action] ?? `${actor} ${humanize(event.action)} ${target}`, details };
}

function humanize(value: string) {
  return value.replaceAll('_', ' ').replace(/^./, character => character.toUpperCase());
}

function formatAuditValue(value: unknown) {
  if (value === null || value === undefined || value === '') return 'none';
  if (typeof value === 'boolean') return value ? 'enabled' : 'disabled';
  return String(value);
}

function Card({ icon, label, value, detail }: { icon: React.ReactNode; label: string; value: string; detail: string }) {
  return <article className="rounded-xl border border-[#3d3d3d] bg-[#202020] p-5"><div className="flex h-9 w-9 items-center justify-center rounded-lg bg-amber-500/10 text-amber-300 [&>svg]:h-4 [&>svg]:w-4">{icon}</div><p className="mt-4 text-xs font-semibold uppercase tracking-wide text-gray-500">{label}</p><p className="mt-2 text-2xl font-semibold">{value}</p><p className="mt-1 text-xs text-gray-600">{detail}</p></article>;
}
