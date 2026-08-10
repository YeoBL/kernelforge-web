"use client";

import { useState } from 'react';
import { Power } from 'lucide-react';
import { apiFetch, IS_WEB_DEPLOYMENT } from '../lib/api';
import { useAuth } from './AuthProvider';

export default function ShutdownButton({ compact = false }: { compact?: boolean }) {
  const { user } = useAuth();
  const [isShuttingDown, setIsShuttingDown] = useState(false);
  const [error, setError] = useState('');

  const handleShutdown = async () => {
    const confirmed = window.confirm(
      'Shut down KernelForge? Your code is saved locally. Reopen KernelForge when you want to continue.',
    );
    if (!confirmed) return;

    setError('');
    setIsShuttingDown(true);
    try {
      const response = await apiFetch('/shutdown', {
        method: 'POST',
        headers: { 'X-KernelForge-Control': 'shutdown' },
      });
      if (!response.ok) throw new Error('Shutdown request was rejected');
    } catch {
      setIsShuttingDown(false);
      setError('Could not shut down KernelForge. Try the button again.');
    }
  };

  if (IS_WEB_DEPLOYMENT || !user?.is_admin) return null;

  return (
    <>
      <button
        type="button"
        onClick={handleShutdown}
        disabled={isShuttingDown}
        className={`flex h-9 items-center justify-center rounded-md border border-red-500/30 bg-red-950/15 font-sans text-sm font-medium text-red-300 transition-colors hover:border-red-500/50 hover:bg-red-950/40 hover:text-red-200 disabled:opacity-60 [font-family:var(--font-geist-sans)] ${compact ? 'w-9 p-0' : 'w-9 p-0 sm:w-auto sm:px-3'}`}
        title="Stop the KernelForge frontend and backend"
        aria-label="Shut down KernelForge"
      >
        <Power className={`h-4 w-4 ${compact ? '' : 'sm:mr-2'}`} />
        {!compact && <span className="hidden sm:inline">Shutdown</span>}
      </button>

      {error && (
        <div role="alert" className="fixed bottom-5 right-5 z-[100] max-w-sm rounded-lg border border-red-700 bg-red-950 px-4 py-3 text-sm text-red-200 shadow-2xl">
          {error}
        </div>
      )}

      {isShuttingDown && (
        <div className="fixed inset-0 z-[100] flex items-center justify-center bg-[#181818]/95 px-6" role="status" aria-live="assertive">
          <div className="max-w-md text-center">
            <Power className="w-12 h-12 mx-auto text-orange-400" />
            <h2 className="mt-5 text-2xl font-semibold text-white">KernelForge is shutting down</h2>
            <p className="mt-3 text-gray-400">
              Your work is saved locally. You can close this tab and reopen KernelForge whenever you want to continue.
            </p>
          </div>
        </div>
      )}
    </>
  );
}
