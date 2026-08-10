"use client";

import Link from 'next/link';
import type { KeyboardEvent, ReactNode } from 'react';
import WorkspaceTrackSwitcher from './WorkspaceTrackSwitcher';
import type { WorkspaceTab } from '../lib/workspaceRoutes';

export type SharedWorkspaceTab = WorkspaceTab;

export function WorkspaceHeader({
  track,
  activeTab,
  selector,
  actions,
}: {
  track: 'pytorch' | 'gpu';
  activeTab: SharedWorkspaceTab;
  selector: ReactNode;
  actions: ReactNode;
}) {
  const position = activeTab === 'solution' ? 'solution' : activeTab === 'submissions' ? 'middle' : 'problem';
  return (
    <nav className="flex min-h-16 shrink-0 flex-wrap items-center justify-between gap-2 border-b border-[#353739] bg-[#202122] px-3 py-2 lg:flex-nowrap lg:gap-4 lg:px-5">
      <div className="contents lg:flex lg:min-w-0 lg:items-center lg:gap-3">
        <Link href="/dashboard" className="order-1 shrink-0 bg-gradient-to-r from-orange-400 to-cyan-400 bg-clip-text text-lg font-semibold tracking-[-0.02em] text-transparent lg:order-none">
          KernelForge
        </Link>
        <WorkspaceTrackSwitcher active={track} position={position} />
        {selector}
      </div>
      <div className="order-3 flex w-full shrink-0 items-center justify-end gap-2 lg:order-none lg:w-auto">
        {actions}
      </div>
    </nav>
  );
}

export function WorkspaceTabs({
  track,
  activeTab,
  onChange,
  submissionBadge,
}: {
  track: 'pytorch' | 'gpu';
  activeTab: SharedWorkspaceTab;
  onChange: (tab: SharedWorkspaceTab) => void;
  submissionBadge?: ReactNode;
}) {
  const tabs: Array<{ id: SharedWorkspaceTab; label: string }> = [
    { id: 'problem', label: 'Problem' },
    { id: 'submissions', label: 'Submissions' },
    { id: 'solution', label: 'Solution' },
  ];
  const activeClass = track === 'pytorch'
    ? 'border-orange-400 bg-[#171717] text-white'
    : 'border-cyan-400 bg-[#171717] text-white';

  const moveFocus = (event: KeyboardEvent<HTMLButtonElement>, tab: SharedWorkspaceTab) => {
    const current = tabs.findIndex(item => item.id === tab);
    let next = current;
    if (event.key === 'ArrowRight') next = (current + 1) % tabs.length;
    else if (event.key === 'ArrowLeft') next = (current - 1 + tabs.length) % tabs.length;
    else if (event.key === 'Home') next = 0;
    else if (event.key === 'End') next = tabs.length - 1;
    else return;
    event.preventDefault();
    onChange(tabs[next].id);
    document.getElementById(`${track}-tab-${tabs[next].id}`)?.focus();
  };

  return (
    <div className="grid shrink-0 grid-cols-3 border-b border-[#404040] bg-[#222]" role="tablist" aria-label={`${track === 'pytorch' ? 'PyTorch' : 'GPU Kernel'} workspace`}>
      {tabs.map(tab => (
        <button
          key={tab.id}
          type="button"
          role="tab"
          id={`${track}-tab-${tab.id}`}
          aria-controls={`${track}-workspace-panel`}
          aria-selected={activeTab === tab.id}
          tabIndex={activeTab === tab.id ? 0 : -1}
          onClick={() => onChange(tab.id)}
          onKeyDown={event => moveFocus(event, tab.id)}
          className={`min-w-0 border-b-2 border-transparent px-1 py-3 text-xs font-medium transition-colors xl:px-3 xl:text-sm ${activeTab === tab.id ? activeClass : 'text-gray-400 hover:text-gray-200'}`}
        >
          <span>{tab.label}</span>
          {tab.id === 'submissions' && submissionBadge}
        </button>
      ))}
    </div>
  );
}

export function CompactPaneToggle({
  track,
  pane,
  onChange,
}: {
  track: 'pytorch' | 'gpu';
  pane: 'lesson' | 'code';
  onChange: (pane: 'lesson' | 'code') => void;
}) {
  const activeClass = track === 'pytorch' ? 'bg-orange-500/15 text-orange-200' : 'bg-cyan-500/15 text-cyan-200';
  return (
    <div className="grid shrink-0 grid-cols-2 border-b border-[#404040] bg-[#202020] p-1" aria-label="Workspace pane">
      <button type="button" onClick={() => onChange('lesson')} aria-pressed={pane === 'lesson'} className={`rounded px-3 py-2 text-sm font-medium ${pane === 'lesson' ? activeClass : 'text-gray-400'}`}>Learn & inspect</button>
      <button type="button" onClick={() => onChange('code')} aria-pressed={pane === 'code'} className={`rounded px-3 py-2 text-sm font-medium ${pane === 'code' ? activeClass : 'text-gray-400'}`}>Write code</button>
    </div>
  );
}
