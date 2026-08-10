export type WorkspaceTrack = 'pytorch' | 'gpu';
export type WorkspaceTab = 'problem' | 'submissions' | 'solution';

const WORKSPACE_TABS = new Set<WorkspaceTab>(['problem', 'submissions', 'solution']);

export function workspacePath(track: WorkspaceTrack, tab: WorkspaceTab, search = '') {
  const parameters = new URLSearchParams(search);
  parameters.delete('tab');
  const query = parameters.toString();
  return `/${track}/${tab}${query ? `?${query}` : ''}`;
}

export function workspaceTabFromLocation(track: WorkspaceTrack): WorkspaceTab | null {
  if (typeof window === 'undefined') return null;
  const segments = window.location.pathname.split('/').filter(Boolean);
  const pathTab = segments[0] === track ? segments[1] : undefined;
  if (WORKSPACE_TABS.has(pathTab as WorkspaceTab)) return pathTab as WorkspaceTab;
  const queryTab = new URLSearchParams(window.location.search).get('tab');
  return WORKSPACE_TABS.has(queryTab as WorkspaceTab) ? queryTab as WorkspaceTab : null;
}

export function replaceWorkspacePath(track: WorkspaceTrack, tab: WorkspaceTab) {
  if (typeof window === 'undefined') return;
  const target = workspacePath(track, tab, window.location.search);
  const current = `${window.location.pathname}${window.location.search}`;
  if (current !== target) window.history.replaceState(window.history.state, '', target);
}

export function pushWorkspacePath(track: WorkspaceTrack, tab: WorkspaceTab) {
  if (typeof window === 'undefined') return;
  const target = workspacePath(track, tab, window.location.search);
  const current = `${window.location.pathname}${window.location.search}`;
  if (current !== target) window.history.pushState(window.history.state, '', target);
}
