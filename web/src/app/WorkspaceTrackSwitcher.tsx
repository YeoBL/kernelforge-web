import Link from 'next/link';
import { Cpu, Zap } from 'lucide-react';

type WorkspaceTrack = 'pytorch' | 'gpu';
type WorkspacePosition = 'problem' | 'middle' | 'solution';

export default function WorkspaceTrackSwitcher({ active, position = 'problem' }: { active: WorkspaceTrack; position?: WorkspacePosition }) {
  const targetTab = position === 'middle'
    ? 'submissions'
    : position;
  const otherTrack = active === 'pytorch' ? 'gpu' : 'pytorch';
  const otherHref = `/${otherTrack}/${targetTab}`;
  const otherLabel = active === 'pytorch' ? 'Switch to GPU Kernels' : 'Switch to PyTorch';

  return (
    <>
      <Link
        href={otherHref}
        title={otherLabel}
        aria-label={otherLabel}
        className={`order-1 flex h-9 w-9 shrink-0 items-center justify-center rounded-md border transition-colors lg:order-none xl:hidden ${active === 'pytorch' ? 'border-cyan-500/20 bg-cyan-500/10 text-cyan-300 hover:bg-cyan-500/20' : 'border-orange-500/20 bg-orange-500/10 text-orange-300 hover:bg-orange-500/20'}`}
      >
        {active === 'pytorch' ? <Zap className="h-4 w-4" /> : <Cpu className="h-4 w-4" />}
      </Link>
      <div className="hidden h-9 shrink-0 items-center rounded-md border border-[#444] bg-[#1c1c1c] p-0.5 text-xs font-medium xl:flex">
        {active === 'pytorch' ? (
          <>
            <span className="flex h-8 items-center rounded bg-orange-500/15 px-3 text-orange-200"><Cpu className="mr-1.5 h-3.5 w-3.5" />PyTorch</span>
            <Link href={otherHref} className="flex h-8 items-center rounded px-3 text-gray-400 transition-colors hover:bg-white/5 hover:text-cyan-200"><Zap className="mr-1.5 h-3.5 w-3.5" />GPU Kernels</Link>
          </>
        ) : (
          <>
            <Link href={otherHref} className="flex h-8 items-center rounded px-3 text-gray-400 transition-colors hover:bg-white/5 hover:text-orange-200"><Cpu className="mr-1.5 h-3.5 w-3.5" />PyTorch</Link>
            <span className="flex h-8 items-center rounded bg-cyan-500/15 px-3 text-cyan-200"><Zap className="mr-1.5 h-3.5 w-3.5" />GPU Kernels</span>
          </>
        )}
      </div>
    </>
  );
}
