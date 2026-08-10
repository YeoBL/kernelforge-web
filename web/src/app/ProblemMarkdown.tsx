"use client";

import { BookOpen, X } from 'lucide-react';
import { useEffect, useState } from 'react';
import ReactMarkdown, { type Components } from 'react-markdown';
import rehypeKatex from 'rehype-katex';
import remarkGfm from 'remark-gfm';
import remarkMath from 'remark-math';
import { PROBLEM_GLOSSARY, remarkProblemGlossary } from '../lib/problemGlossary';

export default function ProblemMarkdown({ children, className = '' }: { children: string; className?: string }) {
  const [activeTerm, setActiveTerm] = useState<string | null>(null);
  const entry = activeTerm ? PROBLEM_GLOSSARY[activeTerm] : null;

  useEffect(() => {
    if (!entry) return;
    const closeOnEscape = (event: KeyboardEvent) => {
      if (event.key === 'Escape') setActiveTerm(null);
    };
    window.addEventListener('keydown', closeOnEscape);
    return () => window.removeEventListener('keydown', closeOnEscape);
  }, [entry]);

  const components: Components = {
    a: ({ href, children: linkChildren }) => {
      const slug = href?.startsWith('#term-') ? href.slice('#term-'.length) : null;
      if (slug && PROBLEM_GLOSSARY[slug]) {
        return <button type="button" onClick={() => setActiveTerm(slug)} className="inline-flex items-baseline gap-1 border-b border-dotted border-cyan-400/70 text-cyan-300 transition hover:border-cyan-200 hover:text-cyan-200" aria-label={`Explain ${PROBLEM_GLOSSARY[slug].term}`}><span>{linkChildren}</span><BookOpen className="relative top-0.5 h-3 w-3 shrink-0" /></button>;
      }
      return <a href={href} className="text-cyan-300 underline decoration-cyan-400/40 underline-offset-2 hover:text-cyan-200">{linkChildren}</a>;
    },
  };

  return (
    <>
      <div className={className}>
        <ReactMarkdown components={components} remarkPlugins={[remarkGfm, remarkMath, remarkProblemGlossary]} rehypePlugins={[rehypeKatex]}>{children}</ReactMarkdown>
      </div>
      {entry && (
        <div className="fixed inset-0 z-[120] flex items-center justify-center bg-black/70 p-4 backdrop-blur-sm" role="presentation" onMouseDown={() => setActiveTerm(null)}>
          <section role="dialog" aria-modal="true" aria-labelledby="glossary-term-title" className="w-full max-w-lg rounded-2xl border border-cyan-500/25 bg-[#202122] p-5 text-gray-100 shadow-2xl" onMouseDown={event => event.stopPropagation()}>
            <header className="flex items-start justify-between gap-4">
              <div><p className="text-xs font-semibold uppercase tracking-[0.18em] text-cyan-300">Problem glossary</p><h2 id="glossary-term-title" className="mt-1 text-xl font-semibold">{entry.term}</h2></div>
              <button type="button" onClick={() => setActiveTerm(null)} className="rounded-lg p-2 text-gray-500 hover:bg-white/5 hover:text-white" aria-label="Close explanation"><X className="h-5 w-5" /></button>
            </header>
            <p className="mt-4 text-sm leading-6 text-gray-300">{entry.definition}</p>
            <div className="mt-4 rounded-lg border border-[#414141] bg-[#161616] p-4"><p className="text-[11px] font-semibold uppercase tracking-wide text-gray-500">Example</p><div className="mt-2 text-sm leading-6 text-gray-300 [&>p:last-child]:mb-0"><ReactMarkdown remarkPlugins={[remarkGfm, remarkMath]} rehypePlugins={[rehypeKatex]}>{entry.example}</ReactMarkdown></div></div>
          </section>
        </div>
      )}
    </>
  );
}
