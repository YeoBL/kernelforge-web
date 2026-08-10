export type GlossaryEntry = {
  term: string;
  aliases: string[];
  definition: string;
  example: string;
};

export const PROBLEM_GLOSSARY: Record<string, GlossaryEntry> = {
  'row-major': {
    term: 'Row-major storage',
    aliases: ['row-major', 'row major'],
    definition: 'A matrix is stored one complete row at a time in a flat buffer. Consecutive columns in the same row are adjacent in memory.',
    example: '$$A=\\begin{bmatrix}1&2&3\\\\4&5&6\\end{bmatrix}\\longrightarrow [1,2,3,4,5,6]$$\n\n$$\\operatorname{offset}(r,c)=rC+c$$',
  },
  'half-open': {
    term: 'Half-open range',
    aliases: ['half-open'],
    definition: 'A range includes its starting index but excludes its ending index. This makes its length equal to end − start.',
    example: '$$[2,5)=\\{2,3,4\\}$$',
  },
  csr: {
    term: 'Compressed sparse row (CSR)',
    aliases: ['CSR'],
    definition: 'A sparse-matrix layout that stores only nonzero values, their column indices, and an index into those arrays for the start of each row.',
    example: '$$\\mathrm{row\\_ptr}=[0,2,3]$$\n\nRow $0$ uses entries $0$ and $1$; row $1$ uses entry $2$.',
  },
  logits: {
    term: 'Logits',
    aliases: ['logits'],
    definition: 'Raw, unnormalized scores produced before a probability function such as softmax or sigmoid is applied.',
    example: '$$\\operatorname{softmax}([2,1,0])\\approx[0.665,0.245,0.090]$$',
  },
  atomic: {
    term: 'Atomic operation',
    aliases: ['atomic operation', 'atomic operations'],
    definition: 'A read-modify-write operation that completes as one indivisible update, preventing concurrent work items from overwriting one another.',
    example: '$$\\operatorname{atomicAdd}(\\mathrm{out},v)$$\n\nsafely accumulates concurrent contributions into the same address.',
  },
  coalescing: {
    term: 'Coalesced memory access',
    aliases: ['coalesced', 'coalescing'],
    definition: 'Neighboring GPU threads access neighboring memory addresses, allowing the hardware to combine their requests into fewer memory transactions.',
    example: 'Thread $t$ reads $x_t$, so threads $t,t+1,t+2,\\ldots$ read consecutive elements.',
  },
  reduction: {
    term: 'Reduction',
    aliases: ['reduction', 'reductions'],
    definition: 'An operation that combines many input values into fewer outputs, often one scalar per array or row.',
    example: '$$s=\\sum_{i=0}^{n-1}x_i$$',
  },
  stride: {
    term: 'Stride',
    aliases: ['stride', 'strides'],
    definition: 'The number of positions by which a window or index advances between consecutive outputs.',
    example: 'A width-$3$ window with stride $2$ starts at positions $0,2,4,\\ldots$.',
  },
  padding: {
    term: 'Padding',
    aliases: ['padding', 'zero padding'],
    definition: 'Extra boundary values treated as surrounding an input, commonly zeros, so a neighborhood operation can be defined at the edges.',
    example: '$$[1,2,3]\\xrightarrow{\\text{one zero on each side}}[0,1,2,3,0]$$',
  },
  broadcasting: {
    term: 'Broadcasting',
    aliases: ['broadcasting', 'broadcast'],
    definition: 'Reusing a lower-dimensional value across a compatible larger shape without explicitly copying it.',
    example: '$$[1,2,3]+10=[11,12,13]$$',
  },
  warp: {
    term: 'Warp',
    aliases: ['warp', 'warps'],
    definition: 'A group of 32 CUDA threads that the GPU schedules and executes together.',
    example: 'CUDA thread indices $0$ through $31$ normally form the first warp of a block.',
  },
  'shared-memory': {
    term: 'Shared memory',
    aliases: ['shared memory'],
    definition: 'Fast on-chip memory shared by all threads in one block. It is useful for reusing data and coordinating block-local work.',
    example: 'A block can load one tile from global memory into shared memory, synchronize, and reuse that tile across many calculations.',
  },
  synchronization: {
    term: 'Synchronization barrier',
    aliases: ['synchronization', 'synchronize', 'barrier', 'barriers'],
    definition: 'A coordination point that prevents participating threads from continuing until all of them have reached it.',
    example: '$$\\operatorname{syncthreads}()$$\n\nensures a shared-memory tile is fully written before any thread reads it.',
  },
  softmax: {
    term: 'Softmax',
    aliases: ['softmax'],
    definition: 'A function that converts a vector of scores into positive values that sum to one.',
    example: '$$p_i=\\frac{e^{x_i}}{\\sum_j e^{x_j}}$$',
  },
  embedding: {
    term: 'Embedding table',
    aliases: ['embedding table', 'embedding'],
    definition: 'A matrix whose rows are learned feature vectors. An integer token ID selects one row.',
    example: '$$\\mathrm{out}_{t,:}=E_{\\mathrm{token}_t,:}$$',
  },
};

type MarkdownNode = {
  type: string;
  value?: string;
  url?: string;
  children?: MarkdownNode[];
};

const aliasToSlug = Object.entries(PROBLEM_GLOSSARY)
  .flatMap(([slug, entry]) => entry.aliases.map(alias => ({ alias, slug })))
  .sort((left, right) => right.alias.length - left.alias.length);

const glossaryPattern = new RegExp(
  `\\b(${aliasToSlug.map(item => escapeRegExp(item.alias)).join('|')})\\b`,
  'gi',
);

function escapeRegExp(value: string) {
  return value.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
}

function glossarySlug(value: string) {
  const normalized = value.toLowerCase();
  return aliasToSlug.find(item => item.alias.toLowerCase() === normalized)?.slug;
}

function transformText(node: MarkdownNode): MarkdownNode[] {
  const value = node.value ?? '';
  const output: MarkdownNode[] = [];
  let cursor = 0;
  for (const match of value.matchAll(glossaryPattern)) {
    const index = match.index ?? 0;
    if (index > cursor) output.push({ type: 'text', value: value.slice(cursor, index) });
    const slug = glossarySlug(match[0]);
    output.push(slug
      ? { type: 'link', url: `#term-${slug}`, children: [{ type: 'text', value: match[0] }] }
      : { type: 'text', value: match[0] });
    cursor = index + match[0].length;
  }
  if (cursor < value.length) output.push({ type: 'text', value: value.slice(cursor) });
  return output.length ? output : [node];
}

function visit(node: MarkdownNode, protectedParent = false) {
  const protectedNode = protectedParent || ['link', 'code', 'inlineCode', 'math', 'inlineMath'].includes(node.type);
  if (!node.children || protectedNode) return;
  node.children = node.children.flatMap(child => {
    if (child.type === 'text') return transformText(child);
    visit(child, protectedNode);
    return [child];
  });
}

export function remarkProblemGlossary() {
  return (tree: MarkdownNode) => visit(tree);
}
