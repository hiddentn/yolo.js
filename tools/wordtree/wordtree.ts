export type WordTree = {
  synsets: string[];
  parent: number[];
  child: number[]; // first child group index, or -1 for a leaf
  groups: { start: number; end: number }[];
};

// tree.c:read_tree groups adjacent children of the same parent. Group 0
// contains all roots. Parent indices refer to rows, independent of names.
export function parseTree(text: string): WordTree {
  const tree: WordTree = { synsets: [], parent: [], child: [], groups: [] };
  const seen = new Set<string>();
  for (const line of text.trim().split(/\r?\n/)) {
    const id = tree.parent.length;
    const match = /^(\S+)\s+(-?\d+)$/.exec(line.trim());
    if (!match) throw new Error(`Invalid tree row ${id}`);
    const [, synset, value] = match;
    const parent = Number(value);
    if (parent < -1 || parent >= id) throw new Error(`Invalid parent at row ${id}`);
    if (seen.has(synset)) throw new Error(`Duplicate synset ${synset}`);
    seen.add(synset);

    if (tree.parent[id - 1] !== parent) {
      if (parent < 0 ? id !== 0 : tree.child[parent] !== -1) {
        throw new Error(`Noncontiguous siblings at row ${id}`);
      }
      if (parent >= 0) tree.child[parent] = tree.groups.length;
      tree.groups.push({ start: id, end: id });
    }
    tree.groups[tree.groups.length - 1].end++;
    tree.parent.push(parent);
    tree.child.push(-1);
    tree.synsets.push(synset);
  }
  return tree;
}

const f = Math.fround;

// blas.c:softmax at temperature 1. Reads and writes may have different
// strides: the normal path gathers a single NCHW cell into contiguous memory.
export function softmax(
  input: Float32Array, offset: number, stride: number, size: number,
  output: Float32Array, start: number, step: number,
) {
  let max = -Infinity;
  for (let i = 0; i < size; i++) max = Math.max(max, input[offset + i * stride]);
  let sum = 0;
  for (let i = 0; i < size; i++) {
    const term = f(Math.exp(f(input[offset + i * stride] - max)));
    output[start + i * step] = term;
    sum = f(sum + term);
  }
  for (let i = 0; i < size; i++) output[start + i * step] /= sum;
}

export function groupedSoftmax(
  tree: WordTree, input: Float32Array, offset = 0, stride = 1,
): Float32Array {
  const probabilities = new Float32Array(tree.parent.length);
  for (const { start, end } of tree.groups) {
    softmax(input, offset + start * stride, stride, end - start, probabilities, start, 1);
  }
  return probabilities;
}

// tree.c:hierarchy_predictions(only_leaves=0). Keep internal nodes available
// as fallbacks when no child clears the threshold.
export function propagate(tree: WordTree, probabilities: Float32Array) {
  for (let i = 0; i < tree.parent.length; i++) {
    const parent = tree.parent[i];
    if (parent >= 0) probabilities[i] *= probabilities[parent];
  }
}

// tree.c:hierarchy_top_prediction. The no-map region path calls this AFTER
// propagation, so its running product includes ancestors multiple times.
// Calling it on conditional probabilities instead counts each edge once.
export function topPrediction(tree: WordTree, values: Float32Array, threshold: number): number {
  let product = 1;
  let group = 0;
  for (;;) {
    const { start, end } = tree.groups[group];
    let best = 0;
    let max = 0;
    for (let i = start; i < end; i++) {
      if (values[i] > max) {
        max = values[i];
        best = i;
      }
    }
    product = f(product * max);
    if (!(product > f(threshold))) return group === 0 ? best : tree.parent[start];
    group = tree.child[best];
    if (group < 0) return best;
  }
}
