const f32 = Math.fround

/** Darknet's tree.c structure: contiguous sibling groups, with group 0 holding the roots. */
export interface WordTree {
  parents: Int32Array
  /** First child group per node, or -1 for a leaf. */
  child: Int32Array
  groupStart: Int32Array
  groupEnd: Int32Array
}

export function buildTree(parents: readonly number[]): WordTree {
  const child = new Int32Array(parents.length).fill(-1)
  const starts: number[] = []
  const ends: number[] = []
  for (const [i, parent] of parents.entries()) {
    if (i === 0 || parent !== parents[i - 1]) {
      if (parent >= 0) child[parent] = starts.length
      starts.push(i)
      ends.push(i)
    }
    ends[ends.length - 1]!++
  }
  return { parents: Int32Array.from(parents), child, groupStart: Int32Array.from(starts), groupEnd: Int32Array.from(ends) }
}

/**
 * blas.c softmax at temperature 1 for every sibling group of one anchor and cell,
 * reading the raw class planes with the given stride, as the GPU kernel indexes them.
 */
export function groupedSoftmax(tree: WordTree, input: Float32Array, offset: number, stride: number, output: Float32Array) {
  const { groupStart, groupEnd } = tree
  for (let g = 0; g < groupStart.length; g++) {
    const start = groupStart[g]!
    const end = groupEnd[g]!
    let max = -Infinity
    for (let i = start; i < end; i++) max = Math.max(max, input[offset + i * stride]!)
    let sum = 0
    for (let i = start; i < end; i++) {
      const term = f32(Math.exp(f32(input[offset + i * stride]! - max)))
      output[i] = term
      sum = f32(sum + term)
    }
    for (let i = start; i < end; i++) output[i] = output[i]! / sum
  }
}

/** tree.c hierarchy_predictions(only_leaves=0): multiply each node by its parent's absolute probability. */
export function propagate(tree: WordTree, values: Float32Array) {
  const { parents } = tree
  for (let i = 0; i < parents.length; i++) {
    const parent = parents[i]!
    if (parent >= 0) values[i] = values[i]! * values[parent]!
  }
}

/**
 * tree.c hierarchy_top_prediction on propagated values, as get_region_detections calls it.
 * A failed threshold returns the parent, or the best root when no root passes.
 */
export function topPrediction(tree: WordTree, values: Float32Array, threshold: number): number {
  const { child, groupStart, groupEnd, parents } = tree
  const limit = f32(threshold)
  let product = 1
  let group = 0
  for (;;) {
    const start = groupStart[group]!
    let best = 0
    let max = 0
    for (let i = start; i < groupEnd[group]!; i++) {
      if (values[i]! > max) {
        max = values[i]!
        best = i
      }
    }
    if (f32(product * max) > limit) {
      product = f32(product * max)
      group = child[best]!
      if (group < 0) return best
    } else {
      return group === 0 ? best : parents[start]!
    }
  }
}
