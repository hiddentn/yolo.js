import type { DetectionHead, Head, ModelManifest, RegionHead, TreeHead, YoloHead } from './manifest.js'
import type { Transform } from './preprocess.js'
import type { Detection, DetectionOptions } from './types.js'
import { buildTree, groupedSoftmax, propagate, topPrediction, type WordTree } from './wordtree.js'

// Round at Darknet's float assignments to keep thresholds and ties comparable.
const f32 = Math.fround

/** A normalized box in original-image coordinates, before clipping. */
export interface Box {
  left: number
  top: number
  right: number
  bottom: number
  area: number
}

export interface Candidate {
  box: Box
  labelIndex: number
  score: number
}

/** Candidates above a confidence floor, ready for repeated selection. */
export interface Decoded {
  floor: number
  boxes: Box[]
  /** Per-class candidates; empty for WordTree models, whose label depends on the hierarchy threshold. */
  candidates: Candidate[]
  /** WordTree boxes with objectness scores and propagated class probabilities. */
  tree?: { box: Box; score: number; values: Float32Array }[]
}

function sigmoid(value: number): number {
  return Number.isFinite(value) ? f32(1 / (1 + Math.exp(-value))) : NaN
}

/**
 * Logits below this cannot pass `sigmoid(logit) > floor`, so most cells skip the
 * exponential. The margin absorbs float32 rounding; survivors are tested exactly.
 */
function logitCutoff(floor: number) {
  if (floor <= 0) return -Infinity
  if (floor >= 1) return Infinity
  return Math.log(floor / (1 - floor)) - 1e-3
}

/** correct_yolo_boxes / correct_region_boxes with relative=1: undo the letterbox, keep half pixels. */
function corrector({ netWidth, netHeight, resizedWidth, resizedHeight }: Transform) {
  const padX = (netWidth - resizedWidth) / 2 / netWidth
  const padY = (netHeight - resizedHeight) / 2 / netHeight
  const scaleX = f32(resizedWidth / netWidth)
  const scaleY = f32(resizedHeight / netHeight)
  const growX = f32(netWidth / resizedWidth)
  const growY = f32(netHeight / resizedHeight)
  return (x: number, y: number, w: number, h: number): Box | undefined => {
    const cx = f32((x - padX) / scaleX)
    const cy = f32((y - padY) / scaleY)
    const bw = f32(w * growX)
    const bh = f32(h * growY)
    return makeBox(cx, cy, bw, bh)
  }
}

function makeBox(x: number, y: number, w: number, h: number): Box | undefined {
  const area = f32(w * h)
  if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(area) || !(w > 0) || !(h > 0)) return undefined
  return { left: x - w / 2, top: y - h / 2, right: x + w / 2, bottom: y + h / 2, area }
}

function decodeYolo(head: YoloHead, outputs: readonly Float32Array[], shapes: readonly number[][], transform: Transform, classes: number, floor: number): Decoded {
  const correct = corrector(transform)
  const { netWidth, netHeight } = transform
  const anchors = head.anchors.map(([w, h]) => [f32(w), f32(h)] as const)
  const channels = 5 + classes
  const cutoff = logitCutoff(floor)
  const boxes: Box[] = []
  const candidates: Candidate[] = []
  for (const [index, mask] of head.masks.entries()) {
    const [, , rows, cols] = shapes[index]! as [number, number, number, number]
    const data = outputs[index]!
    const stride = rows * cols
    // Scan cells first to preserve Darknet's tie order, with one plane per channel.
    for (let cell = 0; cell < stride; cell++) {
      for (const [anchor, id] of mask.entries()) {
        const base = anchor * channels * stride + cell
        if (data[base + 4 * stride]! < cutoff) continue
        const objectness = sigmoid(data[base + 4 * stride]!)
        if (!(objectness > floor)) continue
        const [aw, ah] = anchors[id]!
        const x = f32(f32((cell % cols) + sigmoid(data[base]!)) / cols)
        const y = f32(f32(Math.floor(cell / cols) + sigmoid(data[base + stride]!)) / rows)
        const w = f32((Math.exp(data[base + 2 * stride]!) * aw) / netWidth)
        const h = f32((Math.exp(data[base + 3 * stride]!) * ah) / netHeight)
        const box = correct(x, y, w, h)
        if (!box) continue
        let used = false
        for (let labelIndex = 0; labelIndex < classes; labelIndex++) {
          // YOLOv3 scores each class with an independent logistic.
          const score = f32(objectness * sigmoid(data[base + (5 + labelIndex) * stride]!))
          if (!(score > floor)) continue
          used = true
          candidates.push({ box, labelIndex, score })
        }
        if (used) boxes.push(box)
      }
    }
  }
  return { floor, boxes, candidates }
}

function regionBoxes(
  head: RegionHead | TreeHead,
  data: Float32Array,
  shape: readonly number[],
  transform: Transform,
  classes: number,
  floor: number,
  visit: (box: Box, objectness: number, offset: number, stride: number) => void,
) {
  const [, , rows, cols] = shape as [number, number, number, number]
  const correct = corrector(transform)
  const stride = rows * cols
  const channels = 5 + classes
  // parse_region stores anchors as float biases.
  const anchors = head.anchors.map(([w, h]) => [f32(w), f32(h)] as const)
  const cutoff = logitCutoff(floor)
  for (let cell = 0; cell < stride; cell++) {
    for (const [anchor, [aw, ah]] of anchors.entries()) {
      const base = anchor * channels * stride + cell
      if (data[base + 4 * stride]! < cutoff) continue
      const objectness = sigmoid(data[base + 4 * stride]!)
      if (!(objectness > floor)) continue
      // get_region_box: anchors are in grid cells.
      const x = f32(f32((cell % cols) + sigmoid(data[base]!)) / cols)
      const y = f32(f32(Math.floor(cell / cols) + sigmoid(data[base + stride]!)) / rows)
      const w = f32((Math.exp(data[base + 2 * stride]!) * aw) / cols)
      const h = f32((Math.exp(data[base + 3 * stride]!) * ah) / rows)
      const box = correct(x, y, w, h)
      if (box) visit(box, objectness, base + 5 * stride, stride)
    }
  }
}

function decodeRegion(head: RegionHead, data: Float32Array, shape: readonly number[], transform: Transform, classes: number, floor: number): Decoded {
  const boxes: Box[] = []
  const candidates: Candidate[] = []
  const probabilities = new Float32Array(classes)
  regionBoxes(head, data, shape, transform, classes, floor, (box, objectness, offset, stride) => {
    // blas.c softmax: float max, rounded exponentials and running sum.
    let max = -Infinity
    for (let i = 0; i < classes; i++) max = Math.max(max, data[offset + i * stride]!)
    let sum = 0
    for (let i = 0; i < classes; i++) {
      const term = f32(Math.exp(f32(data[offset + i * stride]! - max)))
      probabilities[i] = term
      sum = f32(sum + term)
    }
    let used = false
    for (let labelIndex = 0; labelIndex < classes; labelIndex++) {
      const score = f32(objectness * f32(probabilities[labelIndex]! / sum))
      if (!(score > floor)) continue
      used = true
      candidates.push({ box, labelIndex, score })
    }
    if (used) boxes.push(box)
  })
  return { floor, boxes, candidates }
}

function decodeTree(head: TreeHead, tree: WordTree, data: Float32Array, shape: readonly number[], transform: Transform, classes: number, floor: number): Decoded {
  const boxes: Box[] = []
  const entries: NonNullable<Decoded['tree']> = []
  regionBoxes(head, data, shape, transform, classes, floor, (box, score, offset, stride) => {
    const values = new Float32Array(classes)
    groupedSoftmax(tree, data, offset, stride, values)
    propagate(tree, values)
    boxes.push(box)
    // Without a class map, get_region_detections reports objectness as the score.
    entries.push({ box, score, values })
  })
  return { floor, boxes, candidates: [], tree: entries }
}

function decodeDetection(head: DetectionHead, data: Float32Array, classes: number, floor: number): Decoded {
  const { side, boxes: count, sqrt, softmax } = head
  const cells = side * side
  const boxes: Box[] = []
  const candidates: Candidate[] = []
  let scores = data
  if (softmax) {
    scores = data.slice(0, cells * classes)
    for (let cell = 0; cell < cells; cell++) {
      const offset = cell * classes
      let max = -Infinity
      for (let i = 0; i < classes; i++) max = Math.max(max, scores[offset + i]!)
      let sum = 0
      for (let i = 0; i < classes; i++) {
        const term = f32(Math.exp(f32(scores[offset + i]! - max)))
        scores[offset + i] = term
        sum = f32(sum + term)
      }
      for (let i = 0; i < classes; i++) scores[offset + i] = scores[offset + i]! / sum
    }
  }
  // detection_layer.c get_detection_detections with w = h = 1: boxes are already
  // relative to the stretched original image, and confidence is not activated.
  for (let cell = 0; cell < cells; cell++) {
    const row = Math.floor(cell / side)
    const col = cell % side
    for (let n = 0; n < count; n++) {
      const scale = data[cells * classes + cell * count + n]!
      const at = cells * (classes + count) + (cell * count + n) * 4
      const x = f32(f32(data[at]! + col) / side)
      const y = f32(f32(data[at + 1]! + row) / side)
      const w = sqrt ? f32(data[at + 2]! ** 2) : data[at + 2]!
      const h = sqrt ? f32(data[at + 3]! ** 2) : data[at + 3]!
      const box = makeBox(x, y, w, h)
      if (!box) continue
      let used = false
      for (let labelIndex = 0; labelIndex < classes; labelIndex++) {
        const score = f32(scale * scores[cell * classes + labelIndex]!)
        if (!(score > floor)) continue
        used = true
        candidates.push({ box, labelIndex, score })
      }
      if (used) boxes.push(box)
    }
  }
  return { floor, boxes, candidates }
}

function overlaps(a: Box, b: Box, threshold: number): boolean {
  const w = f32(Math.min(f32(a.right), f32(b.right)) - Math.max(f32(a.left), f32(b.left)))
  if (w <= 0) return false
  const h = f32(Math.min(f32(a.bottom), f32(b.bottom)) - Math.max(f32(a.top), f32(b.top)))
  if (h <= 0) return false
  const intersection = f32(w * h)
  const union = f32(f32(a.area + b.area) - intersection)
  return union > 0 && f32(intersection / union) > threshold
}

export interface Decoder {
  decode(outputs: readonly Float32Array[], transform: Transform, floor: number): Decoded
  select(decoded: Decoded, transform: Transform, options: DetectionOptions): Detection[]
}

/** Build a decoder for one validated manifest. Output order follows manifest.outputs. */
export function createDecoder(manifest: Pick<ModelManifest, 'head' | 'labels' | 'outputs'>): Decoder {
  const { head, labels } = manifest
  const classes = labels.length
  const shapes = manifest.outputs.map((output) => output.shape)
  const expected = shapes.map((shape) => shape.reduce((a, b) => a * b, 1))
  const tree = head.type === 'tree' ? buildTree(head.parents) : undefined

  function decode(outputs: readonly Float32Array[], transform: Transform, floor: number): Decoded {
    if (outputs.length !== shapes.length || outputs.some((output, i) => output.length !== expected[i])) {
      throw new RangeError(`Expected ${shapes.length} output tensor(s) of shape ${shapes.map((s) => `[${s.join(', ')}]`).join(', ')}`)
    }
    const threshold = f32(floor)
    switch (head.type) {
      case 'yolo':
        return decodeYolo(head, outputs, shapes, transform, classes, threshold)
      case 'region':
        return decodeRegion(head, outputs[0]!, shapes[0]!, transform, classes, threshold)
      case 'tree':
        return decodeTree(head, tree!, outputs[0]!, shapes[0]!, transform, classes, threshold)
      case 'detection':
        return decodeDetection(head, outputs[0]!, classes, threshold)
    }
  }

  function select(decoded: Decoded, { width, height }: Transform, options: DetectionOptions): Detection[] {
    const confidence = f32(options.confidence)
    if (confidence < decoded.floor) throw new RangeError(`confidence ${options.confidence} is below the analyzed minimum ${decoded.floor}`)
    const threshold = f32(options.iouThreshold)
    let candidates = decoded.candidates
    if (decoded.tree) {
      candidates = decoded.tree.map(({ box, score, values }) => ({ box, score, labelIndex: topPrediction(tree!, values, options.hierarchyThreshold) }))
    }
    // A stable sort by score also orders each class for greedy per-class NMS
    // (do_nms_sort). At low confidence many labels share a box: find its
    // overlapping boxes only once.
    candidates = candidates.filter((candidate) => candidate.score > confidence).sort((a, b) => b.score - a.score)
    const neighbors = new Map<Box, Box[]>()
    const suppressed = new Map<number, Set<Box>>()
    const detections: Detection[] = []
    for (const { box, labelIndex, score } of candidates) {
      if (detections.length >= options.maxDetections) break
      let excluded = suppressed.get(labelIndex)
      if (!excluded) suppressed.set(labelIndex, (excluded = new Set()))
      if (excluded.has(box)) continue
      if (threshold < 1) {
        let matches = neighbors.get(box)
        if (!matches) {
          matches = decoded.boxes.filter((other) => other !== box && overlaps(box, other, threshold))
          neighbors.set(box, matches)
        }
        for (const other of matches) excluded.add(other)
      }
      // Even a box entirely in the padding can suppress a lower-scoring box.
      const x = Math.max(0, box.left) * width
      const y = Math.max(0, box.top) * height
      const w = Math.min(1, box.right) * width - x
      const h = Math.min(1, box.bottom) * height - y
      if (w > 0 && h > 0) {
        const detection: Detection = { label: labels[labelIndex]!, labelIndex, score, x, y, w, h }
        if (head.type === 'tree') detection.synset = head.synsets[labelIndex]!
        detections.push(detection)
      }
    }
    return detections
  }

  return { decode, select }
}

export type { Head }
