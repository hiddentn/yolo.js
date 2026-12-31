/** `[yolo]` layers (YOLOv3): anchors in input pixels, one mask per output in cfg order. */
export interface YoloHead {
  type: 'yolo'
  anchors: [number, number][]
  masks: number[][]
}

/** `[region]` layer (YOLOv2): anchors in grid cells, softmax classes. */
export interface RegionHead {
  type: 'region'
  anchors: [number, number][]
}

/** YOLO9000 `[region]` layer with a WordTree softmax. */
export interface TreeHead {
  type: 'tree'
  anchors: [number, number][]
  /** Parent label index per label, or -1 for a root. Siblings are contiguous. */
  parents: number[]
  /** WordNet synset per label, as in Darknet's 9k.labels. */
  synsets: string[]
}

/** `[detection]` layer (YOLOv1): separate class, confidence and box blocks. */
export interface DetectionHead {
  type: 'detection'
  side: number
  boxes: number
  /** Square the predicted width and height (`sqrt=1`). */
  sqrt: boolean
  /** Apply softmax to class scores per cell (`softmax=1`). */
  softmax: boolean
}

export type Head = YoloHead | RegionHead | TreeHead | DetectionHead

/** Version 2 contract between the converter and the runtime detector. */
export interface ModelManifest {
  format: 'yolo.js/model'
  version: 2
  name: string
  title: string
  /** Sibling ONNX file name, resolved relative to the manifest. */
  file: string
  sha256: string
  bytes: number
  input: {
    name: string
    width: number
    height: number
    layout: 'NCHW'
    color: 'RGB'
    /** Darknet `letterbox_image` (v2, v3, 9000) or direct `resize_image` (v1). */
    resize: 'letterbox' | 'stretch'
  }
  labels: string[]
  outputs: { name: string; shape: number[] }[]
  head: Head
  /** Provenance such as source digests; ignored at runtime. */
  source?: Record<string, unknown>
}

type Json = Record<string, unknown>

function fail(message: string): never {
  throw new Error(`Invalid model manifest: ${message}`)
}

const isObject = (value: unknown): value is Json => !!value && typeof value === 'object' && !Array.isArray(value)
const isCount = (value: unknown): value is number => Number.isSafeInteger(value) && (value as number) > 0
const isPair = (value: unknown): value is [number, number] => Array.isArray(value) && value.length === 2 && value.every((v) => typeof v === 'number' && Number.isFinite(v) && v > 0)

function anchors(head: Json): [number, number][] {
  const value = head.anchors
  if (!Array.isArray(value) || !value.length || !value.every(isPair)) fail('anchors must be positive [width, height] pairs')
  return value.map(([w, h]) => [w, h])
}

function same(actual: readonly number[], expected: readonly number[]) {
  return actual.length === expected.length && actual.every((v, i) => v === expected[i])
}

/** Check internal consistency: every output shape must follow from the head and labels. */
export function parseManifest(value: unknown): ModelManifest {
  if (!isObject(value)) fail('expected a JSON object')
  if (value.format !== 'yolo.js/model' || value.version !== 2) fail("expected format 'yolo.js/model' version 2")
  const { name, title, file, sha256, bytes, input, labels, outputs, head } = value
  if (typeof name !== 'string' || !/^[\w.-]+$/.test(name)) fail('name must be a simple identifier')
  if (typeof title !== 'string' || !title) fail('title must be a nonempty string')
  if (typeof file !== 'string' || !/^[\w-][\w.-]*\.onnx$/.test(file)) fail('file must be a sibling .onnx file name')
  if (typeof sha256 !== 'string' || !/^[a-f0-9]{64}$/.test(sha256)) fail('sha256 must be 64 lowercase hex digits')
  if (!isCount(bytes)) fail('bytes must be a positive integer')
  if (!isObject(input)) fail('missing input')
  const { width, height } = input
  if (typeof input.name !== 'string' || !input.name) fail('input.name must be a nonempty string')
  if (!isCount(width) || !isCount(height)) fail('input width and height must be positive integers')
  if (input.layout !== 'NCHW' || input.color !== 'RGB') fail('input must be NCHW RGB')
  if (input.resize !== 'letterbox' && input.resize !== 'stretch') fail("input.resize must be 'letterbox' or 'stretch'")
  if (!Array.isArray(labels) || !labels.length || !labels.every((label) => typeof label === 'string' && label.length > 0)) fail('labels must be nonempty strings')
  if (!Array.isArray(outputs) || !outputs.length) fail('outputs must be a nonempty array')
  const names = new Set<string>()
  for (const output of outputs) {
    if (!isObject(output) || typeof output.name !== 'string' || !output.name || names.has(output.name)) fail('outputs need unique names')
    if (!Array.isArray(output.shape) || !output.shape.every(isCount) || output.shape[0] !== 1) fail(`output ${output.name} needs a positive batch-one shape`)
    names.add(output.name)
  }
  if (names.has(input.name)) fail('input and output names must differ')
  const shapes = (outputs as { shape: number[] }[]).map((output) => output.shape)
  const classes = labels.length
  if (!isObject(head)) fail('missing head')

  let parsed: Head
  switch (head.type) {
    case 'yolo': {
      const pairs = anchors(head)
      const masks = head.masks
      if (!Array.isArray(masks) || masks.length !== shapes.length) fail('yolo needs one mask per output')
      const seen = new Set<number>()
      for (const [i, mask] of masks.entries()) {
        if (!Array.isArray(mask) || !mask.length || !mask.every((n) => Number.isSafeInteger(n) && n >= 0 && n < pairs.length && !seen.has(n) && seen.add(n))) {
          fail(`mask ${i} must hold distinct anchor indices`)
        }
        const [, channels, rows, cols] = shapes[i]!
        if (shapes[i]!.length !== 4 || channels !== mask.length * (5 + classes) || width % cols! || height % rows! || width / cols! !== height / rows!) {
          fail(`output ${i} must be [1, ${mask.length * (5 + classes)}, H, W] with an integer stride`)
        }
      }
      parsed = { type: 'yolo', anchors: pairs, masks: masks as number[][] }
      break
    }
    case 'region':
    case 'tree': {
      const pairs = anchors(head)
      const [shape] = shapes
      if (shapes.length !== 1 || shape!.length !== 4 || shape![1] !== pairs.length * (5 + classes)) {
        fail(`region needs one [1, ${pairs.length * (5 + classes)}, H, W] output`)
      }
      if (head.type === 'region') {
        parsed = { type: 'region', anchors: pairs }
        break
      }
      const { parents, synsets } = head
      if (!Array.isArray(parents) || parents.length !== classes) fail('tree needs one parent per label')
      if (!Array.isArray(synsets) || synsets.length !== classes || !synsets.every((s) => typeof s === 'string' && s)) fail('tree needs one synset per label')
      // tree.c:read_tree starts a sibling group whenever the parent changes.
      const started = new Set<number>()
      for (const [i, parent] of parents.entries()) {
        if (!Number.isSafeInteger(parent) || parent < -1 || parent >= i) fail(`invalid parent at label ${i}`)
        if (i > 0 && parent === parents[i - 1]) continue
        if (started.has(parent)) fail(`noncontiguous siblings at label ${i}`)
        started.add(parent)
      }
      if (parents[0] !== -1) fail('the first label must be a root')
      parsed = { type: 'tree', anchors: pairs, parents: parents as number[], synsets: synsets as string[] }
      break
    }
    case 'detection': {
      const { side, boxes, sqrt, softmax } = head
      if (!isCount(side) || !isCount(boxes) || typeof sqrt !== 'boolean' || typeof softmax !== 'boolean') fail('detection needs side, boxes, sqrt and softmax')
      if (shapes.length !== 1 || !same(shapes[0]!, [1, side * side * (classes + 5 * boxes)])) fail(`detection needs one [1, ${side * side * (classes + 5 * boxes)}] output`)
      parsed = { type: 'detection', side, boxes, sqrt, softmax }
      break
    }
    default:
      fail("head.type must be 'yolo', 'region', 'tree' or 'detection'")
  }
  if (parsed.type !== 'detection' && input.resize !== 'letterbox') fail('v2, v3 and YOLO9000 heads use letterboxing')
  if (parsed.type === 'detection' && input.resize !== 'stretch') fail('v1 detection heads use direct resizing')

  return {
    format: 'yolo.js/model',
    version: 2,
    name,
    title,
    file,
    sha256,
    bytes,
    input: { name: input.name, width, height, layout: 'NCHW', color: 'RGB', resize: input.resize },
    labels: labels as string[],
    outputs: (outputs as { name: string; shape: number[] }[]).map(({ name, shape }) => ({ name, shape: [...shape] })),
    head: parsed,
    ...(isObject(value.source) ? { source: value.source } : {}),
  }
}
