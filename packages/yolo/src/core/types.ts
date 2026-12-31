import type { ModelManifest } from './manifest.js'

/** Interleaved RGB or RGBA bytes, one row after another with no extra stride. */
export interface RawImage {
  readonly width: number
  readonly height: number
  readonly data: Uint8Array | Uint8ClampedArray
}

/** A top-left rectangle in original-image pixels, clipped to its boundaries. */
export interface Detection {
  label: string
  /** Zero-based index into the model's labels, in Darknet channel order. */
  labelIndex: number
  score: number
  x: number
  y: number
  w: number
  h: number
  /** WordNet synset for YOLO9000 WordTree classes. */
  synset?: string
}

export interface DetectionOptions {
  /** A class score must exceed this value. Default: 0.25. */
  confidence: number
  /** Suppress same-class boxes whose IoU exceeds this value. Default: 0.45. */
  iouThreshold: number
  /** Limit across all classes after suppression. Default: 100. */
  maxDetections: number
  /** YOLO9000 only: descend the WordTree while the path probability exceeds this. Default: 0.5. */
  hierarchyThreshold: number
}

export type DetectOptions = Partial<DetectionOptions> & { signal?: AbortSignal }

/** Milliseconds spent in each stage of one detection. */
export interface Timings {
  /** Decoding or reading the input into RGB(A) bytes. */
  read: number
  /** Resizing, letterboxing and normalization. */
  preprocess: number
  /** ONNX Runtime inference, including output readback. */
  inference: number
  /** Activations, thresholds, box correction and non-maximum suppression. */
  postprocess: number
  total: number
}

export interface Analysis {
  /** Original image size, the coordinate space of every detection. */
  readonly width: number
  readonly height: number
  readonly detections: Detection[]
  readonly timings: Timings
  /**
   * Re-run thresholds and suppression without inference. `confidence` cannot be
   * lower than the value used for analyze(), which bounds the retained candidates.
   */
  select(options?: Partial<DetectionOptions>): Detection[]
}

export type Bytes = Uint8Array | ArrayBuffer

/**
 * A preset name such as `'yolov3-tiny'` (resolved as `models/<name>.json`), a
 * manifest path or URL, or a manifest object with its graph bytes or location.
 */
export type ModelSource = string | URL | { manifest: ModelManifest | string | URL; graph?: Bytes | string | URL }

export interface LoadProgress {
  url: string
  loaded: number
  /** Total bytes when known. */
  total?: number
}

export interface BackendFailure<Backend extends string = string> {
  backend: Backend
  error: string
}

export interface DetectorOptions<Backend extends string> extends Partial<DetectionOptions> {
  model?: ModelSource
  /**
   * `'auto'` (default) uses WebGPU in browsers when a hardware adapter is available,
   * otherwise WebAssembly; Node uses its CPU provider. An array is tried in order,
   * falling back when a provider cannot load or run the graph.
   */
  backend?: 'auto' | Backend | readonly Backend[]
  /** Cancel loading. Use a separate signal on detect() to cancel a detection. */
  signal?: AbortSignal
  /** Called while downloading the manifest and graph. */
  onProgress?: (progress: LoadProgress) => void
}

export interface ModelInfo {
  readonly name: string
  readonly title: string
  readonly head: ModelManifest['head']['type']
  readonly labels: readonly string[]
  readonly input: { readonly width: number; readonly height: number; readonly resize: 'letterbox' | 'stretch' }
  readonly bytes: number
}

export interface Detector<Input, Backend extends string> {
  readonly model: ModelInfo
  /** The provider that runs this session. */
  readonly backend: Backend
  /** Providers tried before `backend`, with the reason each was skipped. */
  readonly fallbacks: readonly BackendFailure<Backend>[]
  detect(input: Input, options?: DetectOptions): Promise<Detection[]>
  /** Detect with per-stage timings, keeping candidates for select(). */
  analyze(input: Input, options?: DetectOptions): Promise<Analysis>
  /** Run one blank inference to compile kernels and allocate buffers. */
  warmup(): Promise<void>
  /** Reject new calls, wait for work already in flight, then release the session. */
  dispose(): Promise<void>
  [Symbol.asyncDispose](): Promise<void>
}
