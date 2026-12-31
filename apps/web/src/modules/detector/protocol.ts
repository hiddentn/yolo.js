import type { BackendFailure, Detection, DetectionOptions, Timings } from '@hiddentn/yolo.js/browser'

export type Backend = 'webgpu' | 'wasm'
export type BackendChoice = 'auto' | Backend

export interface LoadParams {
  url: string
  backend: BackendChoice
}

export interface LoadedModel {
  name: string
  title: string
  head: 'yolo' | 'region' | 'tree' | 'detection'
  classes: number
  input: { width: number; height: number; resize: 'letterbox' | 'stretch' }
  bytes: number
  backend: Backend
  fallbacks: readonly BackendFailure<Backend>[]
  /** Download, verification and session creation, in milliseconds. */
  loadMs: number
  warmupMs: number
}

export type Thresholds = DetectionOptions

export interface AnalyzeParams {
  image: ImageBitmap | Blob
  options: Thresholds
  /**
   * Infer at this confidence and keep the result, so `select` can answer later
   * threshold changes without inference. Omit for one-off video frames.
   */
  floor?: number
}

export interface FrameResult {
  detections: Detection[]
  width: number
  height: number
  timings: Timings
  /** Inferences this worker has run, for diagnostics and tests. */
  inferences: number
}

export interface WorkerInfo {
  crossOriginIsolated: boolean
  /** ONNX Runtime WebAssembly threads. */
  threads: number
  webgpu: boolean
}

export interface Calls {
  info: { params: undefined; result: WorkerInfo }
  load: { params: LoadParams; result: LoadedModel }
  analyze: { params: AnalyzeParams; result: FrameResult }
  select: { params: { options: Thresholds }; result: FrameResult }
  unload: { params: undefined; result: undefined }
}

export type Method = keyof Calls

export type LoadPhase = 'download' | 'initialize' | 'warmup'

export interface LoadProgressEvent {
  phase: LoadPhase
  loaded: number
  total?: number
}

export type Request = { [M in Method]: { id: number; method: M; params: Calls[M]['params'] } }[Method] | { id: number; method: 'abort' }

export type Response = { id: number; type: 'result'; result: Calls[Method]['result'] } | { id: number; type: 'error'; error: string; name: string } | { id: number; type: 'progress'; progress: LoadProgressEvent }
