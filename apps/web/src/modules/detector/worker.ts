/// <reference lib="webworker" />
import { configureRuntime, createDetector, type Analysis, type Detector } from '@hiddentn/yolo.js/browser'
import type { AnalyzeParams, Calls, FrameResult, LoadedModel, LoadParams, LoadProgressEvent, Method, Request, Response, Thresholds, WorkerInfo } from './protocol'

declare const self: DedicatedWorkerGlobalScope

let detector: Detector | undefined
/** The last analysis kept for `select`, always from the current detector. */
let kept: Analysis | undefined
let inferences = 0
/** Loads run one after another so an aborted load releases its memory before the next starts. */
let loads = Promise.resolve()
let loading: AbortController | undefined
const controllers = new Map<number, AbortController>()

// ONNX Runtime's own default, made explicit so the page can report it. Threads need cross-origin isolation.
const threads = self.crossOriginIsolated ? Math.min(4, Math.ceil((navigator.hardwareConcurrency || 1) / 2)) : 1
configureRuntime({ numThreads: threads })

function post(message: Response) {
  self.postMessage(message)
}

function info(): WorkerInfo {
  return { crossOriginIsolated: self.crossOriginIsolated, threads, webgpu: 'gpu' in navigator }
}

function aborted() {
  return new DOMException('The operation was aborted', 'AbortError')
}

async function load({ url, backend }: LoadParams, id: number, signal: AbortSignal): Promise<LoadedModel> {
  loading?.abort()
  loading = controllers.get(id)
  const previous = loads
  let settle!: () => void
  loads = new Promise((resolve) => (settle = resolve))
  try {
    await previous
    signal.throwIfAborted()
    kept = undefined
    const old = detector
    detector = undefined
    await old?.dispose()

    let sent = 0
    const progress = (event: LoadProgressEvent) => post({ id, type: 'progress', progress: event })
    const start = performance.now()
    const created = await createDetector({
      model: url,
      backend,
      signal,
      onProgress: ({ loaded, total }) => {
        // Throttle to about one message per percent of the graph.
        if (loaded === total || !total || loaded - sent >= total / 100) {
          sent = loaded
          progress({ phase: loaded === total ? 'initialize' : 'download', loaded, total })
        }
      },
    })
    const loadMs = performance.now() - start
    if (signal.aborted) {
      await created.dispose()
      throw aborted()
    }
    progress({ phase: 'warmup', loaded: 1, total: 1 })
    const warm = performance.now()
    try {
      await created.warmup()
    } catch (error) {
      await created.dispose()
      throw error
    }
    const warmupMs = performance.now() - warm
    if (signal.aborted) {
      await created.dispose()
      throw aborted()
    }
    detector = created
    const { model } = created
    return {
      name: model.name,
      title: model.title,
      head: model.head,
      classes: model.labels.length,
      input: model.input,
      bytes: model.bytes,
      backend: created.backend,
      fallbacks: created.fallbacks,
      loadMs,
      warmupMs,
    }
  } finally {
    if (loading === controllers.get(id)) loading = undefined
    settle()
  }
}

function current() {
  if (!detector) throw new Error('No model is loaded')
  return detector
}

async function analyze({ image, options, floor }: AnalyzeParams, signal: AbortSignal): Promise<FrameResult> {
  try {
    const active = current()
    const confidence = floor === undefined ? options.confidence : Math.min(floor, options.confidence)
    const analysis = await active.analyze(image, { ...options, confidence, signal })
    inferences++
    if (floor !== undefined && active === detector) kept = analysis
    const detections = confidence === options.confidence ? analysis.detections : analysis.select(options)
    return { detections, width: analysis.width, height: analysis.height, timings: analysis.timings, inferences }
  } finally {
    // The main thread transferred this frame; release its pixels right away.
    if (image instanceof ImageBitmap) image.close()
  }
}

function select(options: Thresholds): FrameResult {
  if (!kept) throw new Error('No analysis to refine')
  return { detections: kept.select(options), width: kept.width, height: kept.height, timings: kept.timings, inferences }
}

async function unload() {
  loading?.abort()
  kept = undefined
  const old = detector
  detector = undefined
  await old?.dispose()
  return undefined
}

async function handle(request: Exclude<Request, { method: 'abort' }>, signal: AbortSignal): Promise<Calls[Method]['result']> {
  switch (request.method) {
    case 'info':
      return info()
    case 'load':
      return load(request.params, request.id, signal)
    case 'analyze':
      return analyze(request.params, signal)
    case 'select':
      return select(request.params.options)
    case 'unload':
      return unload()
  }
}

self.addEventListener('message', async ({ data }: MessageEvent<Request>) => {
  if (data.method === 'abort') {
    controllers.get(data.id)?.abort()
    return
  }
  const controller = new AbortController()
  controllers.set(data.id, controller)
  try {
    post({ id: data.id, type: 'result', result: await handle(data, controller.signal) })
  } catch (error) {
    const name = controller.signal.aborted ? 'AbortError' : error instanceof Error ? error.name : 'Error'
    post({ id: data.id, type: 'error', name, error: error instanceof Error ? error.message : String(error) })
  } finally {
    controllers.delete(data.id)
  }
})
