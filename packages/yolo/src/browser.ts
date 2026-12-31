import { openDetector, type Platform, type Runtime } from './core/detector.js'
import { fetchAsset } from './core/model.js'
import type { Detector as BaseDetector, DetectorOptions as Options, RawImage } from './core/types.js'

export { parseManifest } from './core/manifest.js'
export type { DetectionHead, Head, ModelManifest, RegionHead, TreeHead, YoloHead } from './core/manifest.js'
export { models, type ModelName } from './core/models.js'
export type { Analysis, BackendFailure, Detection, DetectOptions, DetectionOptions, LoadProgress, ModelInfo, ModelSource, RawImage, Timings } from './core/types.js'

export type Backend = 'webgpu' | 'wasm'
type Drawable = HTMLImageElement | HTMLVideoElement | HTMLCanvasElement | ImageBitmap | OffscreenCanvas | VideoFrame
export type Input = RawImage | ImageData | Drawable | Blob
export type Detector = BaseDetector<Input, Backend>
export type DetectorOptions = Options<Backend>

export interface RuntimeOptions {
  /** ONNX Runtime WebAssembly threads. Default: chosen by ONNX Runtime (one unless cross-origin isolated). */
  numThreads?: number
  /** Where ONNX Runtime finds its .wasm and .mjs files when your bundler does not copy them. */
  wasmPaths?: string | Record<string, string>
}

const settings: RuntimeOptions = {}

/** Configure ONNX Runtime Web globally, before creating the first detector. */
export function configureRuntime(options: RuntimeOptions) {
  Object.assign(settings, options)
}

let canvas: OffscreenCanvas | HTMLCanvasElement | undefined
let context: OffscreenCanvasRenderingContext2D | CanvasRenderingContext2D | undefined

function size(source: Drawable): [number, number] {
  if ('displayWidth' in source) return [source.displayWidth, source.displayHeight]
  if ('videoWidth' in source) return [source.videoWidth, source.videoHeight]
  if ('naturalWidth' in source) return [source.naturalWidth, source.naturalHeight]
  return [source.width, source.height]
}

// Reuse one canvas: reads are synchronous, so detectors cannot interleave here.
function readPixels(source: Drawable): RawImage {
  const [width, height] = size(source)
  if (!width || !height || ('readyState' in source && source.readyState < 2)) throw new Error('Image or video frame is not ready')
  if (!canvas || !context) {
    canvas = typeof OffscreenCanvas !== 'undefined' ? new OffscreenCanvas(width, height) : document.createElement('canvas')
    context = (canvas.getContext('2d', { willReadFrequently: true }) as typeof context) ?? undefined
    if (!context) throw new Error('Canvas 2D is unavailable')
  }
  if (canvas.width !== width || canvas.height !== height) {
    canvas.width = width
    canvas.height = height
  }
  context.drawImage(source, 0, 0, width, height)
  return context.getImageData(0, 0, width, height)
}

async function image(input: Input): Promise<RawImage> {
  if (!input || typeof input !== 'object') throw new TypeError('Expected a browser image, video, canvas, VideoFrame, Blob or raw RGB/RGBA')
  if ('data' in input) return input
  if (!(input instanceof Blob)) return readPixels(input)
  const bitmap = await createImageBitmap(input)
  try {
    return readPixels(bitmap)
  } finally {
    bitmap.close()
  }
}

interface Adapter {
  info?: { architecture?: string; description?: string; vendor?: string; isFallbackAdapter?: boolean }
  isFallbackAdapter?: boolean
}
type Gpu = { requestAdapter(options?: { powerPreference?: string }): Promise<Adapter | null> }

/**
 * Why WebGPU should not be used automatically, or undefined when a hardware
 * adapter is available. Software adapters such as SwiftShader are usually
 * much slower than WebAssembly.
 */
export async function webgpuUnavailable(): Promise<string | undefined> {
  const gpu = (globalThis.navigator as { gpu?: Gpu } | undefined)?.gpu
  if (!gpu) return 'WebGPU is not available in this browser or context'
  try {
    const adapter = await gpu.requestAdapter({ powerPreference: 'high-performance' })
    if (!adapter) return 'No WebGPU adapter is available'
    const { info = {} } = adapter
    const name = [info.vendor, info.architecture, info.description].filter(Boolean).join(' ')
    if (adapter.isFallbackAdapter || info.isFallbackAdapter || /swiftshader|llvmpipe|lavapipe|software|microsoft basic render/i.test(name)) {
      return `Skipped the software WebGPU adapter${name ? ` (${name})` : ''}; request backend 'webgpu' to use it`
    }
  } catch (error) {
    return `WebGPU adapter request failed: ${error instanceof Error ? error.message : String(error)}`
  }
  return undefined
}

function configure(runtime: Runtime & { env: (typeof import('onnxruntime-common'))['env'] }) {
  if (settings.numThreads !== undefined) runtime.env.wasm.numThreads = settings.numThreads
  if (settings.wasmPaths !== undefined) runtime.env.wasm.wasmPaths = settings.wasmPaths
  return runtime
}

const platform: Platform<Input, Backend> = {
  backends: ['webgpu', 'wasm'],
  async auto() {
    const reason = await webgpuUnavailable()
    return reason ? { order: ['wasm'], skipped: [{ backend: 'webgpu', error: reason }] } : { order: ['webgpu', 'wasm'] }
  },
  async prepare(backend) {
    if (backend === 'wasm') return { runtime: configure(await import('onnxruntime-web/wasm')), options: { executionProviders: ['wasm'], graphOptimizationLevel: 'all' } }
    const gpu = (globalThis.navigator as { gpu?: Gpu } | undefined)?.gpu
    if (!gpu) throw new Error('WebGPU is not available in this browser or context')
    if (!(await gpu.requestAdapter({ powerPreference: 'high-performance' }))) throw new Error('No WebGPU adapter is available')
    const runtime = configure(await import('onnxruntime-web/webgpu'))
    return { runtime, options: { executionProviders: ['webgpu'], graphOptimizationLevel: 'all' } }
  },
  read: fetchAsset,
  image,
}

/**
 * Run on-device with ONNX Runtime Web. Uses WebGPU when a hardware adapter is
 * available and falls back to WebAssembly. Works in windows and dedicated workers.
 */
export function createDetector(options: DetectorOptions = {}): Promise<Detector> {
  return openDetector(platform, options)
}
