import { readFile } from 'node:fs/promises'
import { fileURLToPath } from 'node:url'
import * as runtime from 'onnxruntime-node'
import { openDetector, type Platform } from './core/detector.js'
import { fetchAsset } from './core/model.js'
import type { Detector as BaseDetector, DetectorOptions as Options, RawImage } from './core/types.js'

export { parseManifest } from './core/manifest.js'
export type { DetectionHead, Head, ModelManifest, RegionHead, TreeHead, YoloHead } from './core/manifest.js'
export { models, type ModelName } from './core/models.js'
export type { Analysis, BackendFailure, Detection, DetectOptions, DetectionOptions, LoadProgress, ModelInfo, ModelSource, RawImage, Timings } from './core/types.js'

export type Backend = 'cpu' | 'webgpu'
export type Input = RawImage | string | URL | Uint8Array | ArrayBuffer
export type Detector = BaseDetector<Input, Backend>
export type DetectorOptions = Options<Backend>

async function read(location: string | URL, signal?: AbortSignal) {
  if (/^https?:\/\//i.test(String(location))) return fetchAsset(location, signal)
  const path = typeof location === 'string' && location.startsWith('file:') ? new URL(location) : location
  return readFile(path, { signal })
}

async function image(input: Input, signal?: AbortSignal): Promise<RawImage> {
  if (input && typeof input === 'object' && 'data' in input && 'width' in input) return input
  if (input instanceof URL) input = fileURLToPath(input)
  if (input instanceof ArrayBuffer) input = new Uint8Array(input)
  if (typeof input !== 'string' && !(input instanceof Uint8Array)) throw new TypeError('Expected a local path, image bytes, or raw RGB/RGBA')
  const { default: sharp } = await import('sharp')
  signal?.throwIfAborted()
  const { data, info } = await sharp(input).autoOrient().toColourspace('srgb').removeAlpha().raw().toBuffer({ resolveWithObject: true })
  return { data, width: info.width, height: info.height }
}

const platform: Platform<Input, Backend> = {
  backends: ['cpu', 'webgpu'],
  // Dawn may expose only a software adapter; GPU use in Node is opt-in.
  auto: async () => ({ order: ['cpu'] }),
  prepare: async (backend) => ({ runtime, options: { executionProviders: [backend], graphOptimizationLevel: 'all' } }),
  read,
  image,
}

/**
 * Create one inference session. Reuse it across images and await dispose() when
 * finished. Pass `backend: ['webgpu', 'cpu']` to try ONNX Runtime's WebGPU provider.
 */
export function createDetector(options: DetectorOptions = {}): Promise<Detector> {
  return openDetector(platform, options)
}
