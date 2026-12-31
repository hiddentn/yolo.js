import type { InferenceSession } from 'onnxruntime-common'
import { createDecoder } from './decode.js'
import type { ModelManifest } from './manifest.js'
import { loadModel, type ReadAsset } from './model.js'
import { preprocess } from './preprocess.js'
import type { Analysis, BackendFailure, DetectionOptions, Detector, DetectorOptions, ModelInfo, RawImage, Timings } from './types.js'

export type Runtime = Pick<typeof import('onnxruntime-common'), 'InferenceSession' | 'Tensor'>

export interface Platform<Input, Backend extends string> {
  backends: readonly Backend[]
  /** Providers for backend 'auto', best first, and providers skipped with a reason. */
  auto(): Promise<{ order: readonly Backend[]; skipped?: readonly BackendFailure<Backend>[] }>
  /** Import a runtime and return session options for one provider. Throw when it is unavailable. */
  prepare(backend: Backend): Promise<{ runtime: Runtime; options: InferenceSession.SessionOptions }>
  read: ReadAsset
  image(input: Input, signal?: AbortSignal): Promise<RawImage>
}

export const defaults: DetectionOptions = { confidence: 0.25, iouThreshold: 0.45, maxDetections: 100, hierarchyThreshold: 0.5 }

export function thresholds(options: Partial<DetectionOptions>, base = defaults): DetectionOptions {
  const { confidence = base.confidence, iouThreshold = base.iouThreshold, maxDetections = base.maxDetections, hierarchyThreshold = base.hierarchyThreshold } = options
  for (const [key, value] of Object.entries({ confidence, iouThreshold, hierarchyThreshold })) {
    if (typeof value !== 'number' || !Number.isFinite(value) || value < 0 || value > 1) throw new RangeError(`${key} must be in [0, 1]`)
  }
  if (!Number.isSafeInteger(maxDetections) || maxDetections < 1) throw new RangeError('maxDetections must be a positive integer')
  return { confidence, iouThreshold, maxDetections, hierarchyThreshold }
}

function validateGraph(session: InferenceSession, manifest: ModelManifest) {
  const { input, outputs, name } = manifest
  function check(nodes: readonly InferenceSession.ValueMetadata[], id: string, shape: readonly number[]) {
    const node = nodes.find((item) => item.name === id)
    if (!node?.isTensor || node.type !== 'float32' || node.shape.length !== shape.length || shape.some((size, i) => size !== node.shape[i])) {
      throw new Error(`Incompatible ${name} graph: expected ${id} float32 [${shape.join(', ')}]`)
    }
  }
  if (session.inputMetadata.length !== 1 || session.outputMetadata.length !== outputs.length) {
    throw new Error(`Incompatible ${name} graph: expected one input and ${outputs.length} raw output(s)`)
  }
  check(session.inputMetadata, input.name, [1, 3, input.height, input.width])
  for (const output of outputs) check(session.outputMetadata, output.name, output.shape)
}

function message(error: unknown) {
  return error instanceof Error ? error.message : String(error)
}

const isAbort = (error: unknown) => error instanceof Error && error.name === 'AbortError'

function order<Backend extends string>(requested: DetectorOptions<Backend>['backend'], supported: readonly Backend[]): Backend[] | 'auto' {
  if (requested === undefined || requested === 'auto') return 'auto'
  const list = typeof requested === 'string' ? [requested] : [...requested]
  if (!list.length) throw new Error('backend must name at least one provider')
  for (const backend of list) {
    if (!supported.includes(backend)) throw new Error(`Unsupported backend '${backend}'; this entry point supports ${supported.map((b) => `'${b}'`).join(', ')}`)
  }
  return [...new Set(list)]
}

export async function openDetector<Input, Backend extends string>(platform: Platform<Input, Backend>, options: DetectorOptions<Backend>): Promise<Detector<Input, Backend>> {
  const requested = order(options.backend, platform.backends)
  const base = thresholds(options)
  const { signal } = options
  const { manifest, graph } = await loadModel(options.model ?? 'yolov3-tiny', platform.read, signal, options.onProgress)
  const auto = requested === 'auto' ? await platform.auto() : undefined
  const candidates = auto?.order ?? (requested as Backend[])
  const decoder = createDecoder(manifest)
  const { input } = manifest
  const shape = [1, 3, input.height, input.width]
  const outputs = manifest.outputs.map((output) => output.name)
  const fallbacks: BackendFailure<Backend>[] = [...(auto?.skipped ?? [])]

  let runtime!: Runtime
  let session: InferenceSession | undefined
  let backend!: Backend
  for (const [index, name] of candidates.entries()) {
    signal?.throwIfAborted()
    let created: InferenceSession | undefined
    try {
      const prepared = await platform.prepare(name)
      created = await prepared.runtime.InferenceSession.create(graph, prepared.options)
      signal?.throwIfAborted()
      validateGraph(created, manifest)
      // A provider can accept a graph and fail on its first run, for example when
      // a buffer exceeds a device limit. Probe before committing to a fallback chain.
      if (index < candidates.length - 1) {
        const probe = new prepared.runtime.Tensor('float32', new Float32Array(shape[1]! * shape[2]! * shape[3]!), shape)
        const result = await created.run({ [input.name]: probe })
        for (const tensor of Object.values(result)) tensor.dispose()
        probe.dispose()
      }
      session = created
      runtime = prepared.runtime
      backend = name
      break
    } catch (error) {
      await created?.release().catch(() => {})
      if (isAbort(error) || signal?.aborted) throw error
      // An incompatible graph fails everywhere; don't mask it as a provider problem.
      if (error instanceof Error && error.message.startsWith('Incompatible')) throw error
      fallbacks.push({ backend: name, error: message(error) })
    }
  }
  if (!session) {
    throw new Error(`Could not create an ONNX Runtime session for ${manifest.name}: ${fallbacks.map((f) => `${f.backend}: ${f.error}`).join('; ')}`)
  }
  const active = session

  // Serialize work per instance. In particular, never release a session while an
  // earlier call is awaiting image decoding or inference.
  let pending = Promise.resolve()
  let closing: Promise<void> | undefined
  function enqueue<T>(work: () => Promise<T>): Promise<T> {
    if (closing) return Promise.reject(new Error('Detector has been disposed'))
    const result = pending.then(work)
    pending = result.then(
      () => {},
      () => {},
    )
    return result
  }

  let buffer: Float32Array | undefined
  // Consume outputs before disposing them: a provider may own their memory.
  async function infer<T>(pixels: Float32Array, consume: (heads: Float32Array[], inferred: number) => T, signal?: AbortSignal): Promise<T> {
    signal?.throwIfAborted()
    const tensor = new runtime.Tensor('float32', pixels, shape)
    let result: InferenceSession.ReturnType | undefined
    try {
      result = await active.run({ [input.name]: tensor })
      const heads = manifest.outputs.map(({ name, shape }) => {
        const out = result![name]
        if (!out || out.type !== 'float32' || out.dims.length !== shape.length || !shape.every((dim, i) => dim === out.dims[i])) {
          throw new Error(`Invalid ${manifest.name} output: ${name}`)
        }
        return out.data as Float32Array
      })
      const inferred = performance.now()
      signal?.throwIfAborted()
      return consume(heads, inferred)
    } finally {
      tensor.dispose()
      if (result) for (const name of outputs) result[name]?.dispose()
    }
  }

  async function analyze(image: Input, overrides: Partial<DetectionOptions> & { signal?: AbortSignal }): Promise<Analysis> {
    const settings = thresholds(overrides, base)
    const { signal } = overrides
    signal?.throwIfAborted()
    const start = performance.now()
    const raw = await platform.image(image, signal)
    signal?.throwIfAborted()
    const read = performance.now()
    const { pixels, transform } = preprocess(raw, input, buffer)
    buffer = pixels
    const prepared = performance.now()
    const { decoded, inferred } = await infer(pixels, (heads, inferred) => ({ decoded: decoder.decode(heads, transform, settings.confidence), inferred }), signal)
    const detections = decoder.select(decoded, transform, settings)
    const end = performance.now()
    const timings: Timings = { read: read - start, preprocess: prepared - read, inference: inferred - prepared, postprocess: end - inferred, total: end - start }
    return {
      width: transform.width,
      height: transform.height,
      detections,
      timings,
      select: (changes = {}) => decoder.select(decoded, transform, thresholds(changes, settings)),
    }
  }

  const model: ModelInfo = {
    name: manifest.name,
    title: manifest.title,
    head: manifest.head.type,
    labels: Object.freeze([...manifest.labels]),
    input: { width: input.width, height: input.height, resize: input.resize },
    bytes: manifest.bytes,
  }

  function dispose() {
    closing ??= pending.then(() => active.release())
    return closing
  }

  return {
    model,
    backend,
    fallbacks,
    analyze: (image, overrides = {}) => enqueue(() => analyze(image, overrides)),
    detect: (image, overrides = {}) => enqueue(async () => (await analyze(image, overrides)).detections),
    warmup: () =>
      enqueue(async () => {
        await infer(new Float32Array(3 * input.width * input.height), () => {})
      }),
    dispose,
    [Symbol.asyncDispose]: dispose,
  }
}
