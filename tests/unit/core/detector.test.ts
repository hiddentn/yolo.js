import { createHash } from 'node:crypto'
import { expect, test, vi } from 'vitest'
import { openDetector, type Platform } from '../../../packages/yolo/src/core/detector.js'
import type { RawImage } from '../../../packages/yolo/src/core/types.js'
import { tinyV2 } from '../helpers.js'

const graph = new Uint8Array([1, 2, 3, 4])
const manifest = { ...tinyV2(), bytes: 4, sha256: createHash('sha256').update(graph).digest('hex') }
const image: RawImage = { width: 2, height: 2, data: new Uint8Array(12).fill(128) }

class Tensor {
  constructor(
    public type: string,
    public data: Float32Array,
    public dims: number[],
  ) {}
  dispose = vi.fn()
}

/** One dog box at the image center from every run: objectness 0.95, dog logit 8. */
function head() {
  const stride = 169
  const data = new Float32Array(425 * stride).fill(-20)
  const base = 2 * 85 * stride + 6 * 13 + 6
  for (let c = 0; c < 4; c++) data[base + c * stride] = 0
  data[base + 4 * stride] = 3
  for (let c = 0; c < 80; c++) data[base + (5 + c) * stride] = 0
  data[base + (5 + 16) * stride] = 8
  return data
}

function fakeSession(behavior: { create?: Error; run?: Error; outputs?: unknown } = {}) {
  const session = {
    inputMetadata: [{ name: 'images', isTensor: true, type: 'float32', shape: [1, 3, 416, 416] }],
    outputMetadata: [{ name: 'head0', isTensor: true, type: 'float32', shape: [1, 425, 13, 13] }],
    run: vi.fn(async () => {
      if (behavior.run) throw behavior.run
      return behavior.outputs ?? { head0: new Tensor('float32', head(), [1, 425, 13, 13]) }
    }),
    release: vi.fn(async () => {}),
  }
  return session
}

function platform(sessions: Record<string, ReturnType<typeof fakeSession> | Error>, auto: string[] = ['gpu', 'cpu']): Platform<RawImage, 'gpu' | 'cpu'> {
  return {
    backends: ['gpu', 'cpu'],
    auto: async () => ({ order: auto as ('gpu' | 'cpu')[] }),
    prepare: async (backend) => {
      const session = sessions[backend]
      if (session instanceof Error) throw session
      const runtime = { InferenceSession: { create: vi.fn(async () => session) }, Tensor } as never
      return { runtime, options: { executionProviders: [backend] } }
    },
    read: async (location) => (String(location).endsWith('.json') ? new TextEncoder().encode(JSON.stringify(manifest)) : graph),
    image: async (input) => input,
  }
}

test('detects, reports model info, timings and reselects candidates without inference', async () => {
  const cpu = fakeSession()
  const detector = await openDetector(platform({ cpu }, ['cpu']), { model: 'yolov2-tiny' })
  expect(detector.backend).toBe('cpu')
  expect(detector.fallbacks).toEqual([])
  expect(detector.model).toMatchObject({ name: 'yolov2-tiny', title: 'Tiny YOLOv2', head: 'region', input: { width: 416, height: 416, resize: 'letterbox' } })
  const [dog] = await detector.detect(image)
  expect(dog).toMatchObject({ label: 'dog', labelIndex: 16 })
  expect(dog!.score).toBeGreaterThan(0.9)
  const analysis = await detector.analyze(image, { confidence: 0.05 })
  expect(cpu.run).toHaveBeenCalledTimes(2)
  expect(analysis).toMatchObject({ width: 2, height: 2 })
  for (const key of ['read', 'preprocess', 'inference', 'postprocess', 'total'] as const) expect(analysis.timings[key]).toBeGreaterThanOrEqual(0)
  expect(analysis.select({ confidence: 0.99 })).toEqual([])
  expect(analysis.select()).toEqual(analysis.detections)
  expect(() => analysis.select({ confidence: 0.01 })).toThrow(/below the analyzed minimum/)
  expect(cpu.run).toHaveBeenCalledTimes(2)
  await detector.dispose()
  expect(cpu.release).toHaveBeenCalledOnce()
})

test('falls back when a provider is unavailable, fails to create a session, or fails its probe run', async () => {
  const probe = fakeSession({ run: new Error('buffer exceeds maxStorageBufferBindingSize') })
  const cpu = fakeSession()
  const detector = await openDetector(platform({ gpu: probe, cpu }), {})
  expect(detector.backend).toBe('cpu')
  expect(detector.fallbacks).toEqual([{ backend: 'gpu', error: 'buffer exceeds maxStorageBufferBindingSize' }])
  expect(probe.release).toHaveBeenCalledOnce()
  // The last candidate is not probed: its first real run reports any error.
  expect(cpu.run).not.toHaveBeenCalled()
  await detector.dispose()

  const unavailable = await openDetector(platform({ gpu: new Error('No WebGPU adapter is available'), cpu: fakeSession() }), { backend: ['gpu', 'cpu'] })
  expect(unavailable.fallbacks).toEqual([{ backend: 'gpu', error: 'No WebGPU adapter is available' }])
  await unavailable.dispose()

  const working = fakeSession()
  const gpu = await openDetector(platform({ gpu: working, cpu: fakeSession() }), { backend: 'auto' })
  expect(gpu.backend).toBe('gpu')
  expect(working.run).toHaveBeenCalledOnce()
  await gpu.dispose()
})

test('an explicit single provider does not fall back, and all failures are reported together', async () => {
  await expect(openDetector(platform({ gpu: new Error('no adapter'), cpu: fakeSession() }), { backend: 'gpu' })).rejects.toThrow(/gpu: no adapter/)
  await expect(openDetector(platform({ gpu: new Error('no adapter'), cpu: new Error('broken') }), {})).rejects.toThrow(/gpu: no adapter; cpu: broken/)
  await expect(openDetector(platform({ cpu: fakeSession() }), { backend: 'tpu' as never })).rejects.toThrow(/Unsupported backend 'tpu'.*'gpu', 'cpu'/)
  await expect(openDetector(platform({ cpu: fakeSession() }), { backend: [] })).rejects.toThrow(/at least one/)
})

test('an incompatible graph fails immediately instead of falling back', async () => {
  const wrong = fakeSession()
  wrong.outputMetadata = [{ name: 'head0', isTensor: true, type: 'float32', shape: [1, 255, 13, 13] }]
  const cpu = fakeSession()
  await expect(openDetector(platform({ gpu: wrong, cpu }), {})).rejects.toThrow(/Incompatible yolov2-tiny graph: expected head0 float32 \[1, 425, 13, 13\]/)
  expect(wrong.release).toHaveBeenCalledOnce()
})

test('validates options, serializes calls, honors cancellation and disposes after pending work', async () => {
  const cpu = fakeSession()
  await expect(openDetector(platform({ cpu }, ['cpu']), { confidence: 2 })).rejects.toThrow(/confidence/)
  const detector = await openDetector(platform({ cpu }, ['cpu']), { maxDetections: 1 })
  await expect(detector.detect(image, { iouThreshold: NaN })).rejects.toThrow(/iouThreshold/)
  await expect(detector.detect(image, { hierarchyThreshold: -1 })).rejects.toThrow(/hierarchyThreshold/)
  await expect(detector.detect(image, { maxDetections: 0.5 })).rejects.toThrow(/maxDetections/)
  const controller = new AbortController()
  const cancelled = detector.detect(image, { signal: controller.signal })
  controller.abort()
  await expect(cancelled).rejects.toMatchObject({ name: 'AbortError' })
  const pending = detector.detect(image)
  const closing = detector[Symbol.asyncDispose]()
  await expect(pending).resolves.toHaveLength(1)
  await closing
  expect(cpu.release).toHaveBeenCalledOnce()
  await expect(detector.detect(image)).rejects.toThrow(/disposed/)
  await expect(detector.warmup()).rejects.toThrow(/disposed/)
  await detector.dispose()
  expect(cpu.release).toHaveBeenCalledOnce()
})

test('rejects malformed outputs and cancels loading', async () => {
  const bad = fakeSession({ outputs: { head0: new Tensor('float32', new Float32Array(3), [1, 3]) } })
  const detector = await openDetector(platform({ cpu: bad }, ['cpu']), {})
  await expect(detector.detect(image)).rejects.toThrow(/Invalid yolov2-tiny output: head0/)
  await detector.dispose()
  await expect(openDetector(platform({ cpu: fakeSession() }, ['cpu']), { signal: AbortSignal.abort() })).rejects.toMatchObject({ name: 'AbortError' })
})
