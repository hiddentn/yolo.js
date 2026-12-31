import { createHash } from 'node:crypto'
import { expect, test, vi } from 'vitest'
import { fetchAsset, loadModel } from '../../../packages/yolo/src/core/model.js'
import { tinyV3 } from '../helpers.js'

const graph = new TextEncoder().encode('test')
const manifest = { ...tinyV3(), bytes: 4, sha256: createHash('sha256').update(graph).digest('hex') }
const encode = (value: unknown) => new TextEncoder().encode(JSON.stringify(value))

test('a preset name resolves to a local manifest and its sibling graph', async () => {
  const read = vi.fn().mockResolvedValueOnce(encode(manifest)).mockResolvedValueOnce(graph)
  const loaded = await loadModel('yolov3-tiny', read)
  expect(loaded.graph).toBe(graph)
  expect(loaded.manifest.name).toBe('yolov3-tiny')
  expect(read.mock.calls.map((call) => call[0])).toEqual(['models/yolov3-tiny.json', 'models/yolov3-tiny.onnx'])
})

test('manifest URLs resolve their graph relatively and verify only the supplied byte range', async () => {
  const view = new TextEncoder().encode('xxxtestxxx').subarray(3, 7)
  const read = vi.fn().mockResolvedValueOnce(encode(manifest)).mockResolvedValueOnce(view)
  const progress = vi.fn()
  await expect(loadModel(new URL('https://example.org/nested/model.json?v=4'), read, undefined, progress)).resolves.toMatchObject({ graph: view })
  expect(read).toHaveBeenLastCalledWith(new URL('https://example.org/nested/yolov3-tiny.onnx'), undefined, progress)
})

test('a manifest object accepts graph bytes or a graph location', async () => {
  const read = vi.fn(async () => graph)
  await expect(loadModel({ manifest, graph: graph.buffer as ArrayBuffer }, read)).resolves.toMatchObject({ graph })
  expect(read).not.toHaveBeenCalled()
  await loadModel({ manifest, graph: '/somewhere/else.onnx' }, read)
  expect(read).toHaveBeenCalledWith('/somewhere/else.onnx', undefined, undefined)
  await expect(loadModel({ manifest }, read)).rejects.toThrow(/graph bytes or a graph location/)
})

test('rejects mismatched graphs, sizes, bad sources and invalid manifests before reading weights', async () => {
  const read = vi.fn().mockResolvedValueOnce(encode(manifest)).mockResolvedValueOnce(new TextEncoder().encode('tesT'))
  await expect(loadModel('C:\\models\\manifest.json', read)).rejects.toThrow(/SHA-256/)
  expect(read).toHaveBeenLastCalledWith('C:\\models\\yolov3-tiny.onnx', undefined, undefined)
  await expect(loadModel({ manifest, graph: new Uint8Array(3) }, read)).rejects.toThrow(/4 bytes/)
  await expect(loadModel('model.onnx', read)).rejects.toThrow(/\.json/)
  await expect(loadModel(42 as never, read)).rejects.toThrow(TypeError)
  const invalid = vi.fn(async () => encode({ ...manifest, version: 1 }))
  await expect(loadModel('./manifest.json', invalid)).rejects.toThrow(/Invalid model manifest/)
  expect(invalid).toHaveBeenCalledTimes(1)
  await expect(loadModel('yolov3-tiny', read, AbortSignal.abort())).rejects.toMatchObject({ name: 'AbortError' })
})

test('fetchAsset reports HTTP status and streams progress', async () => {
  vi.stubGlobal(
    'fetch',
    vi.fn(async (url: string) => {
      if (url.includes('missing')) return new Response(null, { status: 404 })
      const body = new ReadableStream({
        start(controller) {
          controller.enqueue(new Uint8Array([1, 2]))
          controller.enqueue(new Uint8Array([3]))
          controller.close()
        },
      })
      return new Response(body, { headers: { 'content-length': '3' } })
    }),
  )
  try {
    await expect(fetchAsset('/models/missing.onnx')).rejects.toThrow(/missing\.onnx: HTTP 404/)
    const events: number[] = []
    const bytes = await fetchAsset('/models/a.onnx', undefined, ({ loaded, total }) => {
      events.push(loaded)
      expect(total).toBe(3)
    })
    expect([...bytes]).toEqual([1, 2, 3])
    expect(events).toEqual([0, 2, 3])
  } finally {
    vi.unstubAllGlobals()
  }
})
