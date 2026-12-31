import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import { mkdirSync, writeFileSync } from 'node:fs'
import { readFile } from 'node:fs/promises'
import { test } from 'node:test'
import { fileURLToPath } from 'node:url'
import sharp from 'sharp'
import { createDetector, models } from '@hiddentn/yolo.js'
import { createDetector as fromNode } from '@hiddentn/yolo.js/node'
import { preprocess } from '../../packages/yolo/dist/core/preprocess.js'
import { compare, example, fixture, manifestUrl, modelNames, prepared } from './parity.mjs'

const evidence = {}
const tiny = manifestUrl('yolov3-tiny')
const png = new URL('dog.png', example)

for (const name of modelNames) {
  test(`${name} matches pinned Darknet on every fixture image (Node CPU)`, { skip: !prepared(name) && `run pnpm model:prepare ${name}` }, async () => {
    const { cases } = fixture(name)
    const start = performance.now()
    const detector = await createDetector({ model: manifestUrl(name) })
    const load = performance.now() - start
    try {
      assert.equal(detector.backend, 'cpu')
      assert.equal(detector.model.name, name)
      assert.equal(detector.model.title, models[name].title)
      const report = { load, cases: {} }
      for (const [image, reference] of Object.entries(cases)) {
        const path = fileURLToPath(new URL(`${image}.png`, example))
        const data = await sharp(path).raw().toBuffer()
        const { pixels } = preprocess({ width: reference.width, height: reference.height, data }, detector.model.input)
        assert.equal(createHash('sha256').update(pixels).digest('hex'), reference.inputSha256, `${name} ${image} input tensor`)
        const analysis = await detector.analyze(path)
        const result = compare(analysis.detections, reference, { labels: detector.model.labels })
        assert.deepEqual(result.problems, [], `${name} ${image}`)
        report.cases[image] = { ...result, timings: analysis.timings }
      }
      evidence[name] = report
    } finally {
      await detector.dispose()
    }
  })
}

test('YOLO9000 reports WordTree synsets and differs from the broken upstream CPU path', { skip: !prepared('yolo9000') }, async () => {
  const detector = await createDetector({ model: manifestUrl('yolo9000') })
  try {
    const boxes = await detector.detect(fileURLToPath(png))
    assert.deepEqual(boxes.map((b) => b.label).sort(), ['bicycle', 'canine', 'car', 'carnivore', 'feline'])
    assert.equal(boxes.find((b) => b.label === 'car').synset, 'n02958343')
    const { cases } = fixture('yolo9000')
    assert.equal(cases.dog.upstreamNaNs, 134710)
    assert.notDeepEqual(cases.dog.upstreamDetections.map((d) => d.classId).sort(), boxes.map((b) => b.labelIndex).sort())
    // A lower hierarchy threshold descends further without another inference.
    const analysis = await detector.analyze(fileURLToPath(png), { hierarchyThreshold: 0.5 })
    const deeper = analysis.select({ hierarchyThreshold: 0.1 })
    const before = new Set(analysis.detections.map((d) => d.label))
    assert.ok(deeper.some((d) => !before.has(d.label)))
  } finally {
    await detector.dispose()
  }
})

test('Node conditional exports, preset names, warmup, file URLs, encoded buffers and JPEG input', async (t) => {
  assert.equal(createDetector, fromNode)
  process.chdir(fileURLToPath(example))
  const detector = await createDetector({ model: 'yolov3-tiny', backend: 'cpu' })
  t.after(() => detector.dispose())
  assert.deepEqual(detector.model.input, { width: 416, height: 416, resize: 'letterbox' })
  await detector.warmup()
  const reference = fixture('yolov3-tiny').cases.dog
  assert.deepEqual(compare(await detector.detect(png), reference).problems, [])
  assert.deepEqual(compare(await detector.detect(await readFile(png)), reference).problems, [])
  const jpg = await detector.detect(new URL('dog.jpg', example))
  assert.ok(jpg.some((box) => box.label === 'dog'))
  assert.ok(jpg.some((box) => box.label === 'bicycle'))
})

test('manifest objects, RGB and RGBA pixels, per-call overrides and lifecycle', async () => {
  const manifest = JSON.parse(await readFile(tiny, 'utf8'))
  const graph = await readFile(new URL('models/yolov3-tiny.onnx', example))
  const detector = await createDetector({ model: { manifest, graph }, maxDetections: 1 })
  try {
    const rgb = { data: await sharp(fileURLToPath(png)).raw().toBuffer(), width: 768, height: 576 }
    const rgba = { ...rgb, data: await sharp(fileURLToPath(png)).ensureAlpha().raw().toBuffer() }
    const [limited, all, none] = await Promise.all([detector.detect(rgb), detector.detect(rgba, { maxDetections: 100 }), detector.detect(rgb, { confidence: 1 })])
    assert.deepEqual(compare(all, fixture('yolov3-tiny').cases.dog).problems, [])
    assert.deepEqual(limited, all.slice(0, 1))
    assert.deepEqual(none, [])
    await assert.rejects(detector.detect(rgb, { confidence: 1.01 }), /confidence/)
    await assert.rejects(detector.detect({ ...rgb, height: 1 }), /RGB/)
    await assert.rejects(detector.detect(new Uint8Array([0, 1, 2])))
    const controller = new AbortController()
    const cancelled = detector.detect(rgb, { signal: controller.signal })
    controller.abort()
    await assert.rejects(cancelled, { name: 'AbortError' })
    const final = detector.detect(rgb)
    const closing = detector.dispose()
    assert.deepEqual(await final, limited)
    await closing
    await assert.rejects(detector.detect(rgb), /disposed/)
  } finally {
    await detector.dispose()
  }
})

test('rejects unsupported backends, failed loads, tampered graphs and cancellation', async () => {
  await assert.rejects(createDetector({ model: tiny, backend: 'wasm' }), /Unsupported backend 'wasm'/)
  await assert.rejects(createDetector({ model: './missing.json' }), { code: 'ENOENT' })
  await assert.rejects(createDetector({ model: tiny, signal: AbortSignal.abort() }), { name: 'AbortError' })
  const manifest = JSON.parse(await readFile(tiny, 'utf8'))
  const graph = await readFile(new URL('models/yolov3-tiny.onnx', example))
  graph[graph.length - 1] ^= 1
  await assert.rejects(createDetector({ model: { manifest, graph } }), /SHA-256 mismatch/)
  graph[graph.length - 1] ^= 1
  // Rename an output without changing its length; the manifest digest must follow.
  let index = graph.indexOf('head1')
  while (index !== -1) {
    Buffer.from('wrong').copy(graph, index)
    index = graph.indexOf('head1', index + 5)
  }
  const sha256 = createHash('sha256').update(graph).digest('hex')
  await assert.rejects(createDetector({ model: { manifest: { ...manifest, sha256 }, graph } }), /Incompatible yolov3-tiny graph.*head1/)
})

test.after(() => {
  if (!Object.keys(evidence).length) return
  const directory = new URL('../../.cache/evidence/', import.meta.url)
  mkdirSync(directory, { recursive: true })
  writeFileSync(new URL(`node-parity-${process.version}.json`, directory), `${JSON.stringify({ node: process.version, platform: `${process.platform}-${process.arch}`, models: evidence }, null, 1)}\n`)
})
