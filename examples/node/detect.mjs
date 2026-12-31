// Detect objects in a local image and print JSON.
// Usage: node examples/node/detect.mjs [image] [--model yolov3-tiny] [--backend cpu|webgpu] [--confidence 0.25]
import { parseArgs } from 'node:util'
import { createDetector } from '@hiddentn/yolo.js/node'

const { values, positionals } = parseArgs({
  allowPositionals: true,
  options: {
    model: { type: 'string', default: 'yolov3-tiny' },
    backend: { type: 'string', default: 'cpu' },
    confidence: { type: 'string', default: '0.25' },
  },
})
const models = new URL('../../.cache/example/models/', import.meta.url)
const image = positionals[0] ?? new URL('../../.cache/example/dog.jpg', import.meta.url)

// 'webgpu' falls back to the CPU provider when no adapter is available.
await using detector = await createDetector({
  model: new URL(`${values.model}.json`, models),
  backend: values.backend === 'webgpu' ? ['webgpu', 'cpu'] : 'cpu',
  confidence: Number(values.confidence),
})
const { detections, timings } = await detector.analyze(image)
console.log(JSON.stringify({ model: detector.model.name, backend: detector.backend, fallbacks: detector.fallbacks, timings, detections }, null, 2))
