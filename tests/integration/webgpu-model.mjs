// Check one model on strict Node WebGPU against its Darknet fixture and print JSON.
// Usage: VK_ICD_FILENAMES=<icd.json> node tests/integration/webgpu-model.mjs yolov2 [dog horses ...]
import { fileURLToPath } from 'node:url'
import { createDetector } from '@hiddentn/yolo.js/node'
import { compare, example, fixture, manifestUrl } from './parity.mjs'

const [name = 'yolov3-tiny', ...images] = process.argv.slice(2)
const start = performance.now()
const detector = await createDetector({ model: manifestUrl(name), backend: 'webgpu' })
const load = performance.now() - start
const cases = {}
try {
  for (const image of images.length ? images : ['dog']) {
    const analysis = await detector.analyze(fileURLToPath(new URL(`${image}.png`, example)))
    const outcome = compare(analysis.detections, fixture(name).cases[image])
    cases[image] = { ...outcome, timings: analysis.timings }
  }
} finally {
  await detector.dispose()
}
const passed = Object.values(cases).every((outcome) => outcome.problems.length === 0)
process.stdout.write(`${JSON.stringify({ model: name, backend: detector.backend, load, passed, cases })}\n`)
process.exitCode = passed ? 0 : 1
