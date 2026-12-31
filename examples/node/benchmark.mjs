// Measure load time, cold start, warm latency and memory for each prepared model.
// Usage: node --expose-gc examples/node/benchmark.mjs [models...] [--runs 20] [--backend cpu|webgpu] [--json out.json]
// Each model runs in a fresh child process so peak RSS belongs to that model alone.
import { execFileSync } from 'node:child_process'
import { existsSync, writeFileSync } from 'node:fs'
import { cpus, loadavg, totalmem } from 'node:os'
import { fileURLToPath } from 'node:url'
import { parseArgs } from 'node:util'

const all = ['yolov3-tiny', 'yolov3', 'yolov2-tiny', 'yolov2', 'yolo9000', 'yolov1-tiny', 'yolov1']
const { values, positionals } = parseArgs({
  allowPositionals: true,
  options: { runs: { type: 'string', default: '20' }, backend: { type: 'string', default: 'cpu' }, json: { type: 'string' }, child: { type: 'boolean' } },
})
const models = new URL('../../.cache/example/models/', import.meta.url)
const image = fileURLToPath(new URL('../../.cache/example/dog.png', import.meta.url))
const quantile = (sorted, q) => sorted[Math.min(sorted.length - 1, Math.floor(q * sorted.length))]
const mib = (bytes) => Math.round(bytes / 2 ** 20)

async function measure(name) {
  const { createDetector } = await import('@hiddentn/yolo.js/node')
  const sharp = (await import('sharp')).default
  const { data, info } = await sharp(image).raw().toBuffer({ resolveWithObject: true })
  const raw = { data, width: info.width, height: info.height }
  globalThis.gc?.()
  const before = process.memoryUsage().rss
  let start = performance.now()
  const detector = await createDetector({ model: new URL(`${name}.json`, models), backend: values.backend })
  const load = performance.now() - start
  start = performance.now()
  const cold = await detector.analyze(raw)
  const first = performance.now() - start
  const totals = []
  const stages = { preprocess: [], inference: [], postprocess: [] }
  for (let i = 0; i < Number(values.runs); i++) {
    const { timings } = await detector.analyze(raw)
    totals.push(timings.total)
    for (const key of Object.keys(stages)) stages[key].push(timings[key])
  }
  const loaded = process.memoryUsage().rss
  await detector.dispose()
  globalThis.gc?.()
  const sorted = totals.sort((a, b) => a - b)
  const median = (list) =>
    quantile(
      [...list].sort((a, b) => a - b),
      0.5,
    )
  return {
    model: name,
    backend: detector.backend,
    detections: cold.detections.length,
    loadMs: load,
    firstMs: first,
    medianMs: quantile(sorted, 0.5),
    p95Ms: quantile(sorted, 0.95),
    stagesMedianMs: Object.fromEntries(Object.entries(stages).map(([key, list]) => [key, median(list)])),
    rssBeforeMiB: mib(before),
    rssLoadedMiB: mib(loaded),
    rssAfterDisposeMiB: mib(process.memoryUsage().rss),
    peakRssMiB: Math.round(process.resourceUsage().maxRSS / 1024),
  }
}

if (values.child) {
  process.stdout.write(JSON.stringify(await measure(positionals[0])))
} else {
  const names = (positionals.length ? positionals : all).filter((name) => existsSync(new URL(`${name}.json`, models)))
  const results = []
  for (const name of names) {
    const args = ['--expose-gc', fileURLToPath(import.meta.url), name, '--child', '--runs', values.runs, '--backend', values.backend]
    const result = JSON.parse(execFileSync(process.execPath, args, { encoding: 'utf8', maxBuffer: 1 << 24, stdio: ['ignore', 'pipe', 'ignore'] }))
    results.push(result)
    const { model, backend, loadMs, firstMs, medianMs, p95Ms, stagesMedianMs: s, peakRssMiB } = result
    console.log(
      `${model.padEnd(12)} ${backend.padEnd(6)} load ${loadMs.toFixed(0).padStart(5)} ms  first ${firstMs.toFixed(0).padStart(5)} ms  ` +
        `median ${medianMs.toFixed(1).padStart(7)} ms  p95 ${p95Ms.toFixed(1).padStart(7)} ms  (pre ${s.preprocess.toFixed(1)}, infer ${s.inference.toFixed(1)}, post ${s.postprocess.toFixed(1)})  peak RSS ${peakRssMiB} MiB`,
    )
  }
  const report = { node: process.version, cpu: cpus()[0]?.model, cores: cpus().length, memoryGiB: Math.round(totalmem() / 2 ** 30), loadAverage: loadavg(), runs: Number(values.runs), results }
  if (values.json) writeFileSync(values.json, `${JSON.stringify(report, null, 1)}\n`)
}
