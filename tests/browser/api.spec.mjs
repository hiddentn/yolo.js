import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { expect, test } from '@playwright/test'
import { compare, fixture, modelNames, prepared } from '../integration/parity.mjs'
import { mib, sampler } from './memory.mjs'

const tinyModels = ['yolov3-tiny', 'yolov2-tiny', 'yolov1-tiny']
const evidence = { models: {}, webgpu: {}, video: {} }

test.beforeEach(async ({ page }) => {
  await page.goto('/api-test.html')
  await page.waitForFunction(() => window.ready)
})

/** Load a model in the page and detect every fixture image from a PNG Blob. */
async function runModel(page, name, backend, images) {
  return page.evaluate(
    async ({ name, backend, images }) => {
      const start = performance.now()
      const detector = await window.createDetector({ model: `/models/${name}.json`, backend })
      const load = performance.now() - start
      try {
        const warm = performance.now()
        await detector.warmup()
        const warmup = performance.now() - warm
        const cases = {}
        for (const image of images) {
          const blob = await (await fetch(`/${image}.png`)).blob()
          const analysis = await detector.analyze(blob)
          cases[image] = { detections: analysis.detections, timings: analysis.timings }
        }
        return { backend: detector.backend, fallbacks: detector.fallbacks, load, warmup, isolated: crossOriginIsolated, cases }
      } finally {
        await detector.dispose()
      }
    },
    { name, backend, images },
  )
}

function checkParity(name, result) {
  const { cases } = fixture(name)
  const report = {}
  for (const [image, { detections, timings }] of Object.entries(result.cases)) {
    const outcome = compare(detections, cases[image])
    expect(outcome.problems, `${name} ${image}`).toEqual([])
    report[image] = { ...outcome, timings }
  }
  return report
}

for (const name of modelNames) {
  test(`${name} matches pinned Darknet on WASM`, async ({ page, browserName }) => {
    test.skip(!prepared(name), `run pnpm model:prepare ${name}`)
    test.skip(browserName !== 'chromium' && !tinyModels.includes(name) && !process.env.ALL_MODELS, 'full models run on Chromium; set ALL_MODELS=1 for every engine')
    test.setTimeout(600_000)
    const memory = sampler()
    const result = await runModel(page, name, 'wasm', Object.keys(fixture(name).cases))
    const rss = memory.stop()
    expect(result.backend).toBe('wasm')
    evidence.models[name] = {
      load: result.load,
      warmup: result.warmup,
      isolated: result.isolated,
      browserRssMiB: rss && { baseline: mib(rss.baseline), peak: mib(rss.peak), final: mib(rss.final) },
      cases: checkParity(name, result),
    }
  })
}

// Software WebGPU is slow; WEBGPU_MODELS=all adds the full-size models.
const webgpuModels = process.env.WEBGPU_MODELS === 'all' ? modelNames : tinyModels
for (const name of webgpuModels) {
  test(`${name} matches pinned Darknet on WebGPU (software adapter)`, async ({ page, browserName }) => {
    test.skip(browserName !== 'chromium', 'SwiftShader WebGPU is available in headless Chromium')
    test.skip(!prepared(name), `run pnpm model:prepare ${name}`)
    test.setTimeout(600_000)
    const result = await runModel(page, name, 'webgpu', ['dog', 'horses'])
    expect(result.backend).toBe('webgpu')
    evidence.webgpu[name] = { load: result.load, warmup: result.warmup, cases: checkParity(name, result) }
  })
}

test('auto skips software WebGPU adapters with a reason and an explicit chain falls back', async ({ page, browserName }) => {
  const auto = await page.evaluate(async () => {
    const detector = await window.createDetector({ model: '/models/yolov3-tiny.json' })
    const result = { backend: detector.backend, fallbacks: detector.fallbacks, reason: await window.webgpuUnavailable() }
    await detector.dispose()
    return result
  })
  // Hardware adapters would legitimately select WebGPU here.
  if (auto.reason) {
    expect(auto.backend).toBe('wasm')
    expect(auto.fallbacks).toEqual([{ backend: 'webgpu', error: auto.reason }])
  } else {
    expect(auto.backend).toBe('webgpu')
  }
  if (browserName === 'chromium') expect(auto.reason).toMatch(/software WebGPU adapter/)

  await page.addInitScript(() => Object.defineProperty(Navigator.prototype, 'gpu', { get: () => undefined }))
  await page.reload()
  await page.waitForFunction(() => window.ready)
  const chain = await page.evaluate(async () => {
    const detector = await window.createDetector({ model: '/models/yolov3-tiny.json', backend: ['webgpu', 'wasm'] })
    const result = { backend: detector.backend, fallbacks: detector.fallbacks }
    await detector.dispose()
    const strict = await window.createDetector({ model: '/models/yolov3-tiny.json', backend: 'webgpu' }).then(
      () => 'created',
      (error) => error.message,
    )
    return { ...result, strict }
  })
  expect(chain.backend).toBe('wasm')
  expect(chain.fallbacks).toEqual([{ backend: 'webgpu', error: 'WebGPU is not available in this browser or context' }])
  expect(chain.strict).toMatch(/webgpu: WebGPU is not available/)
})

test('every browser input type gives the same detections, CSS size does not matter', async ({ page }) => {
  const results = await page.evaluate(async () => {
    const detector = await window.createDetector({ model: '/models/yolov3-tiny.json', backend: 'wasm' })
    try {
      const image = new Image(160, 90)
      image.src = '/dog.png'
      await image.decode()
      const { naturalWidth: width, naturalHeight: height } = image
      const canvas = document.createElement('canvas')
      canvas.width = width
      canvas.height = height
      const context = canvas.getContext('2d')
      context.drawImage(image, 0, 0)
      const data = context.getImageData(0, 0, width, height)
      const file = await (await fetch('/dog.png')).blob()
      const bitmap = await createImageBitmap(file)
      const offscreen = new OffscreenCanvas(width, height)
      offscreen.getContext('2d').drawImage(bitmap, 0, 0)
      const raw = { width, height, data: new Uint8Array(data.data.buffer.slice(0)) }
      const inputs = { image, canvas, data, file, bitmap, offscreen, raw }
      if (typeof VideoFrame !== 'undefined') inputs.videoFrame = new VideoFrame(bitmap, { timestamp: 0 })
      const outputs = {}
      for (const [name, input] of Object.entries(inputs)) outputs[name] = await detector.detect(input)
      inputs.videoFrame?.close()
      bitmap.close()
      return outputs
    } finally {
      await detector.dispose()
    }
  })
  const reference = fixture('yolov3-tiny').cases.dog
  for (const [name, detections] of Object.entries(results)) expect(compare(detections, reference).problems, name).toEqual([])
})

test('a module worker hosts the detector and accepts transferred ImageBitmaps', async ({ page }) => {
  const result = await page.evaluate(async () => {
    const worker = window.createWorker()
    const call = (message, transfer = []) =>
      new Promise((resolve, reject) => {
        worker.onmessage = ({ data }) => (data.type === 'error' ? reject(new Error(data.message)) : resolve(data))
        worker.postMessage(message, transfer)
      })
    try {
      const opened = await call({ type: 'open', model: '/models/yolov3-tiny.json', backend: 'wasm' })
      const bitmap = await createImageBitmap(await (await fetch('/dog.png')).blob())
      const detected = await call({ type: 'detect', image: bitmap }, [bitmap])
      await call({ type: 'close' })
      return { opened, detected, transferred: bitmap.width === 0 }
    } finally {
      worker.terminate()
    }
  })
  expect(result.opened.backend).toBe('wasm')
  expect(result.transferred).toBe(true)
  expect(compare(result.detected.detections, fixture('yolov3-tiny').cases.dog).problems).toEqual([])
})

/**
 * Play a real video file and detect frames continuously in a worker, one frame
 * in flight, as the playground does. Reports labels per time window, throughput
 * and JS heap before and after.
 */
async function sustain(page, { src, seconds, windows = [] }) {
  return page.evaluate(
    async ({ src, seconds, windows }) => {
      const video = document.createElement('video')
      video.muted = true
      video.playsInline = true
      // Restart by hand: WebKit (WPE, GStreamer) stops advancing currentTime with loop.
      video.addEventListener('ended', () => {
        video.currentTime = 0
        void video.play()
      })
      const type = src.endsWith('.webm') ? 'video/webm; codecs="vp9"' : 'video/mp4; codecs="avc1.4D401E"'
      video.src = video.canPlayType(type) ? src : src.replace(/\.webm$/, '.mp4')
      document.body.append(video)
      await video.play()
      const resolution = [video.videoWidth, video.videoHeight]
      const worker = window.createWorker()
      const call = (message, transfer = []) =>
        new Promise((resolve, reject) => {
          const timer = setTimeout(() => reject(new Error(`worker did not answer ${message.type} within 60 s at ${video.currentTime} s`)), 60_000)
          worker.onmessage = ({ data }) => {
            clearTimeout(timer)
            if (data.type === 'error') reject(new Error(data.message))
            else resolve(data)
          }
          worker.postMessage(message, transfer)
        })
      const heap = () => (window.gc?.(), performance.memory?.usedJSHeapSize)
      const opening = performance.now()
      await call({ type: 'open', model: '/models/yolov3-tiny.json', backend: 'wasm' })
      const load = performance.now() - opening
      const labels = windows.map(() => new Set())
      let frames = 0
      let inference = 0
      let boxes = 0
      const heapStart = heap()
      const start = performance.now()
      const end = start + seconds * 1000
      while (performance.now() < end) {
        // The restart seek briefly leaves no current frame.
        if (video.readyState < 2) {
          await new Promise((resolve) => {
            video.addEventListener('canplay', resolve, { once: true })
            setTimeout(resolve, 1000)
          })
          continue
        }
        const time = video.currentTime
        const bitmap = await createImageBitmap(video)
        const { detections, timings } = await call({ type: 'detect', image: bitmap }, [bitmap])
        frames++
        inference += timings.inference
        boxes += detections.length
        windows.forEach(([from, to], i) => {
          if (time >= from && time < to) for (const d of detections) labels[i].add(d.label)
        })
      }
      const elapsed = (performance.now() - start) / 1000
      await call({ type: 'close' })
      worker.terminate()
      video.pause()
      video.removeAttribute('src')
      video.load()
      video.remove()
      await new Promise((resolve) => setTimeout(resolve, 500))
      return {
        source: src,
        load,
        frames,
        fps: frames / elapsed,
        meanInference: inference / frames,
        meanDetections: boxes / frames,
        heapStart,
        heapEnd: heap(),
        labels: labels.map((set) => [...set].sort()),
        resolution,
        isolated: crossOriginIsolated,
      }
    },
    { src, seconds, windows },
  )
}

test('sustained detection on real video files keeps memory stable and releases resources', async ({ page, browserName }) => {
  test.setTimeout(300_000)
  const memory = sampler(250)
  const slideshow = await sustain(page, {
    src: '/videos/slideshow.webm',
    seconds: 20,
    windows: [
      [0.2, 1.8],
      [2.2, 3.8],
      [4.2, 7.8],
    ],
  })
  const middle = memory.stop()
  const second = sampler(250)
  const traffic = await sustain(page, { src: '/videos/traffic.webm', seconds: 40 })
  const rss = second.stop()
  expect(slideshow.frames).toBeGreaterThan(20)
  expect(slideshow.labels[0]).toContain('dog')
  expect(slideshow.labels[1]).toContain('horse')
  expect(slideshow.labels[2]).toContain('person')
  expect(traffic.frames).toBeGreaterThan(40)
  expect(traffic.meanDetections).toBeGreaterThan(0)
  if (traffic.heapStart !== undefined) expect(traffic.heapEnd - traffic.heapStart).toBeLessThan(32 * 2 ** 20)
  // A second long session must not keep growing the process tree.
  if (middle && rss) expect(rss.final - middle.final).toBeLessThan(256 * 2 ** 20)
  evidence.video[browserName] = {
    slideshow,
    traffic,
    browserRssMiB: rss && { afterSlideshow: mib(middle.final), peakDuringTraffic: mib(rss.peak), afterTraffic: mib(rss.final) },
  }
})

test.afterAll(async ({ browserName }) => {
  if (!Object.values(evidence).some((section) => Object.keys(section).length)) return
  const directory = new URL('../../.cache/evidence/', import.meta.url)
  const file = new URL(`browser-${browserName}.json`, directory)
  mkdirSync(directory, { recursive: true })
  // Merge with earlier partial runs so a filtered rerun keeps the other results.
  const previous = existsSync(file) ? JSON.parse(readFileSync(file, 'utf8')) : {}
  const merged = { browser: browserName }
  for (const [section, entries] of Object.entries(evidence)) merged[section] = { ...previous[section], ...entries }
  writeFileSync(file, `${JSON.stringify(merged, null, 1)}\n`)
})
