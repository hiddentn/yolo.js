import { existsSync } from 'node:fs'
import { expect, test } from '@playwright/test'

// The playground runs Tiny YOLOv3 on WebAssembly (auto skips software WebGPU adapters).
// Firefox and WebKit run the same flows; only Chromium reports JS heap sizes for the memory check.

/**
 * Fail the test on uncaught page errors and console errors. Chromium and WebKit
 * log a 404 when the availability check probes an unprepared model's manifest.
 */
function watch(page) {
  const errors = []
  const probes = new Set()
  page.on('pageerror', (error) => errors.push(error.message))
  page.on('response', (response) => {
    if (response.status() === 404 && response.request().method() === 'HEAD' && /\/models\/[\w-]+\.json$/.test(response.url())) probes.add(response.url())
  })
  page.on('console', (message) => {
    if (message.type() !== 'error') return
    const url = message.location()?.url
    if (/status of 404/.test(message.text()) && (probes.has(url) || /\/models\/[\w-]+\.json$/.test(url ?? ''))) return
    errors.push(message.text())
  })
  return errors
}

const metrics = (page) => page.getByTestId('metrics')
const overlay = (page) => page.getByTestId('overlay')
const count = (page) => page.getByTestId('detection-count')
const number = async (locator, name) => Number(await locator.getAttribute(name))

async function labels(page) {
  return (await overlay(page).getAttribute('data-labels')).split(',').filter(Boolean)
}

async function listed(page) {
  return page
    .getByTestId('detections')
    .locator('li[data-label]')
    .evaluateAll((items) => items.map((item) => item.dataset.label))
}

async function openVideo(page, title) {
  await page.getByRole('tab', { name: 'Videos' }).click()
  await page.getByRole('button', { name: `Sample video ${title}` }).click()
  await expect(page.getByTestId('stage')).toHaveAttribute('data-source', 'video')
  await expect(page.getByRole('button', { name: 'Play' })).toBeEnabled()
}

async function heap(page) {
  return page.evaluate(async () => {
    for (let i = 0; i < 3; i++) {
      window.gc?.()
      await new Promise((resolve) => setTimeout(resolve, 50))
    }
    return performance.memory?.usedJSHeapSize ?? 0
  })
}

test('detects the sample image and refines thresholds without inference', async ({ page }) => {
  const errors = watch(page)
  await page.goto('/')
  await expect(metrics(page)).toHaveAttribute('data-inferences', '1')
  await expect(page.getByTestId('active-backend')).toHaveText('WebAssembly')
  await expect.poll(() => listed(page)).toEqual(expect.arrayContaining(['dog', 'bicycle', 'car']))
  const boxes = Number(await count(page).textContent())
  expect(boxes).toBeGreaterThanOrEqual(3)
  await expect(overlay(page)).toHaveAttribute('data-boxes', String(boxes))
  expect(await labels(page)).toEqual(expect.arrayContaining(['dog', 'bicycle', 'car']))

  const confidence = page.getByRole('slider', { name: 'Confidence' })
  await confidence.press('End')
  await expect(count(page)).toHaveText('0')
  await expect(page.getByText(/^No detections/)).toBeVisible()
  await expect(overlay(page)).toHaveAttribute('data-boxes', '0')
  await confidence.press('Home')
  await expect.poll(async () => Number(await count(page).textContent())).toBeGreaterThan(boxes)
  await confidence.press('End')
  await confidence.press('Home')
  for (let i = 0; i < 20; i++) await confidence.press('ArrowRight')
  await expect(count(page)).toHaveText(String(boxes))

  const iou = page.getByRole('slider', { name: 'IoU threshold' })
  await iou.press('End')
  await expect.poll(async () => Number(await count(page).textContent())).toBeGreaterThan(boxes)
  await iou.press('Home')
  await expect.poll(async () => Number(await count(page).textContent())).toBeLessThan(boxes)
  for (let i = 0; i < 45; i++) await iou.press('ArrowRight')
  await expect(count(page)).toHaveText(String(boxes))

  await page.getByRole('switch', { name: 'Show boxes' }).click()
  await expect(overlay(page)).toHaveAttribute('data-boxes', '0')
  await page.getByRole('switch', { name: 'Show boxes' }).click()
  await expect(overlay(page)).toHaveAttribute('data-boxes', String(boxes))
  // Every slider change above reused the kept analysis.
  await expect(metrics(page)).toHaveAttribute('data-inferences', '1')
  expect(errors).toEqual([])
})

test('opens local images and switches models', async ({ page }) => {
  const errors = watch(page)
  // The confirmation is cancelled before any download, so an unprepared YOLOv3 only needs to look available.
  if (!existsSync('.cache/example/models/yolov3.json')) {
    await page.route('**/models/yolov3.json', (route) => route.fulfill({ status: 200, contentType: 'application/json', body: '{}' }))
  }
  await page.goto('/')
  await expect(metrics(page)).toHaveAttribute('data-inferences', '1')
  await page.locator('input[type=file]').setInputFiles('.cache/example/dog.png')
  await expect(page.getByAltText('dog.png')).toBeVisible()
  await expect(metrics(page)).toHaveAttribute('data-inferences', '2')
  await expect.poll(() => listed(page)).toContain('dog')

  await page.locator('input[type=file]').setInputFiles({ name: 'broken.png', mimeType: 'image/png', buffer: Buffer.from('not a png') })
  await expect(page.getByRole('alert')).toContainText('Could not read broken.png')
  await page.locator('input[type=file]').setInputFiles({ name: 'notes.txt', mimeType: 'text/plain', buffer: Buffer.from('hello') })
  await expect(page.getByRole('alert')).toContainText('not an image or a video')
  await page.getByRole('button', { name: 'Dismiss' }).click()
  await expect(page.getByRole('alert')).toHaveCount(0)
  await page.getByRole('button', { name: 'Sample image Dog' }).click()
  await expect(page.getByAltText('dog.jpg')).toBeVisible()

  // Large models ask first; cancelling keeps the current model.
  await page.getByRole('combobox', { name: 'Model' }).click()
  await page.getByRole('option', { name: /^YOLOv3/ }).click()
  await expect(page.getByRole('dialog')).toContainText('Download YOLOv3?')
  await page.getByRole('button', { name: 'Cancel' }).click()
  await expect(page.getByRole('dialog')).toHaveCount(0)
  await expect(page.getByRole('combobox', { name: 'Model' })).toContainText('Tiny YOLOv3')

  await page.getByRole('combobox', { name: 'Model' }).click()
  await page.getByRole('option', { name: /Tiny YOLOv2/ }).click()
  await expect(metrics(page)).toContainText('Tiny YOLOv2')
  await expect.poll(() => listed(page)).toContain('dog')
  expect(errors).toEqual([])
})

test('detects video frames in real time and redetects on pause and seek', async ({ page }) => {
  const errors = watch(page)
  await page.goto('/')
  await expect(metrics(page)).toHaveAttribute('data-inferences', '1')
  await openVideo(page, 'Slideshow')
  const video = page.locator('video')
  // The paused first frame (dog.jpg) is analyzed on load.
  await expect.poll(() => labels(page)).toContain('dog')

  await page.getByRole('button', { name: 'Play' }).click()
  const seen = new Set()
  let horse = false
  const start = Date.now()
  while (Date.now() - start < 15_000) {
    const time = await video.evaluate((element) => element.currentTime)
    const current = await labels(page)
    current.forEach((label) => seen.add(label))
    if (time > 2.4 && time < 3.9 && current.includes('horse')) horse = true
    if (horse && (await number(metrics(page), 'data-processed')) >= 10) break
    await page.waitForTimeout(100)
  }
  expect(seen).toContain('dog')
  expect(horse).toBe(true)
  expect(await number(metrics(page), 'data-fps')).toBeGreaterThan(0)
  expect(await number(metrics(page), 'data-processed')).toBeGreaterThanOrEqual(10)

  await page.getByRole('button', { name: 'Pause' }).click()
  await expect(page.getByRole('button', { name: 'Play' })).toBeVisible()
  await video.evaluate((element) => (element.currentTime = 1))
  await expect.poll(() => labels(page)).toContain('dog')
  await expect.poll(() => labels(page)).not.toContain('horse')
  const inferences = await number(metrics(page), 'data-inferences')
  await page.getByRole('slider', { name: 'Seek' }).focus()
  await video.evaluate((element) => (element.currentTime = 3))
  await expect.poll(() => labels(page)).toContain('horse')
  expect(await number(metrics(page), 'data-inferences')).toBeGreaterThan(inferences)

  // Paused: threshold changes refine the kept frame without inference.
  const settled = await number(metrics(page), 'data-inferences')
  await page.getByRole('slider', { name: 'Confidence' }).press('End')
  await expect(overlay(page)).toHaveAttribute('data-boxes', '0')
  await page.getByRole('slider', { name: 'Confidence' }).press('Home')
  await expect.poll(() => number(overlay(page), 'data-boxes')).toBeGreaterThan(0)
  expect(await number(metrics(page), 'data-inferences')).toBe(settled)

  const before = await video.evaluate((element) => element.currentTime)
  await page.getByRole('button', { name: 'Next frame' }).click()
  await expect.poll(() => video.evaluate((element) => element.currentTime)).toBeGreaterThan(before)
  await expect.poll(() => number(metrics(page), 'data-inferences')).toBeGreaterThan(settled)
  expect(errors).toEqual([])
})

test('sustains video detection without unbounded memory growth', async ({ page }) => {
  test.setTimeout(120_000)
  const errors = watch(page)
  await page.goto('/')
  await expect(metrics(page)).toHaveAttribute('data-inferences', '1')
  await openVideo(page, 'Street traffic')
  await page.getByRole('button', { name: 'Play' }).click()
  await expect.poll(() => number(metrics(page), 'data-processed')).toBeGreaterThan(5)
  const initial = await heap(page)
  let processed = await number(metrics(page), 'data-processed')
  const first = { processed, time: Date.now() }
  const samples = []
  for (let i = 0; i < 9; i++) {
    await page.waitForTimeout(5000)
    const next = await number(metrics(page), 'data-processed')
    samples.push({ processed: next, fps: await number(metrics(page), 'data-fps'), dropped: await number(metrics(page), 'data-dropped') })
    expect(next, 'frames processed keep increasing').toBeGreaterThan(processed)
    processed = next
  }
  const final = await heap(page)
  const { dropped } = samples.at(-1)
  const rate = ((processed - first.processed) * 1000) / (Date.now() - first.time)
  const peak = Math.max(...samples.map((sample) => sample.fps))
  console.log(`traffic.webm 45 s: ${processed} frames, ${rate.toFixed(1)} FPS average, ${peak.toFixed(1)} FPS peak, ${dropped} dropped, heap ${(initial / 2 ** 20).toFixed(1)} → ${(final / 2 ** 20).toFixed(1)} MiB`)
  console.log(`last metrics: ${(await metrics(page).innerText()).replace(/\s+/g, ' ')}`)
  expect(rate).toBeGreaterThan(0)
  expect(peak).toBeGreaterThan(0)
  // The video presents 25–30 frames per second; slower detection must drop and count frames.
  if (rate < 20) expect(dropped).toBeGreaterThan(0)
  expect(await page.locator('video').evaluate((element) => element.paused)).toBe(false)
  if (initial) expect(final).toBeLessThan(initial + 64 * 2 ** 20)
  expect(errors).toEqual([])
})

test('switches sources and models repeatedly without errors', async ({ page }) => {
  test.setTimeout(150_000)
  const errors = watch(page)
  await page.goto('/')
  await expect(metrics(page)).toHaveAttribute('data-inferences', '1')
  const model = async (pattern) => {
    await page.getByRole('combobox', { name: 'Model' }).click()
    await page.getByRole('option', { name: pattern }).click()
  }
  const image = async (title) => {
    await page.getByRole('tab', { name: 'Images' }).click()
    await page.getByRole('button', { name: `Sample image ${title}` }).click()
  }
  const steps = [
    () => openVideo(page, 'Crosswalk'),
    () => page.getByRole('button', { name: 'Play' }).click(),
    () => image('Horses'),
    () => model(/Tiny YOLOv2/),
    () => openVideo(page, 'Slideshow'),
    () => page.getByRole('button', { name: 'Play' }).click(),
    () => model(/Tiny YOLOv3/),
    () => image('Person'),
    () => openVideo(page, 'Street traffic'),
    () => page.getByRole('button', { name: 'Play' }).click(),
    () => model(/Tiny YOLOv2/),
    () => image('Dog'),
    () => model(/Tiny YOLOv3/),
  ]
  for (const step of steps) {
    await step()
    await page.waitForTimeout(400)
  }
  await expect(metrics(page)).toContainText('Tiny YOLOv3')
  await expect.poll(() => listed(page)).toEqual(expect.arrayContaining(['dog', 'bicycle']))
  await expect(page.getByRole('alert')).toHaveCount(0)
  expect(errors).toEqual([])
})

test('reports a failed model download', async ({ page }) => {
  await page.route('**/*.onnx', (route) => route.fulfill({ status: 404 }))
  await page.goto('/')
  await expect(page.getByRole('alert')).toContainText('HTTP 404')
  await expect(page.getByRole('button', { name: 'Retry' })).toBeVisible()
})
