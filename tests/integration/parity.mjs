import { existsSync, readFileSync } from 'node:fs'

export const modelNames = ['yolov3-tiny', 'yolov3', 'yolov2-tiny', 'yolov2', 'yolo9000', 'yolov1-tiny', 'yolov1']
export const example = new URL('../../.cache/example/', import.meta.url)
export const manifestUrl = (name) => new URL(`models/${name}.json`, example)
export const prepared = (name) => existsSync(manifestUrl(name)) && existsSync(new URL(`models/${name}.onnx`, example))

export function fixture(name) {
  return JSON.parse(readFileSync(new URL(`../fixtures/darknet/${name}.json`, import.meta.url), 'utf8'))
}

/** Darknet's normalized, unclipped center boxes as clipped top-left pixel rectangles. */
export function expectedBoxes({ width, height, detections }) {
  return detections
    .map(({ classId, score, x: cx, y: cy, w: bw, h: bh }) => {
      const x = Math.max(0, cx - bw / 2) * width
      const y = Math.max(0, cy - bh / 2) * height
      return { labelIndex: classId, score, x, y, w: Math.min(1, cx + bw / 2) * width - x, h: Math.min(1, cy + bh / 2) * height - y }
    })
    .filter((box) => box.w > 0 && box.h > 0)
    .sort((a, b) => b.score - a.score)
}

function iou(a, b) {
  const w = Math.min(a.x + a.w, b.x + b.w) - Math.max(a.x, b.x)
  const h = Math.min(a.y + a.h, b.y + b.h) - Math.max(a.y, b.y)
  if (w <= 0 || h <= 0) return 0
  return (w * h) / (a.w * a.h + b.w * b.h - w * h)
}

export const tolerance = { score: 0.001, iou: 0.99 }

/**
 * Pair each Darknet detection with an unused detection of the same class. A
 * detection may stay unpaired only when its score is within the score tolerance
 * of the threshold, where FP32 differences can legitimately flip the decision.
 */
export function compare(actual, reference, { threshold = 0.25, labels } = {}) {
  const expected = expectedBoxes(reference)
  const unused = new Set(actual.keys())
  const pairs = []
  const problems = []
  for (const want of expected) {
    let best
    for (const i of unused) {
      const got = actual[i]
      if (got.labelIndex !== want.labelIndex) continue
      const overlap = iou(got, want)
      const delta = Math.abs(got.score - want.score)
      if (overlap >= tolerance.iou && delta <= tolerance.score && (!best || overlap > best.overlap)) best = { i, overlap, delta }
    }
    if (best) {
      unused.delete(best.i)
      pairs.push(best)
      if (labels && actual[best.i].label !== labels[want.labelIndex]) problems.push(`label ${actual[best.i].label} for class ${want.labelIndex}`)
    } else if (Math.abs(want.score - threshold) > tolerance.score) {
      problems.push(`missing class ${want.labelIndex} score ${want.score.toFixed(6)} at ${[want.x, want.y, want.w, want.h].map((v) => v.toFixed(1))}`)
    }
  }
  for (const i of unused) {
    const extra = actual[i]
    if (Math.abs(extra.score - threshold) > tolerance.score) problems.push(`extra ${extra.label} (${extra.labelIndex}) score ${extra.score.toFixed(6)}`)
  }
  return {
    matched: pairs.length,
    expected: expected.length,
    actual: actual.length,
    maxScoreDelta: Math.max(0, ...pairs.map((p) => p.delta)),
    minIoU: Math.min(1, ...pairs.map((p) => p.overlap)),
    problems,
  }
}
