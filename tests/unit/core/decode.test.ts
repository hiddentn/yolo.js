import { describe, expect, test } from 'vitest'
import { createDecoder } from '../../../packages/yolo/src/core/decode.js'
import { options, smallTree, tinyV1, tinyV2, tinyV3, transform } from '../helpers.js'

const square = transform(416, 416)
const wide = transform(416, 208)

describe('yolo heads (YOLOv3)', () => {
  const decoder = createDecoder(tinyV3())
  const run = (heads: readonly Float32Array[], t = square, o = options) => decoder.select(decoder.decode(heads, t, o.confidence), t, o)

  function emptyHeads() {
    return [new Float32Array(255 * 13 ** 2).fill(-1000), new Float32Array(255 * 26 ** 2).fill(-1000)] as const
  }

  function predict(head: Float32Array, anchor: number, col: number, row: number, logits: Record<number, number> = { 0: 4 }, box: [x: number, y: number, w: number, h: number, objectness: number] = [0, 0, 0, 0, 4]) {
    const stride = head.length / 255
    const base = anchor * 85 * stride + row * Math.sqrt(stride) + col
    for (const [channel, value] of box.entries()) head[base + channel * stride] = value
    for (const [label, value] of Object.entries(logits)) head[base + (5 + Number(label)) * stride] = value
  }

  test('reads the two NCHW grids and all six anchors in cfg order', () => {
    const heads = emptyHeads()
    for (let i = 0; i < 3; i++) {
      predict(heads[0], i, 6, 6, { [i]: 4 })
      predict(heads[1], i, 12, 12, { [i + 3]: 4 })
    }
    const boxes = run(heads)
    expect(boxes.map((b) => b.labelIndex)).toEqual([0, 1, 2, 3, 4, 5])
    expect(boxes.map((b) => [Math.round(b.w), Math.round(b.h)])).toEqual([
      [81, 82],
      [135, 169],
      [344, 319],
      [10, 14],
      [23, 27],
      [37, 58],
    ])
    expect(boxes[0]!.x).toBeCloseTo(167.5)
    expect(boxes[3]!.y).toBeCloseTo(193)
  })

  test('uses sigmoid offsets, exponential sizes and half-pixel padding on either axis', () => {
    const heads = emptyHeads()
    predict(heads[0], 0, 6, 6, { 16: Math.log(3) }, [Math.log(3), -Math.log(3), Math.log(2), -Math.log(2), Math.log(3)])
    const [dog] = run(heads, transform(832, 426))
    expect(dog).toMatchObject({ label: 'dog', labelIndex: 16, score: 0.5625 })
    expect(dog!.x).toBeCloseTo(270)
    expect(dog!.y).toBeCloseTo(156)
    expect(dog!.w).toBeCloseTo(324)
    expect(dog!.h).toBeCloseTo(82)
    const [other] = run(heads, transform(426, 832))
    expect(other!.x).toBeCloseTo(67)
    expect(other!.y).toBeCloseTo(359)
  })

  test('keeps each class strictly above the joint confidence threshold, with independent logistic classes', () => {
    const heads = emptyHeads()
    predict(heads[1], 2, 10, 15, { 0: 0, 1: 1, 79: 2 }, [0, 0, 0, 0, 0])
    const boxes = run(heads)
    expect(boxes.map((b) => b.labelIndex)).toEqual([79, 1])
    expect(boxes[0]!.label).toBe('toothbrush')
    expect(boxes[0]!.score).toBeCloseTo(0.5 / (1 + Math.exp(-2)))
  })

  test('suppresses across heads independently per class before taking the global limit', () => {
    const heads = emptyHeads()
    predict(heads[0], 0, 6, 6, { 0: 4, 1: 1 })
    predict(heads[1], 0, 12, 12, { 0: 3, 1: 2 }, [0, 0, Math.log(8.1), Math.log(82 / 14), 4])
    const boxes = run(heads, square, { ...options, maxDetections: 2 })
    expect(boxes.map((b) => b.labelIndex)).toEqual([0, 1])
    expect(boxes[0]!.x).toBeCloseTo(167.5)
    expect(boxes[1]!.x).toBeCloseTo(159.5)
    expect(run(heads, square, { ...options, iouThreshold: 1 })).toHaveLength(4)
  })

  test('retains boxes whose IoU only exceeds the threshold after clipping', () => {
    const heads = emptyHeads()
    // Vertical ranges [24,120] and [88,120] both clip to [0,16].
    predict(heads[1], 0, 10, 4, { 0: 4 }, [0, 0, 0, Math.log(96 / 14), 4])
    predict(heads[1], 0, 10, 6, { 0: 3 }, [0, 0, 0, Math.log(32 / 14), 4])
    const boxes = run(heads, wide)
    expect(boxes).toHaveLength(2)
    for (const box of boxes) {
      expect(box.y).toBe(0)
      expect(box.h).toBeCloseTo(16)
    }
  })

  test('a box in padding can suppress a box but cannot consume the result limit', () => {
    const heads = emptyHeads()
    predict(heads[1], 0, 10, 5, { 0: 4 }, [0, 0, 0, Math.log(2), 4])
    predict(heads[1], 0, 10, 6, { 0: 3, 1: 2 }, [0, 0, 0, Math.log(2), 4])
    const boxes = run(heads, wide, { ...options, iouThreshold: 0.25, maxDetections: 1 })
    expect(boxes.map((b) => b.labelIndex)).toEqual([1])
    expect(boxes[0]!.h).toBeCloseTo(14)
  })

  test('skips invalid predictions and clips oversized boxes on all four sides', () => {
    const heads = emptyHeads()
    predict(heads[0], 0, 1, 1, { 0: 4 }, [NaN, 0, 0, 0, 4])
    predict(heads[0], 0, 2, 2, { 0: 4 }, [0, Infinity, 0, 0, 4])
    predict(heads[0], 0, 3, 3, { 0: 4 }, [0, 0, 1000, 0, 4])
    predict(heads[0], 0, 4, 4, { 0: 4 }, [0, 0, 0, -1000, 4])
    predict(heads[0], 0, 5, 5, { 0: 4 }, [0, 0, 0, 0, Infinity])
    predict(heads[0], 2, 6, 6, { 0: NaN, 1: Infinity, 2: 4 }, [0, 0, 1, 1, 4])
    expect(run(heads)).toMatchObject([{ labelIndex: 2, x: 0, y: 0, w: 416, h: 416 }])
  })

  test('breaks ties by cell before anchor and by head before cell', () => {
    const heads = emptyHeads()
    predict(heads[0], 2, 7, 5, { 2: 4 })
    predict(heads[0], 0, 6, 6, { 1: 4 })
    predict(heads[1], 0, 0, 0, { 0: 4 })
    expect(run(heads).map((b) => b.labelIndex)).toEqual([2, 1, 0])
  })

  test('limits dense zero-confidence results in anchor and class order', () => {
    const heads = emptyHeads()
    for (const head of heads) head.fill(0)
    const boxes = run(heads, square, { ...options, confidence: 0, maxDetections: 81 })
    expect(boxes).toHaveLength(81)
    expect(boxes[0]).toMatchObject({ labelIndex: 0, score: 0.25 })
    expect(boxes[79]!.labelIndex).toBe(79)
    expect(boxes[80]!.labelIndex).toBe(0)
    expect(boxes[80]!.w).toBeCloseTo(83.5)
  })

  test('selection from a low floor equals direct decoding at every threshold', () => {
    const heads = emptyHeads()
    predict(heads[0], 0, 6, 6, { 0: 2, 1: 0.5, 16: 1 })
    predict(heads[1], 1, 12, 12, { 0: 1.5, 16: 3 }, [0.2, -0.1, 0.4, 0.3, 1])
    predict(heads[1], 2, 13, 12, { 0: -1, 16: 2 }, [0.1, 0.1, 0.6, 0.5, 2])
    const decoded = decoder.decode(heads, square, 0.05)
    for (const confidence of [0.05, 0.2, 0.25, 0.5, 0.7]) {
      for (const iouThreshold of [0, 0.3, 0.45, 1]) {
        const settings = { ...options, confidence, iouThreshold }
        expect(decoder.select(decoded, square, settings)).toEqual(run(heads, square, settings))
      }
    }
    expect(() => decoder.select(decoded, square, { ...options, confidence: 0.01 })).toThrow(RangeError)
  })

  test('rejects missing or incorrectly sized heads', () => {
    const [coarse, fine] = emptyHeads()
    expect(() => run([coarse])).toThrow(RangeError)
    expect(() => run([fine, coarse])).toThrow(RangeError)
  })
})

describe('region head (YOLOv2)', () => {
  const manifest = tinyV2()
  const decoder = createDecoder(manifest)
  const stride = 13 * 13
  const run = (head: Float32Array, t = square, o = options) => decoder.select(decoder.decode([head], t, o.confidence), t, o)
  const empty = () => new Float32Array(425 * stride).fill(-50)
  function predict(head: Float32Array, anchor: number, col: number, row: number, box: number[], logits: Record<number, number>) {
    const base = anchor * 85 * stride + row * 13 + col
    for (let c = 0; c < 80; c++) head[base + (5 + c) * stride] = 0
    for (const [channel, value] of box.entries()) head[base + channel * stride] = value
    for (const [label, value] of Object.entries(logits)) head[base + (5 + Number(label)) * stride] = value
  }

  test('anchors are in grid cells and classes share one softmax', () => {
    const head = empty()
    predict(head, 3, 6, 6, [0, 0, 0, 0, 3], { 16: 6 })
    const [dog, ...rest] = run(head)
    const softmax = Math.exp(6) / (Math.exp(6) + 79)
    expect(dog).toMatchObject({ label: 'dog', labelIndex: 16 })
    expect(dog!.score).toBeCloseTo(softmax / (1 + Math.exp(-3)), 5)
    expect(dog!.w).toBeCloseTo((7.88282 / 13) * 416, 3)
    expect(dog!.h).toBeCloseTo((3.52778 / 13) * 416, 3)
    expect(dog!.x + dog!.w / 2).toBeCloseTo((6.5 / 13) * 416, 3)
    expect(rest).toHaveLength(0)
  })

  test('requires objectness above the threshold before scoring classes', () => {
    const head = empty()
    // Objectness 0.25 exactly fails even though the class probability is 1.
    predict(head, 0, 1, 1, [0, 0, 0, 0, Math.log(1 / 3)], { 0: 50 })
    expect(run(head)).toEqual([])
    expect(run(head, square, { ...options, confidence: 0.2 })).toHaveLength(1)
  })

  test('undoes letterboxing like correct_region_boxes', () => {
    const head = empty()
    predict(head, 0, 6, 6, [0, 0, 0, 0, 5], { 2: 9 })
    const [car] = run(head, transform(800, 400))
    expect(car!.x + car!.w / 2).toBeCloseTo(400, 2)
    expect(car!.y + car!.h / 2).toBeCloseTo(200, 2)
    expect(car!.w).toBeCloseTo((0.57273 / 13) * 800, 2)
  })
})

describe('WordTree head (YOLO9000)', () => {
  const manifest = smallTree()
  const decoder = createDecoder(manifest)
  const cells = 17 * 17
  const stride = 10 * cells
  const image = transform(320, 640, 544)
  function fixture() {
    const raw = new Float32Array(3 * stride)
    for (let a = 0; a < 3; a++) raw.fill(-50, a * stride + 4 * cells, a * stride + 5 * cells)
    return raw
  }

  test('scores by objectness, softmaxes sibling groups and undoes portrait letterboxing', () => {
    const raw = fixture()
    const offset = stride + 3 * 17 + 5
    raw[offset + 4 * cells] = Math.log(0.3 / 0.7)
    raw[offset + 5 * cells] = Math.log(4) // P(A) = 0.8
    raw[offset + 7 * cells] = Math.log(3) // P(C | A) = 0.75
    const decoded = decoder.decode([raw], image, 0.25)
    const [d] = decoder.select(decoded, image, options)
    // Darknet multiplies propagated values again: 0.8 × 0.6 = 0.48 stops at A.
    expect(d).toMatchObject({ label: 'A', synset: 'a', labelIndex: 0 })
    expect(d!.score).toBeCloseTo(0.3, 6)
    // The box crosses the left edge: check the unclipped right edge instead.
    const x = (5.5 / 17 - 0.25) * 2
    expect(d!.x).toBe(0)
    expect(d!.x + d!.w).toBeCloseTo((x + ((3.00525 / 17) * 2) / 2) * 320, 3)
    expect(d!.y + d!.h / 2).toBeCloseTo((3.5 / 17) * 640, 3)
    // A lower hierarchy threshold descends to the leaf E without new inference.
    expect(decoder.select(decoded, image, { ...options, hierarchyThreshold: 0.2 })[0]).toMatchObject({ label: 'E' })
  })

  test('falls back to the best root when no root passes, and applies strict objectness', () => {
    const raw = fixture()
    const cell = 8 * 17 + 8
    raw[cell + 4 * cells] = 0 // objectness 0.5
    raw[cell + 5 * cells] = 0.1
    const decoded = decoder.decode([raw], image, 0.25)
    expect(decoder.select(decoded, image, { ...options, hierarchyThreshold: 0.9 })).toMatchObject([{ label: 'A', score: 0.5 }])
    expect(decoder.select(decoder.decode([raw], image, 0.5), image, { ...options, confidence: 0.5 })).toEqual([])
  })
})

describe('detection head (YOLOv1)', () => {
  const manifest = tinyV1()
  const decoder = createDecoder(manifest)
  const image = transform(640, 480, 448, 'stretch')
  const run = (raw: Float32Array, o = options) => decoder.select(decoder.decode([raw], image, o.confidence), image, o)
  const classes = 20
  const cells = 49
  function predict(raw: Float32Array, cell: number, box: number, scale: number, xywh: number[], probabilities: Record<number, number>) {
    raw[cells * classes + cell * 2 + box] = scale
    raw.set(xywh, cells * (classes + 2) + (cell * 2 + box) * 4)
    for (const [label, p] of Object.entries(probabilities)) raw[cell * classes + Number(label)] = p
  }

  test('reads separate class, confidence and box blocks, squaring sizes on the stretched image', () => {
    const raw = new Float32Array(1470)
    predict(raw, 7 * 3 + 2, 1, 0.8, [0.5, 0.25, 0.5, 0.6], { 11: 0.9, 14: 0.2 })
    const [dog, ...rest] = run(raw)
    expect(rest).toHaveLength(0)
    expect(dog).toMatchObject({ label: 'dog', labelIndex: 11 })
    expect(dog!.score).toBeCloseTo(0.72, 6)
    expect(dog!.w).toBeCloseTo(0.25 * 640, 3)
    expect(dog!.h).toBeCloseTo(0.36 * 480, 3)
    expect(dog!.x + dog!.w / 2).toBeCloseTo((2.5 / 7) * 640, 3)
    expect(dog!.y + dog!.h / 2).toBeCloseTo((3.25 / 7) * 480, 3)
  })

  test('does not activate confidence: two negatives can pass the threshold like Darknet', () => {
    const raw = new Float32Array(1470)
    predict(raw, 0, 0, -0.6, [0.5, 0.5, 0.5, 0.5], { 0: -0.5 })
    expect(run(raw)).toMatchObject([{ label: 'aeroplane' }])
  })

  test('suppresses overlapping boxes of the same class only', () => {
    const raw = new Float32Array(1470)
    predict(raw, 24, 0, 0.9, [0.5, 0.5, 0.5, 0.5], { 6: 0.9, 14: 0.5 })
    predict(raw, 24, 1, 0.8, [0.52, 0.5, 0.5, 0.5], { 6: 0.9, 14: 0.9 })
    expect(run(raw).map((d) => d.label)).toEqual(['car', 'person'])
    expect(run(raw, { ...options, iouThreshold: 1 }).map((d) => d.label)).toEqual(['car', 'person', 'car', 'person'])
  })

  test('applies a per-cell class softmax when configured', () => {
    const decoder = createDecoder({ ...manifest, head: { ...tinyV1().head, softmax: true } as typeof manifest.head })
    const raw = new Float32Array(1470)
    predict(raw, 0, 0, 1, [0.5, 0.5, 0.5, 0.5], { 3: 10 })
    const [boat] = decoder.select(decoder.decode([raw], image, 0.25), image, options)
    expect(boat!.score).toBeCloseTo(Math.exp(10) / (Math.exp(10) + 19), 6)
  })
})
