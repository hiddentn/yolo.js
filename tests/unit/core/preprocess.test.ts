import { describe, expect, it } from 'vitest'
import { preprocess as run, type InputSpec } from '../../../packages/yolo/src/core/preprocess.js'
import type { RawImage } from '../../../packages/yolo/src/core/types.js'

const letterbox: InputSpec = { width: 416, height: 416, resize: 'letterbox' }
const preprocess = (image: RawImage, spec = letterbox) => run(image, spec)
const net = { netWidth: 416, netHeight: 416 }

function rgbAt(pixels: Float32Array, x: number, y: number) {
  return [0, 1, 2].map((c) => pixels[c * 416 * 416 + y * 416 + x])
}

describe('preprocess', () => {
  it('aligns RGB corners and matches Darknet float32 interpolation in planar order', () => {
    const data = new Uint8Array([7, 24, 41, 58, 75, 92, 109, 126, 143, 160, 177, 194])
    const { pixels, transform } = preprocess({ data, width: 2, height: 2 })
    expect(pixels).toBeInstanceOf(Float32Array)
    expect(pixels).toHaveLength(3 * 416 * 416)
    expect(transform).toEqual({ width: 2, height: 2, ...net, resizedWidth: 416, resizedHeight: 416 })
    expect(rgbAt(pixels, 0, 0)).toEqual([7, 24, 41].map((v) => Math.fround(v / 255)))
    expect(rgbAt(pixels, 415, 415)).toEqual([160, 177, 194].map((v) => Math.fround(v / 255)))
    // Sampled from the C reference on this 2x2 RGB image.
    expect(rgbAt(pixels, 93, 201)).toEqual([0.2660052180290222, 0.3326718509197235, 0.3993385434150696])
  })

  it('ignores alpha and puts the extra padding row below a landscape image', () => {
    const data = new Uint8ClampedArray(3 * 2 * 4)
    data.set([255, 0, 0, 0])
    data.set([0, 255, 0, 127], 20)
    const { pixels, transform } = preprocess({ data, width: 3, height: 2 })
    expect(transform).toEqual({ width: 3, height: 2, ...net, resizedWidth: 416, resizedHeight: 277 })
    expect(rgbAt(pixels, 0, 68)).toEqual([0.5, 0.5, 0.5])
    expect(rgbAt(pixels, 0, 69)).toEqual([1, 0, 0])
    expect(rgbAt(pixels, 415, 345)).toEqual([0, 1, 0])
    expect(rgbAt(pixels, 415, 346)).toEqual([0.5, 0.5, 0.5])
  })

  it('puts the extra padding column to the right of a portrait image', () => {
    const data = new Uint8Array(2 * 3 * 3).fill(255)
    const { pixels, transform } = preprocess({ data, width: 2, height: 3 })
    expect(transform).toEqual({ width: 2, height: 3, ...net, resizedWidth: 277, resizedHeight: 416 })
    expect(rgbAt(pixels, 68, 0)).toEqual([0.5, 0.5, 0.5])
    expect(rgbAt(pixels, 69, 0)).toEqual([1, 1, 1])
    expect(rgbAt(pixels, 345, 415)).toEqual([1, 1, 1])
    expect(rgbAt(pixels, 346, 415)).toEqual([0.5, 0.5, 0.5])
  })

  it('preserves the C last-row weight when the scaled coordinate rounds down', () => {
    const data = new Uint8Array(16 * 16 * 3).fill(255)
    const { pixels } = preprocess({ data, width: 16, height: 16 })
    // 415 * float32(15 / 415) rounds to 15 - 2^-20, and the last row skips the lower term.
    expect(pixels[415 * 416]).toBe(2 ** -20)
  })

  it('replicates a single source pixel across the whole tensor', () => {
    const data = new Uint8Array([0, 255, 127])
    const { pixels } = preprocess({ data, width: 1, height: 1 })
    const expected = [0, 1, Math.fround(127 / 255)]
    expect(pixels.every((v, i) => v === expected[Math.floor(i / (416 * 416))])).toBe(true)
  })

  it('uses the first source row for a single output row', () => {
    const data = new Uint8Array(677 * 2 * 3).fill(255, 0, 677 * 3)
    const { pixels } = preprocess({ data, width: 677, height: 2 })
    expect(rgbAt(pixels, 415, 207)).toEqual([1, 1, 1])
  })

  it('uses the last source column for a single output column', () => {
    const data = new Uint8Array(2 * 677 * 3)
    data.set([255, 0, 0], 3)
    const { pixels } = preprocess({ data, width: 2, height: 677 })
    expect(rgbAt(pixels, 207, 0)).toEqual([1, 0, 0])
  })

  it('matches the all-padding result when the short side truncates to zero', () => {
    const data = new Uint8Array(417 * 3)
    const { pixels, transform } = preprocess({ data, width: 417, height: 1 })
    expect(transform.resizedHeight).toBe(0)
    expect(pixels.every((v) => v === 0.5)).toBe(true)
  })

  it('stretches to the full input for v1 without padding, and reuses an output buffer', () => {
    const data = new Uint8Array(3 * 2 * 3)
    data.set([255, 0, 0], 0)
    data.set([0, 0, 255], 15)
    const spec: InputSpec = { width: 448, height: 448, resize: 'stretch' }
    const buffer = new Float32Array(3 * 448 * 448).fill(9)
    const { pixels, transform } = run({ data, width: 3, height: 2 }, spec, buffer)
    expect(pixels).toBe(buffer)
    expect(transform).toEqual({ width: 3, height: 2, netWidth: 448, netHeight: 448, resizedWidth: 448, resizedHeight: 448 })
    expect(pixels.includes(9)).toBe(false)
    expect(pixels.includes(0.5)).toBe(false)
    expect([pixels[0], pixels[448 * 448], pixels[2 * 448 * 448]]).toEqual([1, 0, 0])
    const last = 448 * 448 - 1
    expect([pixels[last], pixels[448 * 448 + last], pixels[2 * 448 * 448 + last]]).toEqual([0, 0, 1])
  })

  it('letterboxes non-square inputs with the float comparison Darknet uses', () => {
    const data = new Uint8Array(100 * 50 * 3).fill(255)
    const { transform } = run({ data, width: 100, height: 50 }, { width: 608, height: 320, resize: 'letterbox' })
    expect(transform).toMatchObject({ resizedWidth: 608, resizedHeight: 304 })
  })

  it.each([0, -1, 0.5, NaN, Infinity, Number.MAX_SAFE_INTEGER + 1])('rejects invalid dimensions (%s)', (value) => {
    const data = new Uint8Array(3)
    expect(() => preprocess({ data, width: value, height: 1 })).toThrow(RangeError)
    expect(() => preprocess({ data, width: 1, height: value })).toThrow(RangeError)
  })

  it.each([0, 5, 7, 9])('rejects %i bytes for two pixels', (length) => {
    const data = new Uint8Array(length)
    expect(() => preprocess({ data, width: 2, height: 1 })).toThrow(RangeError)
  })

  it('requires unsigned byte data', () => {
    // @ts-expect-error Check the runtime guard for JavaScript callers.
    expect(() => preprocess({ data: new Float32Array(3), width: 1, height: 1 })).toThrow(TypeError)
  })
})
