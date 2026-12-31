import type { RawImage } from './types.js'

/** Maps network coordinates back to the original image. */
export interface Transform {
  /** Original image size. */
  width: number
  height: number
  /** Network input size. */
  netWidth: number
  netHeight: number
  /** Size of the resized image inside the network input (equal to it when stretching). */
  resizedWidth: number
  resizedHeight: number
}

export interface InputSpec {
  width: number
  height: number
  resize: 'letterbox' | 'stretch'
}

const f32 = Math.fround
const normalized = Float32Array.from({ length: 256 }, (_, i) => i / 255)

export function checkImage(input: RawImage): number {
  const { data, width, height } = input
  if (!Number.isSafeInteger(width) || width <= 0 || !Number.isSafeInteger(height) || height <= 0) {
    throw new RangeError('Image width and height must be positive integers')
  }
  if (!(data instanceof Uint8Array || data instanceof Uint8ClampedArray)) {
    throw new TypeError('Image data must be a Uint8Array or Uint8ClampedArray')
  }
  const channels = data.length / (width * height)
  if (channels !== 3 && channels !== 4) {
    throw new RangeError('Image data must contain exactly 3 RGB or 4 RGBA bytes per pixel')
  }
  return channels
}

/**
 * Darknet's `letterbox_image` (gray 0.5 padding, centered with the odd pixel at the
 * bottom or right) or `resize_image`, in planar RGB float32 within [0, 1].
 * Pass `pixels` to reuse a buffer of length 3 × width × height.
 */
export function preprocess(input: RawImage, spec: InputSpec, pixels?: Float32Array): { pixels: Float32Array; transform: Transform } {
  const channels = checkImage(input)
  const { data, width, height } = input
  const { width: netWidth, height: netHeight } = spec
  const plane = netWidth * netHeight
  let resizedWidth = netWidth
  let resizedHeight = netHeight
  if (spec.resize === 'letterbox') {
    if (f32(netWidth / width) < f32(netHeight / height)) resizedHeight = Math.floor((height * netWidth) / width)
    else resizedWidth = Math.floor((width * netHeight) / height)
  }
  const left = Math.floor((netWidth - resizedWidth) / 2)
  const top = Math.floor((netHeight - resizedHeight) / 2)
  if (!pixels || pixels.length !== 3 * plane) pixels = new Float32Array(3 * plane)
  if (resizedWidth !== netWidth || resizedHeight !== netHeight) pixels.fill(0.5)

  // A single output column selects the last source column. For a single
  // output row Darknet divides by zero, so use the first source row.
  const scaleX = resizedWidth > 1 ? f32((width - 1) / (resizedWidth - 1)) : 0
  const scaleY = resizedHeight > 1 ? f32((height - 1) / (resizedHeight - 1)) : 0
  const stride = width * channels

  // Darknet resizes in two float32 passes, horizontal then vertical. Compute
  // each output value directly from its two source rows, with the column
  // offsets and weights precomputed. Each product is rounded before adding.
  const offsets = new Int32Array(resizedWidth)
  const lefts = new Float32Array(resizedWidth)
  const rights = new Float32Array(resizedWidth)
  for (let x = 0; x < resizedWidth; x++) {
    const sx = x === resizedWidth - 1 ? width - 1 : f32(x * scaleX)
    const ix = Math.floor(sx)
    offsets[x] = ix * channels
    lefts[x] = f32(1 - (sx - ix))
    rights[x] = sx - ix
  }
  for (let y = 0; y < resizedHeight; y++) {
    const sy = f32(y * scaleY)
    const iy = Math.floor(sy)
    const dy = sy - iy
    const weight = f32(1 - dy)
    // Darknet skips the second term on the last row even when sy rounded down.
    const blend = y < resizedHeight - 1 && dy !== 0
    const base = iy * stride
    const row = (top + y) * netWidth + left
    for (let c = 0; c < 3; c++) {
      const into = c * plane + row
      for (let x = 0; x < resizedWidth; x++) {
        const src = base + offsets[x]! + c
        const dx = rights[x]!
        const lw = lefts[x]!
        const top0 = normalized[data[src]!]!
        let value = f32(weight * (dx === 0 ? top0 : f32(f32(lw * top0) + f32(dx * normalized[data[src + channels]!]!))))
        if (blend) {
          const below = src + stride
          const bottom0 = normalized[data[below]!]!
          value += f32(dy * (dx === 0 ? bottom0 : f32(f32(lw * bottom0) + f32(dx * normalized[data[below + channels]!]!))))
        }
        pixels[into + x] = value
      }
    }
  }

  return { pixels, transform: { width, height, netWidth, netHeight, resizedWidth, resizedHeight } }
}
