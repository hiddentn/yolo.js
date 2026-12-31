import type { Detection } from '@hiddentn/yolo.js/browser'
import { useEffect, useRef, useState } from 'react'
import { classColor } from '@/lib/colors'

export interface OverlayFrame {
  detections: readonly Detection[]
  width: number
  height: number
}

interface Props {
  frame?: OverlayFrame
  showBoxes: boolean
  showLabels: boolean
}

interface Size {
  width: number
  height: number
  ratio: number
}

function draw(canvas: HTMLCanvasElement, size: Size, frame: OverlayFrame | undefined, showLabels: boolean) {
  const context = canvas.getContext('2d')
  if (!context) return
  const { width, height, ratio } = size
  context.setTransform(ratio, 0, 0, ratio, 0, 0)
  context.clearRect(0, 0, width, height)
  if (!frame?.width || !frame.height) return
  // Media uses object-fit: contain in the same box, so letterbox the same way.
  const scale = Math.min(width / frame.width, height / frame.height)
  const left = (width - frame.width * scale) / 2
  const top = (height - frame.height * scale) / 2
  context.font = '600 12px "Geist Variable", system-ui, sans-serif'
  context.textBaseline = 'middle'
  const lineWidth = width < 480 ? 1.5 : 2
  const rect = (box: Detection) => ({ x: left + box.x * scale, y: top + box.y * scale, w: box.w * scale, h: box.h * scale })
  for (const box of frame.detections) {
    const { x, y, w, h } = rect(box)
    const color = classColor(box.labelIndex)
    context.globalAlpha = 0.1
    context.fillStyle = color
    context.fillRect(x, y, w, h)
    context.globalAlpha = 1
    context.lineWidth = lineWidth
    context.strokeStyle = color
    context.strokeRect(x, y, w, h)
  }
  if (!showLabels) return
  // Place labels for the most confident boxes first, avoiding earlier labels.
  const placed: { x: number; y: number; w: number; h: number }[] = []
  const labelHeight = 18
  const overlaps = (a: (typeof placed)[number]) => placed.some((b) => a.x < b.x + b.w && b.x < a.x + a.w && a.y < b.y + b.h && b.y < a.y + a.h)
  for (const box of [...frame.detections].sort((a, b) => b.score - a.score)) {
    const { x, y, h } = rect(box)
    const text = `${box.label} ${Math.round(box.score * 100)}%`
    const textWidth = Math.min(context.measureText(text).width + 10, width)
    const labelX = Math.max(0, Math.min(x - lineWidth / 2, width - textWidth))
    const clamp = (value: number) => Math.max(0, Math.min(value, height - labelHeight))
    const candidates = [y - labelHeight, y, y + h, y + labelHeight, y + 2 * labelHeight].map(clamp)
    const labelY = candidates.find((candidate) => !overlaps({ x: labelX, y: candidate, w: textWidth, h: labelHeight })) ?? candidates[0]!
    const label = { x: labelX, y: labelY, w: textWidth, h: labelHeight }
    placed.push(label)
    context.fillStyle = classColor(box.labelIndex)
    context.beginPath()
    context.roundRect(label.x, label.y, label.w, label.h, 4)
    context.fill()
    context.fillStyle = '#fff'
    context.fillText(text, label.x + 5, label.y + labelHeight / 2 + 0.5, textWidth - 10)
  }
}

/** Draws detections over media shown with object-fit: contain in the same parent. */
export function DetectionOverlay({ frame, showBoxes, showLabels }: Props) {
  const canvas = useRef<HTMLCanvasElement>(null)
  const [size, setSize] = useState<Size>({ width: 0, height: 0, ratio: 1 })

  useEffect(() => {
    const element = canvas.current
    const parent = element?.parentElement
    if (!element || !parent) return
    const measure = () => {
      const ratio = window.devicePixelRatio || 1
      const { width, height } = parent.getBoundingClientRect()
      setSize((current) => (current.width === width && current.height === height && current.ratio === ratio ? current : { width, height, ratio }))
    }
    const observer = new ResizeObserver(measure)
    observer.observe(parent)
    const media = matchMedia(`(resolution: ${window.devicePixelRatio}dppx)`)
    media.addEventListener('change', measure)
    measure()
    return () => {
      observer.disconnect()
      media.removeEventListener('change', measure)
    }
  }, [])

  useEffect(() => {
    const element = canvas.current
    if (!element) return
    const pixelWidth = Math.round(size.width * size.ratio)
    const pixelHeight = Math.round(size.height * size.ratio)
    if (element.width !== pixelWidth) element.width = pixelWidth
    if (element.height !== pixelHeight) element.height = pixelHeight
    const visible = showBoxes ? frame : undefined
    draw(element, size, visible, showLabels)
    element.dataset.boxes = String(visible?.detections.length ?? 0)
    element.dataset.labels = visible ? [...new Set(visible.detections.map((box) => box.label))].join(',') : ''
  }, [frame, size, showBoxes, showLabels])

  return <canvas ref={canvas} aria-hidden data-testid="overlay" data-boxes="0" className="pointer-events-none absolute inset-0 size-full" />
}
