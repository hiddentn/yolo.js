import type { Timings } from '@hiddentn/yolo.js/browser'

export interface MetricsSnapshot {
  /** Detections completed per second over the rolling window. */
  fps: number
  /** Mean per-stage timings over the rolling window, or the last result. */
  timings?: Timings
  processed: number
  dropped: number
}

const stages = ['read', 'preprocess', 'inference', 'postprocess', 'total'] as const

/** Rolling detection metrics for a source. Not reactive: read a snapshot after each update. */
export class RollingMetrics {
  #samples: { time: number; timings: Timings }[] = []
  #window: number
  processed = 0
  dropped = 0

  constructor(windowMs = 2000) {
    this.#window = windowMs
  }

  record(timings: Timings, time = performance.now()) {
    this.processed++
    this.#samples.push({ time, timings })
    this.#trim(time)
  }

  drop(count = 1) {
    this.dropped += count
  }

  reset() {
    this.#samples = []
    this.processed = 0
    this.dropped = 0
  }

  #trim(now: number) {
    const start = now - this.#window
    // Keep the newest sample so stills still report their timings.
    while (this.#samples.length > 1 && this.#samples[0]!.time < start) this.#samples.shift()
  }

  snapshot(now = performance.now()): MetricsSnapshot {
    this.#trim(now)
    const recent = this.#samples.filter(({ time }) => time >= now - this.#window)
    let fps = 0
    if (recent.length >= 2) {
      const span = recent.at(-1)!.time - recent[0]!.time
      fps = span > 0 ? ((recent.length - 1) * 1000) / span : 0
    }
    // A frame arriving after a gap would otherwise read as a burst.
    if (recent.length && now - recent.at(-1)!.time > 1000) fps = 0
    let timings: Timings | undefined
    if (this.#samples.length) {
      const sum = { read: 0, preprocess: 0, inference: 0, postprocess: 0, total: 0 }
      for (const sample of this.#samples) for (const stage of stages) sum[stage] += sample.timings[stage]
      for (const stage of stages) sum[stage] /= this.#samples.length
      timings = sum
    }
    return { fps, timings, processed: this.processed, dropped: this.dropped }
  }
}
