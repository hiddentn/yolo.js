// Runs the detector in a dedicated worker, as the playground does.
import { createDetector } from '@hiddentn/yolo.js/browser'

let detector
self.onmessage = async ({ data }) => {
  try {
    if (data.type === 'open') {
      detector = await createDetector({ model: data.model, backend: data.backend })
      self.postMessage({ type: 'opened', backend: detector.backend, fallbacks: detector.fallbacks })
    } else if (data.type === 'detect') {
      const analysis = await detector.analyze(data.image)
      data.image.close?.()
      self.postMessage({ type: 'detected', detections: analysis.detections, timings: analysis.timings })
    } else if (data.type === 'close') {
      await detector.dispose()
      self.postMessage({ type: 'closed' })
    }
  } catch (error) {
    self.postMessage({ type: 'error', message: String(error?.message ?? error) })
  }
}
