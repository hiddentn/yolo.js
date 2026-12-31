import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import { existsSync, readdirSync } from 'node:fs'
import { homedir } from 'node:os'
import { join } from 'node:path'
import { test } from 'node:test'
import { fileURLToPath } from 'node:url'
import { createDetector } from '@hiddentn/yolo.js/node'
import { compare, example, fixture, manifestUrl } from './parity.mjs'

const dog = fileURLToPath(new URL('dog.png', example))
const reference = fixture('yolov3-tiny').cases.dog

test('a WebGPU-first chain runs on WebGPU or records why it fell back to the CPU', async () => {
  const detector = await createDetector({ model: manifestUrl('yolov3-tiny'), backend: ['webgpu', 'cpu'] })
  try {
    if (detector.backend === 'cpu') {
      assert.equal(detector.fallbacks.length, 1)
      assert.equal(detector.fallbacks[0].backend, 'webgpu')
      assert.match(detector.fallbacks[0].error, /adapter|WebGPU|webgpu/i)
    } else {
      assert.equal(detector.backend, 'webgpu')
    }
    assert.deepEqual(compare(await detector.detect(dog), reference).problems, [])
  } finally {
    await detector.dispose()
  }
})

// Dawn reads Vulkan drivers at startup. Chromium ships SwiftShader, a CPU Vulkan
// implementation, which exercises ONNX Runtime's WebGPU kernels without a GPU.
function swiftShader() {
  if (process.env.VK_ICD_FILENAMES) return process.env.VK_ICD_FILENAMES
  const candidates = ['/usr/lib/chromium/vk_swiftshader_icd.json']
  const browsers = join(homedir(), '.cache/ms-playwright')
  if (existsSync(browsers)) {
    for (const entry of readdirSync(browsers)) candidates.push(join(browsers, entry, 'chrome-headless-shell-linux64/vk_swiftshader_icd.json'), join(browsers, entry, 'chrome-linux/vk_swiftshader_icd.json'))
  }
  return candidates.find((path) => existsSync(path))
}

const icd = process.platform === 'linux' ? swiftShader() : undefined
test('strict WebGPU matches Darknet through SwiftShader Vulkan', { skip: !icd && 'no SwiftShader Vulkan ICD found; set VK_ICD_FILENAMES', timeout: 600_000 }, () => {
  const script = `
    import { createDetector } from '@hiddentn/yolo.js/node'
    const detector = await createDetector({ model: ${JSON.stringify(manifestUrl('yolov3-tiny').href)}, backend: 'webgpu' })
    const analysis = await detector.analyze(${JSON.stringify(dog)})
    await detector.dispose()
    process.stdout.write(JSON.stringify({ backend: detector.backend, detections: analysis.detections, timings: analysis.timings }))
  `
  const output = execFileSync(process.execPath, ['--input-type=module', '-e', script], {
    cwd: fileURLToPath(new URL('.', import.meta.url)),
    env: { ...process.env, VK_ICD_FILENAMES: icd },
    encoding: 'utf8',
    stdio: ['ignore', 'pipe', 'ignore'],
    maxBuffer: 1 << 24,
  })
  const result = JSON.parse(output)
  assert.equal(result.backend, 'webgpu')
  assert.deepEqual(compare(result.detections, reference).problems, [])
})
