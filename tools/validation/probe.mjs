// Check an exported model against Darknet without involving any JS image or decoding code.
// Run in a disposable directory. See docs/model-validation.md for dependencies.
import { createReadStream, readFileSync, statSync } from 'node:fs'
import { createServer } from 'node:http'
import { join } from 'node:path'

const [provider, model, fixture] = process.argv.slice(2)
if (!['cpu', 'wasm', 'chromium'].includes(provider) || !fixture) {
  throw new Error('usage: node probe.mjs cpu|wasm|chromium MODEL.onnx FIXTURE_DIRECTORY')
}

// This same function also runs inside the browser via Playwright.
async function probe({ provider, fixture, model }) {
  const web = provider === 'chromium'
  const ort = web ? await import('/ort.wasm.min.mjs') :
    provider === 'wasm' ? await import('onnxruntime-web/wasm') : await import('onnxruntime-node')
  if (provider !== 'cpu') ort.env.wasm.numThreads = 1
  async function readTensor(name) {
    if (web) {
      const response = await fetch(`/${name}.bin`)
      if (!response.ok) throw new Error(`Missing reference ${name}`)
      return new Float32Array(await response.arrayBuffer())
    }
    const bytes = readFileSync(join(fixture, `${name}.bin`))
    return new Float32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4)
  }
  const input = await readTensor('images')
  const size = Math.sqrt(input.length / 3)
  const session = await ort.InferenceSession.create(web ? '/model.onnx' : readFileSync(model), {
    executionProviders: [web ? 'wasm' : provider], intraOpNumThreads: 2,
  })
  const results = []
  try {
    const outputs = await session.run({ images: new ort.Tensor('float32', input, [1, 3, size, size]) })
    for (const [name, output] of Object.entries(outputs)) {
      if (!/^head\d+$/.test(name)) throw new Error(`Unexpected output ${name}`)
      const expected = await readTensor(name)
      const actual = output.data
      if (expected.length !== actual.length) throw new Error(`${name}: wrong output length`)
      let maxAbs = 0
      let failures = 0
      for (let i = 0; i < expected.length; i++) {
        const delta = Math.abs(expected[i] - actual[i])
        maxAbs = Math.max(maxAbs, delta)
        if (!(delta <= 1e-3 + 1e-4 * Math.abs(expected[i]))) failures++
      }
      results.push({ provider, name, shape: output.dims, maxAbs, failures })
    }
    return results
  } finally {
    await session.release()
  }
}

async function inChromium() {
  const { chromium } = await import('playwright-core')
  const server = createServer((req, res) => {
    if (req.url === '/') {
      res.writeHead(200, { 'Content-Type': 'text/html' })
      return res.end('<!doctype html><title>YOLO parity</title>')
    }
    const name = req.url.slice(1)
    let file
    if (/^ort[\w.-]+\.(mjs|wasm)$/.test(name)) file = join(import.meta.dirname, 'node_modules/onnxruntime-web/dist', name)
    else if (/^(images|head\d+)\.bin$/.test(name)) file = join(fixture, name)
    else if (name === 'model.onnx') file = model
    const stat = file && statSync(file, { throwIfNoEntry: false })
    if (!stat?.isFile()) {
      res.writeHead(404)
      return res.end()
    }
    const type = name.endsWith('mjs') ? 'text/javascript' : name.endsWith('wasm') ? 'application/wasm' : 'application/octet-stream'
    res.writeHead(200, { 'Content-Type': type, 'Content-Length': stat.size })
    createReadStream(file).on('error', () => res.destroy()).pipe(res)
  })
  const browser = await chromium.launch({ executablePath: process.env.CHROMIUM })
  try {
    await new Promise(resolve => server.listen(0, '127.0.0.1', resolve))
    const page = await browser.newPage()
    await page.goto(`http://127.0.0.1:${server.address().port}`)
    return await page.evaluate(probe, { provider })
  } finally {
    await browser.close()
    server.close()
  }
}

const results = provider === 'chromium' ? await inChromium() : await probe({ provider, fixture, model })
console.log(results)
if (!results.length || results.some(result => result.failures)) process.exitCode = 1
