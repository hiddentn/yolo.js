# @hiddentn/yolo.js

Original Darknet YOLO detectors for Node.js and browsers: YOLOv3, YOLOv2, YOLOv1, their Tiny variants and YOLO9000. This ESM package includes TypeScript declarations. Build it from the repository and prepare models with `pnpm model:prepare [names|all]` at the workspace root. Each model is a `.json` manifest and an `.onnx` graph in `.cache/example/models/`.

## Node.js

Use Node 22.18+ and install `onnxruntime-node@1.31.1`. Install `sharp@0.35.6` for file paths and encoded images. Raw pixel input works without Sharp.

```ts
import { createDetector } from '@hiddentn/yolo.js/node'

await using detector = await createDetector({ model: '.cache/example/models/yolov3.json' })
const boxes = await detector.detect('.cache/example/dog.jpg')
```

Pass a local path, a `file:` URL object, an encoded `Uint8Array` (including `Buffer`), an `ArrayBuffer`, or raw pixels. Sharp applies EXIF orientation before detection. Coordinates refer to the oriented image. `backend` is `'cpu'` (the `'auto'` default) or `'webgpu'`; see [Backends](#backends).

## Browser

Install `onnxruntime-web@1.31.1`. Serve the model files on localhost or HTTPS. Vite bundles ONNX Runtime's WASM assets; with other bundlers, copy them and call `configureRuntime({ wasmPaths })`. Serve pages with `Cross-Origin-Opener-Policy: same-origin` and `Cross-Origin-Embedder-Policy: require-corp` so ONNX Runtime can use WebAssembly threads. Send them on every response, including `304 Not Modified`: WebKit refuses to start a worker from a revalidated script without them. Vite omits them on 304, so the playground's Vite config ignores conditional requests.

```ts
import { createDetector } from '@hiddentn/yolo.js/browser'

const detector = await createDetector({
  model: '/models/yolov3-tiny.json',
  onProgress: ({ loaded, total }) => console.log(loaded, total),
})
const analysis = await detector.analyze(imageElement, { confidence: 0.05 })
console.log(detector.backend, analysis.timings)
const strict = analysis.select({ confidence: 0.5, iouThreshold: 0.3 }) // no new inference
await detector.dispose()
```

Use a decoded image, a video with a current frame, canvas, `OffscreenCanvas`, `ImageBitmap`, `VideoFrame`, `ImageData`, `Blob`/`File` or raw pixels. Use same-origin images or enable CORS. The detector works in a dedicated module worker; for video, transfer an `ImageBitmap` or `VideoFrame` per frame, keep one frame in flight and close each frame after detection. The caller owns media elements and frames.

## Contract

- The root export resolves by environment. Use `/browser` or `/node` when bundler or TypeScript conditions are ambiguous.
- `model` is a preset name such as `'yolov3-tiny'` (resolved as `models/<name>.json` relative to the document or working directory), a manifest path or URL, or `{ manifest, graph }` with a manifest object or location and the graph bytes or location. The graph defaults to the manifest's sibling `file`. Every graph is checked against the manifest's byte count and SHA-256 before ONNX Runtime sees it. Load only trusted manifests; graphs must expose the converter's raw heads.
- `models` lists the supported networks with dataset, class count, input size and the prepared graph size. `parseManifest` validates a version 2 manifest (`format: 'yolo.js/model'`).
- Both platforms accept `{ width, height, data }` with packed row-major RGB or RGBA bytes in a `Uint8Array` or `Uint8ClampedArray`.
- `detect(input, options?)` resolves to `{ label, labelIndex, score, x, y, w, h, synset? }[]` in descending score order. Coordinates are clipped top-left pixel rectangles. Independent class scores can produce several labels for one box. YOLO9000 adds the WordNet `synset`.
- `analyze(input, options?)` also returns `width`, `height`, `timings` (`read`, `preprocess`, `inference`, `postprocess`, `total`, in ms) and `select(options)`, which reapplies thresholds and suppression to the retained candidates. Its confidence cannot go below the one used for `analyze()`.
- Options at creation or per call: `confidence` (default `0.25`, a score must exceed it), `iouThreshold` (`0.45`, same-class suppression), `maxDetections` (`100`, across classes) and, for YOLO9000, `hierarchyThreshold` (`0.5`).
- `signal` at creation cancels loading; per call it cancels a queued detection. An inference that already started finishes before the promise rejects. Calls run in order. `warmup()` runs a blank inference. `dispose()` (or `await using`) rejects new calls, waits for pending work and releases the session; repeated calls are safe.
- `detector.model` describes the loaded network: name, title, head type, labels, input size and resize mode (`letterbox`, or `stretch` for YOLOv1).

## Backends

| Platform | Providers | `'auto'` |
| --- | --- | --- |
| Node.js | `'cpu'`, `'webgpu'` | `['cpu']` |
| Browser | `'webgpu'`, `'wasm'` | `['webgpu', 'wasm']` with a hardware WebGPU adapter, otherwise `['wasm']` |

A single name is strict. An array is a fallback chain: each provider but the last must create a session and pass a probe inference before it is used. A graph error, such as an incompatible manifest and graph, does not fall back. `detector.backend` reports the provider in use and `detector.fallbacks` lists `{ backend, error }` for each provider skipped first, including a software WebGPU adapter that `'auto'` declined. `webgpuUnavailable()` in the browser entry returns that reason without loading a model.

Node WebGPU needs a Dawn-compatible adapter. Losing a GPU device after loading is not recovered automatically: dispose the detector and create one with `backend: 'wasm'` or `'cpu'`.
