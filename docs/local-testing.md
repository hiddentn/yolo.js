# Test YOLO.js locally

Run commands from the folder containing `pnpm-workspace.yaml`, in a terminal on your computer.

## First run

Install [Node.js 26](https://nodejs.org/en/download) and [uv](https://docs.astral.sh/uv/getting-started/installation/). Install pnpm with `npm install --global pnpm@12.31.0` if needed. Check that all three commands work:

```sh
node --version
pnpm --version
uv --version
```

```sh
pnpm install --frozen-lockfile
pnpm model:prepare
pnpm example:node
```

The first run needs internet access. `uv` can fetch Python 3.12. Preparation downloads and verifies the Darknet config, weights (about 35 MB for Tiny YOLOv3), labels and sample photos. It converts the network into `.cache/example/models/yolov3-tiny.onnx` and writes a matching JSON manifest. Keep both files. Detection runs locally without Python.

Prepare other models by name, or all seven (about 1.6 GB of graphs, plus the same again for the downloaded weights):

```sh
pnpm model:prepare yolov3 yolov2-tiny
pnpm model:prepare all
```

The Node example prints JSON with the backend, per-stage timings and detections. Tiny YOLOv3 finds six on the sample: car, bicycle, dog, truck, car, truck. A model can assign more than one label to a box, and some predictions are simply wrong; the tests check agreement with Darknet, not accuracy. Pass an image path and options:

```sh
pnpm example:node "/path/to/photo.jpg" --model yolov3 --confidence 0.4
pnpm example:annotate "/path/to/photo.jpg" annotated.png --model yolov2
pnpm bench yolov3-tiny yolov3 --runs 20
```

`example:annotate` draws the boxes with Sharp. `bench` runs each model in a fresh process and prints load time, first and warm latency (median and p95), stage medians and peak RSS. Add `--backend webgpu` to either detection example to try Node WebGPU with a CPU fallback.

## Browser playground

```sh
pnpm media:prepare   # optional: sample videos
pnpm dev
```

Open the **Local** URL printed by Vite (usually `http://localhost:5173`). The playground loads Tiny YOLOv3 and analyzes the dog sample; at the default 25% confidence it shows car, bicycle, dog and trucks. Then try:

- **Images / Videos:** choose a sample or **Open file** (or drop a file) for your own image or video. Video plays with play/pause, seek, restart, loop, speed and single-frame steps; boxes follow the playing video.
- **Model:** switch among prepared models. Models of 150 MB or more ask for confirmation, and unprepared ones show the `pnpm model:prepare` command.
- **Backend:** Auto, WebGPU or WASM. The panel shows the active provider, why WebGPU was skipped, WASM threads and load time.
- **Detection:** confidence, IoU, maximum detections, and the hierarchy threshold for YOLO9000. On a still image or a paused frame, sliders reuse the last inference.
- **Performance:** detection FPS, frames processed and dropped, and read, preprocess, inference and postprocess times.

`media:prepare` downloads two pinned Wikimedia Commons clips, a street at night in Hanoi and a crosswalk, and builds an eight-second slideshow of the sample photos. It stores VP9 and H.264 versions under `.cache/example/videos/`. The clips are CC BY-SA; the playground shows their credits, which are also in `credits.json`. Press Ctrl+C in the terminal to stop the server.

## Automated checks

```sh
pnpm test
pnpm typecheck
pnpm lint
pnpm test:integration
pnpm exec playwright install --only-shell chromium
pnpm test:browser --project=chromium
```

The first three checks work without models. Integration and browser checks skip models that are not prepared, and the video tests need `pnpm media:prepare`. On Linux, if Playwright reports missing system libraries, use `pnpm exec playwright install --with-deps chromium firefox webkit`. This can require administrator access; on Debian or Ubuntu, `tools/browser/webkit-libs.sh` prepares WebKit without it (see [AGENTS.md](../AGENTS.md)).

## Common issues

- **Missing `model:prepare` script:** open the workspace root, not a package subfolder.
- **Failed download:** check access to GitHub, `raw.githubusercontent.com` and the Internet Archive. A verified local copy of the weights can be placed at `.cache/weights/<model>.weights`. See [source hashes](../tools/validation/checkpoints.json).
- **SHA-256 mismatch on the first download:** the downloader discards the bad transfer. Run `pnpm model:prepare` again. If verification keeps failing, check the source against the pinned hash. Keep checksum verification enabled.
- **"Not prepared" in the playground or HTTP 404:** run `pnpm model:prepare <name>` from the same workspace, then reload. Use the Vite URL instead of opening the HTML file directly.
- **Slow WebGPU:** a software adapter such as SwiftShader is far slower than WebAssembly, so Auto skips it. Choose WebGPU explicitly to test it anyway.
- **One WASM thread:** the page must be cross-origin isolated. `pnpm dev` and `vite preview` send the required headers; other servers need `Cross-Origin-Opener-Policy: same-origin` and `Cross-Origin-Embedder-Policy: require-corp`.
