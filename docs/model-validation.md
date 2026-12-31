# Darknet model validation

Every supported model is converted offline from pinned Darknet weights and checked against outputs of the pinned Darknet CPU implementation. Keep weights, graphs and reference tensors in `.cache/`, outside the repository and published packages.

## Support matrix

✅ means every fixture matched Darknet in that environment. "Not run" marks gaps in this verification, not known failures.

| Model | Node CPU | Node WebGPU | Chromium WASM | Chromium WebGPU | Firefox WASM | WebKit WASM |
| --- | --- | --- | --- | --- | --- | --- |
| `yolov3-tiny` | ✅ | ✅ software | ✅ | ✅ software | ✅ | ✅ |
| `yolov3` | ✅ | not run | ✅ | timed out | ✅ | ✅ |
| `yolov2-tiny` | ✅ | not run | ✅ | ✅ software | ✅ | ✅ |
| `yolov2` | ✅ | ✅ software, dog only | ✅ | not run | ✅ | ✅ |
| `yolo9000` | ✅ corrected | not run | ✅ corrected | not run | ✅ corrected | ✅ corrected |
| `yolov1-tiny` | ✅ | not run | ✅ | ✅ software | ✅ | ✅ |
| `yolov1` | ✅ | not run | ✅ | not run | ✅ | ✅ |

"Software" means WebGPU ran on SwiftShader, Chromium's CPU implementation of Vulkan, because the test machine has no GPU. That checks ONNX Runtime's WebGPU kernels and the detector's provider handling, but not a hardware adapter's speed, memory limits, precision or device loss. On SwiftShader a Tiny model takes 40 s to 3 min for loading, warm-up and two images; YOLOv3 did not finish within 9.5 minutes, so the other full-size WebGPU cells were not attempted (`WEBGPU_MODELS=all` enables them). Mobile browsers and real Safari were not tested; the WebKit column is Playwright's WPE build 27.2 on Linux with Mesa software rendering. Firefox is Playwright's build 162 and Chromium is 161 (headless shell), all with ONNX Runtime Web 1.31.1 and four WASM threads under cross-origin isolation.

## Tolerances

The detector must reproduce Darknet's final detections on stable FP32 cases: the same class IDs and labels, IoU ≥ 0.99 and |Δscore| ≤ 0.001 for each matched box. A detection within 0.001 of the confidence threshold may appear on one side only; the matcher reports it separately instead of failing. Node tests also compare the SHA-256 of every preprocessed input tensor with Darknet's, so resizing and letterboxing are bit-exact.

Raw graph outputs must stay within `0.001 + 0.0001 × |reference|` of Darknet's head tensors. That isolates conversion errors from decoding.

## Fixtures

`tests/fixtures/darknet/<model>.json` stores, for `dog`, `person`, `horses`, `scream` and an all-black image, Darknet's input hash and its detections at confidence 0.25, NMS IoU 0.45 and hierarchy threshold 0.5. JPEG decoders differ, so preparation decodes each sample once with Pillow and writes RGB PNGs that both Darknet and the tests read.

| Model | dog | person | horses | scream | blank |
| --- | ---: | ---: | ---: | ---: | ---: |
| `yolov3-tiny` | 6 | 5 | 7 | 0 | 0 |
| `yolov3` | 4 | 3 | 5 | 1 | 0 |
| `yolov2-tiny` | 8 | 3 | 4 | 0 | 0 |
| `yolov2` | 4 | 3 | 5 | 1 | 0 |
| `yolo9000` | 5 | 5 | 5 | 0 | 0 |
| `yolov1-tiny` | 2 | 3 | 1 | 0 | 0 |
| `yolov1` | 3 | 3 | 3 | 0 | 0 |

With ONNX Runtime 1.31.1 on Node 26.15.1, all 118 detections matched (Node 22.24.0 and 24.24.0 pass the same suite): the largest score difference was 3.9 × 10⁻⁶ and the smallest IoU 0.99999. All 35 input hashes matched. Browser runs give the same matches with similar differences. The fixtures measure agreement with Darknet. Some predictions are simply wrong, such as overlapping car and truck labels.

The detector's SHA-256 check also caught a hardware fault on the test host. Three times, the 789 MB YOLOv1 graph failed verification with the correct byte count: once in Node, once in Firefox and once in Chromium. Each time the file on disk was intact (`dd iflag=direct | sha256sum`), but one bit with value 0x40 was flipped in a memory copy: twice in the kernel page cache (offset 540,387,803, 0xB2 read as 0xF2) and once in a fresh copy made for comparison (offset 90,868,187, 0x54 as 0x14). Rerunning or evicting cached pages (`dd if=<file> iflag=nocache count=0`) passed. Large graphs are the likeliest to be hit. If verification fails for a file that hashes correctly elsewhere, suspect memory before the model.

Regenerate them after building the reference runners:

```sh
python tools/validation/fixtures.py yolov3-tiny yolov3 yolov2-tiny yolov2 yolo9000 yolov1-tiny yolov1
```

`tests/fixtures/darknet/dog.json` is older raw-head sample data from `tools/validation/export_fixtures.py`.

## Conversion

```sh
python tools/converter/convert.py .cache/darknet/cfg/yolov3-tiny.cfg .cache/weights/yolov3-tiny.weights .cache/tiny.onnx
```

The converter handles the pinned configurations only. It streams large kernels into a single ONNX file and checks the finished graph before replacing the destination. Each graph takes one `images` tensor (FP32, NCHW, RGB, 0–1) of fixed size and emits `head0`, `head1`, … in config order, before activations, thresholds and NMS. `pnpm model:prepare` runs it and writes a version 2 manifest with the input format, labels, output shapes, head parameters (anchors, masks, the WordTree for YOLO9000), the graph's size and SHA-256, and the source digests.

| Configuration | Input | Raw output, excluding batch |
| --- | ---: | --- |
| yolov3-tiny | 416 | 255 × 13 × 13; 255 × 26 × 26 |
| yolov3 | 608 | 255 × 19 × 19; 255 × 38 × 38; 255 × 76 × 76 |
| yolov2-tiny | 416 | 425 × 13 × 13 |
| yolov2 | 608 | 425 × 19 × 19 |
| yolo9000 | 544 | 28,269 × 17 × 17 |
| yolov1-tiny | 448 | 1,470 |
| yolov1 | 448 | 1,715 |

YOLOv1 stretches images to the input square; the others use Darknet letterboxing with 0.5 gray. Full v1 uses separate kernels per spatial location; its graph gathers patches and uses batched matrix multiplication. Full v2 reorders its passthrough layer following Darknet's `reorg_cpu` indexing.

Batch normalization is folded into the preceding convolution by default. This made YOLOv3 about 19% faster on Node CPU (715 → 580 ms in one comparison) and keeps every raw head within 2.7 × 10⁻⁴ of Darknet on `dog`, `horses` and `scream`. `--exact-bn` keeps Darknet's separate subtract, divide, multiply and add, with epsilon outside the square root, for diagnosis. `tools/validation/checkpoints.json` pins `graphSha256` and `graphBytes` for the folded graphs, and `pnpm model:prepare` reuses an existing graph only when it matches.

## YOLO9000

Upstream Darknet `f6afaab` cannot produce correct YOLO9000 detections on CPU:

1. `parse_region` never sets the region layer's `temperature`, so it stays 0. The CPU tree softmax divides by it, which yields NaN: 134,710 NaN values per image on every fixture.
2. The CPU tree softmax passes scalar group offsets and strides that do not match the channel-major tensor layout, so even with a temperature each group mixes values from unrelated cells and anchors.
3. The GPU kernel (`softmax_tree_kernel` in `blas_kernels.cu`) uses the right indexing and temperature 1, but `softmax_device` keeps the running maximum in an `int`, which truncates it. That only shifts the exponent, so results stay mathematically equal.
4. The mapped evaluation path loops `j < 200` over an 80-entry COCO map.

The library implements the GPU semantics: one softmax per anchor, cell and sibling group with temperature 1, then Darknet's own hierarchy propagation, thresholds, box correction and NMS. `tools/reference/build.sh` builds a second runner, `darknet-reference-treefix`, with only the CPU tree softmax replaced by the GPU kernel's indexing. The YOLO9000 fixtures come from that runner, while `upstreamDetections` and `upstreamNaNs` record the unmodified output. On `dog`, both the patched Darknet and the library report canine, feline, carnivore, car and bicycle (synsets such as `n02958343` for car). Unmodified Darknet labels the same boxes limousine and bicycle-built-for-two because of the NaN scores.

`tools/wordtree` keeps a diagnostic decoder that reproduces the upstream CPU path, including its NaNs, and `tools/validation/validate.py` compares both paths. See [WordTree diagnostics](../tools/wordtree/README.md).

## Reference inputs

`tools/validation/checkpoints.json` pins the Darknet commit, configuration files, image and label assets, exact weight sizes, SHA-256 digests and raw output dimensions. Its URLs point to GitHub releases and Wayback snapshots of the author's downloads. The hashes identify the bytes tested here. They do not prove authorship or grant redistribution rights. Darknet's source is public domain; check model and dataset terms separately before hosting binaries.

In a trusted checkout on x86-64 Linux, use Python 3.12, uv, Git and Node 22.18+. The reference build uses Zig 0.13.0 as its C compiler (installed by uv unless `ZIG` is set).

```sh
git clone https://github.com/pjreddie/darknet.git .cache/darknet
git -C .cache/darknet checkout --detach f6afaabcdf85f77e7aff2ec55c020c0e297c77f9
uv venv --python 3.12 .venv
uv pip install -r tools/validation/requirements.txt
source .venv/bin/activate
python tools/validation/checkpoints.py --cache .cache/weights --fetch yolov3-tiny
```

Pass more model names to the last command to download them. Without `--fetch`, it only checks existing files. A manually recovered file must be named `<model>.weights` and match its pinned hash. The native runner is for trusted, validated inputs only.

Recovery sources:

- [Ultralytics v3 release](https://github.com/ultralytics/yolov3/releases/tag/v8) for `yolov3.weights`; its SHA-256 matches the AlexeyAB copy.
- [The 2019 Tiny v1 snapshot](https://web.archive.org/web/20190425190320if_/https://pjreddie.com/media/files/yolov1/tiny-yolov1.weights) matches the 2025 copy byte for byte.
- The original v2 archive returned a partial transfer. Use [LGSVL's pinned v2 weights](https://media.githubusercontent.com/media/lgsvl/autoware-perception/b4175ed5fc74cc96ab736e84a2a5f90f10973246/yolov2/yolo.weights), saved as `yolov2.weights`.
- The [YOLO9000 archive](https://web.archive.org/web/20201124023107if_/https://pjreddie.com/media/files/yolo9000.weights) dropped the connection during testing. The downloader uses [the pinned split weights](https://github.com/philipperemy/yolo-9000/tree/ea3674006ff272b2493855a269cd7879feafdd31/yolo9000-weights), concatenated in `xaa`, `xab` order and verified together.

## Checking real models

```sh
tools/reference/build.sh
python tools/reference/smoke.py .cache/reference/darknet-reference
python tools/validation/validate.py \
  --darknet .cache/darknet --cache .cache/weights \
  --runner .cache/reference/darknet-reference --out .cache/runs \
  --graphs .cache/example/models \
  yolov3-tiny --images dog horses scream
```

The last command accepts several model names before `--images`. It verifies file hashes, runs [the CPU reference](../tools/reference/README.md) and feeds Darknet's exact input tensor to ONNX Runtime CPU. `--graphs` compares the prepared graphs instead of converting into `--out`. Results are in `.cache/runs/<model>/<image>/results.json`. `--reference-only` skips ONNX Runtime and `--compare-only` reuses earlier tensors. The check fails on an unexpected shape, a non-finite value or any logit outside the tolerance above. For YOLO9000 it also runs both WordTree decoders.

To run a graph on raw inputs with ONNX Runtime in Node and Chromium in an isolated directory:

```sh
npm install --prefix .cache/probe --ignore-scripts onnxruntime-node@1.31.1 onnxruntime-web@1.31.1 playwright-core@1.66.1
cp tools/validation/probe.mjs .cache/probe/
node .cache/probe/probe.mjs cpu .cache/example/models/yolov3-tiny.onnx .cache/runs/yolov3-tiny/dog
CHROMIUM=/usr/bin/chromium node .cache/probe/probe.mjs chromium .cache/example/models/yolov3-tiny.onnx .cache/runs/yolov3-tiny/dog
```

## Checks without pretrained weights

```sh
pnpm test         # TypeScript decoders, preprocessing, manifests, detector queue and fallback
pnpm test:tools   # converter and validation tools
DARKNET_ROOT=.cache/darknet node --experimental-strip-types --test tools/wordtree/*.test.ts
```

## Measurements

All figures come from one machine: Intel Core i7-6700T (4 cores, 8 threads, no GPU), 16 GiB RAM, Linux x86-64, Node 26.15.1 and ONNX Runtime 1.31.1. The host is shared, so expect noise; runs under heavy load from other work were discarded. Raw results are in `.cache/evidence/` after a test or benchmark run.

### Node CPU

`node examples/node/benchmark.mjs --runs 20` loads each model in a fresh process and detects `dog.png` (768 × 576). Load time includes reading, SHA-256 verification and session creation. Latency is the whole `analyze` call; stage times are medians. Peak RSS is the process maximum.

| Model | Load | First | Median | p95 | Preprocess | Inference | Postprocess | Peak RSS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `yolov3-tiny` | 0.3 s | 48 ms | 34 ms | 70 ms | 7.8 ms | 24 ms | 0.3 ms | 273 MiB |
| `yolov3` | 1.7 s | 632 ms | 600 ms | 726 ms | 14.7 ms | 581 ms | 1.9 ms | 898 MiB |
| `yolov2-tiny` | 0.4 s | 50 ms | 31 ms | 58 ms | 6.8 ms | 20 ms | 0.4 ms | 307 MiB |
| `yolov2` | 1.5 s | 290 ms | 243 ms | 322 ms | 13.1 ms | 228 ms | 0.3 ms | 847 MiB |
| `yolo9000` | 1.5 s | 272 ms | 226 ms | 314 ms | 11.5 ms | 195 ms | 5.7 ms | 1,068 MiB |
| `yolov1-tiny` | 0.8 s | 47 ms | 41 ms | 101 ms | 17.2 ms | 23 ms | 0.1 ms | 457 MiB |
| `yolov1` | 5.0 s | 196 ms | 187 ms | 271 ms | 13.1 ms | 169 ms | 0.2 ms | 2,054 MiB |

Node WebGPU on SwiftShader matched Darknet but is far slower than the CPU provider: about 13 s per Tiny YOLOv3 inference and 209 s for YOLOv2. It says nothing about hardware GPUs.

### Browsers

`tests/browser/api.spec.mjs` loads each model in a fresh page, warms it up and analyzes the five fixtures from PNG blobs with WebAssembly and four threads. Load covers download over loopback, SHA-256 verification and session creation. Times are medians over the fixtures. Memory is the resident size of the whole browser process tree at its peak, minus its size before loading. WebAssembly memory does not shrink, so it stays allocated after `dispose()` until the page or worker closes; the playground terminates its worker for that reason.

| Model | Chromium load | Chromium inference | Chromium memory | Firefox inference | Firefox memory | WebKit inference | WebKit memory |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `yolov3-tiny` | 2.3 s | 108 ms | +247 MiB | 123 ms | +318 MiB | 226 ms | +308 MiB |
| `yolov3` | 11.6 s | 2.5 s | +872 MiB | 3.2 s | +1,421 MiB | 7.5 s | +920 MiB |
| `yolov2-tiny` | 2.7 s | 107 ms | +271 MiB | 136 ms | +258 MiB | 179 ms | +347 MiB |
| `yolov2` | 9.7 s | 1.0 s | +830 MiB | 2.0 s | +514 MiB | 2.4 s | +900 MiB |
| `yolo9000` | 9.5 s | 0.87 s | +927 MiB | 1.1 s | +1,378 MiB | 2.4 s | +938 MiB |
| `yolov1-tiny` | 5.8 s | 71 ms | +592 MiB | 87 ms | +794 MiB | 137 ms | +669 MiB |
| `yolov1` | 37.7 s | 0.75 s | +2,902 MiB | 0.98 s | +4,372 MiB | 1.5 s | +2,759 MiB |

YOLO9000's browser budget is therefore about 0.9–1.4 GB above the page's baseline, including its 195 MB graph and its 31 MB output per frame. Full YOLOv1 needs about 3–4.5 GB and loaded in every engine here; it is unlikely to fit on phones. WebKit loaded the large graphs slowly (YOLOv1 took 8.3 minutes). On SwiftShader WebGPU, Chromium took 14–16 s per Tiny inference after an 18 s warm-up.

### Sustained video

The same suite plays the slideshow (20 s) and the Hanoi traffic clip (40 s) in a page, sends each frame as an `ImageBitmap` to a detector worker running Tiny YOLOv3, keeps one frame in flight and checks the labels in each segment of the slideshow (dog, horse, person).

| Engine | Detection rate | Inference | JS heap growth over 40 s | Process memory after the second clip |
| --- | ---: | ---: | ---: | ---: |
| Chromium | 7.7 FPS | 112 ms | +1.8 KB | +202 MiB vs after the first clip, below its peak |
| Firefox | 6.3 FPS | 143 ms | not exposed | +54 MiB |
| WebKit | 2.3 FPS | 349 ms | not exposed | +57 MiB |

Each clip uses a new worker that is terminated afterwards. The test fails if the JS heap grows by 32 MiB or process memory by 256 MiB between the two clips. The playground's own suite (`tests/browser/playground.spec.mjs`) adds a 45-second run with the full UI, model and source switching, pause, seek and single-frame steps, and passes on all three engines.

## Not verified

- Hardware WebGPU adapters on any platform, including speed, memory limits, precision and device loss. The detector does not recover from a lost device; create a new detector with another backend.
- Full-size models on WebGPU in browsers (too slow on SwiftShader), and on Node WebGPU except YOLOv2 on one image.
- Real Safari, mobile browsers, Windows and macOS.
