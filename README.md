# YOLO.js

Run the original Darknet **YOLOv1, YOLOv2, YOLOv3**, their Tiny variants and **YOLO9000** locally with TypeScript: native ONNX Runtime CPU in Node.js, WebAssembly or WebGPU in browsers. Detectors return labels, scores and boxes in original-image pixels and match pinned Darknet CPU outputs. This development version breaks compatibility with 0.1.x.

| Model | Dataset | Input | Graph | Head |
| --- | --- | ---: | ---: | --- |
| `yolov3-tiny` | COCO, 80 classes | 416 | 35 MB | YOLO |
| `yolov3` | COCO, 80 classes | 608 | 248 MB | YOLO |
| `yolov2-tiny` | COCO, 80 classes | 416 | 45 MB | region |
| `yolov2` | COCO, 80 classes | 608 | 204 MB | region |
| `yolo9000` | WordTree, 9,418 classes | 544 | 195 MB | region tree |
| `yolov1-tiny` | VOC, 20 classes | 448 | 108 MB | detection |
| `yolov1` | VOC, 20 classes | 448 | 789 MB | detection |

## Try it from source

Use Node 22.18+ (26 recommended), pnpm 12.31 and [uv](https://docs.astral.sh/uv/).

```sh
pnpm install --frozen-lockfile
pnpm model:prepare            # Tiny YOLOv3; pass names or "all" for more
pnpm media:prepare            # optional sample videos for the playground
pnpm example:node
pnpm dev
```

Preparation verifies the pinned Darknet weights and configs, converts them to ONNX and writes manifests, graphs and sample images under `.cache/example/`. Python is only needed for conversion. `pnpm dev` opens the playground: still images and video files, model and backend switching, live thresholds, box overlays, playback controls and per-stage timings. Detection runs in a Web Worker; nothing leaves the device.

- [Local walkthrough, expected results and troubleshooting](docs/local-testing.md)
- [Detector API and supported inputs](packages/yolo/README.md)
- [Darknet validation, YOLO9000 corrections, measurements and provenance](docs/model-validation.md)
- [Development and testing](AGENTS.md)

Weights and graphs are excluded from the repository and the package. Review the model and dataset terms before hosting model files.
