# YOLO9000 WordTree decoder (Phase 1)

This standalone prototype is kept for diagnosis: it can reproduce the upstream
CPU path, NaNs included. The library's decoder lives in
`packages/yolo/src/core/wordtree.ts` and `decode.ts`.

Run from the repository root with modern Node (22.18+ recommended). No build or
installed packages are needed. Supply the **original image** width and height;
the example uses 768 × 576.

```sh
node --experimental-strip-types tools/wordtree/decode.ts \
  --head .cache/runs/yolo9000/dog/head0.bin --darknet .cache/darknet \
  --width 768 --height 576 --obj .25 --hier .5 --iou .45

node --experimental-strip-types --test tools/wordtree/decoder.test.ts
```

`head0.bin` is the headerless, little-endian float32 output of the last linear
convolution **before** region activation, NCHW `[1, 28269, 17, 17]` (32,678,964
bytes). This assumes `cfg/yolo9000.cfg` and a 544 × 544 Darknet letterbox.
`--darknet` supplies `data/9k.tree`, `data/9k.labels` (synsets checked against
the tree) and `data/9k.names` (display names). The full-size synthetic CLI test
uses `.cache/darknet`, or `DARKNET_ROOT` if set. It skips
when the default tree is absent.

Stdout is JSON. `beforeNms` counts passing candidates; `detections` is sorted
by descending `score`. Each detection includes zero-based anchor, row, column
and class ID, synset, name, and `box` (normalized center `x,y` and size `w,h`
in the original image, unclipped). `examples/detector.c:test_detector` passes
no class map, so `score` is objectness alone. `classProbability` is the
product of conditional probabilities from root through the selected node.
The defaults shown above use strict `>` for objectness, hierarchy descent and
per-class IoU suppression. Equal scores retain anchor/cell order here; C
`qsort` tie order may differ.

## Reference checks

- **`--mode corrected` (default):** uses `entry_index` and the layout of
  `src/region_layer.c:460–461` and `src/blas_kernels.cu:959–970`. Within each
  anchor/cell, apply stable softmax independently to each of 1,846 sibling
  groups, with class stride 289 and temperature 1.
- **`--mode cpu`:** reproduces the pinned `src/region_layer.c:174–181`
  CPU path. Its group starts at scalar offset `5 + groupStart`, with 867
  positions and stride 867. These writes overlap and span floats `[5,134715)`.
  `make_region_layer` zero-initializes temperature and `parse_region` leaves
  it at zero. The resulting `src/blas.c:305–331` softmax writes NaNs, including
  all 289 first-anchor objectness entries (`invalidObjectness`). The other
  anchors retain raw class logits.
- **`--mode cpu-temp1`:** preserves those indexing errors with temperature
  forced to 1. Both CPU modes report `classProbability: null` because the
  class planes are invalid as probabilities.
- **`--selection darknet` (default):** follows `src/region_layer.c:411–424`
  and `src/tree.c:37–81`. Propagate parents first, then multiply the winning
  propagated values again during descent. A failed threshold returns the
  parent, or the best root when the first group fails. **`--selection
  conditional`** in corrected mode traverses the conditional values instead,
  testing each path product once. For a root of .8 and child conditional of
  .75, the child has probability .6; Darknet tests .48 and stops at the root
  at threshold .5.
