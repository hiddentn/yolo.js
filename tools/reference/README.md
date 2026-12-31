# Darknet CPU reference

Build on x86-64 Linux with Bash, GNU coreutils, sed and `uv`. The script checks
the C sources and headers of pjreddie/darknet `f6afaab`, installs `ziglang==0.13.0`
under the build directory, and prints the executable path. Set `ZIG` to an
existing Zig 0.13.0 executable to skip the install. Both path arguments below
are the defaults.

```sh
tools/reference/build.sh .cache/darknet .cache/reference
ref="$PWD/.cache/reference/darknet-reference"
python3 tools/reference/smoke.py "$ref"

cd .cache/darknet
"$ref" cfg/yolov3-tiny.cfg ../weights/yolov3-tiny.weights \
  data/dog.jpg ../reference-v3-tiny-dog
```

The script also builds `darknet-reference-treefix` for YOLO9000. It differs only
in the region layer's tree softmax, which follows the GPU kernel instead of the
CPU code: one softmax per anchor, cell and sibling group, with class stride
`w*h` and temperature 1. Upstream CPU code leaves the temperature at zero and
produces NaN; see [validation](../../docs/model-validation.md#yolo9000).

The smoke tests generate tiny networks and weights locally. For real models,
run `darknet-reference <cfg> <weights> <image> <outdir>` from Darknet's root
so that relative paths such as `data/9k.tree` resolve. Use a fresh output
directory per case. The runner creates its last path component and overwrites
files of the same name; unrelated files are left in place.

The build uses a temporary source copy. It forces batch, subdivisions and
time steps to one before layer allocation and returns failures on file errors
and short weight reads. CPU inference uses Darknet's bundled image loader and
single-threaded kernels with `-O3 -ffp-contract=off` and no fast math.

## Output

Binary files contain headerless, little-endian float32 values.

* `images.bin`: RGB `[1,3,H,W]` at cfg resolution. `[detection]` uses direct
  resize; `[region]` and `[yolo]` use Darknet letterboxing.
* `head0.bin`, `head1.bin`, …: preceding layer output for each detection,
  region or YOLO layer, in cfg order. YOLOv1 uses `[1,1715]` or `[1,1470]`
  (tiny); convolutional heads use `[1,C,H,W]`.
* `region.bin`: YOLO9000 region output before `get_network_boxes` modifies
  hierarchy probabilities. The pinned CPU tree softmax uses a zero
  temperature and unusual offsets/strides. This dump preserves any NaNs.
* `detections.json`: an array of `{classId, score, x, y, w, h}` objects, one
  per surviving class/box pair in Darknet order. Class IDs are zero-based.
  Centers and sizes are normalized to the original image, without clipping.
  YOLOv1 decoding uses width and height 1. Other models use relative boxes
  with the original dimensions. Threshold is `0.25`, hierarchy threshold
  `0.5`, and class-wise `do_nms_sort` IoU `0.45`. No class map is supplied.
