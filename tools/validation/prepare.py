"""Download, verify and convert original Darknet models for the local examples and tests.

Writes `<name>.onnx` and a version 2 `<name>.json` manifest per model to
.cache/example/models, plus lossless sample PNGs. Existing graphs are reused
when their SHA-256 matches the pinned conversion result.
"""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
from urllib.request import urlopen

from PIL import Image

from checkpoints import CATALOG, MODELS, checkpoint, verify

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / ".cache"
EXAMPLE = CACHE / "example"
sys.path.insert(0, str(ROOT / "tools" / "converter"))
from convert import read_cfg  # noqa: E402

TITLES = {
    "yolov3-tiny": "Tiny YOLOv3", "yolov3": "YOLOv3", "yolov2-tiny": "Tiny YOLOv2",
    "yolov2": "YOLOv2", "yolo9000": "YOLO9000", "yolov1-tiny": "Tiny YOLOv1", "yolov1": "YOLOv1",
}


def asset(relative, digest):
    local = CACHE / "darknet" / relative
    if not local.exists():
        local = CACHE / "inputs" / relative
        if not local.exists():
            url = f"https://raw.githubusercontent.com/pjreddie/darknet/{CATALOG['darknet']}/{relative}"
            local.parent.mkdir(parents=True, exist_ok=True)
            with urlopen(url, timeout=60) as response:
                data = response.read(4 * 1024**2)
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError(f"Unexpected content from {url}")
            local.write_bytes(data)
    verify(local, digest)
    return local


def lines(path):
    return path.read_text(encoding="utf-8").splitlines()


def floats(text):
    return [float(v) for v in text.split(",")]


def pairs(values):
    return [values[i:i + 2] for i in range(0, len(values), 2)]


def head(name, sections):
    """Describe the decoder from the cfg, in the order the converter emits outputs."""
    kinds = [(kind, options) for kind, options in sections if kind in ("yolo", "region", "detection")]
    kind, options = kinds[-1]
    meta = CATALOG["metadata"]
    if kind == "yolo":
        anchors = pairs(floats(kinds[0][1]["anchors"]))
        masks = [[int(i) for i in o["mask"].split(",")] for _, o in kinds]
        return {"type": "yolo", "anchors": anchors, "masks": masks}, lines(asset("data/coco.names", meta["coco.names"]))
    if kind == "region":
        anchors = pairs(floats(options["anchors"]))
        if "tree" not in options:
            return {"type": "region", "anchors": anchors}, lines(asset("data/coco.names", meta["coco.names"]))
        tree = [line.split() for line in lines(asset("data/9k.tree", meta["9k.tree"]))]
        synsets = lines(asset("data/9k.labels", meta["9k.labels"]))
        names = lines(asset("data/9k.names", meta["9k.names"]))
        if [s for s, _ in tree] != synsets or len(names) != len(synsets):
            raise ValueError("9k.tree, 9k.labels and 9k.names disagree")
        return {"type": "tree", "anchors": anchors, "parents": [int(p) for _, p in tree], "synsets": synsets}, names
    return ({"type": "detection", "side": int(options["side"]), "boxes": int(options["num"]),
             "sqrt": bool(int(options.get("sqrt", 0))), "softmax": bool(int(options.get("softmax", 0)))},
            lines(asset("data/voc.names", meta["voc.names"])))


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def prepare(name, out):
    spec = MODELS[name]
    cfg = asset(f"cfg/{name}.cfg", spec["cfgSha256"])
    net, sections = read_cfg(cfg)
    decoder, labels = head(name, sections)
    model = out / f"{name}.onnx"
    pinned = spec.get("graphSha256")
    if not (model.exists() and pinned and digest(model) == pinned):
        weights = checkpoint(CACHE / "weights", name, fetch=True)
        subprocess.run([sys.executable, ROOT / "tools/converter/convert.py", cfg, weights, model], check=True)
    sha = digest(model)
    if pinned and sha != pinned:
        raise ValueError(f"{model}: expected the pinned conversion {pinned}, got {sha}")
    size = int(net["width"])
    manifest = {
        "format": "yolo.js/model", "version": 2, "name": name, "title": TITLES[name],
        "file": model.name, "sha256": sha, "bytes": model.stat().st_size,
        "input": {"name": "images", "width": size, "height": int(net["height"]), "layout": "NCHW",
                  "color": "RGB", "resize": "stretch" if decoder["type"] == "detection" else "letterbox"},
        "labels": labels,
        "outputs": [{"name": f"head{i}", "shape": shape} for i, shape in enumerate(spec["heads"])],
        "head": decoder,
        "source": {"darknet": CATALOG["darknet"], "cfgSha256": spec["cfgSha256"], "weightsSha256": spec["sha256"],
                   "converter": "tools/converter/convert.py (folded batch normalization)"},
    }
    model.with_suffix(".json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(f"Prepared {model} ({manifest['bytes']:,} bytes, SHA-256 {sha})", flush=True)


def samples():
    # Strip profiles and use lossless pixels to isolate JPEG decoder differences.
    for name, sha in CATALOG["images"].items():
        sample = asset(f"data/{name}.jpg", sha)
        if name == "dog":
            shutil.copyfile(sample, EXAMPLE / "dog.jpg")
        with Image.open(sample) as image:
            Image.frombytes("RGB", image.size, image.convert("RGB").tobytes()).save(EXAMPLE / f"{name}.png")
    Image.new("RGB", (320, 240)).save(EXAMPLE / "blank.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="*", choices=[*MODELS, "all"], default=["yolov3-tiny"])
    args = parser.parse_args()
    names = list(MODELS) if "all" in args.models else list(dict.fromkeys(args.models))
    out = EXAMPLE / "models"
    out.mkdir(parents=True, exist_ok=True)
    samples()
    for name in names:
        prepare(name, out)


if __name__ == "__main__":
    main()
