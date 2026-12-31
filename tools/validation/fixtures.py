"""Regenerate end-to-end detector fixtures from prepared RGB PNGs and pinned Darknet.

Each fixture records Darknet's preprocessed input digest and final detections
(normalized centers and sizes) for one model at threshold 0.25, hierarchy 0.5
and NMS IoU 0.45. YOLO9000 uses the tree-corrected runner; the upstream CPU
result is kept for documentation only.
"""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image

from checkpoints import CATALOG, MODELS, checkpoint, verify

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / ".cache"
IMAGES = [*CATALOG["images"], "blank"]


def run(runner, name, image, out):
    out.mkdir(parents=True, exist_ok=True)
    with (out / "darknet.log").open("w") as log:
        subprocess.run([runner, f"cfg/{name}.cfg", CACHE / "weights" / f"{name}.weights", image, out],
                       cwd=CACHE / "darknet", check=True, stderr=log)
    return json.loads((out / "detections.json").read_text())


def generate(name, images, reference):
    spec = MODELS[name]
    verify(CACHE / "darknet" / "cfg" / f"{name}.cfg", spec["cfgSha256"])
    checkpoint(CACHE / "weights", name)
    runner = reference / ("darknet-reference-treefix" if name == "yolo9000" else "darknet-reference")
    cases = {}
    for image in images:
        path = CACHE / "example" / f"{image}.png"
        out = CACHE / "fixtures" / name / image
        detections = run(runner, name, path, out)
        with Image.open(path) as img:
            width, height = img.size
        digest = hashlib.sha256((out / "images.bin").read_bytes()).hexdigest()
        case = {"width": width, "height": height, "inputSha256": digest, "detections": detections}
        if name == "yolo9000":
            (out / "region.bin").unlink(missing_ok=True)
            upstream = CACHE / "fixtures" / "yolo9000-upstream" / image
            case["upstreamDetections"] = run(reference / "darknet-reference", name, path, upstream)
            region = upstream / "region.bin"
            case["upstreamNaNs"] = int(np.isnan(np.fromfile(region, dtype="<f4")).sum())
            for leftover in upstream.glob("*.bin"):
                leftover.unlink()
        cases[image] = case
        print(name, image, len(detections), flush=True)
    fixture = {
        "model": name,
        "darknet": CATALOG["darknet"],
        "cfgSha256": spec["cfgSha256"],
        "weightsSha256": spec["sha256"],
        "thresholds": {"score": 0.25, "hierarchy": 0.5, "iou": 0.45},
        "cases": cases,
    }
    destination = ROOT / "tests/fixtures/darknet" / f"{name}.json"
    destination.write_text(json.dumps(fixture, indent=1) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=CACHE / "reference")
    parser.add_argument("--images", nargs="+", choices=IMAGES, default=IMAGES)
    parser.add_argument("models", nargs="+", choices=MODELS)
    args = parser.parse_args()
    for name in args.models:
        generate(name, args.images, args.reference.resolve())


if __name__ == "__main__":
    main()
