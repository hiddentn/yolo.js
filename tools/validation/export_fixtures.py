"""Keep small numeric regression fixtures; never check in model or image binaries."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from checkpoints import CATALOG, MODELS


def sample(path, shape):
    tensor = np.fromfile(path, dtype="<f4").reshape(shape)
    # Include boundaries and non-contiguous locations without saving entire heads.
    indices = np.linspace(0, tensor.size - 1, 16, dtype=int)
    return {str(i): float(tensor.flat[i]) for i in indices}


def export(root, image):
    models = {}
    for name, spec in MODELS.items():
        folder = root / name / image
        report = json.loads((folder / "results.json").read_text())
        if (report["darknet"] != CATALOG["darknet"] or report["weightsSha256"] != spec["sha256"]
                or report["image"] != image or report["model"] != name
                or not all(h["passed"] for h in report["heads"].values())):
            raise ValueError(f"Unverified results for {name} on {image}")
        with (folder / "images.bin").open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        models[name] = {
            "inputSha256": digest,
            "heads": [sample(folder / f"head{i}.bin", shape) for i, shape in enumerate(spec["heads"])],
            "darknetDetections": report["detections"],
        }
        if name == "yolo9000":
            tree = report["wordTree"]
            if not (tree["cpuMatched"] and tree["correctedMatched"]):
                raise ValueError(f"WordTree mismatch on {image}")
            models[name]["correctedWordTreeDetections"] = tree["correctedDetections"]
    return {
        "image": f"data/{image}.jpg",
        "imageSha256": CATALOG["images"][image],
        "darknet": CATALOG["darknet"],
        "thresholds": {"score": 0.25, "hierarchy": 0.5, "iou": 0.45},
        "models": models,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("image", choices=CATALOG["images"])
    args = parser.parse_args()
    print(json.dumps(export(args.runs, args.image), indent=2, allow_nan=False))
