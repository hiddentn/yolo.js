"""Create Darknet fixtures and compare raw FP32 heads on the same input using ORT CPU."""

import argparse
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import onnxruntime as ort
from PIL import Image

from checkpoints import CATALOG, MODELS, checkpoint, verify


CONVERTER = Path(__file__).resolve().parents[1] / "converter" / "convert.py"
WORDTREE = Path(__file__).resolve().parents[1] / "wordtree" / "decode.ts"


def compare(expected, actual):
    if expected.shape != actual.shape or actual.dtype != np.float32:
        raise ValueError(f"Expected float32 {expected.shape}, got {actual.dtype} {actual.shape}")
    if not np.isfinite(actual).all() or not np.isfinite(expected).all():
        raise ValueError("Non-finite head values")
    delta = np.abs(expected - actual)
    # Raw logits can be large. Test every element, including values close to zero.
    return {
        "shape": list(actual.shape),
        "maxAbs": float(delta.max()),
        "meanAbs": float(delta.mean(dtype=np.float64)),
        "passed": bool(np.all(delta <= 1e-3 + 1e-4 * np.abs(expected))),
    }


def check_tree(darknet, directory, dimensions, actual):
    """Check the broken CPU behavior separately from the intended tree semantics."""
    def decode(path, mode):
        command = ["node", "--experimental-strip-types", WORDTREE, "--darknet", darknet,
                   "--head", path, "--width", str(dimensions[0]), "--height", str(dimensions[1]),
                   "--mode", mode]
        result = json.loads(subprocess.check_output(command))
        return sorted([dict(classId=d["classId"], score=d["score"], **d["box"])
                       for d in result["detections"]], key=lambda d: -d["score"])

    def match(a, b):
        return len(a) == len(b) and all(
            x["classId"] == y["classId"] and
            all(math.isclose(x[k], y[k], abs_tol=1e-4) for k in ("score", "x", "y", "w", "h"))
            for x, y in zip(a, b)
        )

    reference = json.loads((directory / "detections.json").read_text())
    reference.sort(key=lambda d: -d["score"])
    raw = directory / "head0.bin"
    cpu = decode(raw, "cpu")
    corrected = decode(raw, "corrected")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "head0.bin"
        actual.tofile(path)
        converted = decode(path, "corrected")
    invalid = int(np.isnan(np.fromfile(directory / "region.bin", dtype="<f4")).sum())
    return {
        "upstreamNaNs": invalid,
        "cpuMatched": match(cpu, reference),
        "correctedMatched": match(corrected, converted),
        "correctedDetections": corrected,
    }


def compare_session(session, spec, directory):
    size = spec["input"]
    shape = [1, 3, size, size]
    if [(i.name, i.shape) for i in session.get_inputs()] != [("images", shape)]:
        raise ValueError(f"Expected one NCHW input 'images' of shape {shape}")
    names = [f"head{i}" for i in range(len(spec["heads"]))]
    if [o.name for o in session.get_outputs()] != names:
        raise ValueError(f"Expected raw heads {names} in config order")
    pixels = np.fromfile(directory / "images.bin", dtype="<f4").reshape(shape)
    outputs = session.run(names, {"images": pixels})
    metrics = {}
    for name, dims, result in zip(names, spec["heads"], outputs, strict=True):
        expected = np.fromfile(directory / f"{name}.bin", dtype="<f4").reshape(dims)
        metrics[name] = compare(expected, result)
    return metrics, outputs[0]


def validate(args, name):
    spec = MODELS[name]
    cfg = args.darknet / "cfg" / f"{name}.cfg"
    verify(cfg, spec["cfgSha256"])
    weights = checkpoint(args.cache, name)
    target = args.out / name
    target.mkdir(parents=True, exist_ok=True)
    model = (args.graphs or target) / f"{name}.onnx"
    if not args.reference_only and not args.compare_only and not args.graphs:
        subprocess.run([sys.executable, CONVERTER, cfg, weights, model], check=True)

    # Keep the large ORT session out of memory while Darknet is running.
    for image in args.images:
        directory = target / image
        directory.mkdir(exist_ok=True)
        path = args.darknet / "data" / f"{image}.jpg"
        verify(path, CATALOG["images"][image])
        if not args.compare_only:
            with (directory / "darknet.log").open("w") as log:
                subprocess.run([args.runner, cfg, weights, path, directory],
                               cwd=args.darknet, check=True, stderr=log)
    session = None
    if not args.reference_only:
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        session = ort.InferenceSession(str(model), options, providers=["CPUExecutionProvider"])
    passed = True
    for image in args.images:
        directory = target / image
        with Image.open(args.darknet / "data" / f"{image}.jpg") as img:
            dimensions = list(img.size)
        report = {
            "model": name, "image": image, "dimensions": dimensions,
            "darknet": CATALOG["darknet"], "weightsSha256": spec["sha256"],
            "detections": json.loads((directory / "detections.json").read_text()),
        }
        if session is not None:
            metrics, head = compare_session(session, spec, directory)
            report.update(onnxruntime=ort.__version__, heads=metrics)
            passed &= all(head["passed"] for head in metrics.values())
            if name == "yolo9000":
                tree = check_tree(args.darknet, directory, dimensions, head)
                report["wordTree"] = tree
                passed &= tree["cpuMatched"] and tree["correctedMatched"]
            del head
            print(name, image, metrics, flush=True)
        (directory / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return passed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ["darknet", "cache", "out", "runner", "graphs"]:
        parser.add_argument("--" + arg, type=lambda p: Path(p).resolve(), required=arg not in ("runner", "graphs"))
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--reference-only", action="store_true", help="only run Darknet")
    modes.add_argument("--compare-only", action="store_true", help="reuse existing models and fixtures")
    parser.add_argument("--images", choices=CATALOG["images"], nargs="+", default=["dog"])
    parser.add_argument("models", choices=MODELS, nargs="+")
    args = parser.parse_args()
    if not args.compare_only and not args.runner:
        parser.error("provide --runner or use --compare-only")
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=args.darknet, text=True).strip()
    if revision != CATALOG["darknet"]:
        parser.error(f"Expected Darknet {CATALOG['darknet']}")
    for filename, digest in CATALOG["metadata"].items():
        verify(args.darknet / "data" / filename, digest)
    results = [validate(args, name) for name in args.models]
    if not all(results):
        sys.exit("Comparison failed; inspect results.json in the output directories.")


if __name__ == "__main__":
    main()
