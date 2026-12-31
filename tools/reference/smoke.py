"""Exercise Darknet's head types with tiny synthetic networks and no downloads."""
import json
import math
from pathlib import Path
import struct
import subprocess
import sys
import tempfile


def floats(values):
    return struct.pack(f"<{len(values)}f", *values)


def run(binary, root, name, *heads):
    # Linear layers with zero weights make the raw heads equal to their biases.
    cfg = "[net]\nbatch=64\nsubdivisions=8\nwidth=4\nheight=4\nchannels=3\n"
    weights = struct.pack("<iiiQ", 0, 2, 0, 0)
    inputs = 48
    for biases, head in heads:
        cfg += f"[connected]\noutput={len(biases)}\nactivation=linear\n{head}\n"
        weights += floats(biases) + bytes(4 * inputs * len(biases))
        inputs = len(biases)
    (root / "test.cfg").write_text(cfg)
    (root / "test.weights").write_bytes(weights)
    cmd = [binary, "test.cfg", "test.weights", "red.ppm", name]
    result = subprocess.run(cmd, cwd=root, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    out = root / name
    for i, (biases, _) in enumerate(heads):
        assert (out / f"head{i}.bin").read_bytes() == floats(biases)
    red = [1] * 16 + [0] * 32
    if not name.startswith("v1"):
        for i in range(0, 48, 16):
            red[i:i+4] = red[i+12:i+16] = [0.5] * 4
    assert (out / "images.bin").read_bytes() == floats(red)
    assert (out / "region.bin").exists() == (name == "tree")
    return json.loads((out / "detections.json").read_text())


def check(binary, root):
    (root / "red.ppm").write_bytes(b"P6\n4 2\n255\n" + b"\xff\x00\x00" * 8)
    for n in (2, 3):
        biases = [0] * (49 * (20 + 5 * n))
        biases[3] = 1
        biases[980:982] = [0.75, 0.5]  # Same box twice: NMS keeps the first.
        start = 49 * (20 + n)
        biases[start:start+8] = [0.5] * 8
        head = f"[detection]\nside=7\nnum={n}\nclasses=20\ncoords=4\nsqrt=1"
        det, = run(binary, root, f"v1-{n}", (biases, head))
        assert det["classId"] == 3 and det["score"] == 0.75
        assert math.isclose(det["x"], 0.5/7, rel_tol=1e-6) and det["h"] == 0.25

    region = "[region]\nnum=1\nclasses=2\nsoftmax=1\nanchors=.5,.25"
    det, = run(binary, root, "v2", ([0, 0, 0, 0, 0, -2, 2], region))
    assert det["classId"] == 1 and det["h"] == det["w"] == 0.5
    (root / "test.tree").write_text("root -1\nchild 0\n")
    run(binary, root, "tree", ([0] * 7, region + "\ntree=test.tree"))
    post = struct.unpack("<7f", (root / "tree/region.bin").read_bytes())
    assert post[:5] == (0.5, 0.5, 0, 0, 0.5)
    assert all(map(math.isnan, post[5:]))  # f6afaab CPU tree temperature is zero.

    yolo = "[yolo]\nnum=1\nclasses=2\nanchors=2,1"
    dets = run(binary, root, "v3", ([0, 0, 0, 0, 2, 2, 2], yolo),
               ([0, 0, 0, 0, 1, 1, 1], yolo))
    assert sorted(d["classId"] for d in dets) == [0, 1]
    assert all(d["score"] > 0.75 and d["h"] == 0.5 for d in dets)
    assert run(binary, root, "threshold", ([0] * 7, yolo)) == []

    weights = root / "test.weights"
    weights.write_bytes(weights.read_bytes()[:-1])
    bad = subprocess.run([binary, "test.cfg", weights, "red.ppm", "missing"],
                         cwd=root, capture_output=True, text=True)
    assert bad.returncode == 1 and "Incomplete weights" in bad.stderr


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(dir=Path(sys.argv[1]).resolve().parent) as tmp:
        check(Path(sys.argv[1]).resolve(), Path(tmp))
    print("Darknet reference smoke tests passed")
