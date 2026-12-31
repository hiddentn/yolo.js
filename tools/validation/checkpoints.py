"""Fetch selected original Darknet weights into an explicit, verified local cache."""

import argparse
import hashlib
import json
import os
import tempfile
import time
from http.client import IncompleteRead
from pathlib import Path
from urllib.request import Request, urlopen


CATALOG = json.loads(Path(__file__).with_name("checkpoints.json").read_text())
MODELS = CATALOG["models"]


def verify(path, expected_hash, expected_size=None):
    size = path.stat().st_size
    if expected_size is not None and size != expected_size:
        raise ValueError(f"{path}: expected {expected_size} bytes, got {size}")
    with path.open("rb") as f:
        actual = hashlib.file_digest(f, "sha256").hexdigest()
    if actual != expected_hash:
        raise ValueError(f"{path}: expected SHA-256 {expected_hash}, got {actual}")


def download(url, file, size):
    # Archive snapshots may spend minutes seeking to an offset. Prefer one stream,
    # resuming only on failure so a dropped v1 transfer doesn't discard 753 MiB.
    base = file.tell()
    for attempt in range(4):
        start = file.tell() - base
        req = Request(url, headers={"Range": f"bytes={start}-{size - 1}"} if start else {})
        try:
            with urlopen(req, timeout=180) as response:
                if response.status == 206:
                    expected = f"bytes {start}-{size - 1}/{size}"
                    if response.headers.get("Content-Range") != expected:
                        raise ValueError(f"Unexpected range; expected {expected}")
                elif response.status == 200:
                    file.seek(base)
                    file.truncate()
                else:
                    raise ValueError(f"Unexpected HTTP status {response.status}")
                while block := response.read(1024**2):
                    if file.tell() - base + len(block) > size:
                        raise ValueError("Received more bytes than expected")
                    file.write(block)
                if file.tell() - base != size:
                    raise IncompleteRead(b"", size + base - file.tell())
            return
        except (OSError, IncompleteRead):
            if attempt == 3:
                raise
            time.sleep(2**attempt)


def checkpoint(cache, name, fetch=False):
    spec = MODELS[name]
    path = cache / f"{name}.weights"
    if path.exists() or not fetch:
        verify(path, spec["sha256"], spec["bytes"])
        return path
    cache.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=cache, delete=False) as f:
        tmp = Path(f.name)
        try:
            for part in spec.get("parts", [spec]):
                download(part["url"], f, part["bytes"])
            f.close()
            verify(tmp, spec["sha256"], spec["bytes"])
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--fetch", action="store_true", help="download missing weights")
    parser.add_argument("models", nargs="+", choices=MODELS)
    args = parser.parse_args()
    for name in args.models:
        print(f"Verified {checkpoint(args.cache, name, args.fetch)}", flush=True)


if __name__ == "__main__":
    main()
