"""Prepare local test videos: two pinned Wikimedia Commons clips and a slideshow of the samples.

Writes WebM (VP9) and MP4 (H.264) files to .cache/example/videos. The source
clips are CC BY-SA; keep them local and credit the authors when sharing results.
"""

import hashlib
import json
from pathlib import Path
import subprocess
from urllib.request import Request, urlopen

import imageio_ffmpeg

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / ".cache"
OUT = CACHE / "example" / "videos"
SOURCES = {
    "traffic": {
        "url": "https://upload.wikimedia.org/wikipedia/commons/c/c4/Hanoi_traffic.ogv",
        "sha1": "9996aa8c1796830d4d1bcef091c9d2e141a2fedd",
        "bytes": 3273957,
        "credit": "Hanoi traffic, Nick Nguyen, CC BY-SA 2.0, https://commons.wikimedia.org/wiki/File:Hanoi_traffic.ogv",
        "seconds": 40,
    },
    "crosswalk": {
        "url": "https://upload.wikimedia.org/wikipedia/commons/b/b3/Crosswalk_at_San_Jos%C3%A9_International_Airport_Consolidated_Rental_Car_Facility_exit.webm",
        "sha1": "df099ebe220829141db7d57279c34d17a9d8b712",
        "bytes": 8125564,
        "credit": "Crosswalk at San José International Airport, Minh Nguyen, CC BY-SA 4.0, https://commons.wikimedia.org/wiki/File:Crosswalk_at_San_Jos%C3%A9_International_Airport_Consolidated_Rental_Car_Facility_exit.webm",
        "seconds": 6,
    },
}


def fetch(name, spec):
    path = CACHE / "inputs" / "videos" / (name + Path(spec["url"]).suffix)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        request = Request(spec["url"], headers={"User-Agent": "yolo.js-test-media/1.0 (local validation)"})
        with urlopen(request, timeout=120) as response:
            data = response.read()
        path.write_bytes(data)
    data = path.read_bytes()
    if len(data) != spec["bytes"] or hashlib.sha1(data).hexdigest() != spec["sha1"]:
        path.unlink()
        raise ValueError(f"{spec['url']}: unexpected content; delete and retry")
    return path


def ffmpeg(*args):
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y", *args], check=True)


def encode(source, name, extra=(), width=640):
    scale = ["-vf", f"scale={width}:-2,fps=25"]
    ffmpeg(*extra, "-i", source, *scale, "-an", "-c:v", "libvpx-vp9", "-b:v", "1M", "-row-mt", "1", "-deadline", "good", "-cpu-used", "4", OUT / f"{name}.webm")
    ffmpeg(*extra, "-i", source, *scale, "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-profile:v", "main", "-crf", "23", "-movflags", "+faststart", OUT / f"{name}.mp4")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    credits = {}
    for name, spec in SOURCES.items():
        encode(fetch(name, spec), name, ["-t", str(spec["seconds"])])
        credits[name] = spec["credit"]
    # Fixed segments of the prepared samples for frame-accurate checks: dog 0–2 s,
    # horses 2–4 s, person 4–8 s, each fitted into 768 × 576.
    segments = [("dog", 2), ("horses", 2), ("person", 4)]
    inputs = [arg for name, seconds in segments for arg in ("-loop", "1", "-t", str(seconds), "-i", CACHE / "example" / f"{name}.png")]
    fit = "scale=768:576:force_original_aspect_ratio=decrease,pad=768:576:(ow-iw)/2:(oh-ih)/2,setsar=1,fps=25,format=yuv420p"
    graph = ";".join(f"[{i}:v]{fit}[v{i}]" for i in range(len(segments))) + ";" + "".join(f"[v{i}]" for i in range(len(segments))) + f"concat=n={len(segments)}:v=1:a=0[out]"
    for suffix, codec in [("webm", ["-c:v", "libvpx-vp9", "-b:v", "1M", "-row-mt", "1", "-deadline", "good", "-cpu-used", "4"]),
                          ("mp4", ["-c:v", "libx264", "-profile:v", "main", "-crf", "20", "-movflags", "+faststart"])]:
        ffmpeg(*inputs, "-filter_complex", graph, "-map", "[out]", "-an", *codec, OUT / f"slideshow.{suffix}")
    credits["slideshow"] = "pjreddie/darknet sample images data/dog.jpg, horses.jpg, person.jpg (2 s each)"
    (OUT / "credits.json").write_text(json.dumps(credits, indent=1, ensure_ascii=False) + "\n")
    for path in sorted(OUT.iterdir()):
        print(f"{path.name}: {path.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()
