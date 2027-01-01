"""Compare seven DINO.mp4 decoded pictures, including the chroma batch lanes."""
import argparse
import hashlib
import resource
import statistics
import subprocess
import time
from pathlib import Path

import numpy as np

PHOTO_HASH = "c04a0a3050a986b71ecd798e8f333522ae12c2d1a16a45c23b27cbc7c25be066"
FRAMES = dict(z=2754, logits=4964, scene=5080, indoor=7286, outdoor=9658,
              sal=10484, macro=13019)


def cpu_seconds():
    r = resource.getrusage(resource.RUSAGE_CHILDREN)
    return r.ru_utime + r.ru_stime


def run(path, hardware):
    opts = ["-threads", "8"]
    vf = "select=" + "+".join(f"eq(n\\,{n})" for n in FRAMES.values())
    if hardware:
        opts = ["-hwaccel", "vaapi", "-hwaccel_device", "/dev/dri/renderD128",
                "-hwaccel_output_format", "vaapi"]
        vf += ",hwdownload,format=nv12"
    start, cpu = time.perf_counter(), cpu_seconds()
    raw = subprocess.check_output([
        "ffmpeg", "-nostdin", "-v", "error", "-xerror", *opts, "-i", str(path),
        "-vf", vf, "-fps_mode", "passthrough", "-c:v", "rawvideo", "-f", "rawvideo", "-"
    ])
    times = time.perf_counter() - start, cpu_seconds() - cpu
    # Raw software output is planar yuvj420p. Preserve full range on both paths.
    pictures = np.frombuffer(raw, np.uint8).reshape(len(FRAMES), 3, 512*1024)
    if hardware:
        pictures = pictures.copy()
        uv = pictures[:, 2].reshape(len(FRAMES), -1, 2)
        pictures[:, 2] = uv.transpose(0, 2, 1).reshape(len(FRAMES), -1)
    return pictures, times


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("file", type=Path)
    parser.add_argument("--runs", type=int, default=3)
    args = parser.parse_args()
    if hashlib.sha256(args.file.read_bytes()).hexdigest() != PHOTO_HASH:
        parser.error("Unexpected Photos.mp4 version. Recheck frame indices and layout.")
    ref = None
    for_hw = {"software": [], "vaapi": []}
    for i in range(args.runs):
        for name in list(for_hw)[::(-1 if i % 2 else 1)]:
            out, times = run(args.file, name == "vaapi")
            if ref is None:
                ref = out
            mismatch = dict(zip(FRAMES, (out != ref).sum(axis=(1, 2)).tolist()))
            print(name, "wall/CPU seconds", times, "unequal bytes", mismatch, flush=True)
            if any(mismatch.values()):
                raise ValueError("Decoder mismatch")
            for_hw[name].append(times)
    for name, samples in for_hw.items():
        wall, cpu = map(statistics.median, zip(*samples))
        print(f"{name}: median {wall:.3f}s wall, {cpu:.3f}s CPU, {6 / wall:.3f} images/s")


if __name__ == "__main__":
    main()
