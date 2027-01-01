"""Train a six-image H.264 demo using the public UCI Optical Digits split."""

import argparse
import hashlib
import shutil
import tempfile
from pathlib import Path
from urllib.request import urlopen

import torch

import digits
from validate import build, scores

URL = (
    "https://archive.ics.uci.edu/static/public/80/"
    "optical+recognition+of+handwritten+digits.zip"
)


def prepare(folder):
    folder.mkdir(parents=True, exist_ok=True)
    archive = folder / "digits.zip"
    weights = folder / "mobile.pt"
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        if not archive.exists():
            print("Downloading UCI Optical Digits (CC BY 4.0)", flush=True)
            with urlopen(URL, timeout=45) as response:
                data = response.read(1_000_000)
            if hashlib.sha256(data).hexdigest() != digits.SHA256:
                raise ValueError("Unexpected UCI Optical Digits archive")
            download = Path(tmp) / archive.name
            download.write_bytes(data)
            download.replace(archive)
        if not weights.exists():
            print("Training the digit classifier on CPU", flush=True)
            checkpoint = Path(tmp) / weights.name
            digits.train(archive, checkpoint, epochs=80)
            checkpoint.replace(weights)
    return archive, weights


def demo(folder, hardware=False):
    if not shutil.which("ffmpeg"):
        raise SystemExit("Install FFmpeg and put ffmpeg on PATH.")
    torch.set_num_threads(1)
    archive, weights = prepare(folder)
    _, q = build(archive, weights)
    images, labels = digits.dataset(archive, "tes")
    with torch.inference_mode():
        codes = q.encode(images[:6])
        program = q.compile(codes.shape)
        maps = program(codes, hardware=hardware)
        torch.testing.assert_close(maps, q.model(codes), rtol=0, atol=0)
        predicted = scores(maps)
    print("H.264", "VA-API" if hardware else "software", f"({program.pictures} pictures)")
    print("Labels      ", *labels[:6].tolist())
    print("Predictions ", *predicted.tolist())
    print(f"All {maps.numel():,} values match quantized PyTorch.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vaapi", action="store_true", help="require VA-API decoding")
    parser.add_argument("--cache", type=Path, default=Path("measurements/demo"))
    args = parser.parse_args()
    demo(args.cache, args.vaapi)
