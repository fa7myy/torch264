"""Paired runs of the released DINO.mp4 photo program and our recompile."""

import argparse
import hashlib
import json
from pathlib import Path
import statistics
import struct
import subprocess
import sys
import tempfile
from time import perf_counter

import numpy as np


def program_stats(program):
    """Count length-prefixed slices in the constant and computation pictures."""
    code = program.code
    offset = slices = 0
    while offset < len(code):
        length = struct.unpack_from(">I", code, offset)[0]
        if not length or offset + 4 + length > len(code) or code[offset + 4] & 31 != 1:
            raise ValueError("Expected an H.264 non-IDR slice")
        slices += 1
        offset += 4 + length
    return dict(
        pictures=1 + max(v["frame"] for v in program.available.values()),
        slices_after_input=slices,
        bytes=(program.folder / "Photos.mp4").stat().st_size,
    )


def hardware(program, rows, task):
    import extract
    import run

    requested = run.tasks if task == "all" else {task: run.tasks[task]}
    meta = program.available
    frames = sorted(meta[k]["frame"] for k in requested.values())
    vf = (
        "select=" + "+".join(f"eq(n\\,{i})" for i in frames) + ",hwdownload,format=nv12"
    )
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "batch.mp4"
        program.write(rows, path)
        raw = subprocess.check_output(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-xerror",
                "-hwaccel",
                "vaapi",
                "-hwaccel_device",
                "/dev/dri/renderD128",
                "-hwaccel_output_format",
                "vaapi",
                "-apply_cropping",
                "0",
                "-i",
                str(path),
                "-vf",
                vf,
                "-frames:v",
                str(len(frames)),
                "-fps_mode",
                "passthrough",
                "-enc_time_base:v",
                "1:60000",
                "-f",
                "rawvideo",
                "-",
            ]
        )
    # Reuse upstream's tensor reader with planar chroma, no color conversion.
    planar = np.frombuffer(raw, np.uint8).reshape(len(frames), 3, 512 * 1024).copy()
    uv = planar[:, 2].reshape(len(frames), -1, 2)
    planar[:, 2] = uv.transpose(0, 2, 1).reshape(len(frames), -1)
    result = {}
    for name, key in requested.items():
        pic = planar[frames.index(meta[key]["frame"])].tobytes()
        result[name] = [
            extract.unpack(pic, lane, meta[key]["locations"], key == "z")
            for lane in range(6)
        ]
    return result


def predict(program, rows, task, mode):
    if mode == "vaapi":
        return hardware(program, rows, task)
    return program.predict(rows, task, threads=8)


def check(out, shift, published, task):
    import run

    expected = set(run.tasks) if task == "all" else {task}
    if set(out) != expected or any(len(rows) != 6 for rows in out.values()):
        raise ValueError(f"Incomplete {task} batch at rotation {shift}")
    for name, rows in out.items():
        digest = hashlib.sha256(b"".join(rows[-shift:] + rows[:-shift])).hexdigest()
        if digest != published[run.tasks[name]]["sha256"]:
            raise ValueError(f"Wrong {name} bytes at rotation {shift}")


def fresh_inputs(programs, tasks, modes):
    # Include boundaries, unrelated random images, ramps and a checkerboard.
    img = np.random.default_rng(2027).integers(
        256, size=(6, 112, 224, 3), dtype=np.uint8
    )
    img[0].fill(0)
    img[1].fill(255)
    img[2] = (np.indices((112, 224)).sum(axis=0) % 2 * 255)[..., None]
    img[3] = np.arange(224, dtype=np.uint8)[None, :, None]
    rows = [x.tobytes() for x in img]
    task = "all" if "all" in tasks or len(tasks) > 1 else tasks[0]
    expected = predict(programs["upstream"], rows, task, "software")
    for mode in modes:
        for name, program in programs.items():
            if mode == "software" and name == "upstream":
                continue
            if predict(program, rows, task, mode) != expected:
                raise ValueError(f"Fresh input mismatch in {mode}/{name}")
    print("All fresh input outputs match", flush=True)


def benchmark(args):
    source = args.source.resolve()
    sys.path.insert(0, str(source))
    import run

    programs = {
        "upstream": run.Program(source / "Demo"),
        "torch264": run.Program(args.model),
    }
    published = json.loads((source / "Results/verify-photo.json").read_text())
    if (
        hashlib.sha256((source / "Demo/Photos.mp4").read_bytes()).hexdigest()
        != published["sha256"]
    ):
        raise ValueError("The baseline differs from the published program")
    with np.load(source / "Compiler/inputs.npz", allow_pickle=False) as z:
        inputs = [x.tobytes() for x in z["x"]]
    if len(inputs) != 6 or len(set(inputs)) != 6:
        raise ValueError("Expected six distinct input photographs")
    if args.json and args.json.exists():
        raise FileExistsError(args.json)
    for name, program in programs.items():
        print(name, program_stats(program), flush=True)
    modes = ["software", "vaapi"] if args.vaapi else ["software"]
    samples = []
    for j in range(-1, args.rounds):
        shift = j % 6
        batch = inputs[shift:] + inputs[:shift]
        for task in args.tasks:
            for mode in modes:
                pair = list(programs.items())
                if j % 2:
                    pair.reverse()
                for name, program in pair:
                    t0 = perf_counter()
                    out = predict(program, batch, task, mode)
                    dt = perf_counter() - t0
                    check(out, shift, published, task)
                    print(j, mode, task, name, round(dt, 4), flush=True)
                    if j >= 0:
                        samples.append(
                            dict(
                                rotation=shift,
                                mode=mode,
                                task=task,
                                compiler=name,
                                seconds=dt,
                            )
                        )
    for mode in modes:
        for task in args.tasks:
            rates = []
            for name in programs:
                v = [
                    r["seconds"]
                    for r in samples
                    if r["mode"] == mode and r["task"] == task and r["compiler"] == name
                ]
                rates.append(len(v) * 6 / sum(v))
                print(
                    mode,
                    task,
                    name,
                    "images/s",
                    round(rates[-1], 3),
                    "median sec",
                    round(statistics.median(v), 4),
                )
            print("ratio", round(rates[1] / rates[0], 3), flush=True)
    fresh_inputs(programs, args.tasks, modes)
    if args.json:
        with args.json.open("x") as f:
            json.dump(samples, f, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument(
        "--tasks",
        nargs="+",
        choices=["features", "scene", "indoor", "outdoor", "sal", "macro", "all"],
        default=["features", "all"],
    )
    parser.add_argument("--vaapi", action="store_true")
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("rounds must be positive")
    benchmark(args)
