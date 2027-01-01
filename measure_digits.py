"""Paired end-to-end timing and optional energy measurements for Optical Digits."""

from dataclasses import dataclass
import json
from pathlib import Path
from time import perf_counter

import torch
import digits
from validate import build, execute, parser, scores


@dataclass
class Energy:
    source: str
    directory: Path

    def read(self):
        if self.source == "battery":
            if (self.directory / "status").read_text().strip() != "Discharging":
                raise RuntimeError("Battery must remain discharging during measurement")
            return int((self.directory / "energy_now").read_text())
        return int((self.directory / "energy_uj").read_text())

    def joules(self, start, end):
        if self.source == "battery":
            # energy_now is remaining micro-watt-hours, decreasing on discharge.
            return (start - end) * 0.0036
        maximum = int((self.directory / "max_energy_range_uj").read_text())
        return ((end - start) % maximum) / 1e6


def sensor():
    for source, path in [
        ("package", "/sys/class/powercap/intel-rapl:0"),
        ("battery", "/sys/class/power_supply/BAT0"),
    ]:
        meter = Energy(source, Path(path))
        try:
            meter.read()
            return meter
        except (OSError, RuntimeError):
            pass
    return None


def measure(fn, meter, duration):
    initial = meter.read() if meter else None
    count = 0
    start = perf_counter()
    while True:
        maps, labels = fn()
        count += len(labels)
        elapsed = perf_counter() - start
        if elapsed >= duration:
            break
    result = dict(images=count, seconds=elapsed, images_per_s=count / elapsed)
    if meter:
        energy = meter.joules(initial, meter.read())
        if energy <= 0:
            raise RuntimeError("Energy counter did not change. Increase --seconds")
        result.update(watts=energy / elapsed, joules_per_image=energy / count)
    return result, maps, labels


@torch.inference_mode()
def run(args):
    if args.rounds < 1 or args.seconds < 0:
        raise ValueError("Expected positive rounds and nonnegative duration")
    net, q = build(args.archive, args.checkpoint)
    x, _ = digits.dataset(args.archive, "tes")
    batch = x[:36]
    expected = q.model(q.encode(batch))
    reference = net(batch)
    programs = {
        name: q.compile(batch[:6].shape, optimize=enabled)
        for name, enabled in [("baseline", False), ("optimized", True)]
    }
    meta = {
        k: dict(
            pictures=p.pictures, predictions=p.operations, bytes=len(p.instructions)
        )
        for k, p in programs.items()
    }
    print(meta, flush=True)
    if len(torch.unique(batch.flatten(1), dim=0)) != len(batch):
        raise ValueError("Expected distinct test images in every position")

    def forward(kind, images):
        if kind == "float":
            maps = net(images)
        elif kind == "quantized":
            maps = q.model(q.encode(images))
        else:
            decoder, variant = kind.split("/")
            maps = execute(programs[variant], q.encode(images), decoder == "vaapi")
        return maps, scores(maps)

    modes = ["float", "quantized"]
    for backend in ["software", "vaapi"] if args.vaapi else ["software"]:
        modes.extend([backend + "/baseline", backend + "/optimized"])
    records = []
    meter = sensor()
    if args.require_energy and meter is None:
        raise RuntimeError("No readable package counter or discharging battery")
    duration = max(args.seconds, 30 if meter and meter.source == "battery" else 0)
    print("energy source", meter.source if meter else "unavailable", flush=True)
    for i in range(-1, args.rounds):
        images = batch.roll(i, 0)
        for mode in reversed(modes) if i % 2 else modes:
            sample, maps, labels = measure(
                lambda: forward(mode, images),
                meter if i >= 0 else None,
                duration if i >= 0 else 0,
            )
            target = (reference if mode == "float" else expected).roll(i, 0)
            torch.testing.assert_close(maps, target, rtol=0, atol=0)
            torch.testing.assert_close(labels, scores(target), rtol=0, atol=0)
            if i >= 0:
                records.append(dict(round=i, mode=mode, **sample))
                print(i, mode, sample, flush=True)
    for name in modes:
        times = [t for t in records if t["mode"] == name]
        fps = sum(t["images"] for t in times) / sum(t["seconds"] for t in times)
        print(name, round(fps, 3), "images/s", flush=True)
        if meter:
            total = sum(t["joules_per_image"] * t["images"] for t in times)
            print(
                name,
                total / sum(t["seconds"] for t in times),
                "W",
                total / sum(t["images"] for t in times),
                "J/image",
                flush=True,
            )
    if args.json:
        with args.json.open("x") as out:
            json.dump(
                dict(
                    programs=meta,
                    sensor=meter.source if meter else None,
                    measurements=records,
                ),
                out,
                indent=2,
            )


if __name__ == "__main__":
    cli = parser()
    cli.add_argument("--rounds", type=int, default=6)
    cli.add_argument(
        "--seconds", type=float, default=0.3, help="Minimum seconds per mode and round"
    )
    cli.add_argument("--require-energy", action="store_true")
    torch.set_num_threads(1)
    run(cli.parse_args())
