"""An optional, reproducible hybrid experiment on torchvision MobileNetV2."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import torch

from torch264 import compile_hybrid

CALIBRATION = ("coins", "horse", "clock", "moon", "page", "text")
EVALUATION = ("astronaut", "coffee", "chelsea", "rocket", "hubble_deep_field", "camera")


def images(names, transform):
    from PIL import Image
    from skimage import data

    return torch.stack(
        [transform(Image.fromarray(getattr(data, n)()).convert("RGB")) for n in names]
    )


@torch.no_grad()
def experiment(targets, vaapi=False, rounds=0):
    from torchvision.models import MobileNet_V2_Weights, mobilenet_v2

    weights = MobileNet_V2_Weights.IMAGENET1K_V2
    model = mobilenet_v2(weights=weights).eval()
    calibration = images(CALIBRATION, weights.transforms())
    x = images(EVALUATION, weights.transforms())
    start = perf_counter()
    plan = compile_hybrid(
        model, calibration, targets=targets, input_max=127, weight_max=63
    )
    report = plan.report()
    report["compile_seconds"] = perf_counter() - start
    expected = model(x)
    ref = plan(x, reference=True)
    report["top1_equal"] = int((ref.argmax(1) == expected.argmax(1)).sum())
    report["logit_mae"] = (ref - expected).abs().mean().item()
    report["images"] = list(EVALUATION)
    report["calibration"] = list(CALIBRATION)
    for mode in ["software", "vaapi"] if vaapi else ["software"]:
        y = plan(x, hardware=mode == "vaapi", verify=True)
        torch.testing.assert_close(y, ref, rtol=0, atol=0)
        report[mode] = dict(exact_logits=y.numel())
    if rounds:
        # Warm runs above include exactness checks. Timed passes exclude them.
        runs = {"float_cpu": model, "software": plan}
        if vaapi:
            runs["vaapi"] = lambda value: plan(value, hardware=True)
        times = {k: [] for k in runs}
        for i in range(rounds):
            for name in list(runs) if i % 2 == 0 else reversed(runs):
                start = perf_counter()
                y = runs[name](x)
                times[name].append(perf_counter() - start)
                torch.testing.assert_close(
                    y, expected if name == "float_cpu" else ref, rtol=0, atol=0
                )
        report["seconds_per_batch"] = times
        report["images_per_second"] = {
            k: rounds * len(x) / sum(v) for k, v in times.items()
        }
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--auto", action="store_true")
    parser.add_argument("--rounds", type=int, default=0)
    group.add_argument("--targets", nargs="+", default=["features.7.conv.1.0"])
    parser.add_argument("--vaapi", action="store_true")
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.rounds < 0:
        parser.error("rounds must be nonnegative")
    result = experiment(None if args.auto else args.targets, args.vaapi, args.rounds)
    print(json.dumps({k: v for k, v in result.items() if k != "nodes"}, indent=2))
    if args.json:
        with args.json.open("x") as out:
            json.dump(result, out, indent=2)
