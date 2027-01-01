"""Compare six independent lanes on a 16-layer network. See THROUGHPUT.md."""
import argparse
from contextlib import ExitStack
import json
import random
import statistics
import time

import torch

from direct import Decoder
from probe import network


def exact(output, expected):
    if not torch.equal(output, expected):
        raise AssertionError(f"incorrect results: {int((output != expected).sum())} samples")


def verify_lanes(model, decoder):
    # Every possible byte pair in every lane, in distinct permutations.
    index = torch.arange(65536)
    exhaustive = torch.stack([index // 256, index % 256]).reshape(2,256,256).float()
    x = torch.stack([exhaustive.roll(1747*i, 2).roll(19*i, 1) for i in range(6)])
    if decoder.side > 256:
        # Keep exhaustive coverage in the top-left quadrant, with fresh
        # independent samples elsewhere (never repeat the tile for timing).
        larger = torch.randint(256, (6, 2, decoder.side, decoder.side)).float()
        larger[:, :, :256, :256] = x
        x = larger
    for shift in range(6):
        batch = x.roll(shift, 0)
        expected = model(batch)
        for i in range(6):
            for j in range(i):
                if torch.equal(expected[i], expected[j]):
                    raise AssertionError("Repeated output image")
        decoder.load(batch)
        trace = decoder.execute(trace=True)
        values = [batch[:,0], batch[:,1]]
        for op, actual in zip(decoder.ops, trace, strict=True):
            a, b = op.weights
            p, q = op.refs
            values.append((a*values[p] + b*values[q] + op.bias).clamp(0,255))
            exact(actual, values[-1])
        exact(decoder.read(), expected)
        exact(decoder(batch), expected)
    # Fail closed on values which cannot round-trip through an NV12 byte.
    for bad in [-1, 256, 1.5, float("nan")]:
        batch[5,1,-1,-1] = bad
        try:
            decoder.load(batch)
        except ValueError:
            continue
        raise AssertionError("Accepted non-byte input")


def setup_cpu(name):
    _, nth, backend = name.split("/")
    torch.set_num_threads(int(nth))
    torch.backends.mkldnn.enabled = backend in ("default", "channels_last")


def time_batch(name, model, engines, x, ref):
    cpu = name.startswith("torch/")
    core = name.endswith("core")
    if cpu:
        run = model
        if name.endswith("serial"):
            def run(batch):
                return torch.cat([model(img) for img in batch.split(1)])
        if name.endswith("channels_last"):
            x = x.contiguous(memory_format=torch.channels_last)
    else:
        run = engines[name.split("/")[0]]
        if core:
            run.load(x)

    start = time.perf_counter_ns()
    if core:
        run.execute()  # includes vaSyncSurface
    else:
        out = run(x)
    elapsed = time.perf_counter_ns() - start

    if core:
        out = run.read()
    exact(out, ref)
    return elapsed / (6 * 1e6)


@torch.inference_mode()
def bench(args):
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    model = network(8, args.layers)
    rng = random.Random(args.seed)
    gen = torch.Generator().manual_seed(args.seed)
    configs = ["torch/1/default"]
    for t in (2,4,8):
        configs.extend([f"torch/{t}/native", f"torch/{t}/channels_last"])
    if args.extra_cpu:
        for t in (1, 2, 4, 8):
            configs.extend([f"torch/{t}/inplace", f"torch/{t}/serial"])
    configs += ["raw/core", "raw/full", "fold/core", "fold/full"]
    times = {key: [] for key in configs}

    inplace = network(8, args.layers)
    inplace.load_state_dict(model.state_dict())
    for activation in inplace[1::2]:
        activation.inplace = True
    with ExitStack() as stack:
        engines = {}
        for name in ("raw", "fold"):
            d = stack.enter_context(Decoder(model, optimize=name == "fold", side=args.side))
            engines[name] = d
            verify_lanes(model, d)
            print(name, len(d.ops), "pictures, all six rotations exact", flush=True)

        # Shuffle short blocks, so every method sees the same fresh tensors
        # without including thread pool changes or graph setup in timings.
        for block in range(args.rounds):
            torch.set_num_threads(1)
            batches = []
            for _ in range(args.samples + 2):
                x = torch.randint(256, (6,2,args.side,args.side), generator=gen).float()
                batches.append((x, model(x)))
            order = configs.copy()
            rng.shuffle(order)
            for key in order:
                if key.startswith("torch/"):
                    setup_cpu(key)
                else:
                    torch.set_num_threads(1)
                variant = inplace if key.endswith(("/inplace", "/serial")) else model
                for i, (x, ref) in enumerate(batches):
                    elapsed = time_batch(key, variant, engines, x, ref)
                    if i >= 2:
                        times[key].append(elapsed)
            print("block", block+1, {k:round(statistics.median(v[-args.samples:]), 3)
                                    for k,v in times.items()}, flush=True)

        print("method, median ms/image, executed Gweighted/s, images/s")
        for k,v in times.items():
            ms = statistics.median(v)
            engine = engines.get(k.split("/")[0], engines["raw"])
            print(f"{k:24} {ms:.4f} {len(engine.ops)*args.side**2/(ms*1e6):.3f} {1000/ms:.1f}")
        if args.json:
            with open(args.json, "x") as f:
                json.dump(dict(parameters=vars(args), ms_per_image=times), f)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--side", type=int, choices=[256, 512, 1024], default=256)
    p.add_argument("--seed", type=int, default=783)
    p.add_argument("--layers", type=int, default=16)
    p.add_argument("--rounds", type=int, default=7)
    p.add_argument("--samples", type=int, default=7)
    p.add_argument("--extra-cpu", action="store_true", help="also try in-place activation and one image at a time")
    p.add_argument("--json")
    args = p.parse_args()
    if args.rounds < 1 or args.samples < 1:
        p.error("rounds and samples must be positive")
    bench(args)
