"""Give eager PyTorch the exact same simplified graph as the H.264 decoder."""
import argparse
import json
import random
import statistics
import time

import torch

from direct import Decoder
from probe import network
from throughput import exact, verify_lanes


def cpu_program(ops, side, batch, rows=None):
    # References never reach more than three pictures back. Preallocate
    # buffers for intermediates. Return a fresh output on each invocation.
    buf = torch.empty((4, batch, rows or side, side))
    def run(x, dst=None):
        values = [x[:,0], x[:,1]]
        for i, op in enumerate(ops):
            a, b = op.weights
            p, q = op.refs
            u, v = values[p], values[q]
            out = buf[i % 4]
            if i+1 == len(ops):
                out = torch.empty_like(u) if dst is None else dst
            if b == 1:
                u, v, a, b = v, u, b, a
            if a == 1:
                torch.add(u, v, alpha=b, out=out)
            else:
                torch.mul(u, a, out=out)
                out.add_(v, alpha=b)
            if op.bias:
                out.add_(op.bias)
            values.append(out.clamp_(0, 255))
        return out.unsqueeze(1)
    return run


@torch.inference_mode()
def compare(args):
    torch.set_num_threads(1)
    gen = torch.Generator().manual_seed(args.seed)
    order = random.Random(args.seed)
    model = network(8, 16)
    with Decoder(model, side=args.side) as d:
        if args.side == 1024:
            verify_lanes(model, d)
            print("all lanes exact", flush=True)
        runs = {b: cpu_program(d.ops, args.side, b) for b in (1, 6)}
        configs = [(t, b) for t in (1, 2, 4, 8) for b in runs] + [(0, 0), (0, 6)]
        if args.strips:
            # Give the CPU enough locality for its intermediate buffers
            # to fit in cache. Use full rows without a layout conversion.
            configs = [(0, 0), (0, 6)]
            for rows in (32, 64, 128):
                runs[rows] = cpu_program(d.ops, args.side, 1, rows)
                configs.extend([(t, rows) for t in (1, 2, 4, 8)])
        results = {str(k): [] for k in configs}
        for block in range(args.rounds):
            torch.set_num_threads(1)
            batches = []
            for _ in range(args.samples + 2):
                x = torch.randint(256, (6, 2, args.side, args.side), generator=gen).float()
                batches.append((x, model(x)))
            order.shuffle(configs)
            for threads, chunk in configs:
                torch.set_num_threads(threads or 1)
                for i, (x, ref) in enumerate(batches):
                    if not chunk:
                        d.load(x)
                    start = time.perf_counter_ns()
                    if not chunk:
                        d.execute()
                    elif not threads:
                        out = d(x)
                    elif args.strips:
                        out = torch.empty((6, 1, args.side, args.side))
                        for j in range(6):
                            for y in range(0, args.side, chunk):
                                strip = x[j:j+1, :, y:y+chunk]
                                runs[chunk](strip, out[j:j+1,0,y:y+chunk])
                    elif chunk == 6:
                        out = runs[6](x)
                    else:
                        out = torch.cat([runs[1](img) for img in x.split(1)])
                    elapsed = time.perf_counter_ns() - start
                    if not chunk:
                        out = d.read()
                    exact(out, ref)
                    if i >= 2:
                        results[str((threads,chunk))].append(elapsed/6e6)
            print("completed block", block+1, flush=True)
        for key, values in results.items():
            ms = statistics.median(values)
            print(key, f"{ms:.4f} ms/image, {len(d.ops)*args.side**2/(ms*1e6):.3f} Gsamples/s")
        if args.json:
            with open(args.json, "x") as f:
                json.dump(dict(parameters=vars(args), ms_per_image=results), f)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--side", type=int, choices=[256, 512, 1024], default=256)
    parser.add_argument("--rounds", type=int, default=7)
    parser.add_argument("--samples", type=int, default=7)
    parser.add_argument("--strips", action="store_true")
    parser.add_argument("--json")
    args = parser.parse_args()
    if args.rounds < 1 or args.samples < 1:
        parser.error("rounds and samples must be positive")
    compare(args)
