"""Evaluate the trained Optical Digits stack, including every decoded class map."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import torch
import digits
from quantize import quantize


def scores(maps):
    return maps.mean((2, 3)).argmax(1)


def build(archive, checkpoint):
    model = digits.network().eval()
    model.load_state_dict(torch.load(checkpoint, weights_only=True, map_location="cpu"))
    training, _ = digits.dataset(archive, "tra")
    idx = torch.randperm(len(training), generator=torch.Generator().manual_seed(625))[
        :192
    ]
    q = quantize(model, training[idx], input_max=16, activation_max=16, weight_max=63)
    return model, q


def execute(program, batch, hardware):
    chunks = batch.split(6)
    data = b"".join(program.pack(x) for x in chunks)
    return program.decode(data, hardware=hardware, batches=len(chunks)).flatten(0, 1)


@torch.inference_mode()
def validate(args):
    net, q = build(args.archive, args.checkpoint)
    x, y = digits.dataset(args.archive, "tes")
    n = len(y)
    padded = torch.cat([x, x[: (-n) % 6]])
    codes = q.encode(padded)
    maps = q.model(codes)
    floats = scores(net(x))
    integers = scores(maps[:n])
    report = dict(
        samples=n,
        parameters=sum(p.numel() for p in net.parameters()),
        layers=q.layers,
        float_correct=int((floats == y).sum()),
        quantized_correct=int((integers == y).sum()),
        changed=int((floats != integers).sum()),
    )
    print(report, flush=True)

    def compare(name, program, hardware):
        correct = 0
        start = perf_counter()
        for i in range(0, n, 72):
            batch = codes[i : i + 72]
            outputs = execute(program, batch, hardware)
            torch.testing.assert_close(outputs, maps[i : i + 72], rtol=0, atol=0)
            actual = y[i : i + 72]
            correct += int((scores(outputs[: len(actual)]) == actual).sum())
            if i % 360 == 0:
                print(name, i + len(actual), "/", n, flush=True)
        report[name] = dict(
            correct=correct,
            checked_values=maps[:n].numel(),
            seconds=perf_counter() - start,
        )
        print(name, report[name], flush=True)

    p = q.compile(codes[:6].shape)
    compare("software", p, False)
    if args.vaapi:
        compare("vaapi", p, True)
    if args.json:
        with args.json.open("x") as out:
            json.dump(report, out, indent=2)


def parser():
    cli = argparse.ArgumentParser()
    cli.add_argument("archive", type=Path)
    cli.add_argument("checkpoint", type=Path)
    cli.add_argument("--vaapi", action="store_true")
    cli.add_argument("--json", type=Path)
    return cli


if __name__ == "__main__":
    torch.set_num_threads(1)
    validate(parser().parse_args())
