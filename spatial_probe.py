"""Exercise the six-image FX backend on a deterministic integer residual CNN."""

import argparse
from statistics import median
from time import perf_counter

import torch
from torch import nn

from spatial import compile_spatial


class ResidualCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.rgb = nn.Conv2d(3, 4, 3, padding=1)
        self.depthwise = nn.Conv2d(4, 4, 3, padding=1, groups=4)
        self.head = nn.Conv2d(4, 2, 1)
        self.clip = nn.Hardtanh(0, 255)
        rng = torch.Generator().manual_seed(2027)
        with torch.no_grad():
            for layer in (self.rgb, self.depthwise, self.head):
                layer.weight.random_(-2, 3, generator=rng)
                layer.bias.random_(-64, 65, generator=rng)
            self.rgb.bias.add_(1024)
            self.depthwise.bias.add_(256)
            self.head.bias.add_(128)

    def forward(self, x):
        a = self.clip(self.rgb(x) // 16)
        b = torch.clamp((self.depthwise(a) + a) // 4, min=0, max=255)
        return self.head(b).clamp(0, 255)


def inputs(height, width):
    gen = torch.Generator().manual_seed(1029)
    x = torch.randint(256, (6, 3, height, width), generator=gen).float()
    x[0].zero_()
    x[1].fill_(255)
    x[2] = ((torch.arange(width) + torch.arange(height)[:, None]) % 2) * 255
    x[3].zero_()
    x[3, 0, 0, 0] = 255
    x[3, 1, -1, -1] = 127
    return x


@torch.inference_mode()
def benchmark(x, hardware, optimize=True):
    net = ResidualCNN().eval()
    start = perf_counter()
    p = compile_spatial(net, x.shape, optimize=optimize)
    print(
        tuple(x.shape),
        "compile ms",
        round(1000 * (perf_counter() - start), 2),
        "predictions",
        p.operations,
        "pictures",
        p.pictures,
        "instruction bytes",
        len(p.instructions),
        flush=True,
    )
    expected = net(x)
    if len(torch.unique(expected.flatten(1), dim=0)) != 6:
        raise ValueError("Example outputs must distinguish all six photos")
    modes = {"PyTorch": net, "FFmpeg": p}
    if hardware:
        modes["VA-API"] = lambda batch: p(batch, hardware=True)
    times = {name: [] for name in modes}
    for i in range(-1, 6):
        batch = x.roll(i, 0)
        order = list(modes.items())
        if i % 2:
            order.reverse()
        for name, fn in order:
            start = perf_counter()
            result = fn(batch)
            ms = 1000 * (perf_counter() - start)
            torch.testing.assert_close(result, expected.roll(i, 0), atol=0, rtol=0)
            if i >= 0:
                times[name].append(ms)
    for name, ms in times.items():
        print(
            name,
            "exact, median ms/batch",
            round(median(ms), 3),
            "measurements",
            [round(v, 3) for v in ms],
            flush=True,
        )

    # Amortize FFmpeg launch. Reuse only the encoded inputs and instructions.
    payload = b"".join(p.pack(x.roll(i, 0)) for i in range(6)) * 2
    target = torch.stack([expected.roll(i, 0) for i in range(12)])
    for hw in [False, True] if hardware else [False]:
        timings = []
        for _ in range(3):
            start = perf_counter()
            actual = p.decode(payload, hardware=hw, batches=12)
            timings.append((perf_counter() - start) * 1000 / 12)
            torch.testing.assert_close(actual, target, rtol=0, atol=0)
        print(
            "VA-API" if hw else "FFmpeg",
            "prepacked replay median ms/batch",
            round(median(timings), 3),
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vaapi", action="store_true")
    parser.add_argument(
        "--baseline", action="store_true", help="Disable range optimization"
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    for h, w in ((28, 56), (112, 224)):
        benchmark(inputs(h, w), args.vaapi, optimize=not args.baseline)
