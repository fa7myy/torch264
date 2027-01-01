"""Measure quantization-aware fine-tuning on the official Optical Digits split."""

import argparse
import json
from pathlib import Path

import torch

import digits
from demo import prepare
from torch264 import Compiled, DecoderTraining
from validate import execute, scores


def experiment(cache, epochs, vaapi):
    torch.manual_seed(71)
    archive, checkpoint = prepare(cache)
    torch.manual_seed(264)
    net = digits.network().eval()
    net.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    x, y = digits.dataset(archive, "tra")
    test, labels = digits.dataset(archive, "tes")
    idx = torch.randperm(len(x), generator=torch.Generator().manual_seed(625))[:192]
    trainer = DecoderTraining(
        net, x[idx], input_max=16, activation_max=16, weight_max=63
    )
    opt = torch.optim.Adam(trainer.parameters(), lr=0.08)
    for epoch in range(epochs):
        for batch in torch.randperm(len(x)).split(128):
            opt.zero_grad(set_to_none=True)
            loss = torch.nn.functional.cross_entropy(
                trainer(x[batch]).mean((2, 3)), y[batch]
            )
            loss.backward()
            opt.step()
    q = trainer.freeze()
    p = Compiled(q, q.compile((6, *x.shape[1:])))
    with torch.no_grad():
        before = trainer.template
        actual = 0
        for i in range(0, len(test), 72):
            group = test[i : i + 72]
            codes = q.encode(group)
            padded = torch.cat([codes, codes[: (-len(codes)) % 6]])
            maps = execute(p.program, padded, vaapi)[: len(group)]
            torch.testing.assert_close(q.decode(maps), trainer(group), rtol=0, atol=0)
            actual += int((scores(maps) == labels[i : i + 72]).sum())
        return dict(
            samples=len(labels),
            epochs=epochs,
            baseline_correct=int(
                (scores(before.model(before.encode(test))) == labels).sum()
            ),
            trained_correct=actual,
            vaapi=vaapi,
            program=p.report(),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("measurements/demo"))
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--vaapi", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(experiment(args.cache, args.epochs, args.vaapi), indent=2))
