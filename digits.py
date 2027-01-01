"""Train a small depthwise-separable classifier on UCI Optical Digits."""

import argparse
import hashlib
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
from torch import nn

SHA256 = "0d7b054fea010270e9b3f06411c654c5e59547732ad626381980baffe0a23fb0"


def dataset(path, split):
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA256:
        raise ValueError("Unexpected UCI Optical Digits archive")
    with ZipFile(path) as f, f.open("optdigits." + split) as data:
        rows = torch.from_numpy(np.loadtxt(data, delimiter=",", dtype=np.int64))
    return rows[:, :64].reshape(-1, 1, 8, 8).float() / 16, rows[:, 64]


def network():
    layers = []

    def block(cin, cout, k=3, groups=1):
        layers.extend(
            [
                nn.Conv2d(cin, cout, k, padding=k // 2, groups=groups, bias=False),
                nn.BatchNorm2d(cout),
                nn.ReLU(),
            ]
        )

    block(1, 8)
    for cin, cout in [(8, 8), (8, 12), (12, 12)]:
        block(cin, cin, groups=cin)
        block(cin, cout, 1)
    layers.append(nn.Conv2d(12, 10, 1))
    return nn.Sequential(*layers)


def train(path, weights, epochs):
    if weights.exists():
        raise FileExistsError(weights)
    torch.manual_seed(71)
    x, y = dataset(path, "tra")
    model = network()
    opt = torch.optim.AdamW(model.parameters(), lr=0.012, weight_decay=0.005)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    for epoch in range(epochs):
        correct = 0
        for idx in torch.randperm(len(y)).split(128):
            logits = model(x[idx]).mean((2, 3))
            loss = nn.functional.cross_entropy(logits, y[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            correct += (logits.detach().argmax(1) == y[idx]).sum().item()
        schedule.step()
        if epoch % 10 == 9:
            print(
                "epoch",
                epoch + 1,
                "train accuracy",
                round(correct / len(y), 4),
                flush=True,
            )
    with weights.open("xb") as f:
        torch.save(model.state_dict(), f)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--epochs", type=int, default=80)
    args = p.parse_args()
    torch.set_num_threads(1)
    train(args.archive, args.checkpoint, args.epochs)
