"""Exact arithmetic, graph boundaries and six-lane decoder comparisons."""

import os
import unittest

import numpy as np
import torch
from torch import nn

from spatial import Builder, compile_spatial
from spatial_avc import Ref
from spatial_probe import ResidualCNN, inputs


def evaluate(terms, bias, divisor, x):
    """Evaluate emitted prediction arithmetic without invoking a video decoder."""
    builder = Builder(len(terms))
    result = builder.reduce(
        [(Ref(i), int(w)) for i, w in enumerate(terms)], bias, divisor
    )
    values = [*x, np.zeros_like(x[0])]
    for op in builder.ops[len(terms) + 1 :]:
        v = op.a * values[op.left.index] + op.b * values[op.right.index]
        values.append(np.clip((v + op.divisor // 2) // op.divisor + op.bias, 0, 255))
    return values[result.index]


class AccumulatorTests(unittest.TestCase):
    def test_cancellation(self):
        a, b = np.indices((256, 256), dtype=np.int64)
        # Early saturation of a+b would corrupt 32,640 results.
        x = np.stack([a, b, a])
        np.testing.assert_array_equal(evaluate([1, 1, -1], 0, 1, x), b)
        for divisor in (1, 2, 4, 8, 16, 32, 64, 128, 256):
            expected = np.clip((127 * a - 128 * b + a + 127) // divisor, 0, 255)
            np.testing.assert_array_equal(
                evaluate([127, -128, 1], 127, divisor, x), expected
            )

    def test_signed_sums(self):
        rng = np.random.default_rng(2041)
        for count in (1, 3, 27):
            x = rng.integers(256, size=(count, 64))
            for divisor in (1, 2, 4, 8, 16, 32, 64, 128, 256):
                for bias in (-32768, -1, 0, 127, 32767):
                    weights = rng.integers(-128, 128, size=count)
                    expected = np.clip((weights @ x + bias) // divisor, 0, 255)
                    np.testing.assert_array_equal(
                        evaluate(weights, bias, divisor, x), expected
                    )


class SpatialTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    @torch.inference_mode()
    def verify(self, model, x):
        model.eval()
        program = compile_spatial(model, x.shape)
        batches = [x, x.roll(3, 0)]
        data = b"".join(program.pack(batch) for batch in batches)
        expected = torch.stack([model(batch) for batch in batches])
        for hardware in [False, True] if os.getenv("VAAPI") == "1" else [False]:
            result = program.decode(data, batches=2, hardware=hardware)
            torch.testing.assert_close(result, expected, atol=0, rtol=0)
        return program

    def test_scaled_residual(self):
        net = ResidualCNN()
        x = inputs(13, 19)
        program = self.verify(net, x)
        self.assertGreater(program.pictures, 16)
        # The program is frozen and supports dynamic pixels.
        expected = net(x).detach()
        with torch.no_grad():
            net.rgb.weight.zero_()
        torch.testing.assert_close(program(x), expected, atol=0, rtol=0)

    def test_bias_halo(self):
        first = nn.Conv2d(3, 2, 1)
        second = nn.Conv2d(2, 2, 3, padding=1, groups=2, bias=False)
        with torch.no_grad():
            first.weight.zero_()
            first.bias.copy_(torch.tensor([7, 210]))
            second.weight.fill_(1)
        # The corners should sum only four valid 6s, not nine.
        m = nn.Sequential(first, nn.ReLU6(), second, nn.Hardtanh(0, 200))
        self.verify(m, inputs(11, 17))

    def test_signed_rgb(self):
        conv = nn.Conv2d(3, 3, 3, padding=1)
        with torch.no_grad():
            conv.weight.random_(-128, 128, generator=torch.Generator().manual_seed(311))
            conv.bias.copy_(torch.tensor([-32768, 0, 32767]))
        self.verify(nn.Sequential(conv, nn.Hardtanh(0, 255)), inputs(12, 14))

    def test_reject(self):
        x = inputs(8, 8)
        layer = nn.Conv2d(3, 1, 1, bias=False)
        with torch.no_grad():
            layer.weight.fill_(1)
        for model in (
            nn.Sequential(layer),
            nn.Sequential(layer, nn.ReLU()),
            nn.Sequential(nn.Conv2d(3, 1, 3, stride=2), nn.ReLU6()),
            nn.Sequential(nn.MaxPool2d(2, stride=1)),
        ):
            with self.assertRaises(ValueError):
                compile_spatial(model, x.shape)
        model = nn.Sequential(layer, nn.Hardtanh(0, 255))
        program = compile_spatial(model, x.shape)
        for bad in (x[:5], x.int(), x + 0.25, x - 1, x + 1):
            with self.assertRaises(ValueError):
                program.pack(bad)
        with torch.no_grad():
            layer.weight.fill_(0.25)
        with self.assertRaises(ValueError):
            compile_spatial(model, x.shape)


if __name__ == "__main__":
    unittest.main()
