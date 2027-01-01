"""Regression tests for range proofs, calibration, conversion and metering."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch
from torch import nn

from measure_digits import Energy
from quantize import quantize
from spatial import compile_spatial


class RangeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def compare(self, model, x, maximum):
        expected = model(x)
        for optimized in (False, True):
            p = compile_spatial(model, x.shape, input_max=maximum, optimize=optimized)
            torch.testing.assert_close(p(x), expected, rtol=0, atol=0)
        return p

    def test_input_contract_and_relu(self):
        layer = nn.Conv2d(1, 1, 1, bias=False)
        with torch.no_grad():
            layer.weight.fill_(15)
        net = nn.Sequential(layer, nn.ReLU())
        x = torch.randint(17, (6, 1, 11, 9)).float()
        p = self.compare(net, x, 16)
        with self.assertRaisesRegex(ValueError, "ReLU"):
            compile_spatial(net, x.shape)
        with self.assertRaisesRegex(ValueError, "integral samples"):
            p.pack(torch.full_like(x, 17))

    def test_zero_padding_affects_bounds(self):
        a = nn.Conv2d(1, 1, 1)
        b = nn.Conv2d(1, 1, 3, padding=1)
        with torch.no_grad():
            a.weight.zero_()
            a.bias.fill_(7)
            b.weight.fill_(-1)
            b.bias.fill_(50)
        x = torch.zeros(6, 1, 7, 11)
        model = nn.Sequential(a, nn.Hardtanh(0, 16), b, nn.Hardtanh(0, 255))
        self.compare(model, x, 255)
        self.assertEqual(model(x)[0, 0, 0, 0].item(), 22)

    def test_signed_digit_boundaries(self):
        conv = nn.Conv2d(4, 4, 3, padding=1, groups=2)
        gen = torch.Generator().manual_seed(1401)
        with torch.no_grad():
            conv.weight.random_(-128, 128, generator=gen)
            conv.bias.copy_(torch.tensor([0, 127, -400, 654]))
        net = nn.Sequential(conv, nn.Hardtanh(0, 255))
        for m in (1, 16, 17):
            x = torch.randint(m + 1, (6, 4, 7, 9), generator=gen).float()
            x[:2].fill_(m)
            x[2].zero_()
            self.compare(net, x, m)


class QuantizerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_calibrated_depthwise(self):
        torch.manual_seed(122)
        net = nn.Sequential(
            nn.Sequential(
                nn.Conv2d(2, 4, 3, padding=1, groups=2, bias=False),
                nn.BatchNorm2d(4),
                nn.ReLU6(),
            ),
            nn.Conv2d(4, 3, 1),
        )
        x = torch.rand(18, 2, 11, 13)
        net(x)
        net.eval()
        original = net(x).detach()
        q = quantize(net, x[:12], input_max=16, activation_max=16, weight_max=63)
        self.assertEqual(q.zero_point, 128)
        self.assertEqual(len(q.layers), 2)
        torch.testing.assert_close(net(x), original, rtol=0, atol=0)
        a = q.encode(x[12:])
        expected = q.model(a)
        self.assertLess((q.decode(expected) - original[12:]).abs().mean().item(), 0.07)
        baseline = q.compile(a.shape, optimize=False)
        p = q.compile(a.shape)
        self.assertLess(p.operations, baseline.operations)
        for program in [baseline, p]:
            for hw in [False, True] if os.getenv("VAAPI") == "1" else [False]:
                torch.testing.assert_close(
                    program(a, hardware=hw), expected, rtol=0, atol=0
                )

    def test_bad_calibration_or_graph(self):
        net = nn.Sequential(nn.Conv2d(1, 2, 1), nn.ReLU())
        x = torch.ones(6, 1, 8, 8)
        with self.assertRaisesRegex(ValueError, "eval"):
            quantize(net, x)
        net.eval()
        for bad in (-x, x * float("nan"), x * 0, x.int(), x[:0]):
            with self.assertRaises(ValueError):
                quantize(net, bad)
        with self.assertRaises(ValueError):
            quantize(nn.Sequential(nn.MaxPool2d(2)).eval(), x)


class MeterTests(unittest.TestCase):
    def test_units_and_wrap(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path / "max_energy_range_uj").write_text("10000000")
            meter = Energy("package", path)
            self.assertAlmostEqual(meter.joules(9500000, 2000000), 2.5)
            meter = Energy("battery", path)
            self.assertAlmostEqual(meter.joules(10000, 9000), 3.6)
            (path / "status").write_text("Full")
            with self.assertRaises(RuntimeError):
                meter.read()


if __name__ == "__main__":
    unittest.main()
