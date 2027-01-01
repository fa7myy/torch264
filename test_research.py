"""End-to-end tests with real FFmpeg byte readback, without downloaded models."""

import json
import os
import unittest

import torch
from torch import nn

from spatial import compile_spatial
from torch264 import check_model, compile_h264, compile_hybrid

HARDWARE = os.getenv("VAAPI") == "1"
MODES = (False, True) if HARDWARE else (False,)


class Residual(nn.Module):
    def __init__(self):
        super().__init__()
        self.path = nn.Sequential(
            nn.Conv2d(2, 4, 3, padding=1),
            nn.BatchNorm2d(4),
            nn.ReLU(),
            nn.Conv2d(4, 2, 1),
        )
        self.relu = nn.ReLU6()

    def forward(self, x):
        return self.relu(torch.add(x, self.path(x)))


class Mixed(nn.Module):
    def __init__(self):
        super().__init__()
        self.path = nn.Sequential(
            nn.Conv2d(2, 2, 3, padding=1, groups=2),
            nn.BatchNorm2d(2),
            nn.ReLU6(inplace=True),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Linear(2, 3)

    def forward(self, x):
        return self.head(self.pool(x + self.path(x)).flatten(1))


class ResearchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        torch.manual_seed(101)
        self.x = torch.rand(12, 2, 13, 15)

    def test_parity_planes(self):
        for h, w in ((13, 15), (12, 16), (12, 15), (1, 1)):
            x = torch.randint(256, (6, 2, h, w)).float()
            x[:2].zero_()
            x[0, :, -1, -1] = 255
            x[1, :, 0, 0] = 255
            for k in (1, 3):
                conv = nn.Conv2d(2, 4, k, 2, k // 2, groups=2)
                with torch.no_grad():
                    conv.weight.random_(-3, 4)
                    conv.bias.random_(0, 100)
                model = nn.Sequential(conv, nn.Hardtanh(0, 255))
                program = compile_spatial(model, x.shape)
                expected = model(x)
                self.assertEqual(program.output_shape, tuple(expected.shape))
                for hw in MODES:
                    torch.testing.assert_close(
                        program(x, hardware=hw), expected, rtol=0, atol=0
                    )

    def test_pool_extrema_and_boundaries(self):
        x = torch.randint(256, self.x[:6].shape).float()
        x[0].fill_(255)
        x[1].zero_()
        x[1, :, 1::2, ::2] = 255
        x[2].zero_()
        x[2, :, -1, :] = 255
        x[2, :, :, -1] = 255
        m = nn.Sequential(nn.MaxPool2d(2))
        program = compile_spatial(m, x.shape)
        for hw in MODES:
            torch.testing.assert_close(program(x, hardware=hw), m(x), rtol=0, atol=0)
        for layer in (
            nn.MaxPool2d(3),
            nn.MaxPool2d(2, ceil_mode=True),
            nn.MaxPool2d(2, return_indices=True),
        ):
            self.assertFalse(
                check_model(nn.Sequential(layer), x, integer=True)["compatible"]
            )

    def test_mixed_resolutions_tail_batch(self):
        model = nn.Sequential(
            nn.Conv2d(2, 4, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(4, 2, 3, 2, 1, groups=2),
            nn.ReLU6(),
        ).eval()
        x = self.x[:7]
        compiled = compile_h264(model, self.x)
        self.assertEqual(
            [s["sampling"] for s in compiled.report()["stages"]],
            ["identity", "pool", "phases"],
        )
        expected = compiled(x, reference=True)
        self.assertEqual(expected.shape, model(x).shape)
        for hw in MODES:
            actual = compiled(x, hardware=hw, verify=True)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        with self.assertRaises(ValueError):
            compiled(x[:, :, :-1])

    def test_calibrated_skip_and_frozen_snapshot(self):
        model = Residual().eval()
        before = torch.get_rng_state()
        config = dict(weight_max=63, input_max=63)
        plan = compile_h264(model, self.x, **config)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        with torch.no_grad():
            out = model(self.x)
            model.path[0].weight.zero_()
        expected = plan(self.x, reference=True)
        self.assertLess((out - expected).abs().mean().item(), 0.04)
        for hw in MODES:
            actual = plan(self.x[:6], verify=True, hardware=hw)
            torch.testing.assert_close(actual, expected[:6], rtol=0, atol=0)

    def test_checker(self):
        model = nn.Sequential(nn.Conv2d(2, 1, 3, padding=1, stride=2), nn.ReLU()).eval()
        report = check_model(model, self.x)
        self.assertTrue(report["compatible"], report)
        self.assertEqual(report["output"], [6, 1, 7, 8])
        self.assertGreater(report["instruction_bytes"], 0)
        json.dumps(report)
        for m in (
            model.train(),
            nn.Sequential(nn.Sigmoid()).eval(),
            nn.Sequential(nn.Conv2d(2, 1, 5)).eval(),
        ):
            failure = check_model(m, self.x)
            self.assertFalse(failure["compatible"])
            self.assertTrue(failure["error"])
        self.assertFalse(
            check_model(nn.Sequential(nn.Identity()), self.x[:6], integer=True)[
                "compatible"
            ]
        )

    def test_preflight_and_single_conv(self):
        conv = nn.Conv2d(2, 1, 1).eval()
        self.assertTrue(check_model(conv, self.x)["compatible"])
        report = check_model(conv, torch.ones(1, 2, 300, 16))
        self.assertFalse(report["compatible"])
        self.assertIn("Block 0: H.264 canvas", report["error"])
        report = check_model(conv, torch.ones(1, 3, 9, 9))
        self.assertIn("expected 2 channels", report["error"])

    def test_hybrid_partition(self):
        model = Mixed().eval()
        plan = compile_hybrid(model, self.x)
        self.assertEqual(len(plan.regions), 1)
        row = plan.report()["nodes"][0]
        self.assertEqual(row["fused"], ["path.0", "path.1", "path.2"])
        self.assertEqual(row["backend"], "h264")
        json.dumps(plan.report())
        x = self.x[:7]
        ref = plan(x, reference=True)
        self.assertLess((model(x) - ref).abs().max().item(), 0.04)
        with torch.no_grad():
            model.head.weight.zero_()
        for hw in MODES:
            torch.testing.assert_close(
                plan(x, hardware=hw, verify=True), ref, atol=0, rtol=0
            )
        with self.assertRaisesRegex(ValueError, "requested targets"):
            compile_hybrid(model, self.x, targets=["missing"])
        with self.assertRaisesRegex(ValueError, "No H.264"):
            compile_hybrid(model, self.x, max_weights=0)

    def test_branch_consumer_prevents_fusion(self):
        class Branch(nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = nn.Conv2d(2, 2, 1)
                self.relu = nn.ReLU()

            def forward(self, x):
                y = self.conv(x)
                return y, self.relu(y)

        model = Branch().eval()
        plan = compile_hybrid(model, self.x, targets="conv")
        self.assertEqual(plan.report()["nodes"][0]["fused"], ["conv"])
        raw, positive = plan(self.x[:1], verify=True)
        torch.testing.assert_close(positive, raw.relu())
