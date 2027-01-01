"""Independent optimizer checks plus optional Intel VA-API integration tests."""
import os
import unittest

import numpy as np
import torch

from compiler import Op, compile_model
from direct import Decoder
from fold import fold, optimize, table
from probe import network
from throughput import verify_lanes


class FoldTests(unittest.TestCase):
    def test_exhaustive(self):
        original = compile_model(network(8, 16), "avc").ops
        reduced = fold(original)
        self.assertEqual((len(original), len(reduced)), (31, 17))
        np.testing.assert_array_equal(table(original)[-1], table(reduced)[-1])

        fused = optimize(original)
        self.assertEqual(len(fused), 11)
        np.testing.assert_array_equal(table(original)[-1], table(fused)[-1])
        for i, op in enumerate(fused, 2):
            self.assertGreaterEqual(min(op.refs), i-3)
            self.assertLess(max(op.refs), i)

    def test_random_chains(self):
        rng = np.random.default_rng(77)
        for _ in range(10):
            ops = []
            for i in range(2, 12):
                w = tuple(int(v) for v in rng.integers(-2, 3, 2))
                ops.append(Op((i-2, i-1), w, int(rng.integers(-128, 128))))
            np.testing.assert_array_equal(table(ops)[-1], table(optimize(ops))[-1])

    def test_clipping_changes_result(self):
        # clip(clip(x+4)-y) cannot generally become clip(x+4-y).
        ops = (Op((0, 1), (1, 0), 4), Op((2, 1), (1, -1), 0))
        self.assertEqual(fold(ops), ops)

    def test_no_unrepresentable_offset(self):
        ops = (Op((0, 1), (1, 0), 100), Op((2, 1), (1, 1), 100))
        self.assertEqual(fold(ops), ops)


@unittest.skipUnless(os.getenv("VAAPI") == "1", "requires VA-API and fast.so")
class DirectTests(unittest.TestCase):
    @torch.inference_mode()
    def test_mixed_inputs_and_lifetime(self):
        model = network(8, 2)
        x = torch.randint(256, (6, 2, 256, 256)).float()
        with Decoder(model) as d:
            with self.assertRaises(RuntimeError):
                d.execute()
            with self.assertRaises(ValueError):
                d.load(x[:5])
            with self.assertRaises(ValueError):
                d.load(x.transpose(2, 3))
            for lane in range(6):
                x[lane].random_(0, 256)
                torch.testing.assert_close(d(x), model(x), atol=0, rtol=0)
            with self.assertRaises(ValueError):
                d.load(x - 256)
            with self.assertRaises(RuntimeError):
                d.read()
        with self.assertRaises(RuntimeError):
            d.load(x)

    @torch.inference_mode()
    def test_six_positions(self):
        model = network(8, 16)
        with Decoder(model) as d:
            verify_lanes(model, d)
