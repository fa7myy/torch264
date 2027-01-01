"""Check optional interchange and training paths against independent results."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from torch264 import DecoderTraining, compile_h264, load_onnx


class Frontends(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    @unittest.skipUnless(find_spec("onnx"), "requires optional onnx")
    def test_cli_invalid_onnx(self):
        from torch264.__main__ import main

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.onnx"
            samples = Path(tmp) / "sample.npy"
            np.save(samples, np.ones((1, 1, 4, 4), dtype=np.float32))
            for data in (b"invalid", b""):
                path.write_bytes(data)
                output = io.StringIO()
                with (
                    patch("sys.argv", ["torch264", str(path), str(samples)]),
                    redirect_stdout(output),
                ):
                    self.assertEqual(main(), 1)
                report = json.loads(output.getvalue())
                self.assertFalse(report["compatible"])
                self.assertIn("Invalid ONNX", report["error"])

    def test_train_freeze_decode(self):
        torch.manual_seed(122)
        m = nn.Sequential(
            nn.Conv2d(1, 3, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(3, 1, 1),
        ).eval()
        x = torch.rand(6, 1, 10, 11)
        fit = DecoderTraining(m, x)
        opt = torch.optim.Adam(fit.parameters(), lr=0.6)
        before = fit(x).detach()
        loss = (fit(x) - 0.2).square().mean()
        loss.backward()
        self.assertTrue(
            all(
                p.grad is not None and torch.isfinite(p.grad).all()
                for p in fit.parameters()
            )
        )
        opt.step()
        self.assertFalse(torch.equal(fit(x), before))
        q = fit.freeze()
        actual = q.compile(x.shape)(q.encode(x))
        torch.testing.assert_close(q.decode(actual), fit(x), rtol=0, atol=0)

    @unittest.skipUnless(find_spec("onnx"), "requires optional onnx")
    def test_onnx(self):
        import onnx
        from onnx import TensorProto as T
        from onnx import helper as h
        from onnx.reference import ReferenceEvaluator

        x = h.make_tensor_value_info("x", T.FLOAT, [6, 1, 8, 8])
        y = h.make_tensor_value_info("y", T.FLOAT, [6, 2, 4, 4])
        w = h.make_tensor("w", T.FLOAT, [2, 1, 1, 1], [2, -1])
        nodes = [
            h.make_node("Conv", ["x", "w"], ["a"]),
            h.make_node("Relu", ["a"], ["b"]),
            h.make_node("MaxPool", ["b"], ["y"], kernel_shape=[2, 2], strides=[2, 2]),
        ]
        model = h.make_model(
            h.make_graph(nodes, "test", [x], [y], [w]),
            opset_imports=[h.make_opsetid("", 17)],
        )
        value = torch.rand(6, 1, 8, 8)
        expected = ReferenceEvaluator(model).run(None, {"x": value.numpy()})[0]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.onnx"
            onnx.save(model, path)
            net = load_onnx(path)
            torch.testing.assert_close(net(value), torch.tensor(expected))
            plan = compile_h264(net, value)
            torch.testing.assert_close(
                plan(value, verify=True), plan(value, reference=True)
            )
            model.graph.node[1].op_type = "Sigmoid"
            onnx.save(model, path)
            with self.assertRaisesRegex(ValueError, "Sigmoid"):
                load_onnx(path)
