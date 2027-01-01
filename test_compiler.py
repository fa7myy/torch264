"""Numerical and rejection tests. Set VAAPI=1 to also require Intel hardware."""
import os
import unittest

import numpy as np
import torch
from torch import nn

from compiler import DEPTH, compile_model
from probe import network, decode


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.pairs = torch.stack(torch.meshgrid(torch.arange(256), torch.arange(256),
                                               indexing='ij')).unsqueeze(0).float()

    def verify(self, model, x, target):
        program = compile_model(model, target)
        data = program.pack(x)
        layers = [x]
        with torch.inference_mode():
            for i in range(0, len(model), 2):
                layers.append(model[i:i+2](layers[-1]))
        expected = torch.cat(layers, dim=1)[0].numpy()
        for hw in [False, True] if os.getenv('VAAPI') == '1' else [False]:
            out = decode(program, data, hw)
            np.testing.assert_array_equal(out, expected)
            torch.testing.assert_close(program(x,hardware=hw),model(x),atol=0,rtol=0)
        return out[-1]

    def test_per_step_clipping(self):
        # Desired unsaturated expression (x+y)-x = y. The lowered graph
        # deliberately clips the partial sum. Count differences from y.
        for target, depth in DEPTH.items():
            model = network(depth)
            with torch.no_grad():
                model[0].weight.copy_(torch.tensor([[1, 1], [1, 0]]).reshape(2, 2, 1, 1))
                model[2].weight.copy_(torch.tensor([[1, -1]]).reshape(1, 2, 1, 1))
                model[0].bias.zero_()
                model[2].bias.zero_()
            out = self.verify(model, self.pairs, target)
            self.assertEqual(np.count_nonzero(out != self.pairs[0,1].numpy()),
                             32640 if depth == 8 else 0)

    def test_longer_chain(self):
        for target, depth in DEPTH.items():
            torch.manual_seed(701)
            layers = []
            for n in [2, 2, 2, 2, 1]:
                conv = nn.Conv2d(2, n, 1)
                with torch.no_grad():
                    conv.weight.random_(-3, 4)
                    conv.bias.random_(-31, 32).mul_(4)
                layers.extend([conv, nn.Hardtanh(0, 2**depth-1)])
            self.verify(nn.Sequential(*layers), self.pairs, target)

    def test_reject(self):
        for target, depth in DEPTH.items():
            model = network(depth)
            for wrong in [model[:-1], nn.Sequential(nn.Conv2d(2, 1, 3), model[1]),
                          nn.Sequential(model[0], nn.ReLU(), model[2], model[3])]:
                with self.assertRaises(ValueError):
                    compile_model(wrong, target)
            with torch.no_grad():
                model[0].weight.fill_(0.25)
            with self.assertRaises(ValueError):
                compile_model(model, target)
            program = compile_model(network(depth), target)
            for x in [self.pairs + 0.5, self.pairs - 1, self.pairs + 1024, self.pairs[:,0]]:
                with self.assertRaises(ValueError):
                    program.pack(x)


if __name__ == '__main__':
    unittest.main()
