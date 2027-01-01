"""Fine-tune a calibrated sequential model on its decoder byte arithmetic."""

from copy import deepcopy
from dataclasses import replace

import torch
from torch import nn

from .quantize import Requantize, quantize


def ste(x, rounded):
    # Forward uses the exact integer value, backward uses the identity.
    return rounded.detach() + (x - x.detach())


class DecoderTraining(nn.Module):
    """Train in code units with fixed scales, divisors and activation ceilings."""

    def __init__(self, model, calibration, **options):
        super().__init__()
        if type(model) is not nn.Sequential:
            raise ValueError("Decoder training requires a sequential model")
        self.template = quantize(model, calibration, **options)
        self.layers = deepcopy(self.template.model).requires_grad_()
        self.weight_max = options.get("weight_max", 31)

    def forward(self, x):
        codes = self.template.encode(x)
        for layer in self.layers:
            if type(layer) is nn.Conv2d:
                w = layer.weight.clamp(-self.weight_max, self.weight_max)
                b = layer.bias.clamp(-32768, 32767)
                codes = nn.functional.conv2d(
                    codes,
                    ste(w, w.round()),
                    ste(b, b.round()),
                    layer.stride,
                    layer.padding,
                    groups=layer.groups,
                )
            elif type(layer) is Requantize:
                scaled = codes / layer.divisor
                codes = ste(scaled, scaled.floor()).clamp(0, layer.cap)
            else:
                codes = layer(codes)
        return self.template.decode(codes)

    @torch.no_grad()
    def freeze(self):
        frozen = deepcopy(self.layers).eval().requires_grad_(False)
        layers = []
        for layer in frozen:
            if type(layer) is nn.Conv2d:
                layer.weight.clamp_(-self.weight_max, self.weight_max).round_()
                layer.bias.clamp_(-32768, 32767).round_()
                layers.append(dict(nonzero=int(layer.weight.count_nonzero())))
            elif type(layer) is Requantize:
                layers[-1].update(divisor=layer.divisor, cap=layer.cap)
        return replace(self.template, model=frozen, layers=layers)
