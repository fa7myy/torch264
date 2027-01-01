"""Calibrated post-training conversion of float convolutional stacks."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn.utils.fusion import fuse_conv_bn_eval


class Requantize(nn.Module):
    def __init__(self, divisor, cap):
        super().__init__()
        self.divisor = divisor
        self.cap = cap

    def forward(self, x):
        return (x // self.divisor).clamp(0, self.cap)


@dataclass
class Quantized:
    model: nn.Sequential
    input_scale: float
    input_max: int
    output_scale: torch.Tensor
    zero_point: int
    layers: list

    def encode(self, x):
        if x.dtype != torch.float32 or x.device.type != "cpu" or x.ndim != 4:
            raise ValueError("Expected float32 CPU NCHW input")
        if not torch.isfinite(x).all() or (x < 0).any():
            raise ValueError("Expected finite nonnegative inputs")
        return (x / self.input_scale).round().clamp(0, self.input_max)

    def decode(self, y):
        return (y - self.zero_point) * self.output_scale

    def compile(self, shape, *, optimize=True):
        from spatial import compile_spatial

        return compile_spatial(
            self.model, shape, input_max=self.input_max, optimize=optimize
        )


def blocks(model):
    """Only flatten plain Sequential containers, preserving shared calls."""
    if type(model) is not nn.Sequential:
        raise ValueError("Expected an nn.Sequential convolutional stack")

    def flatten(m):
        for layer in m:
            if type(layer) is nn.Sequential:
                yield from flatten(layer)
            else:
                yield layer

    layers = list(flatten(model))
    i = 0
    if not layers:
        raise ValueError("Empty model")
    while i < len(layers):
        conv = layers[i]
        i += 1
        if (
            type(conv) is not nn.Conv2d
            or conv.weight.dtype != torch.float32
            or conv.weight.device.type != "cpu"
        ):
            raise ValueError("Expected float32 CPU Conv2d")
        if (
            conv.kernel_size not in ((1, 1), (3, 3))
            or conv.stride != (1, 1)
            or conv.dilation != (1, 1)
            or conv.padding_mode != "zeros"
            or conv.padding != (conv.kernel_size[0] // 2,) * 2
        ):
            raise ValueError("Expected shape-preserving 1x1 or 3x3 Conv2d")
        if i < len(layers) and type(layers[i]) is nn.BatchNorm2d:
            if not layers[i].track_running_stats:
                raise ValueError("Batch normalization needs frozen running statistics")
            conv = fuse_conv_bn_eval(conv, layers[i])
            i += 1
        relu = i < len(layers) and type(layers[i]) in (nn.ReLU, nn.ReLU6)
        if relu:
            activation = layers[i]
            i += 1
        elif i < len(layers):
            raise ValueError("Each hidden layer needs a ReLU or ReLU6")
        yield conv, activation if relu else None, i == len(layers)


@torch.no_grad()
def quantize(model, calibration, *, activation_max=31, weight_max=31, input_max=255):
    """Fit scales on a representative NCHW training subset without changing model."""
    if any(m.training for m in model.modules()):
        raise ValueError("Use eval() before quantization")
    if (
        calibration.ndim != 4
        or not calibration.numel()
        or calibration.dtype != torch.float32
        or calibration.device.type != "cpu"
        or not torch.isfinite(calibration).all()
        or calibration.min() < 0
        or calibration.max() <= 0
    ):
        raise ValueError(
            "Expected nonnegative nonzero finite float32 NCHW calibration data on CPU"
        )
    for value, limit in ((activation_max, 255), (input_max, 255), (weight_max, 127)):
        if type(value) is not int or not 1 <= value <= limit:
            raise ValueError("Invalid quantization limits")
    inscale = calibration.max().item() / input_max
    scale = torch.full((calibration.shape[1],), inscale)
    x = calibration
    codes = (x / inscale).round().clamp(0, input_max)
    modules = []
    report = []
    for conv, activation, last in blocks(model):
        if conv.in_channels != x.shape[1]:
            raise ValueError("Calibration input does not match model channels")
        x = conv(x)
        if activation is not None:
            x = activation(x)
        if not torch.isfinite(x).all():
            raise ValueError("Nonfinite calibration activations")
        signed = activation is None
        zero = 128 if signed else 0
        cap = 255 if last else activation_max
        peak = x.abs().amax((0, 2, 3))
        # A common final scale makes integer class scores comparable.
        if last:
            peak = peak.max().expand_as(peak)
        peak = torch.where(peak > 1e-8, peak, peak.max().clamp_min(1e-6))
        prev = torch.as_tensor(scale).reshape(conv.groups, -1)
        per_filter = prev.repeat_interleave(conv.out_channels // conv.groups, 0)
        weight = conv.weight * per_filter[:, :, None, None]
        bias = conv.bias if conv.bias is not None else torch.zeros_like(peak)
        best = None
        for fraction in (1.0, 0.85, 0.7):
            outscale = peak * fraction / (127 if signed else cap)
            for d in (1, 2, 4, 8, 16, 32, 64, 128, 256):
                qw = (
                    (weight * d / outscale[:, None, None, None])
                    .round()
                    .clamp(-weight_max, weight_max)
                )
                qb = (bias * d / outscale).round() + d * zero + d // 2
                if qb.min() < -32768 or qb.max() > 32767:
                    continue
                raw = nn.functional.conv2d(
                    codes, qw, qb, padding=conv.padding, groups=conv.groups
                )
                q = (raw // d).clamp(0, cap)
                err = (
                    (((q - zero) * outscale[None, :, None, None] - x) ** 2)
                    .mean()
                    .item()
                )
                if best is None or err < best[0]:
                    best = (err, d, qw, qb, q, outscale)
        if best is None:
            raise ValueError("Layer cannot fit signed 16-bit bias")
        err, d, qw, qb, codes, scale = best
        layer = nn.Conv2d(
            conv.in_channels,
            conv.out_channels,
            conv.kernel_size,
            padding=conv.padding,
            groups=conv.groups,
        )
        layer.weight.copy_(qw)
        layer.bias.copy_(qb)
        modules.extend([layer, Requantize(d, cap)])
        report.append(
            dict(divisor=d, cap=cap, mse=err, nonzero=int(qw.count_nonzero()))
        )
    return Quantized(
        nn.Sequential(*modules).eval().requires_grad_(False),
        inscale,
        input_max,
        scale[None, :, None, None],
        zero,
        report,
    )
