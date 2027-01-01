"""Calibrated post-training conversion of float convolutional stacks."""

import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn.utils.fusion import fuse_conv_bn_eval

from .spatial import check_input_canvas, entry_sampling


class Requantize(nn.Module):
    def __init__(self, divisor, cap):
        super().__init__()
        self.divisor = divisor
        self.cap = cap

    def forward(self, x):
        return (x // self.divisor).clamp(0, self.cap)


@dataclass
class Quantized:
    model: nn.Module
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
        if type(self.model) is not nn.Sequential:
            from .spatial import compile_spatial

            return compile_spatial(
                self.model, shape, input_max=self.input_max, optimize=optimize
            )
        from .pipeline import compile_stack

        return compile_stack(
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
    if not any(type(layer) is nn.Conv2d for layer in layers):
        names = ", ".join(type(layer).__name__ for layer in layers)
        raise ValueError(f"Expected at least one Conv2d, got [{names}]")
    while i < len(layers):
        conv = layers[i]
        i += 1
        if type(conv) is nn.MaxPool2d:
            entry_sampling(conv)
            yield conv, None, i == len(layers)
            continue
        if (
            type(conv) is not nn.Conv2d
            or conv.weight.dtype != torch.float32
            or conv.weight.device.type != "cpu"
        ):
            raise ValueError(
                f"Layer {i - 1}: expected float32 CPU Conv2d, got {type(conv).__name__}"
            )
        if (
            conv.kernel_size not in ((1, 1), (3, 3))
            or conv.stride not in ((1, 1), (2, 2))
            or conv.dilation != (1, 1)
            or conv.padding_mode != "zeros"
            or conv.padding != (conv.kernel_size[0] // 2,) * 2
        ):
            raise ValueError(
                f"Layer {i - 1}: unsupported {conv}. Expected same-padded 1x1 or 3x3 Conv2d with stride one or two"
            )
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
            raise ValueError(
                f"Layer {i}: expected ReLU or ReLU6 before {type(layers[i]).__name__}"
            )
        yield (
            conv,
            activation if relu else None,
            all(type(m) is nn.MaxPool2d for m in layers[i:]),
        )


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
    if type(model) is nn.Conv2d:
        model = nn.Sequential(model).eval()
    inscale = calibration.max().item() / input_max
    scale = torch.full((calibration.shape[1],), inscale)
    x = calibration
    codes = (x / inscale).round().clamp(0, input_max)
    modules = []
    report = []
    shortcuts = {}
    if type(model) is not nn.Sequential:
        from .residual import parse

        model, shortcuts = parse(model)
    chain = list(blocks(model))
    # Check all stage inputs before the calibration search allocates feature maps.
    shape = calibration.shape
    for i, (layer, _, _) in enumerate(chain):
        sampling = entry_sampling(layer)
        if i == 0 or sampling != "identity":
            try:
                _, _, h, w = check_input_canvas(shape, sampling)
            except ValueError as exc:
                raise ValueError(f"Block {i}: {exc}") from exc
        c = shape[1]
        if type(layer) is nn.Conv2d:
            if layer.in_channels != c:
                raise ValueError(
                    f"Block {i}: expected {layer.in_channels} channels, got {c}"
                )
            c = layer.out_channels
        shape = (shape[0], c, h, w)
    sources = set(shortcuts.values())
    saved, projections = {}, {}
    for index, (conv, activation, last) in enumerate(chain):
        if index in sources:
            saved[index] = x, codes, scale
        skip = saved[shortcuts[index]] if index in shortcuts else None
        if type(conv) is nn.MaxPool2d:
            x, codes = conv(x), conv(codes)
            modules.append(nn.MaxPool2d(2))
            continue
        x = conv(x)
        if skip is not None:
            if skip[0].shape != x.shape:
                raise ValueError("Residual operands must have the same shape")
            x = x + skip[0]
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
                    codes,
                    qw,
                    qb,
                    stride=conv.stride,
                    padding=conv.padding,
                    groups=conv.groups,
                )
                gain = None
                if skip is not None:
                    gain = (skip[2] * d / outscale).round()
                    if gain.max() > weight_max or gain.min() < 1:
                        continue
                    raw = raw + skip[1] * gain[None, :, None, None]
                q = (raw // d).clamp(0, cap)
                err = (
                    (((q - zero) * outscale[None, :, None, None] - x) ** 2)
                    .mean()
                    .item()
                )
                if best is None or err < best[0]:
                    best = (err, d, qw, qb, q, outscale, gain)
        if best is None or not math.isfinite(best[0]):
            raise ValueError(
                f"Layer {index} cannot fit the bias or shortcut gain within quantization limits"
            )
        err, d, qw, qb, codes, scale, gain = best
        if gain is not None:
            c = conv.out_channels
            projection = nn.Conv2d(c, c, 1, groups=c, bias=False)
            projection.weight.copy_(gain[:, None, None, None])
            projections[str(index)] = projection
        layer = nn.Conv2d(
            conv.in_channels,
            conv.out_channels,
            conv.kernel_size,
            stride=conv.stride,
            padding=conv.padding,
            groups=conv.groups,
        )
        layer.weight.copy_(qw)
        layer.bias.copy_(qb)
        modules.extend([layer, Requantize(d, cap)])
        report.append(
            dict(divisor=d, cap=cap, mse=err, nonzero=int(qw.count_nonzero()))
        )
    if shortcuts:
        from .residual import ResidualGraph

        frozen = ResidualGraph(modules, shortcuts, projections)
    else:
        frozen = nn.Sequential(*modules)
    return Quantized(
        frozen.eval().requires_grad_(False),
        inscale,
        input_max,
        scale[None, :, None, None],
        zero,
        report,
    )
