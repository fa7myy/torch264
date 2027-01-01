"""Compile integer PyTorch FX graphs to six-lane H.264."""

import operator
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, replace

import torch
from torch import nn

from .spatial_avc import Prediction, Ref, canvas_limits, emit, packed_shape


class Builder:
    """Instructions have byte operands and saturate to [0,255] after rounding."""

    def __init__(self, channels, input_max=255, optimize=True):
        self.optimize = optimize
        # Bounds apply to the valid interior. Shifted reads may hit zero padding.
        self.ranges = {i: (0, input_max) for i in range(channels)}
        self.mask = Ref(channels)
        self.ops = [None] * (channels + 1)
        self.memo = {}

    def op(self, x, a=1, y=None, b=0, bias=0, divisor=1):
        op = Prediction(x, x if y is None else y, a, b, bias, divisor)
        if op not in self.memo:
            self.memo[op] = Ref(len(self.ops))
            self.ops.append(op)
        return self.memo[op]

    def interval(self, terms, bias):
        lo = hi = bias
        for ref, w in terms:
            a, b = self.ranges[ref.index]
            if ref.dx or ref.dy:
                a = 0
            lo += w * (a if w > 0 else b)
            hi += w * (b if w > 0 else a)
        return lo, hi

    def chunk(self, column):
        """Take signed digits whose sum fits for any offset from 96 to 111."""
        if not self.optimize:
            return [column.popleft() for _ in range(min(6, len(column)))]
        terms = []
        neg = pos = 0
        while column and len(terms) < 60:
            ref, sign = column[0]
            high = self.ranges.get(ref.index, (0, 16))[1]
            if sign < 0:
                if neg + high > 96:
                    break
                neg += high
            else:
                if pos + high > 144:
                    break
                pos += high
            terms.append(column.popleft())
        return terms

    def split(self, x):
        # x = 16*q + r - 8, with 0 <= q <= 16 and 0 <= r <= 15.
        # Share the split across all spatial taps on this channel.
        base = Ref(x.index)
        q = self.op(base, divisor=16)
        r = self.op(base, 1, q, -16, 8)
        return Ref(r.index, x.dx, x.dy), Ref(q.index, x.dx, x.dy)

    def group(self, terms, offset):
        # The chunk bounds guarantee no internal saturation, in any order.
        weights = Counter()
        for ref, sign in terms:
            weights[ref] += sign
        pairs = list(weights.items())
        if not pairs:
            return self.op(self.mask, 0, bias=offset)
        x, a = pairs[0]
        if len(pairs) == 1:
            return self.op(x, a, bias=offset)
        y, b = pairs[1]
        v = self.op(x, a, y, b, offset)
        for y, b in pairs[2:]:
            v = self.op(v, 1, y, b)
        return v

    def reduce(self, terms, bias, divisor=1):
        """Compute clamp((sum(w*x)+bias)//divisor,0,255) without saturating partial sums."""
        terms = [(x, w) for x, w in terms if w]
        if not terms:
            bias //= divisor
            if bias <= 127:
                return self.op(self.mask, 0, bias=max(0, bias))
            return self.op(self.op(self.mask, 0, bias=85), 3, bias=min(bias, 255) - 255)
        if divisor == 1 and len(terms) <= 2 and -128 <= bias <= 127:
            (x, a) = terms[0]
            y, b = terms[1] if len(terms) == 2 else (x, 0)
            if all(-64 <= v <= 63 for v in (a, b, a + b)):
                return self.op(x, a, y, b, bias)

        # Scale the requested denominator up to a power of 16. Subtract
        # the offset of all discarded centered digits before propagation
        # so that dropping them computes floor division, including negatives.
        discard = (divisor.bit_length() - 1 + 3) // 4
        radix = 16**discard
        factor = radix // divisor
        bias = bias * factor - 8 * ((radix - 1) // 15)
        columns = defaultdict(deque)
        for x, w in terms:
            w *= factor
            if self.optimize and self.ranges.get(x.index, (0, 255))[1] <= 16:
                digits = (x,)
            else:
                digits = self.split(x)
                bias -= 8 * w
            # Balanced radix-16 weight digits keep even int8 extrema small.
            place = 0
            while w:
                digit = (w + 8) % 16 - 8
                w = (w - digit) // 16
                for j, ref in enumerate(digits):
                    columns[place + j].extend(
                        [(ref, 1 if digit > 0 else -1)] * abs(digit)
                    )
                place += 1

        low = []
        place = 0
        while True:
            column = columns.pop(place, deque())
            # Replace groups with one remainder here and one carry above.
            group = self.chunk(column)
            while column:
                v = self.group(group, 96)
                r, q = self.split(v)
                column.append((r, 1))
                columns[place + 1].append((q, 1))
                bias -= 104
                group = self.chunk(column)
            if not columns and place >= discard and -32 <= bias <= 222:
                v = self.group(group, 96)
                # Keep a one-unit guard so a negative upper prefix remains
                # negative after adding any remaining centered digit.
                top = self.op(v, bias=bias - 96 + int(bool(low)))
                break
            offset = 96 + bias % 16
            v = self.group(group, offset)
            r, q = self.split(v)
            if place >= discard:
                low.append(r)
            columns[place + 1].append((q, 1))
            bias = (bias - offset) // 16
            place += 1
        for i in reversed(range(len(low))):
            top = self.op(top, 16, low[i], 1, -23 if i else -24)
        return top


@dataclass
class Affine:
    terms: list
    bias: int
    divisor: int = 1


def integral(t, lo, hi):
    t = t.detach().cpu()
    if t.dtype != torch.float32 or not ((t == t.round()) & (t >= lo) & (t <= hi)).all():
        raise ValueError(f"Expected integral float32 parameters in [{lo},{hi}]")
    return t.int().tolist()


def convolution(layer, inputs, sampling="identity"):
    k = layer.kernel_size[0]
    if (
        k not in (1, 3)
        or layer.kernel_size != (k, k)
        or layer.padding != (k // 2, k // 2)
        or layer.padding_mode != "zeros"
        or layer.dilation != (1, 1)
        or layer.stride != ((1, 1) if sampling == "identity" else (2, 2))
    ):
        raise ValueError(
            "Expected 1x1 or zero-padded 3x3 convolution. Stride two is supported at entry only"
        )
    phases = sampling == "phases"

    def tap(ch, dx, dy):
        if phases:
            # x[2i-1] is the odd plane at i-1, including the zero halo.
            sx, px = divmod(dx, 2)
            sy, py = divmod(dy, 2)
            return Ref(inputs[4 * ch + 2 * py + px].index, sx, sy)
        return Ref(inputs[ch].index, dx, dy)

    if len(inputs) != layer.in_channels * (4 if phases else 1) or not all(
        isinstance(x, Ref) for x in inputs
    ):
        raise ValueError(
            "Convolution requires matching byte channels. Clip the preceding result first"
        )
    weights = integral(layer.weight, -128, 127)
    biases = (
        integral(layer.bias, -32768, 32767)
        if layer.bias is not None
        else [0] * layer.out_channels
    )
    out = []
    for c, kernel in enumerate(weights):
        start = c // (layer.out_channels // layer.groups) * len(kernel)
        terms = [
            (tap(start + j, dx - k // 2, dy - k // 2), w)
            for j, plane in enumerate(kernel)
            for dy, row in enumerate(plane)
            for dx, w in enumerate(row)
            if w
        ]
        out.append(Affine(terms, biases[c]))
    return out


def affine(v):
    return v if isinstance(v, Affine) else Affine([(v, 1)], 0)


def activate(builder, values, cap):
    result = []
    if cap is not None and (int(cap) != cap or not 1 <= cap <= 255):
        raise ValueError("Expected an integral activation ceiling in [1,255]")
    for value in values:
        v = affine(value)
        lower, upper = builder.interval(v.terms, v.bias)
        lower = max(0, lower // v.divisor)
        upper = max(0, upper // v.divisor)
        # Bound every accumulation order, including cancellation with bias.
        if abs(v.bias) + 255 * sum(abs(w) for _, w in v.terms) > 2**24:
            raise ValueError("Convolution exceeds exact float32 integer range")
        if cap is None and upper > 255:
            raise ValueError("ReLU could exceed 255. Use an explicit byte clamp")
        ceiling = 255 if cap is None else int(cap)
        lo, hi = min(lower, ceiling), min(upper, ceiling)
        if builder.optimize and lo == hi:
            x = builder.reduce([], lo)
        else:
            x = builder.reduce(v.terms, v.bias, v.divisor)
        if ceiling < 255 and (not builder.optimize or (upper > ceiling and lo != hi)):
            # min(x, cap) = x - max(0, x - cap).
            extra = builder.op(x, bias=-min(128, int(cap)))
            if cap > 128:
                extra = builder.op(extra, bias=128 - int(cap))
            x = builder.op(x, 1, extra, -1)
        # Clear the padding before the next convolution, even for nonzero bias.
        masked = builder.op(x, 1, builder.mask, -1)
        builder.ranges[masked.index] = (lo, hi)
        result.append(masked)
    return result


def entry_sampling(layer):
    if type(layer) is nn.Conv2d and layer.stride == (2, 2):
        return "even" if layer.kernel_size == (1, 1) else "phases"
    if type(layer) is nn.MaxPool2d:

        def pair(v, n):
            return v == n or v == (n, n)

        if (
            not pair(layer.kernel_size, 2)
            or not pair(layer.stride, 2)
            or not pair(layer.padding, 0)
            or not pair(layer.dilation, 1)
            or layer.ceil_mode
            or layer.return_indices
        ):
            raise ValueError("Expected unpadded MaxPool2d(2, 2) without indices")
        return "pool"
    return "identity"


def pool(builder, inputs):
    def maximum(a, b):
        # b + max(a-b, 0) is exact for byte inputs.
        return builder.op(b, 1, builder.op(a, 1, b, -1), 1)

    result = []
    for j in range(0, len(inputs), 4):
        a, b, c, d = inputs[j : j + 4]
        out = maximum(maximum(a, b), maximum(c, d))
        builder.ranges[out.index] = builder.ranges[a.index]
        result.append(out)
    return result


def check_input_canvas(shape, sampling):
    packed = packed_shape(shape, sampling)
    if min(packed) == 0:
        raise ValueError("Pooling would produce an empty tensor")
    _, _, cols, rows = canvas_limits(*packed[2:])
    if packed[1] + 1 > cols * rows:
        raise ValueError(
            f"H.264 canvas holds {cols * rows} tiles, input needs {packed[1] + 1}"
        )
    return packed


def compile_spatial(model, shape, *, input_max=255, optimize=True):
    """Return an Annex B program for a fixed (6, channels, height, width) shape."""
    if (
        len(shape) != 4
        or shape[0] != 6
        or not all(type(n) is int and n > 0 for n in shape)
    ):
        raise ValueError("Expected [6,C,H,W] with positive dimensions")
    graph = torch.fx.symbolic_trace(model)
    first = next(iter(graph.graph.nodes))
    entry = None
    sampling = "identity"
    if first.op == "placeholder" and len(first.users) == 1:
        entry = next(iter(first.users))
        if entry.op == "call_module":
            sampling = entry_sampling(graph.get_submodule(entry.target))
    packed = check_input_canvas(shape, sampling)
    if type(input_max) is not int or not 1 <= input_max <= 255:
        raise ValueError("input_max must be an integer in [1,255]")
    builder = Builder(packed[1], input_max, optimize)
    values = {}
    for n in graph.graph.nodes:
        args = n.args
        if n.op == "placeholder" and not values and not args:
            result = [Ref(i) for i in range(packed[1])]
        elif n.op == "call_module" and len(args) == 1 and not n.kwargs:
            layer = graph.get_submodule(n.target)
            x = values[args[0]]
            if type(layer) is nn.Conv2d:
                result = convolution(layer, x, sampling if n is entry else "identity")
            elif n is entry and sampling == "pool":
                result = pool(builder, x)
            elif type(layer) in (nn.Hardtanh, nn.ReLU6, nn.ReLU) and not layer.inplace:
                if type(layer) is nn.Hardtanh and layer.min_val != 0:
                    raise ValueError("Only zero-based activations are supported")
                result = activate(builder, x, getattr(layer, "max_val", None))
            elif type(layer) is nn.Identity:
                result = x
            else:
                raise ValueError(f"Unsupported module {layer}")
        elif (
            n.op == "call_function"
            and n.target in (operator.add, torch.add)
            and not n.kwargs
            and len(args) == 2
            and all(isinstance(a, torch.fx.Node) for a in args)
        ):
            left, right = (values[a] for a in args)
            if len(left) != len(right):
                raise ValueError("Broadcasting is unsupported")
            result = []
            for a, b in zip(map(affine, left), map(affine, right)):
                if a.divisor != 1 or b.divisor != 1:
                    raise ValueError("Clip scaled tensors before adding")
                result.append(Affine(a.terms + b.terms, a.bias + b.bias))
        elif (
            n.op == "call_function"
            and n.target in (operator.floordiv, torch.floor_divide)
            and len(args) == 2
            and not n.kwargs
        ):
            divisor = args[1]
            if (
                type(divisor) is not int
                or not 1 <= divisor <= 256
                or divisor & (divisor - 1)
            ):
                raise ValueError(
                    "Expected floor division by a power of two from 1 to 256"
                )
            result = []
            for v in map(affine, values[args[0]]):
                if v.divisor != 1:
                    raise ValueError("Only one scaling operation per activation")
                result.append(Affine(v.terms, v.bias, divisor))
        elif (n.op == "call_method" and n.target == "clamp") or (
            n.op == "call_function" and n.target is torch.clamp
        ):
            lo = args[1] if len(args) > 1 else n.kwargs.get("min")
            hi = args[2] if len(args) > 2 else n.kwargs.get("max")
            if lo != 0 or len(args) > 3 or set(n.kwargs) - {"min", "max"}:
                raise ValueError("Expected clamp(min=0, max=cap)")
            result = activate(builder, values[args[0]], hi)
        elif n.op == "output" and len(args) == 1 and isinstance(args[0], torch.fx.Node):
            out = values[args[0]]
            if not all(isinstance(x, Ref) for x in out):
                raise ValueError("Clip the output with an explicit activation")
            program = emit(builder.ops, out, packed, input_max)
            return replace(program, shape=tuple(shape), sampling=sampling)
        else:
            raise ValueError(f"Unsupported FX node {n.format_node()}")
        values[n] = result
    raise ValueError("Missing tensor output")
