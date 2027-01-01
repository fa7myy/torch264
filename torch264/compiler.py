"""Exact FX lowering for a deliberately small, saturated pointwise network."""
from dataclasses import dataclass

import subprocess

import numpy as np
import torch
from torch import nn

from .codec import SIDE, avc_inputs, avc_op, hevc_inputs, hevc_op

DEPTH = {"avc": 8, "hevc": 8, "hevc10": 10}


@dataclass(frozen=True)
class Op:
    refs: tuple[int, int]
    weights: tuple[int, int]
    bias: int


@dataclass(frozen=True)
class Program:
    target: str
    ops: tuple[Op, ...]
    instructions: bytes

    @property
    def depth(self):
        return DEPTH[self.target]

    def __call__(self, x, *, hardware=False):
        result = decode(self, self.pack(x), hardware, final_only=True)
        return torch.tensor(result, dtype=torch.float32).reshape(1,1,SIDE,SIDE)

    def pack(self, x):
        if x.shape != (1, 2, SIDE, SIDE) or x.dtype != torch.float32:
            raise ValueError("Expected float32 [1,2,256,256]")
        x = x.detach().cpu().numpy()[0]
        if not ((x >= 0) & (x < 2**self.depth) & (x == np.floor(x))).all():
            raise ValueError("Inputs must be integer samples at target depth")
        x = x.astype(np.uint8 if self.depth == 8 else np.uint16)
        prefix = avc_inputs(x) if self.target == "avc" else hevc_inputs(x, self.depth)
        return prefix + self.instructions


def lower(layer, refs, depth):
    if (type(layer) is not nn.Conv2d or layer.in_channels != 2 or
            layer.out_channels not in (1, 2) or layer.kernel_size != (1, 1) or
            layer.stride != (1, 1) or layer.padding != (0, 0) or layer.groups != 1):
        raise ValueError("Expected dense 1x1 Conv2d, 2 inputs, 1 or 2 outputs")
    unit = 1 << (depth - 8)
    for i in range(layer.out_channels):
        weights = layer.weight[i, :, 0, 0].detach().tolist()
        bias = layer.bias[i].item() if layer.bias is not None else 0
        if any(int(w) != w or abs(w) > 63 for w in weights) or not -64 <= sum(weights) <= 63:
            raise ValueError("Weights must fit signed biprediction without rounding")
        if bias % unit or not -128*unit <= bias <= 127*unit:
            raise ValueError(f"Bias must be an int8 multiple of {unit}")
        yield Op(refs, tuple(map(int, weights)), int(bias))


def compile_model(model, target):
    """Compile a chain of Conv2d/Hardtanh pairs to reusable prediction pictures."""
    depth = DEPTH[target]
    graph = torch.fx.symbolic_trace(model)
    ops = []
    refs = (0, 1)
    previous = None
    needs_clip = False
    for node in graph.graph.nodes:
        if node.op == "placeholder" and previous is None:
            previous = node
            continue
        if node.args != (previous,) or node.kwargs:
            raise ValueError("Only single-input sequential graphs are supported")
        if node.op == "output":
            break
        if node.op != "call_module":
            raise ValueError(f"Unsupported operation {node.target}")
        layer = graph.get_submodule(node.target)
        if needs_clip:
            if (type(layer) is not nn.Hardtanh or layer.min_val != 0 or
                    layer.max_val != 2**depth - 1):
                raise ValueError("Need explicit saturation to the sample range after each Conv2d")
        else:
            if len(refs) != 2:
                raise ValueError("A one-channel layer must be final")
            first = len(ops) + 2
            ops.extend(lower(layer, refs, depth))
            refs = tuple(range(first, len(ops) + 2))
        needs_clip = not needs_clip
        previous = node
    if needs_clip or len(refs) != 1 or len(ops) > 253:
        raise ValueError("Expected 1-253 prediction pictures and one saturated output")
    data = b''.join(avc_op(i, op) if target == "avc" else hevc_op(i, op, depth)
                    for i, op in enumerate(ops, 2))
    return Program(target, tuple(ops), data)


def decode(program, data, hardware, final_only=False):
    opts = ['-threads', '4']
    filters = []
    if final_only:
        filters.append(f'select=eq(mod(n\\,{len(program.ops)+2})\\,{len(program.ops)+1})')
    if hardware:
        opts = ['-hwaccel', 'vaapi', '-hwaccel_device', '/dev/dri/renderD128',
                '-hwaccel_output_format', 'vaapi']
        filters += ['hwdownload', 'format=nv12' if program.depth == 8 else 'format=p010le']
        # On Intel iHD 26.1.5, long runs dropping 32 of 33 VA surfaces
        # before synchronizing can fail. Read back before discarding instead.
        if final_only and len(program.ops) > 3:
            filters.append(filters.pop(0))
    stream = 'h264' if program.target == 'avc' else 'hevc'
    cmd = ['ffmpeg', '-v', 'error', '-xerror', *opts, '-f', stream, '-i', '-']
    if filters:
        cmd += ['-vf', ','.join(filters)]
    raw = subprocess.check_output(cmd + ['-fps_mode', 'passthrough', '-f', 'rawvideo', '-'],
                                  input=data)
    planes = np.frombuffer(raw, np.uint8 if program.depth == 8 else np.uint16)
    planes = planes.reshape(-1, SIDE*3//2, SIDE)[:, :SIDE]
    if hardware and program.depth == 10:
        planes = planes >> 6
    return planes
