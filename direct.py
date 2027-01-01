"""Persistent VA-API execution for six independent square H.264 inputs."""
from ctypes import CDLL, Structure, c_char_p, c_int, c_void_p, POINTER
from pathlib import Path

import torch

from codec import ue, se, nal, align
from compiler import compile_model
from fold import optimize as optimize_ops


class Cmd(Structure):
    _fields_ = [(name, c_int) for name in "ref0 ref1 a b bias bits size".split()] + [
        ("data", c_char_p)
    ]


def instruction(i, op, blocks):
    # One slice per picture. Explicit biprediction with the same weight
    # and offset on Y, Cb and Cr. VA expects the header length in RBSP bits.
    header = ue(0) + ue(1) + ue(0) + f"{i:08b}" + "10"
    for ref in op.refs:
        header += "1" + ue(0) + ue(i-ref-1) + ue(3)
    header += ue(0) + ue(0)
    for weight in op.weights:
        pair = se(2 * weight) + se(op.bias)
        header += "1" + pair + "1" + pair * 2
    header += "0" + se(0) + ue(1)
    # B-skip with spatial direct mode gives zero motion and reference 0.
    payload = nal(b"\x41", align(header + ue(blocks) + "1"))[4:]
    return Cmd(*op.refs, *op.weights, op.bias, 8+len(header), len(payload), payload)


def seed(i, blocks):
    # Prime the driver's two DPB slots with I16x16 DC before overwriting
    # their pixels. The Intel driver ignores never-decoded reference slots.
    header = ue(0)+ue(2)+ue(0)+f"{i:08b}"+("100" if i == 0 else "0")+se(0)+ue(1)
    mb = ue(3)+ue(0)+se(0)+"1"
    payload = nal(bytes([0x65 if i == 0 else 0x41]), align(header + mb*blocks + "1"))[4:]
    return Cmd(-1, -1, 0, 0, 0, 8+len(header), len(payload), payload)


def library():
    lib = CDLL(str(Path(__file__).with_name("fast.so")))
    lib.create.argtypes = [c_char_p, c_int]
    lib.create.restype = c_void_p
    lib.release.argtypes = [c_void_p]
    lib.release.restype = None
    lib.prime.argtypes = [c_void_p, POINTER(Cmd)]
    lib.load_input.argtypes = [c_void_p, c_void_p]
    lib.read_output.argtypes = [c_void_p, c_int, c_void_p]
    lib.execute.argtypes = [c_void_p, POINTER(Cmd), c_int, c_void_p]
    return lib


class Decoder:
    """Synchronous batch-six inference. Use one context per caller."""

    def __init__(self, model, optimize=True, device="/dev/dri/renderD128", side=256):
        if side not in (256, 512, 1024):
            raise ValueError("Use 256, 512 or 1024 pixel inputs")
        self.side = side
        blocks = (2 * side // 16)**2
        original = compile_model(model, "avc").ops
        self.ops = optimize_ops(original) if optimize else original
        cmds = [instruction(i, op, blocks) for i, op in enumerate(self.ops, 2)]
        self.cmds = (Cmd * len(cmds))(*cmds)
        self.lib = library()
        self.e = self.lib.create(device.encode(), side)
        self.loaded = self.ready = False
        if not self.e:
            raise RuntimeError("Cannot initialize H.264 Main VLD")
        seeds = (Cmd * 2)(seed(0, blocks), seed(1, blocks))
        if self.lib.prime(self.e, seeds):
            self.close()
            raise RuntimeError("Reference initialization failed")

    def load(self, x):
        self.loaded = self.ready = False
        if not self.e:
            raise RuntimeError("Closed decoder")
        if (x.shape != (6, 2, self.side, self.side) or x.dtype != torch.float32 or
                x.device.type != "cpu" or not x.is_contiguous() or x.is_neg()):
            raise ValueError(f"Expected contiguous CPU float32 [6,2,{self.side},{self.side}]")
        status = self.lib.load_input(self.e, x.data_ptr())
        if status == -2:
            raise ValueError("Expected integral samples in [0,255]")
        if status:
            raise RuntimeError("VA upload failed")
        self.loaded = True

    def execute(self, trace=False):
        """Wait for completion. With trace=True also return every prediction."""
        if not self.loaded:
            raise RuntimeError("Call load before execute")
        self.ready = False
        planes = torch.empty((len(self.ops), 6, self.side, self.side), dtype=torch.float32,
                             device="cpu") if trace else None
        ptr = planes.data_ptr() if trace else None
        if self.lib.execute(self.e, self.cmds, len(self.ops), ptr):
            raise RuntimeError("H.264 decode failed")
        self.ready = True
        return planes

    def read(self):
        if not self.ready:
            raise RuntimeError("Call execute before read")
        out = torch.empty((6, 1, self.side, self.side), dtype=torch.float32, device="cpu")
        if self.lib.read_output(self.e, len(self.ops), out.data_ptr()):
            raise RuntimeError("VA download failed")
        return out

    def __call__(self, x):
        self.load(x)
        self.execute()
        return self.read()

    def close(self):
        self.lib.release(self.e)
        self.e = None
        self.loaded = self.ready = False

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
