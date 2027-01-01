"""Compile CPU float models to H.264 or inspect the real compiler's decision."""

from dataclasses import dataclass

import torch

from .pipeline import Pipeline
from .quantize import Quantized, quantize
from .spatial import compile_spatial
from .spatial_avc import Program


def describe(program):
    stages = program.stages if isinstance(program, Pipeline) else [program]
    return dict(
        input=list(program.shape),
        output=list(program.output_shape),
        pictures=program.pictures,
        tile_operations=program.operations,
        instruction_bytes=sum(len(p.instructions) for p in stages),
        stages=[
            dict(
                sampling=p.sampling,
                pictures=p.pictures,
                output=list(p.output_shape),
                canvas=[2 * p.layout.height, 2 * p.layout.width],
            )
            for p in stages
        ],
    )


@dataclass(frozen=True)
class Compiled:
    quantized: Quantized
    program: Program | Pipeline

    @torch.no_grad()
    def __call__(self, x, *, hardware=False, verify=False, reference=False):
        """Return dequantized outputs. Pad only the last physical group of six."""
        if x.ndim != 4 or not len(x) or x.shape[1:] != self.program.shape[1:]:
            raise ValueError(
                f"Expected positive batch with C,H,W = {self.program.shape[1:]}"
            )
        codes = self.quantized.encode(x)
        if reference:
            if hardware or verify:
                raise ValueError("Reference mode bypasses the decoder")
            return self.quantized.decode(self.quantized.model(codes))
        outputs = []
        for group in codes.split(6):
            n = len(group)
            if n < 6:
                group = torch.cat([group, group[-1:].expand(6 - n, -1, -1, -1)])
            decoded = self.program(group, hardware=hardware)
            if verify:
                torch.testing.assert_close(
                    decoded, self.quantized.model(group), rtol=0, atol=0
                )
            outputs.append(decoded[:n])
        return self.quantized.decode(torch.cat(outputs))

    def report(self):
        return dict(**describe(self.program), layers=self.quantized.layers)


def compile_h264(model, calibration, *, optimize=True, **limits):
    """Freeze a supported CPU float network for variable batches at the calibration resolution."""
    with torch.random.fork_rng(devices=[]):
        q = quantize(model, calibration, **limits)
        program = q.compile((6, *calibration.shape[1:]), optimize=optimize)
    return Compiled(q, program)


def check_model(model, calibration, *, integer=False, **options):
    """Try actual lowering and scheduling. No FFmpeg process or hardware is required."""
    if not isinstance(model, torch.nn.Module) or not isinstance(
        calibration, torch.Tensor
    ):
        return dict(
            compatible=False, error="Expected a PyTorch module and sample tensor"
        )
    try:
        if integer:
            program = compile_spatial(model, calibration.shape, **options)
            # Also validate sample dtype, range and input packing.
            program.pack(calibration)
            info = describe(program)
        else:
            info = compile_h264(model, calibration, **options).report()
    except (
        ValueError,
        RuntimeError,
        TypeError,
        LookupError,
        AttributeError,
        OverflowError,
    ) as exc:
        return dict(compatible=False, error=str(exc))
    return dict(compatible=True, **info)


def compile_hybrid(model, calibration, *, targets=None, **options):
    """Select Conv2d regions by FX node name or module path, leaving other nodes on CPU."""
    from .hybrid import partition

    return partition(model, calibration, targets=targets, **options)
