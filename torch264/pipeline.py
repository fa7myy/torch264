"""Compose spatial programs at changes of resolution without dequantizing."""

from dataclasses import dataclass

from torch import nn

from .spatial import compile_spatial
from .spatial_avc import Program


@dataclass(frozen=True)
class Pipeline:
    stages: tuple[Program, ...]

    @property
    def shape(self):
        return self.stages[0].shape

    @property
    def output_shape(self):
        return self.stages[-1].output_shape

    @property
    def pictures(self):
        return sum(p.pictures for p in self.stages)

    @property
    def operations(self):
        return sum(p.operations for p in self.stages)

    def __call__(self, x, *, hardware=False):
        for program in self.stages:
            x = program(x, hardware=hardware)
        return x


def compile_stack(model, shape, *, input_max, optimize):
    """Split only before a decimation. The encoder input bound follows each clip."""
    stages = []
    layers = []
    limit = input_max

    def finish():
        return compile_spatial(
            nn.Sequential(*layers).eval(), shape, input_max=limit, optimize=optimize
        )

    for layer in model:
        if layers and (
            type(layer) is nn.MaxPool2d
            or (type(layer) is nn.Conv2d and layer.stride != (1, 1))
        ):
            stage = finish()
            stages.append(stage)
            shape = stage.output_shape
            # Pooling only selects among existing values.
            limit = getattr(layers[-1], "cap", limit)
            layers = []
        layers.append(layer)
    stages.append(finish())
    return stages[0] if len(stages) == 1 else Pipeline(tuple(stages))
