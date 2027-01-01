"""Recognize plain convolution chains with identity shortcuts in a float FX graph."""

import operator

import torch
from torch import fx, nn


def parse(model):
    graph = fx.symbolic_trace(model)
    layers = []
    shortcuts = {}
    available = {}
    prev = None
    depth = 0
    need_activation = False
    for node in graph.graph.nodes:
        if node.op == "placeholder" and prev is None:
            available[node] = 0
        elif node.op == "call_module" and node.args == (prev,) and not node.kwargs:
            layer = graph.get_submodule(node.target)
            if need_activation and type(layer) not in (nn.ReLU, nn.ReLU6):
                raise ValueError(
                    f"{node.target}: expected ReLU or ReLU6 after addition"
                )
            if type(layer) is nn.Conv2d:
                depth += 1
            elif type(layer) in (nn.ReLU, nn.ReLU6):
                if layer.inplace:
                    raise ValueError(
                        f"{node.target}: in-place activation may change a shortcut"
                    )
                available[node] = depth
                need_activation = False
            elif type(layer) is not nn.BatchNorm2d:
                raise ValueError(
                    f"{node.target}: unsupported float FX layer {type(layer).__name__}"
                )
            layers.append(layer)
        elif (
            node.op == "call_function"
            and node.target in (operator.add, torch.add)
            and not node.kwargs
            and len(node.args) == 2
            and prev in node.args
        ):
            skip = node.args[1] if node.args[0] is prev else node.args[0]
            if (
                skip not in available
                or not layers
                or type(layers[-1]) not in (nn.Conv2d, nn.BatchNorm2d)
                or need_activation
            ):
                raise ValueError(
                    f"{node.name}: expected identity shortcut before activation"
                )
            shortcuts[depth - 1] = available[skip]
            need_activation = True
        elif node.op == "output" and node.args == (prev,) and not need_activation:
            if shortcuts and any(
                type(m) is nn.Conv2d and m.stride != (1, 1) for m in layers
            ):
                raise ValueError("Residual conversion requires stride-one convolutions")
            return nn.Sequential(*layers).eval(), shortcuts
        else:
            raise ValueError(f"Unsupported float FX node {node.format_node()}")
        prev = node
    raise ValueError("Missing float FX output")


class ResidualGraph(nn.Module):
    """Rescale a saved byte tensor into the accumulator before clipping."""

    def __init__(self, modules, shortcuts, projections):
        super().__init__()
        self.ops = nn.ModuleList(modules)
        self.shortcuts = shortcuts
        self.projections = nn.ModuleDict(projections)

    def forward(self, x):
        saved = [x]
        for i in range(len(self.ops) // 2):
            x = self.ops[2 * i](x)
            if i in self.shortcuts:
                x = x + self.projections[str(i)](saved[self.shortcuts[i]])
            x = self.ops[2 * i + 1](x)
            saved.append(x)
        return x
