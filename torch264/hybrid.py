"""Explicit FX partitions with a frozen CPU graph and reusable H.264 programs."""

from copy import deepcopy
from dataclasses import dataclass

import torch
from torch import fx, nn

from .api import compile_h264
from .spatial import entry_sampling
from .spatial_avc import canvas_limits, packed_shape


def module(graph, node):
    if node.op == "call_module":
        return graph.get_submodule(node.target)
    return None


def chain(graph, node):
    # Never fold a convolution or normalization with multiple consumers.
    nodes = [node]
    for types in ((nn.BatchNorm2d,), (nn.ReLU, nn.ReLU6)):
        prev = nodes[-1]
        if len(prev.users) != 1:
            break
        user = next(iter(prev.users))
        if (
            type(module(graph, user)) in types
            and user.args == (prev,)
            and not user.kwargs
        ):
            nodes.append(user)
    return nodes


def check_canvas(layer, x):
    _, c, h, w = packed_shape(x.shape, entry_sampling(layer))
    _, _, cols, rows = canvas_limits(h, w)
    slots = cols * rows
    if max(c + 1, layer.out_channels) > slots:
        raise ValueError(
            f"H.264 canvas holds {slots} tiles, needs {max(c + 1, layer.out_channels)}"
        )


class Planner(fx.Interpreter):
    def __init__(self, graph, targets, max_weights, options):
        super().__init__(graph)
        self.targets = targets
        self.max_weights = max_weights
        self.options = options
        self.regions = {}
        self.folded = set()
        self.rows = []

    def run_node(self, node):
        if node.op in ("placeholder", "output", "get_attr") or node.name in self.folded:
            return super().run_node(node)
        mod = module(self.module, node)
        op = (
            type(mod).__name__
            if mod is not None
            else getattr(node.target, "__qualname__", str(node.target))
        )
        row = dict(
            node=node.name,
            target=str(node.target) if mod is not None else node.name,
            op=op,
            backend="cpu",
        )
        self.rows.append(row)
        if type(mod) is not nn.Conv2d:
            row["reason"] = "outside convolution region"
        elif (
            self.targets is not None
            and node.name not in self.targets
            and node.target not in self.targets
        ):
            row["reason"] = "not selected"
        elif self.targets is None and mod.weight.numel() > self.max_weights:
            row["reason"] = f"exceeds automatic budget of {self.max_weights} weights"
        else:
            args, kwargs = self.fetch_args_kwargs_from_env(node)
            try:
                if (
                    len(args) != 1
                    or kwargs
                    or not isinstance(args[0], torch.Tensor)
                    or args[0].ndim != 4
                ):
                    raise ValueError("Expected a single positional NCHW tensor")
                x = args[0]
                check_canvas(mod, x)
                nodes = chain(self.module, node)
                block = nn.Sequential(*(module(self.module, n) for n in nodes)).eval()
                compiled = compile_h264(block, x, **self.options)
            except ValueError as exc:
                row["reason"] = str(exc)
            else:
                self.regions[node.name] = compiled
                self.folded.update(n.name for n in nodes[1:])
                row.update(
                    backend="h264",
                    fused=[str(n.target) for n in nodes],
                    program=compiled.report(),
                )
        return super().run_node(node)


class Runner(fx.Interpreter):
    def __init__(self, plan, options):
        super().__init__(plan.graph)
        self.plan = plan
        self.options = options

    def run_node(self, node):
        if node.name in self.plan.regions:
            args, _ = self.fetch_args_kwargs_from_env(node)
            return self.plan.regions[node.name](args[0], **self.options)
        if node.name in self.plan.folded:
            args, _ = self.fetch_args_kwargs_from_env(node)
            return args[0]
        return super().run_node(node)


@dataclass
class Hybrid:
    graph: fx.GraphModule
    shape: tuple
    regions: dict
    folded: set
    rows: list

    def report(self):
        return dict(
            input=list(self.shape),
            decoder_regions=len(self.regions),
            pictures_per_six=sum(r.program.pictures for r in self.regions.values()),
            nodes=self.rows,
        )

    @torch.no_grad()
    def __call__(self, x, *, hardware=False, verify=False, reference=False):
        if (
            x.device.type != "cpu"
            or x.dtype != torch.float32
            or x.ndim != 4
            or not len(x)
            or tuple(x.shape[1:]) != self.shape[1:]
        ):
            raise ValueError(
                f"Expected CPU float32 input with C,H,W = {self.shape[1:]}"
            )
        return Runner(
            self, dict(hardware=hardware, verify=verify, reference=reference)
        ).run(x)


@torch.no_grad()
def partition(model, calibration, *, targets=None, max_weights=4096, **options):
    if any(m.training for m in model.modules()):
        raise ValueError("Use eval() before partitioning")
    if (
        calibration.ndim != 4
        or not calibration.numel()
        or calibration.dtype != torch.float32
        or calibration.device.type != "cpu"
        or not torch.isfinite(calibration).all()
    ):
        raise ValueError("Expected finite CPU float32 NCHW calibration inputs")
    if any(t.device.type != "cpu" for t in (*model.parameters(), *model.buffers())):
        raise ValueError("Hybrid execution requires CPU modules")
    if type(model) is nn.Conv2d:
        model = nn.Sequential(model).eval()
    graph = fx.symbolic_trace(deepcopy(model))
    if sum(n.op == "placeholder" for n in graph.graph.nodes) != 1:
        raise ValueError("Expected one input tensor")
    if isinstance(targets, str):
        targets = [targets]
    if targets is not None:
        targets = set(targets)
    planner = Planner(graph, targets, max_weights, options)
    planner.run(calibration.clone())
    if targets is not None:
        selected = {
            k
            for row in planner.rows
            if row["backend"] == "h264"
            for k in (row["node"], row["target"])
        }
        missing = targets - selected
        failures = [
            r
            for r in planner.rows
            if r["backend"] == "cpu" and {r["node"], r["target"]} & targets
        ]
        if missing or failures:
            raise ValueError(
                f"Cannot compile requested targets {sorted(missing)}: {failures}"
            )
    if not planner.regions:
        raise ValueError(f"No H.264 region could be compiled: {planner.rows}")
    return Hybrid(
        graph, tuple(calibration.shape), planner.regions, planner.folded, planner.rows
    )
