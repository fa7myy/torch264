"""Optional ONNX frontend for a single chain with embedded float32 parameters."""

from pathlib import Path

import numpy as np
import torch
from torch import nn


def load_onnx(path):
    import onnx
    from google.protobuf.message import DecodeError
    from onnx import helper, numpy_helper

    try:
        model = onnx.load(Path(path), load_external_data=False)
    except DecodeError as exc:
        raise ValueError(f"Invalid ONNX file: {exc}") from exc
    graph = model.graph
    if any(t.data_location == onnx.TensorProto.EXTERNAL for t in graph.initializer):
        raise ValueError("Use embedded ONNX parameters")
    try:
        onnx.checker.check_model(model)
    except onnx.checker.ValidationError as exc:
        raise ValueError(f"Invalid ONNX model: {exc}") from exc
    if len(graph.input) != 1 or len(graph.output) != 1 or graph.sparse_initializer:
        raise ValueError("Expected a single-input, single-output dense ONNX chain")
    tensor = graph.input[0].type.tensor_type
    if tensor.elem_type != onnx.TensorProto.FLOAT or len(tensor.shape.dim) != 4:
        raise ValueError("Expected float32 NCHW input")
    constants = {t.name: numpy_helper.to_array(t) for t in graph.initializer}

    def param(name):
        if name not in constants or constants[name].dtype != np.float32:
            raise ValueError(f"Expected constant float32 parameter {name}")
        return torch.from_numpy(constants[name].copy())

    modules = []
    last = graph.input[0].name
    for n in graph.node:
        op = n.op_type
        a = {v.name: helper.get_attribute_value(v) for v in n.attribute}
        if n.domain or len(n.output) != 1:
            raise ValueError(f"{op}: expected one standard ONNX output")
        if op == "Constant" and set(a) == {"value"}:
            if a["value"].data_location == onnx.TensorProto.EXTERNAL:
                raise ValueError("Use embedded ONNX constants")
            constants[n.output[0]] = numpy_helper.to_array(a["value"])
            continue
        if not n.input or n.input[0] != last:
            raise ValueError(f"{op}: graph branches or non-sequential input")
        if op == "Conv" and len(n.input) in (2, 3):
            w = param(n.input[1])
            groups = a.get("group", 1)
            if (
                w.ndim != 4
                or w.shape[2:] not in ((1, 1), (3, 3))
                or a.get("auto_pad", b"NOTSET") != b"NOTSET"
                or a.get("dilations", [1, 1]) != [1, 1]
                or a.get("kernel_shape", list(w.shape[2:])) != list(w.shape[2:])
            ):
                raise ValueError("Expected plain 1x1 or 3x3 ONNX Conv")
            pad = w.shape[2] // 2
            stride = a.get("strides", [1, 1])
            if a.get("pads", [0] * 4) != [pad] * 4 or stride not in ([1, 1], [2, 2]):
                raise ValueError(
                    "Expected symmetric same padding and stride one or two"
                )
            bias = param(n.input[2]) if len(n.input) == 3 and n.input[2] else None
            layer = nn.Conv2d(
                w.shape[1] * groups,
                w.shape[0],
                w.shape[2],
                stride[0],
                pad,
                groups=groups,
                bias=bias is not None,
            )
            state = {"weight": w}
            if bias is not None:
                state["bias"] = bias
            layer.load_state_dict(state)
        elif op == "BatchNormalization" and not a.get("training_mode", 0):
            scale, bias, mean, var = map(param, n.input[1:])
            layer = nn.BatchNorm2d(len(scale), eps=a.get("epsilon", 1e-5))
            layer.load_state_dict(
                dict(
                    weight=scale,
                    bias=bias,
                    running_mean=mean,
                    running_var=var,
                    num_batches_tracked=torch.tensor(0),
                )
            )
        elif op == "Relu":
            layer = nn.ReLU()
        elif op == "Clip":
            if len(n.input) == 3:
                lo, hi = (param(k).item() for k in n.input[1:])
            else:
                lo, hi = a.get("min"), a.get("max")
            if (lo, hi) != (0, 6):
                raise ValueError("Only Clip(0,6) is supported")
            layer = nn.ReLU6()
        elif (
            op == "MaxPool"
            and a.get("kernel_shape") == [2, 2]
            and a.get("strides") == [2, 2]
            and a.get("pads", [0] * 4) == [0] * 4
            and a.get("dilations", [1, 1]) == [1, 1]
            and not a.get("ceil_mode", 0)
            and a.get("auto_pad", b"NOTSET") == b"NOTSET"
        ):
            layer = nn.MaxPool2d(2)
        elif op == "Identity":
            last = n.output[0]
            continue
        else:
            raise ValueError(f"Unsupported ONNX operation or attributes: {op}")
        modules.append(layer)
        last = n.output[0]
    if last != graph.output[0].name:
        raise ValueError("Expected final node as ONNX output")
    return nn.Sequential(*modules).eval()
