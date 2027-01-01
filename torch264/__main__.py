"""Check a trusted PyTorch factory or an ONNX model with sample inputs."""

import argparse
import json
from importlib import import_module
from pathlib import Path

import numpy as np
import torch

from . import check_model, compile_hybrid, load_onnx


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "model", help="module:factory (trusted Python code) or path.onnx"
    )
    parser.add_argument("samples", type=Path, help="float32 NCHW calibration .npy")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--integer",
        action="store_true",
        help="check an integral FX graph with six samples",
    )
    mode.add_argument(
        "--hybrid", action="store_true", help="plan partial H.264 execution"
    )
    parser.add_argument(
        "--targets", nargs="+", help="required Conv2d targets in hybrid mode"
    )
    args = parser.parse_args()
    if args.targets and not args.hybrid:
        parser.error("--targets requires --hybrid")
    torch.set_num_threads(1)
    try:
        x = torch.from_numpy(np.load(args.samples, allow_pickle=False))
        if args.model.endswith(".onnx"):
            model = load_onnx(args.model)
        else:
            module, func = args.model.split(":", 1)
            model = getattr(import_module(module), func)().eval()
        if args.hybrid:
            report = compile_hybrid(model, x, targets=args.targets).report()
            report.update(compatible=True, mode="hybrid")
        else:
            report = check_model(model, x, integer=args.integer)
            report["mode"] = "integer" if args.integer else "float"
    except (
        ImportError,
        EOFError,
        LookupError,
        ValueError,
        TypeError,
        RuntimeError,
        AttributeError,
        OSError,
    ) as e:
        report = dict(compatible=False, error=str(e))
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0 if report["compatible"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
