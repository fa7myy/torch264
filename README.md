# torch264

Run small PyTorch networks on a video decoder. torch264 compiles convolutions,
pooling and residual sums into H.264 motion compensation and weighted prediction.

## Try it

Use Linux, Python 3.11 to 3.14 and FFmpeg on PATH.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt -e .
python demo.py
```

The demo trains on [UCI Optical Digits](https://doi.org/10.24432/C50P49)
and checks all 3,840 outputs against quantized PyTorch. Add `--vaapi` for Intel hardware.

## Compile a model

```python
import torch
from torch import nn
from torch264 import compile_h264

torch.manual_seed(264)
model = nn.Sequential(nn.Conv2d(1, 4, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2)).eval()
plan = compile_h264(model, torch.rand(12, 1, 16, 16))
y = plan(torch.rand(7, 1, 16, 16), verify=True)  # [7, 4, 8, 8]
```

Calibrate with representative nonnegative CPU float32 inputs. Each group
packs six images into four luma and two chroma positions. `verify=True` checks
quantized outputs. Measure float accuracy separately. Avoid playing the
streams because intermediate pictures can flash rapidly.

## Compatibility

* `compile_h264` accepts 1×1 and 3×3 convolutions with stride 1 or 2,
  groups, frozen batch norm, ReLU, ReLU6 and unpadded 2×2 max pooling.
  Simple stride-one identity skips also work.
* `compile_hybrid` runs selected convolution blocks on H.264 and the rest
  of an FX graph on CPU. Decoder inputs must remain nonnegative.
* `compile_spatial` accepts integer FX graphs with explicit clipping.
  `compile_model` supports two-channel 1×1 graphs on H.264 and H.265.

Use `torch264.check_model(model, calibration)` for a cost report or the first
error. See `python -m torch264 --help` for the CLI and optional ONNX import.

## Results

CPU PyTorch was faster on digits and MobileNetV2. On the same Intel decoder,
torch264 ran [DINO.mp4](https://github.com/dimentary/dino-mp4) features
1.42× faster than the original schedule. See [benchmarks and commands](RESULTS.md).

This is an experimental project. Ideas, corrections and pull requests are welcome.

Vibe-coded with love.

[MIT](LICENSE) · [Credits](THIRD_PARTY.md) · [Cite](CITATION.cff)
