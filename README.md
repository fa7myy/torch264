# torch264

Compile small PyTorch networks into H.264 bitstreams. A video decoder runs
convolutions, pooling and residual sums using motion compensation and weighted
prediction. You can also run selected layers of a larger model on the decoder.

## Try it

Use Linux, Python 3.11 to 3.14 and FFmpeg on PATH. We tested FFmpeg 7.1.5.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt -e .
python demo.py
```

The demo downloads [UCI Optical Digits](https://doi.org/10.24432/C50P49),
trains a classifier and caches it in `measurements/demo/`. It checks all
3,840 output values for six images against quantized PyTorch. Use
`python demo.py --vaapi` to require Intel hardware decoding.

## Compile a model

```python
import torch
from torch import nn
from torch264 import compile_h264

torch.manual_seed(264)
model = nn.Sequential(nn.Conv2d(1, 4, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2)).eval()
plan = compile_h264(model, torch.rand(12, 1, 16, 16))
print(plan.report())
y = plan(torch.rand(7, 1, 16, 16), verify=True)
print(y.shape)  # [7, 4, 8, 8]
```

Use representative nonnegative inputs for a trained model. Verification
checks exact agreement with **quantized** PyTorch. Measure the change from
the original float model separately.

* [Compatibility and API](RESEARCH.md) covers the checker, ONNX, hybrid execution and training.
* [H.264 internals](SPATIAL.md) covers six-image packing and integer FX graphs.
* [H.265 and Main 10](RESULTS.md) support a narrower two-channel 1×1 graph.
* Avoid playing the streams. Intermediate pictures can flash rapidly.

## Results

CPU PyTorch was faster on our Intel i7-10610U. The [digit classifier](DIGITS.md)
reached 96.38% on H.264 and 96.66% after fine-tuning. We also ran
[seven MobileNetV2 regions](RESEARCH.md#mobilenetv2) on Intel UHD Graphics.

Our optional [DINO.mp4 scheduler](DINO.md) improves on Dmitry Hrybov's
[original schedule](https://github.com/dimentary/dino-mp4) on the same decoder.

| Workload | Original images/s | torch264 images/s | Speedup |
|---|---:|---:|---:|
| Features | 2.350 | 3.331 | 1.42× |
| Segmentation | 1.403 | 2.515 | 1.79× |
| All outputs | 0.575 | 1.239 | 2.15× |

This is an experimental project. Ideas, corrections and pull requests are welcome.

Vibe-coded with love.

[Roadmap](ROADMAP.md) · [MIT](LICENSE) · [Credits](THIRD_PARTY.md) · [Cite](CITATION.cff)
