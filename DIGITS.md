# A trained image classifier on H.264

The [post-training quantizer](torch264/quantize.py) converted a floating-point
depthwise-separable network to byte arithmetic. The [spatial compiler](SPATIAL.md)
ran its eight convolutional layers on the Intel H.264 decoder. The optimized
program reached **48.93 images/s at 96.38% accuracy** for 8 × 8 handwritten
digits. Float CPU PyTorch remained much faster on this small workload.

## Held-out accuracy

| Execution | Correct out of 1,797 | Accuracy |
|---|---:|---:|
| Float32 PyTorch | 1,748 | 97.27% |
| Quantized arithmetic in PyTorch | 1,732 | 96.38% |
| Software H.264 | 1,732 | 96.38% |
| Intel H.264 via VA-API | 1,732 | 96.38% |

Both decoders matched the quantized reference for every one of the 1,150,080
class-map values (1,797 images × 10 classes × 8 × 8). Quantization changed 43
predictions, reducing the number correct by 16. Accuracy excludes three
padding images in the final batch. Each six-image group has distinct inputs.
The host quantizes the input, packs images, reads the ten output maps,
averages each map and chooses the largest class score. The same final scale
and zero point apply to all classes, so this decision needs no dequantization.

We used the [UCI Optical Recognition of Handwritten Digits dataset](https://doi.org/10.24432/C50P49)
by E. Alpaydin and C. Kaynak. Its 8 × 8 entries count foreground pixels
in 4 × 4 blocks of a scanned 32 × 32 digit. The official split contains
3,823 training examples from 30 writers and 1,797 test examples from 13 other
writers. The model is a small MobileNet-style stack with 894 trainable
parameters. It has a dense 3 × 3 stem, three depthwise 3 × 3 and pointwise
1 × 1 pairs, and a 1 × 1 classification head. All convolutions use stride one.
We trained from scratch for 80 epochs. These numbers apply to this custom
architecture and dataset. They do not establish ImageNet MobileNet support.

## Range analysis and throughput

Both compiler configurations use exactly the same quantized model.

| Measure | Original grouping | With range analysis |
|---|---:|---:|
| Scheduled tile operations including readout | 11,845 | 4,137 |
| Coded pictures per six inputs | 435 | 189 |
| Prediction stream bytes | 1,209,038 | 371,808 |
| Software H.264 images/s | 37.50 | 67.24 |
| Intel H.264 images/s | 21.83 | 48.93 |

The optimized version won all six pairs on each decoder. It increased software
throughput **1.79×** and VA-API throughput **2.24×**. One-thread CPU PyTorch
reached 29,141 images/s in float32 and 17,337 images/s emulating the quantized
operations in float32. The latter executes explicit floor divisions and clamps.

The [benchmark](measure_digits.py) uses a ThinkPad T14s Gen 1, Intel i7-10610U,
iHD 26.1.5, PyTorch 2.10 and FFmpeg 7.1.5. Each call processes the same 36
distinct test images. The decoder receives six six-image groups in one
FFmpeg launch. PyTorch processes all 36 together. The timer starts from
normalized inputs in memory and includes input conversion, packing, launch,
decoding, transfers and classification as applicable. On long hardware streams
the Intel driver requires intermediate downloads to keep surfaces synchronized.
Software FFmpeg uses four decoder threads. Training, calibration, compilation,
loading and checking are excluded. After one warmup, six timed rounds rotate
the inputs through all positions and reverse the order on alternate rounds.
Each mode runs at least 0.3 seconds per round. Rates use total images divided
by total time. The benchmark checks the final result from each mode and round.

**Power was unavailable on this run.** Linux denied access to the Intel package
energy counter, and the battery was full on AC. The benchmark reads the package
counter when available, otherwise it can measure whole-laptop energy from a
discharging battery. These have different scopes. It reports average watts
and joules per image including other system activity. Battery runs use at least
30 seconds per mode per round to accommodate coarse battery reporting.
Pass `--require-energy` to stop if no usable sensor is available.

## Convert a float checkpoint

Load a trained float32 CPU `nn.Sequential` in evaluation mode. The converter
accepts nested sequential stacks of stride-one or stride-two 1 × 1 and 3 × 3 convolutions,
including grouped or depthwise layers, optional frozen BatchNorm2d and ReLU or
ReLU6. Every hidden convolution needs an activation. The last convolution can
emit signed scores. The [compiler guide](RESEARCH.md) covers 2×2 max pooling,
identity shortcuts and hybrid execution.

```python
from pathlib import Path
import torch
from validate import build
from digits import dataset

root = Path("measurements/demo")
model, q = build(root / "digits.zip", root / "mobile.pt")
test, labels = dataset(root / "digits.zip", "tes")
codes = q.encode(test[:6])
program = q.compile(codes.shape)
maps = program(codes)
torch.testing.assert_close(maps, q.model(codes), atol=0, rtol=0)
print(q.decode(maps).mean((2, 3)).argmax(1), labels[:6])
```

For another supported network, use `q = quantize(model.eval(), calibration)`
with `from torch264 import quantize`. Supply nonnegative representative float32 CPU NCHW
images. The converter folds batch normalization, estimates per-channel
activation scales, incorporates input scales into grouped filters and searches
power-of-two divisors and clipping thresholds for minimum layer output error.
The original parameters are unchanged. The converter emits a frozen byte-valued
PyTorch reference, the input encoder and output scales. Out-of-range positive
inputs saturate at the calibrated input maximum.

For this experiment we used 192 training images for calibration and compared
code limits on a further 768 training images. We chose a compact setting that
classified all 768 correctly. These training images provide no independent
accuracy estimate. The input and hidden codes range from 0 to 16, weights from
−63 to 63, and signed score maps use a zero point of 128. These limits are
explicitly enforced by the quantized network and input packer. The compiler
uses them to eliminate digit splits and carries without relying on the
calibration observations as guaranteed bounds.

## Reproduce

Run the [demo](README.md#try-it) first. Use fresh JSON paths.

```sh
d=measurements/demo
python validate.py "$d/digits.zip" "$d/mobile.pt" --vaapi --json "$d/accuracy.json"
python measure_digits.py "$d/digits.zip" "$d/mobile.pt" --vaapi --json "$d/speed.json"
```

Omit `--vaapi` for software decoding. Exact training results can vary with
the CPU and PyTorch build. See [data credits](THIRD_PARTY.md).

## Decoder-aware fine-tuning

Run `python finetune_digits.py --vaapi` after the demo. Omit `--vaapi` for
software decoding. Three epochs on the training split improved test accuracy
from 1,732 to 1,737 correct out of 1,797 (96.66%). The stream grew from 189
to 193 pictures and from 4,137 to 4,169 tile operations. All decoded test
maps on Intel matched the training model exactly. This was one seeded run.
