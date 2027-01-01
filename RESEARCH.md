# Compiler guide

## Check compatibility

```python
from torch264 import check_model

report = check_model(model.eval(), calibration)
if not report["compatible"]:
    print(report["error"])
else:
    print(report["pictures"], report["stages"])
```

The checker runs calibration, lowering and scheduling without starting FFmpeg.
It returns the first failure. A successful report describes a physical batch
of six. It cannot predict accuracy, throughput or device support.

For the CLI, save a representative float32 NCHW array with
`numpy.save("samples.npy", samples)`. Use an importable zero-argument factory
that loads your weights. Python factories execute code, so only use trusted ones.

```sh
python -m torch264 mymodel:build samples.npy
python -m torch264 mymodel:build samples.npy --hybrid --targets features.7.conv.1.0
python -m torch264 model.onnx samples.npy
```

The CLI prints JSON and exits with status 1 for an incompatible model.
Use `--integer` for a six-image [integer FX graph](SPATIAL.md).
Install `python -m pip install '.[onnx]'` for ONNX. The installed
`torch264` command also works with installed Python modules and ONNX files.

## Pick an execution mode

| Entry point | Accepted graph | Execution |
|---|---|---|
| `compile_h264(model, calibration)` | Float convolution stacks and simple identity skips | H.264 with host packing and rescaling |
| `compile_hybrid(model, calibration, targets=None)` | Single-input CPU FX graph with eligible Conv2d modules | Selected regions on H.264, remaining nodes on CPU |
| `compile_spatial(model, shape)` | Integer FX expressions with explicit saturation | One H.264 program |
| `compile_model(model, target)` | Two-channel pointwise graph ending in one channel | `avc`, `hevc` or `hevc10` |

Use CPU float32 in eval mode. Strict compilation accepts one Conv2d or
nested `nn.Sequential` stacks. Convolutions can be dense, grouped or
depthwise, with 1×1 or 3×3 kernels, zero padding of 0 or 1 respectively,
unit dilation and stride 1 or 2. Frozen BatchNorm2d can follow a convolution.
Use ReLU or ReLU6 after each hidden convolution. A final linear convolution
can emit signed scores. Unpadded `MaxPool2d(2, 2)` is supported.

The float FX path accepts stride-one chains with identity additions before
ReLU or ReLU6. The skip must come from the input or an earlier activation.
It uses a grouped 1×1 projection to align integer scales. In-place activations,
arbitrary branches and learned shortcuts are outside this path.

`load_onnx(path)` imports a single float32 NCHW chain with embedded parameters.
Supported nodes include Conv, inference BatchNormalization, Relu, Clip(0,6),
MaxPool as above and Identity. Use the same spatial dimensions as the source
model. Imported modules must still pass the selected compiler.

## Run and verify

```python
from torch264 import compile_h264

plan = compile_h264(model.eval(), calibration)
reference = plan(test_images, reference=True)
decoded = plan(test_images, verify=True)
print((decoded - model(test_images)).abs().mean().item())
```

Supply nonnegative inputs and a calibration set with some positive values.
Larger values saturate at the calibrated maximum. Use held-out images to
measure accuracy. Recompile if weights, channels or spatial dimensions change.
The batch size can vary. The last group repeats a sample to fill empty lanes
and drops the padding on return.

`reference=True` runs quantized PyTorch. `verify=True` compares decoder output
bytes exactly before rescaling. Add `hardware=True` to require VA-API on
`/dev/dri/renderD128`. Software FFmpeg is the default.

```python
from torch264 import compile_hybrid

plan = compile_hybrid(model.eval(), calibration, targets=["features.7.conv.1.0"])
print(plan.report()["nodes"])
output = plan(test_images, verify=True)
```

Hybrid planning runs calibration on a copy of the original FX graph. It
can fuse a single-consumer Conv2d with frozen BatchNorm2d and ReLU or ReLU6.
Graph inputs may be signed. Inputs to each decoder region must remain
nonnegative at runtime. Automatic selection tries convolutions with at most
4,096 weights by default and checks canvas capacity. It has no speed model.
Use `targets` to select FX node names or module paths explicitly. A failed
request or zero compiled regions raises an error.

## Lowering and costs

1. [Calibration](torch264/quantize.py) fits per-channel scales, bounded integer
   weights and power-of-two divisors. The last layer shares a scale across channels.
2. [Stage planning](torch264/pipeline.py) splits the stack before downsampling.
   The host reads and repacks integer maps between stages without dequantizing.
3. [FX lowering](torch264/spatial.py) expresses reductions as clipped two-input
   predictions. The [writer](torch264/spatial_avc.py) packs six different images
   into four luma and two chroma positions and schedules live tiles.
4. Each stage starts FFmpeg once per six inputs. `plan.report()` counts pictures
   including input and readout, scheduled tile operations and instruction bytes
   excluding the input picture. Canvas dimensions are luma height and width.
   A model can fail to fit the tile grid or the 16-picture reference buffer.

For sequential models, `DecoderTraining(model.eval(), calibration)` returns
a trainable CPU module. It rounds weights and floors activations in the forward
pass, uses straight-through gradients and keeps scales fixed. Call `.freeze()`
to get a quantized model, then compile and verify it. See
[the training loop](finetune_digits.py) and [digit results](DIGITS.md).

## MobileNetV2

```sh
python -m pip install '.[mobile]'
python mobilenet.py --rounds 3 --vaapi
python mobilenet.py --auto --rounds 3 --vaapi
```

Omit `--vaapi` for software only. Use `--json report.json` for a new file
with node decisions, costs and timings. The example downloads torchvision
MobileNetV2 IMAGENET1K_V2 weights and uses six scikit-image samples for
calibration and six others for comparison at 224×224.

| Depthwise regions | Pictures per six | Top-1 matches | Logit MAE | Float CPU images/s | Hybrid software images/s | Hybrid VA-API images/s |
|---|---:|---:|---:|---:|---:|---:|
| `features.7.conv.1.0` | 108 | 6/6 | 0.00750 | 46.01 | 10.74 | 7.29 |
| Automatic, seven regions | 725 | 5/6 | 0.09406 | 38.48 | 1.87 | 1.33 |

Both decoders reproduced all 6,000 hybrid reference logits in each run.
Top-1 agreement and mean absolute logit error compare against the original
float model. Six images cannot establish ImageNet accuracy.

Intel i7-10610U, one PyTorch thread, PyTorch 2.10, torchvision 0.25,
scikit-image 0.26 and FFmpeg 7.1.5. Each row used three timed batches
after verification. Timings include CPU layers, packing, process startup
and readback. They exclude compilation, preprocessing and verification.
