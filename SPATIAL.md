# Spatial PyTorch graphs on H.264

[compile_spatial](torch264/spatial.py) freezes an integer PyTorch FX graph into a reusable
H.264 program. FFmpeg can execute it in software or through Intel VA-API.
The host packs six independent inputs and reads the outputs. The decoder
performs the convolutions, signed reductions, scaling and activations.
This path needs Python, NumPy, PyTorch and FFmpeg. It has no dependency on the
DINO.mp4 checkout.

For a trained float checkpoint, see [post-training quantization and
validation](DIGITS.md). The example below starts with integer weights.

## Run a model

```python
import torch
from torch264 import compile_spatial
from spatial_probe import ResidualCNN, inputs

model = ResidualCNN().eval()
x = inputs(112, 224)  # [6, 3, 112, 224]
program = compile_spatial(model, x.shape)
with torch.inference_mode():
    y = program(x)  # Pass hardware=True to require Intel VA-API
    torch.testing.assert_close(y, model(x), atol=0, rtol=0)
print(y.shape, program.operations, program.pictures)
```

The example combines a dense RGB 3×3 convolution, a depthwise 3×3 convolution,
a residual addition and a two-channel 1×1 head. It uses seeded synthetic
weights to test arithmetic. It has no trained prediction task. Replace the
model or the input and compile again if weights or dimensions change.
For new pixels at the same shape, reuse the program.

```sh
python3 -m unittest -v test_spatial
python3 spatial_probe.py
VAAPI=1 python3 -m unittest -v test_spatial
python3 spatial_probe.py --vaapi
```

Hardware mode requires access to `/dev/dri/renderD128` and hardware frames.
`program.pack(x)` returns an Annex B stream. Avoid direct playback because
intermediate pictures can flash rapidly.

## Supported graph

* One float32 tensor of integral bytes in NCHW order with batch size six.
  The output is a float32 CPU tensor of integral bytes. See `program.output_shape`.
* The first operator can downsample if it alone consumes the input.
  A stride-two 1×1 convolution reads even rows and columns. A stride-two
  3×3 convolution uses four parity tiles per channel and zero padding for
  odd dimensions. An unpadded `MaxPool2d(2, 2)` drops unmatched rows and
  columns. The decoder reduces each window using `max(a,b) = b + clip(a-b,0,255)`.
* `nn.Conv2d` supports 1×1 and 3×3 kernels with zero padding of zero and one
  respectively, unit dilation, groups and depthwise multipliers. After the
  first operator all convolutions use stride one.
  Float32 parameters must contain signed int8 weights and signed int16 biases.
* Same-shape addition using `+` or `torch.add`. Optional floor division by an
  integer power of two through 256, using `//` or `torch.floor_divide`.
  Add residuals before scaling, or clip scaled branches separately first.
* `nn.Hardtanh(0, cap)`, `nn.ReLU6` or `clamp(0, cap)` with an integer ceiling
  from 1 to 255. Plain `nn.ReLU` requires a provable upper bound of 255.
  Clip after an affine expression before the next convolution or readout.
  In-place activation modules are unsupported.
* The graph must be FX traceable. The compiler rejects sums whose
  conservative integer bound exceeds exact float32 precision.
  The [float frontend](RESEARCH.md) can split sequential models across
  several resolutions. Each stage gets its own input picture.

## How the arithmetic works

A decoder clips the result of each two-input weighted prediction to [0,255].
For example, summing 200 and 100 then subtracting 100 naively gives 155.
PyTorch accumulates 200 before the final activation.

The compiler uses a direct prediction when two operands fit. For larger or
wider signed sums it splits a byte into centered base-16 digits.

```text
q = floor((x + 8) / 16)
r = x - 16*q + 8
x = 16*q + r - 8
```

The quotient is at most 16 and the remainder at most 15. Six signed digit
contributions plus an offset from 96 to 111 fit within [0,207] in any order.
Splitting a group with offset 96 replaces it with one remainder and one
carry, subtracting 104 from the running bias. The compiler accounts for
these offsets and the floor-division scale before reconstructing the result.
An extra unit on the upper prefix preserves the sign when a negative prefix
would clip to zero before a positive low digit is added. The last step removes
this guard. [Tests](test_spatial.py) check signed cancellation over all
65,536 byte pairs and exercise both clipping boundaries.

Each channel occupies a tile with a one-cell border. Four luma positions
and two chroma planes carry different images. Motion offsets are even in
luma coordinates so a shift preserves the six lanes. A padding mask clears
the border after activations to keep bias from leaking into the next layer.
The [writer](torch264/spatial_avc.py) schedules independent tiles together, drops dead
instructions, and copies live tiles together if the 16-picture buffer fills.
The tile canvas is limited to 1024 × 248 cells, with tile dimensions rounded
up to multiples of eight after adding the border. Compilation can still fail
when inputs, outputs or live intermediates do not fit.

## Range analysis

The default compiler propagates a separate [low, high] interval per activation
channel. For a shifted tap the interval includes zero, even if the valid interior
is always positive. Signed weights swap the lower and upper contributions.
Floor division and activation caps then bound each output. Constant outputs
can be materialized directly. Clamps that cannot change the result are omitted.

Values in [0,16] fit a single digit. During accumulation the compiler groups
positive and negative terms until their separate worst-case magnitudes exceed
144 or 96 respectively. The group offset is in [96,111], so each intermediate
fits in [0,255] in any order. Groups are limited to 60 terms for the signed
H.264 weight fields. Wider values still use the exact digit decomposition.

The optional `input_max` argument to `compile_spatial` defaults to 255.
`pack` checks it every time. Calibration statistics alone cannot justify
tighter bounds. Use `optimize=False` for the original six-term grouping,
without omitting splits or redundant clamps.

## Measured cost before range optimization

Use `spatial_probe.py --baseline` to reproduce this configuration.

ThinkPad T14s Gen 1, Intel i7-10610U, iHD 26.1.5, FFmpeg 7.1.5, PyTorch 2.10.
Numbers are median **milliseconds per six-image batch**, lower is better.

| Image W × H | PyTorch CPU | FFmpeg CPU | VA-API | CPU replay | VA-API replay |
|---|---:|---:|---:|---:|---:|
| 56 × 28 | 0.94 | 231.24 | 260.79 | 36.58 | 52.03 |
| 224 × 112 | 10.54 | 373.30 | 386.54 | 119.89 | 179.51 |

PyTorch eager used one thread. Software FFmpeg used four decoder threads.
After one warmup the probe rotated six distinct inputs through every lane,
reversed execution order on alternate runs and checked every output against
PyTorch with zero tolerance. The FFmpeg and VA-API columns include input
packing, one process launch, decoding and output unpacking. Replay amortizes
one launch over 12 prepacked batches and takes the median of three trials.
On this driver, long hardware replays failed surface synchronization when
intermediates were discarded before download. Replay therefore downloads
every picture before selecting outputs. Ordinary calls download the final
picture only. Compilation and output checks are outside the timers.

The network emits 849 tile predictions including readout, taking 74 coded
pictures at 56 × 28 and 126 at 224 × 112. These measurements favor the CPU
for this model.
