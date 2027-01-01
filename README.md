# torch264

Compile small PyTorch networks into H.264 and H.265 bitstreams.
The decoder runs convolutions using motion compensation and weighted prediction.

## Try it

Use Python 3.11 to 3.14 and FFmpeg 7 or newer on Linux. CPU PyTorch works.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python demo.py
```

The first run downloads [UCI Optical Digits](https://doi.org/10.24432/C50P49),
trains an eight-layer classifier and caches it in `measurements/demo/`.
It compiles the model to H.264, runs six test images in parallel and checks
every output against quantized PyTorch. Run `python demo.py --vaapi` to require hardware decoding.

```text
H.264 software (189 pictures)
Labels       0 1 2 3 4 5
Predictions  0 1 2 3 4 9
All 3,840 values match quantized PyTorch.
```

The model misreads the 5. Both decoders reproduce that prediction.

## Compile your own model

The [float converter](DIGITS.md#convert-a-float-checkpoint) accepts `nn.Sequential`
stacks of stride-one, shape-preserving 1×1 or 3×3 convolutions with ReLU or
ReLU6. Supply representative inputs for calibration. Pooling, attention and
strided convolutions are unsupported.

## Results

Intel Core i7-10610U with UHD Graphics, FFmpeg 7.1.5. Higher is faster.

| Workload | Baseline | torch264 | Speedup |
|---|---:|---:|---:|
| [DINO.mp4 features](DINO.md) | 2.350 images/s | 3.331 images/s | 1.42× |
| DINO.mp4 segmentation | 1.403 images/s | 2.515 images/s | 1.79× |
| DINO.mp4 all outputs | 0.575 images/s | 1.239 images/s | 2.15× |

Both columns use the same Intel decoder. The baseline is Dmitry Hrybov's
[DINO.mp4](https://github.com/dimentary/dino-mp4). Our optional scheduler
reorders its integer graph. All six outputs matched on the tested inputs.

The [digit classifier](DIGITS.md) scored **96.38%** on 1,797 test images.
CPU PyTorch ran the float model at 29,141 images/s. Intel H.264 ran the
quantized model at 49 images/s.

## Limits

* [H.264 spatial compiler](SPATIAL.md) supports 1×1 and 3×3 convolutions,
  residual addition and clipped integer activations. The host handles pooling and classification.
* [H.265 and Main 10](RESULTS.md) support a narrower two-channel 1×1 graph.
* [Direct VA-API](THROUGHPUT.md) requires AVX2, libva development headers
  and H.264 Main decoding. Run `make` then `VAAPI=1 python -m unittest`.
  Software tests use `python -m unittest`.
* Avoid playing generated streams. Intermediate pictures can flash rapidly.

[MIT](LICENSE) · [Third-party credits](THIRD_PARTY.md) · [Cite torch264](CITATION.cff)
