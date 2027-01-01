# Benchmarks

Intel i7-10610U, UHD Graphics, iHD 26.1.5, FFmpeg 7.1.5 and PyTorch 2.10.
Omit `--vaapi` for software decoding. Avoid playing generated streams.
Intermediate pictures can flash rapidly.

## Optical Digits

| Model | Correct out of 1,797 | Accuracy | Images/s |
|---|---:|---:|---:|
| Float PyTorch, one CPU thread | 1,748 | 97.27% | 29,141 |
| H.264 software | 1,732 | 96.38% | 67.24 |
| Intel H.264 | 1,732 | 96.38% | 48.93 |
| Intel H.264 after three fine-tuning epochs | 1,737 | 96.66% | Unmeasured |

Both decoders matched all 1,150,080 quantized class scores before fine-tuning.
Timings include packing, FFmpeg startup, readback and classification for
36 images per call. Run the [demo](README.md#try-it) first.

```sh
d=measurements/demo
python validate.py "$d/digits.zip" "$d/mobile.pt" --vaapi
python measure_digits.py "$d/digits.zip" "$d/mobile.pt" --vaapi
python finetune_digits.py --vaapi
```

## MobileNetV2

Only selected depthwise blocks ran on H.264. The remaining layers ran on CPU.
Rates cover three timed batches of six images, including transfers and startup.

| Blocks | Float CPU images/s | Hybrid software images/s | Hybrid VA-API images/s | Top-1 agreement with float |
|---|---:|---:|---:|---:|
| `features.7.conv.1.0` | 46.01 | 10.74 | 7.29 | 6/6 |
| Seven selected automatically | 38.48 | 1.87 | 1.33 | 5/6 |

Both decoders matched all 6,000 quantized reference logits in each run.
The six evaluation images are too few to estimate ImageNet accuracy.

```sh
python -m pip install '.[mobile]'
python mobilenet.py --rounds 3 --vaapi
python mobilenet.py --auto --rounds 3 --vaapi
```

## DINO.mp4

The [scheduler](dino_schedule.py) reduced the photo program from 13,020
to 5,497 pictures. Both schedules ran on the same Intel H.264 decoder.
We rotated six photos through all positions and checked the published
output hashes. Timings include packing, MP4 writing, FFmpeg and readback.

| Workload | Original images/s | torch264 images/s | Speedup |
|---|---:|---:|---:|
| Features | 2.350 | 3.331 | 1.42× |
| Segmentation | 1.403 | 2.515 | 1.79× |
| All outputs | 0.575 | 1.239 | 2.15× |

These commands run [third-party code](THIRD_PARTY.md) from a pinned checkout.

```sh
work=$(mktemp -d)
git clone https://github.com/dimentary/dino-mp4.git "$work/dino"
git -C "$work/dino" checkout 85f383ee52c3c075e0fc0847bf01b65906d5f1e6
python dino_schedule.py "$work/dino" "$work/optimized"
python dino_bench.py "$work/dino" "$work/optimized" --vaapi
python dino_bench.py "$work/dino" "$work/optimized" --tasks features scene --vaapi
```

## Pointwise kernels

At 1024×1024 with the same 11 predictions per pixel, tiled CPU PyTorch
took 4.25 ms per image and direct H.264 took 7.76 ms including transfers.
The direct runtime requires AVX2, libva headers and VA-API.

```sh
python probe.py --batch 60
make
python matched.py --side 1024 --rounds 3 --samples 5 --seed 2027 --strips
```
