# Recompiling DINO.mp4

On a ThinkPad T14s Gen 1, torch264 ran Dmitry Hrybov’s [DINO.mp4 photo model](https://github.com/dimentary/dino-mp4/tree/85f383ee52c3c075e0fc0847bf01b65906d5f1e6)
**1.42× faster for features, 1.79× for segmentation and 2.15× for all outputs**
on the Intel H.264 decoder. The six public outputs matched the released model
byte for byte on the tested inputs. The software decoder also improved.

## Same-laptop comparison

Intel Core i7-10610U with UHD Graphics, iHD 26.1.5, FFmpeg 7.1.5 and NumPy 2.3.5.
Each pair used the same inputs, runner and decoder. Columns show aggregate images/s
and median seconds per batch of six. The last column counts faster torch264 batches.

| Decoder | Outputs | Released images/s | torch264 images/s | Speedup | Median seconds, released → torch264 | Wins |
|---|---|---:|---:|---:|---:|---:|
| CPU | Features | 2.366 | 2.959 | 1.25× | 2.299 → 1.868 | 11/12 |
| CPU | Scene segmentation | 1.317 | 1.919 | 1.46× | 3.953 → 2.775 | 5/6 |
| CPU | All | 0.715 | 1.346 | 1.88× | 8.423 → 4.413 | 6/6 |
| Intel VA-API | Features | 2.350 | 3.331 | 1.42× | 2.549 → 1.779 | 12/12 |
| Intel VA-API | Scene segmentation | 1.403 | 2.515 | 1.79× | 4.296 → 2.380 | 6/6 |
| Intel VA-API | All | 0.575 | 1.239 | 2.15× | 10.432 → 4.800 | 6/6 |

The first run timed features and all outputs. The second repeated features and added
scene segmentation. Each run warmed up once per configuration, then rotated the six
photos through all six positions and alternated compiler order. Rates are total
images divided by total elapsed seconds with both feature runs pooled. No outliers
were removed. CPU feature speedups varied from 1.05× to 1.46× across the two runs.
The CPU still had higher absolute throughput for all outputs on this laptop.

The CPU path calls the author's unmodified `Program.predict` with eight threads.
The VA-API path requires hardware frames and downloads the selected pictures,
deinterleaving NV12 chroma for the same tensor reader. Both time packing from RGB
in memory, writing a temporary MP4, launching FFmpeg, decoding and extracting
outputs. File loading, previews, model loading, compilation and output checks
are outside the timer. The full program was used even for early readouts.

Each rotation was undone before checking the published SHA-256 digests. The
feature tensor and all five maps also matched across both builds and decoders on
a new batch of black, white, checkerboard, ramp and two seeded random images.
The integration test separately rebuilds the 56 × 112 × 8 scene score tensor
from its 32 tiles and checks the published digest on the original batch.
These tests cover the released photo network. They do not establish equivalence
on every possible input or performance on other decoders.

## What the compiler changes

| Program cost | Released | torch264 |
|---|---:|---:|
| Tile operations | 567,896 | 567,896 |
| Pictures through feature readout | 2,755 | 1,992 |
| Pictures through scene readout | 5,081 | 2,769 |
| Full pictures including input | 13,020 | 5,497 |
| H.264 slices after input | 609,849 | 157,575 |
| Full MP4 bytes | 33,163,756 | 29,954,446 |

* [dino_schedule.py](dino_schedule.py) keeps the original integer arithmetic,
  spatial neighborhoods, gather boundaries and output layouts. It groups independent
  operations across original picture boundaries and fills up to 128 flat tiles per
  picture. It favors sources at least four pictures old in the backbone and three
  in the heads so FFmpeg can process more pictures concurrently. The upstream
  allocator checks that live references fit in 16 pictures.
* [multislice.py](multislice.py) groups up to four equal-scale tiles in one B slice.
  Each references an explicit weight table. Unchanged displacements allow one
  explicit macroblock followed by 31 skips. This reduces header parsing and leaves
  fewer partly empty pictures for the decoder to process.
* The backend uses the author's graph, head attachment, reference allocator,
  spatial writer, MP4 container, input packing and runner. It supports the photo
  backbone and five heads. Tracking, temporal filtering and arbitrary PyTorch
  graphs are outside its scope. The narrow PyTorch FX backend is separate.

The original compiler rebuilt the released MP4 byte for byte. The final torch264
build matched the timed file and both JSON indexes. Its MP4 SHA-256 is
`a972edf8f6af3866ada2f208da2172e1904e586d5cbeadfcb0e2f10596cf345e`.

## Reproduce

Use Python 3.11+, NumPy and FFmpeg. Only use a trusted upstream checkout since
the compiler imports Python modules from it. Hrybov distilled the model from Meta DINOv3. See the
[upstream terms](https://github.com/dimentary/dino-mp4/blob/85f383ee52c3c075e0fc0847bf01b65906d5f1e6/DINO-LICENSE.md).
Use fresh output paths. **Avoid direct playback of the MP4. Intermediate pictures flash rapidly.**

```sh
work=$(mktemp -d)
git clone https://github.com/dimentary/dino-mp4.git "$work"/dino-mp4
git -C "$work"/dino-mp4 checkout 85f383ee52c3c075e0fc0847bf01b65906d5f1e6
python3 "$work"/dino-mp4/Compiler/build.py --out "$work"/dino-original
python3 dino_schedule.py "$work"/dino-mp4 "$work"/dino-optimized
python3 dino_bench.py "$work"/dino-mp4 "$work"/dino-optimized --vaapi --json "$work"/paired.json
python3 dino_bench.py "$work"/dino-mp4 "$work"/dino-optimized --tasks features scene --vaapi --json "$work"/repeat.json
DINO_SOURCE="$work"/dino-mp4 python3 -m unittest -v test_dino
python3 dino_probe.py "$work"/dino-mp4/Demo/Photos.mp4
```

For CPU only, omit `--vaapi` and skip `dino_probe.py`. Hardware mode uses `/dev/dri/renderD128`.
For a smaller feature-only program, add `--features` when compiling and use
`--tasks features` when benchmarking. Keep both JSON indexes beside the MP4.
Pass six different photos to `run.py` to fill the batch. Short batches repeat
the last input and discard padded outputs.
