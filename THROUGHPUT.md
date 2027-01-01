# Running the H.264 model on Intel video hardware

On the ThinkPad T14s Gen 1, the direct H.264 path beat the original
single-thread PyTorch baseline in arithmetic throughput. The compiler
also cut the tested network from 31 prediction pictures to 11. With that
rewrite, it beat the fastest tested eager version of the original network
even including host transfers. Giving PyTorch the same rewrite makes the
comparison much closer.

## What ran

The reference is the existing synthetic 16-layer pointwise Conv2d and
Hardtanh network from probe.py, with 2 input channels, 2 hidden channels,
and 1 output. It uses integer-valued FP32 samples in [0,255]. A prediction
is one saturated weighted sum producing one output sample. We count
samples rather than floating-point operations. Some weights are zero.

- The CPU submits H.264 Main slices directly through libva's VLD entry point.
  The decoder performs explicit weighted biprediction with spatial direct
  B-skip blocks. AVX2 code checks input values and converts and interleaves
  bytes on the way in and out. No FFmpeg process or video encoder is involved.
- Two decoded reference pictures are initialized once and updated for every
  batch. Twelve rotating output surfaces let independent submissions proceed.
  Each surface is synchronized before reuse and before returning from execution.
  Skipping those waits caused intermittent driver failures in development.
- For each channel, six distinct input images share one NV12 surface. Each
  2×2 luma block has one pixel from each of images 0–3. The two corresponding
  chroma bytes hold pixels from images 4 and 5. Each receives identical
  coefficients and independent input data. Zero motion and disabled deblocking
  keep these positions separate. This layout depends on pointwise operations.
- As in [Hrybov's benchmark](https://github.com/dimentary/dino-mp4/blob/main/benchmark.py),
  all six positions are rotated and verified. Each lane covers all 65,536 byte
  pairs. The test checks every intermediate against the corresponding arithmetic,
  checks distinct final images, and compares the result with the original
  PyTorch network. Timings use fresh random tensors. All timed outputs are
  checked exactly outside the clock.
- The optimizer first tries to remove single-source predictions. Then it
  composes short sequences of affine operations into pairs of predictions.
  It rejects rewrites violating reference or coefficient limits. Ignoring
  intermediate clips is generally unsafe. Every accepted change must preserve
  the final answer on the entire two-byte input domain. The table is an
  offline equivalence check only. No lookup table is used at inference.

## Original model compared with the compiler

Median milliseconds per image in batches of six. The fastest PyTorch column
takes the lowest median from 15 eager CPU configurations. Core includes
submission and completion of all prediction pictures, with inputs resident.
Full also includes validation, packing, upload, readback, unpacking and
returning a new float32 tensor. Compilation and context initialization are
one-time costs outside both timings.

| Side | Seed | PyTorch 1 thread | Fastest PyTorch | 31 core | 31 full | 11 core | 11 full | Fastest PyTorch time / 11 full |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 256 | 2027 | 1.924 | 0.911 | 1.038 | 1.160 | 0.405 | 0.511 | 1.78× |
| 256 | 31719 | 1.681 | 0.913 | 1.048 | 1.161 | 0.398 | 0.513 | 1.78× |
| 512 | 2027 | 9.995 | 2.673 | 3.844 | 4.460 | 1.439 | 1.936 | 1.38× |

For the original 31 predictions at 256², the decoder sustained 1.94–1.96
billion prediction samples/s versus 1.06–1.21 billion for single-thread
PyTorch. Multithreaded PyTorch reached 2.23 billion. The compiler wins on
completed images by eliminating work. We never credit an 11-picture run with
31 pictures of executed arithmetic.

The PyTorch sweep includes 1 thread with default settings, 2/4/8 threads
using native NCHW or oneDNN-enabled channels-last, plus 1/2/4/8 threads
with in-place activation and oneDNN disabled for both full batches and
serial calls over the six images. The fastest variants used in-place
activation at 4 or 8 threads for 256² and serial calls with 4 threads for 512².

## Same reduced arithmetic on both devices

matched.py gives eager PyTorch the same 11 predictions as the video decoder.
It reuses scratch tensors, uses torch.add with alpha where possible, and
tests both six-image batches and six individual calls with 1/2/4/8 threads.
Both paths produce the same float32 output as the unmodified model.

| Side | Seed | Best PyTorch ms/image | H.264 core ms/image | H.264 full ms/image | CPU / core rate in billions of samples/s |
|---:|---:|---:|---:|---:|---:|
| 256 | 2027 | 0.490 | 0.393 | 0.511 | 1.47 / 1.83 |
| 256 | 31719 | 0.281 | 0.409 | 0.521 | 2.56 / 1.76 |
| 512 | 2027 | 1.358 | 1.427 | 2.026 | 2.12 / 2.02 |
| 512 | 31719 | 1.293 | 1.426 | 1.929 | 2.23 / 2.02 |
| 1024 | 2027 | 14.304 | 5.527 | 8.333 | 0.81 / 2.09 |
| 1024 | 31719 | 13.403 | 5.454 | 8.482 | 0.86 / 2.11 |

The best CPU used four threads, in a batch of six at 256 and one image
at a time at 512 and 1024. The 256 arithmetic win varied between runs.
At 512 the best eager implementation won both comparisons. At 1024, H.264
beat the fastest whole-image CPU variant by 2.46–2.59× in compute throughput
and 1.58–1.72× with transfers. These numbers include exactly 11 predictions
per pixel on each path.

### Cache locality changes the winner

At 1024² the pointwise graph can run on independent strips. I repeated the
matched benchmark with CPU strips of 32, 64 and 128 rows, trying 1, 2, 4
and 8 threads. The CPU writes directly into a single full output tensor.
The fastest configuration was four threads on 128-row strips in both runs.

| Seed | Fastest strip CPU ms/image | H.264 core ms/image | H.264 full ms/image | CPU / core rate in billions of samples/s |
|---:|---:|---:|---:|---:|
| 2027 | 4.254 | 5.510 | 7.761 | 2.71 / 2.09 |
| 31719 | 4.241 | 5.401 | 7.613 | 2.72 / 2.14 |

The hardware wins against the original baseline and against whole-image
PyTorch on large tensors. The fastest tiled CPU implementation wins on the
same arithmetic. The substantial change with tiling is consistent with a
CPU working-set effect. We did not measure hardware cache counters.

## Measurement protocol and limits

Test machine was a ThinkPad T14s Gen 1, Core i7-10610U (4 cores, 8 logical
CPUs), Intel UHD Graphics, iHD 26.1.5, VA-API 1.22, PyTorch 2.10.0+cu128
on CPU and NumPy 2.3.5. All comparisons ran on the same live laptop.

Two warmup batches per configuration per block preceded each timed block.
The scripts shuffle configuration order and use the same fresh inputs per
block for all methods. At 256 and 512, medians cover 49 batches (seven
blocks of seven). At 1024, medians cover 15 batches (three blocks of five)
per configuration per seed. Each batch contains six distinct images.
Every batch produces all six results. Splitting a CPU batch includes
returning the results as one tensor. Reported per-image times divide
elapsed batch time by six. Multiply by six for batch latency.

A prediction rate is the number of executed output pictures times pixels
per input divided by elapsed time per input. It is a logical arithmetic
rate, independent of hardware instruction count. CPU and GPU frequency,
other activity and caches can affect these measurements. No power,
training, classification quality, PyTorch Inductor, custom CPU kernels,
or general-purpose inference speed was measured. This is an artificial
pointwise network. It has no spatial mixing, floating-point weights,
normalization or attention. Its images/s cannot be compared with
DINO.mp4 feature extraction or segmentation.

## Reproduction

Build and test as described in [README.md](README.md). Run comparisons
sequentially with the laptop otherwise idle. Pass --json with a fresh path
outside Git to save every per-batch observation. In matched.py, keys
(0, 0) and (0, 6) denote core and full VA-API. Positive keys give the
thread count and images per call, or rows per strip with --strips.

```sh
python3 throughput.py --side 256 --extra-cpu --seed 2027
python3 throughput.py --side 512 --extra-cpu --seed 2027
python3 throughput.py --side 256 --extra-cpu --seed 31719
for seed in 2027 31719
do
    python3 matched.py --side 256 --seed "$seed"
    python3 matched.py --side 512 --seed "$seed"
    python3 matched.py --side 1024 --rounds 3 --samples 5 --seed "$seed"
    python3 matched.py --side 1024 --rounds 3 --samples 5 --seed "$seed" --strips
done
```
