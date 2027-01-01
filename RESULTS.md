# Decoder suitability on the ThinkPad T14s Gen 1

These measurements describe the **original FFmpeg runtime**. For the later
six-image direct H.264 runtime, see [THROUGHPUT.md](THROUGHPUT.md).

Both codecs execute integer arithmetic on this Intel decoder. For faster inference on this laptop,
the results favor native PyTorch. For reducing host CPU usage under a workload
that tolerates latency, measure offload on the actual application. HEVC Main 10
is worth targeting when an intermediate needs more than eight bits.

## PyTorch comparison

Tested on Intel i7-10610U with UHD Graphics and iHD 26.1.5, Fedora 43,
FFmpeg 7.1.5, PyTorch 2.10.0+cu128 (CPU only in this test), NumPy 2.3.5.
Times are median milliseconds per 256×256 two-channel input. Lower is better.

| Layers | Decoder target | Eager PyTorch | Pack input | Software replay | VA-API replay | Pack + one VA-API process |
|---:|---|---:|---:|---:|---:|---:|
| 2 | AVC Main | 0.188 | 0.489 | 0.929 | 1.120 | 168.3 |
| 2 | HEVC Main | 0.295 | 0.867 | 1.290 | 1.161 | 236.4 |
| 2 | HEVC Main 10 | 0.188 | 0.875 | 1.304 | 1.230 | 158.6 |
| 16 | AVC Main | 1.476 | 0.386 | 2.230 | 3.272 | 165.7 |
| 16 | HEVC Main | 1.547 | 0.442 | 3.128 | 3.422 | 197.7 |
| 16 | HEVC Main 10 | 1.655 | 1.024 | 6.436 | 4.691 | 172.1 |

Each row times the same computation on that row's inputs. The Main 10 input
uses the full 10-bit range. PyTorch ran 101 single-threaded, in-memory FP32
forwards with integer-valued weights and inputs. Software FFmpeg used four
decoder threads. Replay feeds a prebuilt stream of 600 inferences (five trials)
for two layers or 300 (three trials) for sixteen layers. Each stream cycles
through three different inputs. Replay includes one FFmpeg launch per stream,
pipe I/O and output retrieval, excluding packing and compilation. Single-shot
includes packing plus a new process for one inference. FFmpeg startup alone
took about 160 ms in a separate four-call check. This is a prototype runtime
comparison. A persistent native decoder could reduce overhead. The laptop
was live and timings varied between runs.

Each hidden layer emits two pictures, with two inputs and one final picture.
The two depths therefore cost five and 33 coded pictures. For two layers the
instruction payloads were 1,101 bytes (AVC), 65 (HEVC) and 62 (HEVC Main 10).
Raw input pictures dominated the roughly 197–246 kB streams. HEVC's smaller
instruction payload did little for speed here.

### Correctness

For all three targets and both network depths, all luma
samples in both inputs, every hidden channel and the final score matched
PyTorch exactly on three patterns in software and VA-API. The benchmark also
checks the final returned batch against PyTorch. The unit tests cover a
five-layer chain, clipping and rejects for unsupported inputs and operators.

### Precision

Across all 65,536 pairs of unsigned bytes x and y, computing
(x + y) − x with clipping after each step differed from y in 32,640 cases at
8 bits and zero cases at 10 bits. Each decoder exactly matched its explicitly
clipped PyTorch model. The difference arises when replacing a wider accumulator
with a narrow one. This diagnostic isolates saturation and says nothing about
accuracy on a trained dataset.

### Driver limitation

Selecting only the final surface before readback
failed with VA-API surface synchronization errors on sustained 33-picture
programs in all three formats. In an AVC diagnostic, requesting 24 or 64
extra surfaces still failed. Reading back every picture worked. The benchmark
therefore uses full readback before selecting the final plane for deeper
networks. Those transfer costs are included. The five-picture program selected
only the last surface. The underlying driver cause remains unresolved.

## Reproduce

```sh
python probe.py --batch 60
python probe.py --vaapi --batch 600
python probe.py --vaapi --batch 300 --layers 16 --runs 3
```

See the [DINO.mp4 comparison](DINO.md) for the separate photo model.
