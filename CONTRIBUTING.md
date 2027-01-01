# Contributing

Contributions are welcome. Private repositories require access to open a
pull request. See the [roadmap](ROADMAP.md) for small starting tasks.

## Local tests

Follow the [setup](README.md#try-it), then run the software suite.

```sh
python -m pip install -e '.[onnx]'
python -m unittest discover -v
```

The tests use generated tensors and FFmpeg. No training data or GPU is
required. For optional [VA-API tests](THROUGHPUT.md), install libva
development headers on an AVX2 machine, run `make`, then
`VAAPI=1 python -m unittest discover -v`. The [DINO.mp4 test](DINO.md)
requires a separate checkout.

## Pull requests

* Explain the experiment and include the command to reproduce it.
* For an operator, compare all six decoded lanes against quantized PyTorch.
  Cover odd shapes, boundary values and an unsupported case.
* For a benchmark, report device, versions, batch size and which costs
  you timed. Measure accuracy separately from decoder agreement.
* Keep weights, datasets, logs and generated streams out of Git. Use
  `measurements/` for local results. Credit sources and check redistribution rights.

For a bug report, include a small model, input shape, compiler report and
FFmpeg version. Remove private data first.
