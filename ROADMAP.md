# Roadmap

The [compiler](RESEARCH.md) supports calibrated H.264 stacks, identity
skips, hybrid FX execution, a limited ONNX importer and decoder-aware
fine-tuning. H.265 remains limited to pointwise graphs.

## Good first contributions

* Add an ONNX Conv, BatchNormalization and Clip test. Compare float output
  with ONNX ReferenceEvaluator and decoded bytes with quantized PyTorch.
* Add a cost summary that ranks hybrid regions by pictures and instruction
  bytes. Check totals against the per-region reports.
* Test another FFmpeg or VA-API version. Record software and hardware
  agreement on six distinct inputs and include the driver version.

## Research priorities

1. Reduce process startup and intermediate readback. Benchmark a persistent
   spatial runtime on the same inputs as the current FFmpeg path.
2. Group adjacent hybrid regions and measure the accuracy and latency cost of
   each CPU boundary on a larger labeled evaluation set.
3. Explore signed inputs and projection shortcuts. Require exact agreement
   with the integer reference before comparing model quality.
