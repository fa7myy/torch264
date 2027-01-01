"""Run compiled PyTorch layers through FFmpeg and check integer outputs."""
import argparse
import statistics
import subprocess
import time

import numpy as np
import torch
from torch import nn

from codec import SIDE
from compiler import compile_model, DEPTH


def network(depth, layers=2):
    # Two feature channels, followed by one score. Includes signed weights,
    # positive/negative biases, both clipping boundaries and reference reuse.
    net = nn.Sequential(nn.Conv2d(2, 2, 1), nn.Hardtanh(0, 2**depth-1),
                        nn.Conv2d(2, 1, 1), nn.Hardtanh(0, 2**depth-1))
    with torch.no_grad():
        net[0].weight.copy_(torch.tensor([[1, -1], [-1, 2]]).view(2, 2, 1, 1))
        net[0].bias.copy_(torch.tensor([16, -32]))
        net[2].weight.copy_(torch.tensor([[2, -1]]).view(1, 2, 1, 1))
        net[2].bias.fill_(4)
        if not 2 <= layers <= 127:
            raise ValueError("Choose 2..127 layers")
        # Extra pointwise mixing stages exercise reuse of reference slots.
        for i in range(layers - 2):
            layer = nn.Conv2d(2, 2, 1)
            layer.weight.copy_(torch.tensor([[0, 1], [1, -1]]).view(2, 2, 1, 1))
            layer.bias.copy_(torch.tensor([4, 32 + 4 * (i % 8)]))
            net.insert(-2, layer)
            net.insert(-2, nn.Hardtanh(0, 2**depth-1))
    return net.eval()


def decode(program, data, hardware, final_only=False):
    opts = ['-threads', '4']
    filters = []
    if final_only:
        filters.append(f'select=eq(mod(n\\,{len(program.ops)+2})\\,{len(program.ops)+1})')
    if hardware:
        opts = ['-hwaccel', 'vaapi', '-hwaccel_device', '/dev/dri/renderD128',
                '-hwaccel_output_format', 'vaapi']
        filters += ['hwdownload', 'format=nv12' if program.depth == 8 else 'format=p010le']
        # On Intel iHD 26.1.5, long runs dropping 32 of 33 VA surfaces
        # before synchronizing can fail. Read back before discarding instead.
        if final_only and len(program.ops) > 3:
            filters.append(filters.pop(0))
    stream = 'h264' if program.target == 'avc' else 'hevc'
    cmd = ['ffmpeg', '-v', 'error', '-xerror', *opts, '-f', stream, '-i', '-']
    if filters:
        cmd += ['-vf', ','.join(filters)]
    raw = subprocess.check_output(cmd + ['-fps_mode', 'passthrough', '-f', 'rawvideo', '-'],
                                  input=data)
    planes = np.frombuffer(raw, np.uint8 if program.depth == 8 else np.uint16)
    planes = planes.reshape(-1, SIDE*3//2, SIDE)[:, :SIDE]
    if hardware and program.depth == 10:
        planes = planes >> 6
    return planes


def timed(fn, repeats, batch=1):
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        result = fn()
        samples.append(1000 * (time.perf_counter() - start) / batch)
    return result, round(statistics.median(samples), 4)


@torch.inference_mode()
def check(target, hardware, batch, runs, layers):
    depth = DEPTH[target]
    model = network(depth, layers)
    program = compile_model(model, target)
    rng = torch.Generator().manual_seed(42)
    x = torch.randint(2**depth, (1, 2, SIDE, SIDE), generator=rng).float()
    # Vary inputs with frozen instructions. Include a hard boundary pattern.
    inputs = [x, x.flip(1), (x % 2) * (2**depth - 1)]
    modes = [False, True] if hardware else [False]
    streams, outputs = [], []
    for sample in inputs:
        stages = [sample]
        for i in range(0, len(model), 2):
            stages.append(model[i:i+2](stages[-1]))
        result = model(sample)
        torch.testing.assert_close(stages[-1], result, rtol=0, atol=0)
        expected = torch.cat(stages, dim=1)[0].numpy()
        data = program.pack(sample)
        for hw in modes:
            np.testing.assert_array_equal(decode(program, data, hw), expected)
        streams.append(data)
        outputs.append(result[0, 0].numpy())
    print(target, f'exact on all {len(program.ops)+2} planes x three inputs;', len(program.instructions),
          'instruction bytes;', len(streams[0]), 'total bytes', flush=True)
    _, model_ms = timed(lambda: model(x), 101)
    _, pack_ms = timed(lambda: program.pack(x), runs)
    payload = b''.join(streams[i % len(inputs)] for i in range(batch))
    expected = np.stack([outputs[i % len(inputs)] for i in range(batch)])
    print('ms per input: torch', model_ms, 'pack', pack_ms, flush=True)
    for hw in modes:
        def infer():
            return decode(program, program.pack(x), hw, True)
        out, full_ms = timed(infer, runs)
        np.testing.assert_array_equal(out, expected[:1])
        out, replay_ms = timed(lambda: decode(program, payload, hw, True), runs, batch)
        np.testing.assert_array_equal(out, expected)
        print('vaapi' if hw else 'software', 'pack + decode', full_ms,
              'prepacked replay', replay_ms, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--vaapi', action='store_true')
    parser.add_argument('--batch', type=int, default=60)
    parser.add_argument('--runs', type=int, default=5)
    parser.add_argument('--layers', type=int, default=2)
    parser.add_argument('--target', choices=DEPTH)
    args = parser.parse_args()
    torch.set_num_threads(1)
    for codec in ([args.target] if args.target else DEPTH):
        check(codec, args.vaapi, args.batch, args.runs, args.layers)
