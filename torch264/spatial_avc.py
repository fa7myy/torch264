"""H.264 Main profile byte arithmetic on six 4:2:0 sample positions."""

import heapq
import subprocess
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import torch

from .codec import align, nal, se, ue


@dataclass(frozen=True)
class Ref:
    index: int
    dx: int = 0
    dy: int = 0


@dataclass(frozen=True)
class Prediction:
    left: Ref
    right: Ref
    a: int
    b: int
    bias: int
    divisor: int


def headers(width, height):
    # 16-bit frame numbers, picture order type 2, up to 16 reference pictures.
    sps = (
        ue(0)
        + ue(12)
        + ue(2)
        + ue(16)
        + "0"
        + ue(width // 16 - 1)
        + ue(height // 16 - 1)
        + "1100"
    )
    pps = "1100111001" + 3 * se(0) + "100"
    return nal(b"\x67", bytes([77, 0, 50]) + align(sps + "1")) + nal(
        b"\x68", align(pps + "1")
    )


def pcm(y, u, v, idx=0):
    def blocks(a, n):
        h, w = a.shape
        return a.reshape(h // n, n, w // n, n).transpose(0, 2, 1, 3).reshape(-1, n * n)

    records = np.empty((y.size // 256, 386), np.uint8)
    records[:, :2] = np.frombuffer(align(ue(25)), np.uint8)
    records[:, 2:258] = blocks(y, 16)
    records[:, 258:322] = blocks(u, 8)
    records[:, 322:] = blocks(v, 8)
    head = ue(0) + ue(2) + ue(0) + f"{idx:016b}"
    head += ("0" if idx else ue(0) + "00") + se(0) + ue(1) + ue(25)
    return nal(
        b"\x41" if idx else b"\x65", align(head) + records.tobytes()[2:] + b"\x80"
    )


def predict(i, first, count, left, right, weights, bias, divisor, victim):
    """One horizontal bi-predicted run per slice. Whole-cell shifts preserve lanes."""
    bits = ue(first) + ue(1) + ue(0) + f"{i:016b}" + "00"
    for ref, _, _ in (left, right):
        bits += "1" + ue(0) + ue(i - ref - 1) + ue(3)
    # Weighted bi-prediction divides by 2^(denom+1).
    denom = {1: 0, 16: 3, 32: 4}[divisor]
    bits += ue(denom) * 2
    for w in weights:
        pair = se(2 * w if divisor == 1 else w) + se(bias)
        bits += "1" + pair + "1" + pair * 2
    bits += "0" if victim is None else "1" + ue(1) + ue(i - victim - 1) + ue(0)
    bits += se(0) + ue(1)
    mb = ue(0) + ue(3)
    for _, dx, dy in (left, right):
        mb += se(8 * dx) + se(8 * dy)
    # Remaining macroblocks predict the same motion from their left neighbor.
    bits += mb + ue(0) + (ue(0) + ue(3) + "11111") * (count - 1)
    return nal(b"\x41", align(bits + "1"))


@dataclass(frozen=True)
class Layout:
    tw: int
    th: int
    cols: int
    rows: int

    @property
    def width(self):
        return self.tw * self.cols

    @property
    def height(self):
        return self.th * self.rows

    def origin(self, slot):
        return slot % self.cols * self.tw, slot // self.cols * self.th

    def region(self, slot, h, w):
        x, y = self.origin(slot)
        return (slice(y + 1, y + 1 + h), slice(x + 1, x + 1 + w))


def packed_shape(shape, sampling):
    n, c, h, w = shape
    if sampling == "identity":
        return tuple(shape)
    if sampling == "pool":
        return n, 4 * c, h // 2, w // 2
    if sampling in ("even", "phases"):
        return n, c if sampling == "even" else 4 * c, (h + 1) // 2, (w + 1) // 2
    raise ValueError("Unknown input sampling")


@dataclass(frozen=True)
class Program:
    shape: tuple
    outputs: tuple
    layout: Layout
    pictures: int
    operations: int
    instructions: bytes
    input_max: int = 255
    sampling: str = "identity"

    @property
    def output_shape(self):
        batch, _, h, w = packed_shape(self.shape, self.sampling)
        return (batch, len(self.outputs), h, w)

    def pack(self, x):
        if tuple(x.shape) != self.shape or x.dtype != torch.float32:
            raise ValueError(f"Expected float32 {self.shape}")
        data = x.detach().cpu().numpy()
        if not (
            (data >= 0) & (data <= self.input_max) & (data == np.floor(data))
        ).all():
            raise ValueError(f"Expected integral samples in [0,{self.input_max}]")
        _, c, h, w = packed_shape(self.shape, self.sampling)
        if self.sampling == "even":
            data = data[:, :, ::2, ::2]
        elif self.sampling != "identity":
            # Interleave the four parity classes as channel-major tiles.
            # The final odd column/row is zero padded for convolution and
            # discarded for pooling. No reduction runs on the host.
            grid_data = np.zeros((6, c, h, w), np.uint8)
            for dy in range(2):
                for dx in range(2):
                    part = data[:, :, dy : 2 * h : 2, dx : 2 * w : 2]
                    grid_data[:, 2 * dy + dx :: 4, : part.shape[2], : part.shape[3]] = (
                        part
                    )
            data = grid_data
        grid = self.layout
        planes = np.zeros((6, grid.height, grid.width), np.uint8)
        for i in range(c):
            planes[(slice(None), *grid.region(i, h, w))] = data[:, i]
        mx, my = grid.origin(c)
        planes[:, my : my + grid.th, mx : mx + grid.tw] = 255
        planes[(slice(None), *grid.region(c, h, w))] = 0
        y = (
            planes[:4]
            .reshape(2, 2, grid.height, grid.width)
            .transpose(2, 0, 3, 1)
            .reshape(2 * grid.height, 2 * grid.width)
        )
        return (
            headers(y.shape[1], y.shape[0])
            + pcm(y, planes[4], planes[5])
            + self.instructions
        )

    def __call__(self, x, *, hardware=False):
        return self.decode(self.pack(x), hardware=hardware)[0]

    def decode(self, data, *, hardware=False, batches=1):
        """Decode one or more concatenated, independently packed batches."""

        opts = ["-threads", "4"]
        vf = [f"select=eq(mod(n\\,{self.pictures})\\,{self.pictures - 1})"]
        if hardware:
            opts = [
                "-hwaccel",
                "vaapi",
                "-hwaccel_device",
                "/dev/dri/renderD128",
                "-hwaccel_output_format",
                "vaapi",
            ]
            vf += ["hwdownload", "format=nv12"]
            # Intel iHD can lose surface synchronization during long replays
            # if intermediate pictures are dropped before hwdownload.
            if batches > 1:
                vf.append(vf.pop(0))
        raw = subprocess.check_output(
            [
                "ffmpeg",
                "-v",
                "error",
                "-xerror",
                *opts,
                "-f",
                "h264",
                "-i",
                "-",
                "-vf",
                ",".join(vf),
                "-fps_mode",
                "passthrough",
                "-f",
                "rawvideo",
                "-",
            ],
            input=data,
        )
        g = self.layout
        n = g.height * g.width
        a = np.frombuffer(raw, np.uint8).reshape(batches, 6 * n)
        y = (
            a[:, : 4 * n]
            .reshape(-1, g.height, 2, g.width, 2)
            .transpose(0, 2, 4, 1, 3)
            .reshape(-1, 4, g.height, g.width)
        )
        uv = (
            a[:, 4 * n :].reshape(-1, g.height, g.width, 2).transpose(0, 3, 1, 2)
            if hardware
            else a[:, 4 * n :].reshape(-1, 2, g.height, g.width)
        )
        planes = np.concatenate([y, uv], axis=1)
        _, _, h, w = self.output_shape
        return torch.from_numpy(
            np.stack(
                [
                    planes[(slice(None), slice(None), *g.region(i, h, w))]
                    for i in self.outputs
                ],
                axis=2,
            )
        ).float()


def schedule(ops, out):
    # Drop dead expressions and pack independent instructions by DAG depth.
    needed = {x.index for x in out}
    for i in reversed(range(len(ops))):
        op = ops[i]
        if i in needed and op is not None:
            needed.update([op.left.index, op.right.index])
    levels = defaultdict(list)
    depths = {}
    for i, op in enumerate(ops):
        if op is None:
            depths[i] = 0
            levels[0].append(i)
        elif i in needed:
            depth = 1 + max(depths[op.left.index], depths[op.right.index])
            depths[i] = depth
            levels[depth].append(i)
    # Copy all distinct outputs into one readback picture.
    final_level = max(depths.values()) + 1
    for ref in dict.fromkeys(out):
        levels[final_level].append(len(ops))
        ops.append(Prediction(ref, ref, 1, 0, 0, 1))
    return [levels[i] for i in range(len(levels))]


def pack_frames(ops, levels, capacity):
    # Ready instructions with low IDs tend to belong to the same output
    # channel. Finish those reductions first to shorten picture lifetimes.
    users = defaultdict(list)
    pending = {}
    ready = []
    for level in levels[1:-1]:
        for k in level:
            op = ops[k]
            inputs = {r.index for r in (op.left, op.right) if ops[r.index] is not None}
            for ref in inputs:
                users[ref].append(k)
            pending[k] = len(inputs)
            if not inputs:
                heapq.heappush(ready, k)
    frames = [levels[0]]
    while ready:
        frame = [heapq.heappop(ready) for _ in range(min(capacity, len(ready)))]
        frames.append(frame)
        for k in frame:
            for child in users[k]:
                pending[child] -= 1
                if pending[child] == 0:
                    heapq.heappush(ready, child)
    frames.append(levels[-1])
    return frames


def allocate(ops, frames, capacity):
    """Manage the 16-picture decoded picture buffer, compacting sparse pictures."""
    last = {}
    for step, frame in enumerate(frames[1:], 1):
        for k in frame:
            for ref in (ops[k].left, ops[k].right):
                last[ref.index] = step

    live = {0: frames[0]}
    i = 1
    for step, frame in enumerate(frames[1:], 1):
        victim = None
        if len(live) == 16:
            # Memory management operations release a reference *after* reads.
            victim = min(
                (
                    p
                    for p, keys in live.items()
                    if all(last.get(k, 0) <= step for k in keys)
                ),
                default=None,
            )
            if victim is None:
                # All pictures survive this step. Combine the two sparsest
                # ones, retiring one during the copy and one during the step.
                keep = {
                    p: [k for k in keys if last.get(k, 0) >= step]
                    for p, keys in live.items()
                }
                a, b = sorted(keep, key=lambda p: (len(keep[p]), p))[:2]
                moved = keep[a] + keep[b]
                if len(moved) > capacity:
                    raise ValueError(
                        f"Cannot compact 16 live H.264 pictures at frame {i}"
                    )
                yield moved, a, True
                del live[a]
                live[i] = moved
                i += 1
                victim = b
            del live[victim]
        yield frame, victim, False
        live[i] = frame
        i += 1


def canvas_limits(h, w):
    # Each tile has a one-pixel halo on both sides, aligned to eight.
    tw, th = ((n + 9) // 8 * 8 for n in (w, h))
    return tw, th, 1024 // tw, 248 // th


def emit(ops, out, shape, input_max=255):
    levels = schedule(ops, out)
    _, _, h, w = shape
    tw, th, max_cols, max_rows = canvas_limits(h, w)
    if max_cols * max_rows < max(len(levels[0]), len(levels[-1])):
        raise ValueError("Input or output exceeds the H.264 tile canvas")
    peak = max(map(len, levels))
    cols = min(max_cols, peak)
    rows = min(max_rows, (peak + cols - 1) // cols)
    grid = Layout(tw, th, cols, rows)
    cap = cols * rows
    frames = pack_frames(ops, levels, cap)
    loc = {k: (0, *grid.origin(j)) for j, k in enumerate(frames[0])}
    chunks = []
    for i, (frame, victim, copy) in enumerate(allocate(ops, frames, cap), 1):
        if i >= 65536:
            raise ValueError("Frame number overflow")
        for row in range(rows):
            for strip in range(th // 8):
                first = (row * th // 8 + strip) * (grid.width // 8)
                for col in range(cols):
                    slot = row * cols + col
                    if slot >= len(frame):
                        # Fill the rest of this row from the previous picture.
                        dummy = (i - 1, 0, 0)
                        chunks.append(
                            predict(
                                i,
                                first,
                                (cols - col) * tw // 8,
                                dummy,
                                dummy,
                                (1, 0),
                                0,
                                1,
                                victim,
                            )
                        )
                        break
                    key = frame[slot]
                    if copy:
                        src = Ref(key)
                        op = Prediction(src, src, 1, 0, 0, 1)
                    else:
                        op = ops[key]
                    x, y = grid.origin(slot)

                    def source(ref):
                        picture, u, v = loc[ref.index]
                        return picture, u - x + ref.dx, v - y + ref.dy

                    chunks.append(
                        predict(
                            i,
                            first,
                            tw // 8,
                            source(op.left),
                            source(op.right),
                            (op.a, op.b),
                            op.bias,
                            op.divisor,
                            victim,
                        )
                    )
                    first += tw // 8
        # Commit new addresses only after every read of the old ones.
        loc.update({k: (i, *grid.origin(j)) for j, k in enumerate(frame)})
    slots = {ref: i for i, ref in enumerate(dict.fromkeys(out))}
    return Program(
        shape,
        tuple(slots[r] for r in out),
        grid,
        i + 1,
        sum(map(len, frames[1:])),
        b"".join(chunks),
        input_max,
    )
