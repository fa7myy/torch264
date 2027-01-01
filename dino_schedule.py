"""Schedule the published DINO.mp4 integer graph for fewer H.264 pictures."""

import argparse
import collections
from contextlib import contextmanager
import hashlib
import heapq
import json
from pathlib import Path
import sys

import numpy as np
from multislice import FLAT_CAPACITY, pack_flat


HEADS = ("scene", "indoor", "outdoor", "sal", "macro")


def load_graph(source, heads):
    # Upstream uses top-level imports. Use one trusted checkout per process.
    compiler = str(source / "Compiler")
    if compiler not in sys.path:
        sys.path.insert(0, compiler)
    import build
    import circuit

    g = circuit.Circuit.load(source / "Compiler/backbone.npz")
    outputs = {"z": g.out["semantic"]}
    for name in heads:
        result = build.attach(g, name)
        outputs[name] = result["out"]
        if name == "scene":
            outputs["logits"] = result["scores"]
    g.out = outputs
    g.spatial = {int(v[0] // circuit.STRIDE) for v in outputs.values()}
    return g


def pinned(g):
    from circuit import STRIDE

    fixed = set(g.spatial)
    for i, (name, rows) in enumerate(zip(g.labels, g.frames)):
        if i < 2:
            continue
        if name.endswith("/gather"):
            fixed.add(i)
        # Shifted accesses need the original neighborhood and padding.
        for j in (0, 3):
            for ref in rows[(rows[:, j + 1] != 0) | (rows[:, j + 2] != 0), j]:
                fixed.add(int(ref // STRIDE))
    return fixed


def schedule(g):
    """List-schedule the original DAG, preserving spatial and output frames.

    Gather barriers bound the number of live reductions. Shorter lookahead
    in the heads keeps their wider dependency sets within the 16-frame DPB.
    """
    capacity = FLAT_CAPACITY
    import circuit

    stride = circuit.STRIDE
    fixed = pinned(g)
    backbone_end = int(g.out["z"][0]) // stride
    # Each row is [src0, dx0, dy0, src1, dx1, dy1, w0, w1, bias, divisor].
    # Map original picture * stride + slot to the new register number.
    dst = np.full(len(g.frames) * stride, -1, np.int32)
    dst[: 2 * stride] = np.arange(2 * stride)
    h = circuit.Circuit()
    h.consts = g.consts
    data = {}
    users = collections.defaultdict(list)
    missing = {}
    ready = []

    def emit(keys, rows):
        # No value computed in this picture is visible to its peers.
        sources = dst[rows[:, [0, 3]]]
        if sources.min() < 0:
            raise ValueError("Unresolved source")
        rows[:, [0, 3]] = sources
        dst[keys] = len(h.frames) * stride + np.arange(len(keys))
        h.frames.append(rows)
        h.labels.append(g.labels[keys[0] // stride])

    def flush(end):
        # Giving the decoder independent rows of work lets FFmpeg use its
        # frame threads. If older sources run out, fill from the newest ones.
        lag = 4 if end <= backbone_end else 3
        while ready:
            keys = []
            delayed = []
            while ready and len(keys) < capacity:
                k = heapq.heappop(ready)
                row = data[k]
                newest = int(max(dst[row[0]], dst[row[3]])) // stride
                if len(h.frames) - newest < lag:
                    delayed.append(k)
                else:
                    keys.append(k)
            n = capacity - len(keys)
            keys.extend(delayed[:n])
            for k in delayed[n:]:
                heapq.heappush(ready, k)
            # Adjacent equal denominators can share a prediction table.
            keys.sort(key=lambda k: (data[k][9], data[k][6], data[k][7], data[k][8]))
            emit(keys, np.array([data[k] for k in keys], np.int32))
            for k in keys:
                for child in users[k]:
                    missing[child] -= 1
                    if missing[child] == 0:
                        heapq.heappush(ready, child)
        if any(missing.values()):
            raise ValueError("Unresolved tile dependencies at a scheduling barrier")
        data.clear()
        users.clear()
        missing.clear()

    for i, rows in enumerate(g.frames[2:], 2):
        if i in fixed:
            flush(i)
            emit(i * stride + np.arange(len(rows)), rows.copy())
            continue
        for j, row in enumerate(rows.tolist()):
            k = i * stride + j
            data[k] = row
            missing[k] = 0
            for ref in (row[0], row[3]):
                if ref in data:
                    users[ref].append(k)
                    missing[k] += 1
            if not missing[k]:
                heapq.heappush(ready, k)
    flush(len(g.frames))
    if h.count() != g.count():
        raise ValueError("Lost an instruction while scheduling")
    h.out = {key: dst[v] for key, v in g.out.items()}
    h.spatial = {int(v[0] // stride) for v in h.out.values()}
    # Keep the public backbone feature frame in upstream atlas.layout.
    h.out["semantic"] = h.out["z"]
    return h


@contextmanager
def full_canvas(atlas):
    # The photo model needs no display overlay. Restore the upstream module
    # for callers using the original compiler in the same Python process.
    original = atlas.LINEARS
    atlas.LINEARS = tuple(range(FLAT_CAPACITY))
    atlas.positions.cache_clear()
    try:
        yield
    finally:
        atlas.LINEARS = original
        atlas.positions.cache_clear()


def compile_model(source, folder, heads):
    if folder.exists():
        raise FileExistsError(folder)
    g = load_graph(source, heads)
    import atlas
    import avc
    import circuit
    import native
    import packing

    h = schedule(g)
    print(
        "Tiles",
        g.count(),
        h.count(),
        "pictures",
        len(g.frames),
        len(h.frames),
        flush=True,
    )
    with full_canvas(atlas):
        flags = atlas.layout(h)
        if any(
            len(row) > circuit.CAP and not flags[i]
            for i, row in enumerate(h.frames[2:], 2)
        ):
            raise ValueError("Spatial layout overflow")
        last, _ = h.life([h.out["z"]])
        last[:2] = len(last) + 1
        alloc = native.Alloc()
        for j in range(2):
            alloc.step(j, last, set())
        params = native.constant_blocks(h.consts)
        samples = [packing.sample(avc.constants(1, native.CW, native.CH, params))]
        for i, row in enumerate(h.frames[2:], 2):
            victim = alloc.step(i, last, h.sources(i))
            if flags[i]:
                payload = pack_flat(i, row, victim, flags)
            else:
                payload = atlas.pack(i, row, victim, flags)
            samples.append(packing.sample(payload))
    meta = {}
    for key in g.out:
        frames = np.unique(h.out[key] // circuit.STRIDE)
        if len(frames) != 1:
            raise ValueError("Split readout")
        slots = (h.out[key] % circuit.STRIDE).tolist()
        meta[key] = dict(
            frame=int(frames[0]),
            slots=slots,
            locations=[list(map(int, native.tile_grid(s))) for s in slots],
        )
    folder.mkdir(parents=True, exist_ok=False)
    target = folder / "Photos.mp4"
    indices = [None] * (native.CW * native.CH // 256)
    with np.load(source / "Compiler/inputs.npz", allow_pickle=False) as inp:
        photo = packing.photo(inp["x"], positions=indices)
    packing.mux(samples, [photo], target)
    raw = target.read_bytes()
    index = dict(
        sha256=hashlib.sha256(raw).hexdigest(),
        indices=indices,
        address=raw.index(b"stco") + 12,
        size=raw.index(b"stsz") + 16,
        tiles=[list(map(int, native.tile_grid(i))) for i in range(48)],
    )
    for file, info in (("Photos", meta), ("Input", index)):
        (folder / (file + ".json")).write_text(json.dumps(info))
    print(
        {k: v["frame"] for k, v in meta.items()},
        len(raw),
        "bytes",
        index["sha256"],
        flush=True,
    )
    print("Intermediate pictures flash rapidly. Use run.py to read the tensors.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--features", action="store_true")
    a = p.parse_args()
    heads = [] if a.features else HEADS
    compile_model(a.source.resolve(), a.out, heads)
