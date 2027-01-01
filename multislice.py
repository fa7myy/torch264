"""Batch equal-scale predictions under one H.264 weight table per row."""

from functools import lru_cache
from itertools import groupby

from codec import align, nal

# The photo program uses a 2048 x 512 canvas of 16 x 16 macroblocks.
# Four strips of eight consecutive blocks hold one 128 x 64 tile.
TILE_BLOCKS = 32
TILES_PER_ROW = 4
FLAT_CAPACITY = 128


@lru_cache(maxsize=65536)
def ue(n):
    value = f"{n + 1:b}"
    return "0" * (len(value) - 1) + value


@lru_cache(maxsize=65536)
def motion(delta):
    # Convert integer pixels to signed quarter-pixel motion differences.
    return ue(abs(delta) * 8 - (delta > 0))


@lru_cache(maxsize=65536)
def channel(weight, offset, scale):
    from avc import signed

    if weight == 1 << scale and not offset:
        return "00"
    pair = signed(weight) + signed(offset)
    return "1" + pair + "1" + pair + pair


def entries(i, tiles, direction):
    # Avoid index zero for real operands to bypass the spatial-direct
    # colocated-zero exception. Spacers keep picture-number deltas nonzero.
    from avc import split_bias

    result = [(0, "00")]
    ids = {}
    indices = []
    for refs, coeff in tiles:
        ref = refs[direction][0]
        offset = split_bias(coeff[2])[direction]
        entry = (ref, channel(coeff[direction], offset, coeff[3]))
        if entry not in ids:
            if ref == result[-1][0]:
                result.append((0 if ref else 1, "00"))
            ids[entry] = len(result)
            result.append(entry)
        indices.append(ids[entry])
    prev = i
    mods = ["1"]
    weights = []
    for ref, w in result:
        mods.append(ue(int(ref > prev)) + ue(abs(ref - prev) - 1))
        weights.append(w)
        prev = ref
    # With two entries, truncated Exp-Golomb encodes index 1 as a zero bit.
    if len(result) == 2:
        codes = ["0"] * len(indices)
    else:
        codes = [ue(idx) for idx in indices]
    return ue(len(result) - 1), "".join(mods) + ue(3), "".join(weights), codes


@lru_cache(maxsize=4096)
def strips(sx, sy, tx, ty, code):
    # One explicit MB followed by spatial-direct B skips. Collapse all
    # four 8-MB strips if neither operand changes its displacement.
    if sx == sy == tx == ty == 0:
        return "", 31
    step = ue(7) + code + motion(sx) + motion(sy) + motion(tx) + motion(ty) + "1"
    return step * 3, 7


def row_slice(i, first, tiles, victim):
    n0, refs0, w0, ids0 = entries(i, tiles, 0)
    n1, refs1, w1, ids1 = entries(i, tiles, 1)
    # Spatial direct prediction and explicit reference list sizes.
    prefix = ue(first) + ue(1) + ue(0) + f"{i:016b}" + "11" + n0 + n1
    scale = ue(tiles[0][1][3])
    mmco = "0" if victim is None else "1" + ue(1) + ue(i - victim - 1) + ue(0)
    header = prefix + refs0 + refs1 + scale * 2 + w0 + w1 + mmco + "1010"
    chunks = [header]
    px = py = qx = qy = skip = 0
    for ((left, right), _), a, b in zip(tiles, ids0, ids1):
        _, x, y, sx, sy = left
        _, u, v, tx, ty = right
        # B_Bi_16x16 followed by a pair of reference indices.
        code = "00100" + a + b
        bits, next_skip = strips(sx, sy, tx, ty, code)
        chunks.append(
            ue(skip)
            + code
            + motion(x - px)
            + motion(y - py)
            + motion(u - qx)
            + motion(v - qy)
            + "1"
            + bits
        )
        skip = next_skip
        px, py, qx, qy = x + 3 * sx, y + 3 * sy, u + 3 * tx, v + 3 * ty
    chunks.append(ue(skip) + "1")
    return nal(b"\x41", align("".join(chunks)))


def pack_flat(i, rows, victim, flags):
    import atlas
    import avc
    from circuit import STRIDE

    parts = []
    tiles = []
    for j, row in enumerate(rows.tolist()):
        x, y, _, _ = atlas.positions(True)[j]
        refs = []
        for k in (0, 3):
            src, slot = divmod(row[k], STRIDE)
            u, v, s, t = atlas.positions(flags[src])[slot]
            refs.append(
                (src, u + 2 * row[k + 1] - x, v + 2 * row[k + 2] - y, s - 128, t)
            )
        # A zero-weight reference may use the same motion as its peer.
        if not row[6]:
            refs[0] = refs[1]
        if not row[7]:
            refs[1] = refs[0]
        tiles.append((refs, avc.fixscale(row[6:])))
    for base in range(0, len(tiles), TILES_PER_ROW):
        pos = TILE_BLOCKS * base
        for _, group in groupby(
            tiles[base : base + TILES_PER_ROW], key=lambda t: t[1][3]
        ):
            batch = list(group)
            parts.append(row_slice(i, pos, batch, victim))
            pos += len(batch) * TILE_BLOCKS
    if len(rows) < FLAT_CAPACITY:
        dummy = (0, 0, 0)
        start = TILE_BLOCKS * len(rows)
        parts.append(
            avc.bslice(
                i,
                start,
                [(FLAT_CAPACITY * TILE_BLOCKS - start, dummy, dummy, avc.IDENTITY)],
                victim,
            )
        )
    return b"".join(parts)
