"""Exact elimination of offset-only channels for 8-bit two-input programs."""
import numpy as np
from compiler import Op


def table(ops):
    """All possible input pairs. Used only in the offline proof and tests."""
    a = np.arange(65536, dtype=np.int32)
    values = [a//256, a%256]
    for op in ops:
        x, y = (values[i] for i in op.refs)
        p, q = op.weights
        values.append((p*x + q*y + op.bias).clip(0,255))
    return values


def remove(ops, pos, expected):
    # Try moving a saturated unary op into its direct consumers. A nested
    # clamp need not commute with the move. Test the entire input domain.
    unary = ops[pos-2]
    if unary.weights.count(0) != 1:
        return
    k = int(unary.weights[0] == 0)
    result = list(ops[:pos-2])
    for op in ops[pos-1:]:
        refs, weights, bias = list(op.refs), list(op.weights), op.bias
        for j, ref in enumerate(refs):
            if ref == pos:
                refs[j] = unary.refs[k]
                bias += weights[j] * unary.bias
                weights[j] *= unary.weights[k]
            elif ref > pos:
                refs[j] -= 1
        if (min(refs) < len(result)-1 or max(map(abs,weights)) > 63 or
                not -64 <= sum(weights) <= 63 or not -128 <= bias <= 127):
            return
        result.append(Op(tuple(refs), tuple(weights), bias))
    if np.array_equal(table(result)[-1], expected):
        return tuple(result)


def fold(ops):
    expected = table(ops)[-1]
    for pos in range(len(ops),1,-1):
        ops = remove(ops,pos,expected) or ops
    return ops


def compose(ops, start, stop):
    """Replace a straight-line window by two outputs of the preceding pair.

    First ignore all interior clips. The caller must prove full output
    equivalence before accepting a candidate. Only two live-outs are allowed.
    """
    # 'start' names a picture, so the first two entries are source images.
    basis = {start-2: (1,0,0), start-1: (0,1,0)}
    for i in range(start, stop):
        op = ops[i-2]
        if any(r not in basis for r in op.refs):
            return
        u, v = (basis[r] for r in op.refs)
        a, b = op.weights
        p, q, offset = (a*x+b*y for x,y in zip(u,v))
        basis[i] = (p, q, offset + op.bias)

    result = list(ops[:start-2])
    for i in (stop-2, stop-1):
        a, b, c = basis[i]
        if max(abs(a),abs(b)) > 63 or not -64 <= a+b <= 63 or not -128 <= c <= 127:
            return
        result.append(Op((start-2,start-1), (a,b), c))
    saved = stop-start-2
    for op in ops[stop-2:]:
        if any(start <= r < stop-2 for r in op.refs):
            return
        refs = tuple(r if r < start else r-saved for r in op.refs)
        if min(refs) < len(result)-1:
            return
        result.append(Op(refs,op.weights,op.bias))
    return tuple(result)


def optimize(ops):
    """Compress small affine subgraphs, checking all scalar input pairs."""
    expected = table(ops)[-1]
    ops = fold(ops)
    start = 2
    while start + 3 <= len(ops)+2:
        for stop in range(min(start+10, len(ops)+2), start+2, -1):
            replacement = compose(ops, start, stop)
            if replacement and np.array_equal(table(replacement)[-1], expected):
                ops = replacement
                break
        start += 1
    return ops
