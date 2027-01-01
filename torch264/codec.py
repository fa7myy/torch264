"""Small Annex B writers. Two independent 256x256 luma inputs per program."""
import re

import numpy as np

SIDE = 256
N = SIDE * SIDE


def ue(n):
    b = bin(n + 1)[2:]
    return '0' * (len(b) - 1) + b


def se(n):
    return ue(2 * abs(n) - (n > 0))


def align(bits):
    bits += '0' * (-len(bits) % 8)
    return int(bits, 2).to_bytes(len(bits) // 8, 'big')


def nal(header, payload):
    return b'\0\0\0\1' + header + re.sub(rb'\x00\x00(?=[\x00-\x03])', b'\0\0\x03', payload)


def avc_inputs(x):
    # Main, level 3.1, POC type 2, 8-bit frame_num, three reference slots.
    sps = ue(0) + ue(4) + ue(2) + ue(3) + '0' + 2 * ue(15) + '1100'
    pps = '1100111001' + 3 * se(0) + '100'
    data = nal(b'\x67', bytes([77, 0, 31]) + align(sps + '1'))
    data += nal(b'\x68', align(pps + '1'))
    for idx, plane in enumerate(x):
        bits = ue(0) + ue(2) + ue(0) + f'{idx:08b}'
        bits += (ue(0) + '00' if idx == 0 else '0') + se(0) + ue(1)
        # Each PCM macroblock starts on a byte boundary after the first.
        blocks = plane.reshape(16, 16, 16, 16).transpose(0, 2, 1, 3).reshape(256, 256)
        records = np.full((256, 386), 128, np.uint8)
        records[:, :2] = np.frombuffer(align(ue(25)), np.uint8)
        records[:, 2:258] = blocks
        payload = align(bits + ue(25)) + records.tobytes()[2:]
        data += nal(bytes([0x65 if idx == 0 else 0x41]), payload + b'\x80')
    return data


def avc_op(idx, op):
    # One B_Bi_16x16 per macroblock. Explicit lists select two prior pictures.
    bits = ue(0) + ue(1) + ue(0) + f'{idx:08b}' + '00'
    for ref in op.refs:
        bits += '1' + ue(0) + ue(idx - ref - 1) + ue(3)
    bits += ue(0) + ue(0)
    for w in op.weights:
        bits += '1' + se(2*w) + se(op.bias) + '0'
    bits += '0' + se(0) + ue(1)
    mb = ue(0) + ue(3) + 4 * se(0) + ue(0)
    return nal(b'\x41', align(bits + mb * (N // 256) + '1'))


# H.265 rangeTabLPS column 3 at state indices 0..62. The split context at
# QP 26 starts at state 0, MPS=0, then increments until saturated at 62.
LPS = [240,227,216,205,195,185,175,166,158,150,142,135,128,122,116,110,
       104,99,94,89,85,80,76,72,69,65,62,59,56,53,50,48,45,43,41,39,
       37,35,33,31,30,28,27,25,24,23,22,21,20,19,18,17,16,15,14,14,
       13,12,12,11,11,10,9]


def hevc_inputs(x, depth, *, chroma=None, references=3):
    # One layer, 8-bit POC, no reordering, 16..32 CU, 32x32 PCM.
    profile = 1 if depth == 8 else 2
    ptl = f'{profile:08b}' + format(1 << (31-profile), '032b') + '1001' + '0'*44 + f'{120:08b}'
    dpb = '1' + ue(references) + ue(0) + ue(1)
    vps = '0000110000000001' + '1'*16 + ptl + dpb + '000000100'
    sps = '00000001' + ptl + ue(0) + ue(1) + 2*ue(256) + '0'
    sps += 2*ue(depth-8) + ue(4) + dpb
    sps += 2*ue(1) + ue(0) + ue(3) + '11' + '0001'
    sps += 2*f'{depth-1:04b}' + ue(2) + ue(0) + '1100000'
    pps = ue(1) + ue(0) + '0000000' + '111' + '000' + '110' + '11000110101' + '100'
    data = nal(b'\x40\x01', align(vps + '1')) + nal(b'\x42\x01', align(sps + '1'))
    data += nal(b'\x44\x01', align(pps + '1'))
    for idx, plane in enumerate(x):
        bits = ('10' if idx == 0 else '1') + ue(1) + ue(2)
        if idx:
            count = min(idx, references)
            bits += f'{idx:08b}' + '0' + ue(count) + ue(0) + '11' * count
        payload = bytearray(align(bits + se(0) + '1'))
        tiles = plane.reshape(8,32,8,32).transpose(0,2,1,3).reshape(64,1024)
        if depth == 10:
            # Four big-endian 10-bit samples per five bytes.
            a, b, c, d = tiles.reshape(-1, 4).T
            packed = np.empty((len(a), 5), dtype=np.uint8)
            packed[:,0] = a >> 2
            packed[:,1] = (a << 6) | (b >> 4)
            packed[:,2] = (b << 4) | (c >> 6)
            packed[:,3] = (c << 2) | (d >> 8)
            packed[:,4] = d
            tiles = packed.reshape(64, -1)
        if chroma is not None:
            if depth != 8:
                raise ValueError("Six-lane HEVC needs 8-bit inputs")
            uv = chroma[idx].reshape(2,8,16,8,16).transpose(1,3,0,2,4).reshape(64,512)
            tiles = np.concatenate([tiles, uv], axis=1)
        for i, tile in enumerate(tiles):
            # CABAC restarts after each PCM block. All but the first CTU
            # start with end_of_slice_segment_flag=0 (range 510 -> 508).
            high = (510 if i == 0 else 508) - LPS[min(i,62)]
            payload.extend(((high-1) << 7).to_bytes(2,'big'))
            payload.extend(tile.tobytes())
            if chroma is None:
                payload.extend(b'\x80' * 512 if depth == 8 else b'\x80\x20\x08\x02\x00' * 128)
        data += nal(b'\x28\x01' if idx == 0 else b'\x02\x01', payload + b'\xfe\x80')
    return data


def hevc_op(idx, op, depth):
    # Two recent inputs + one retained older slot. Short term RPS, both lists
    # selected explicitly, one active reference each. POC increases in order.
    count = min(idx, 3)
    bits = '1' + ue(1) + ue(0) + f'{idx:08b}' + '0'
    bits += ue(count) + ue(0) + '11' * count + '0'
    for ref in op.refs:
        bits += '1' + format(idx-ref-1, f'0{(count-1).bit_length()}b')
    bits += '0' + ue(0) + se(0)
    for w in op.weights:
        bits += '10' + se(2*w - 1) + se(op.bias >> (depth-8))
    bits += ue(4) + se(-4)
    return hevc_skip(bits)


def hevc_skip(bits):
    # CABAC for a full picture of 64 unsplit, skipped 32x32 CTUs. QP 22,
    # sole merge candidate (zero motion), no SAO, TMVP or deblocking.
    skip = bytes.fromhex('9e80005fc0')
    return nal(b'\x02\x01', align(bits + '1') + skip)
