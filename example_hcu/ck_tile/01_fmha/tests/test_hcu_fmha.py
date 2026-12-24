# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT

"""Test fixed and packed FMHA on one HCU."""

import argparse
import itertools
import json
import math
import os
from pathlib import Path
import re
import struct
import subprocess
import tempfile


def cases(full):
    dtypes = ('fp16', 'bf16')
    masks = ('0', 't', 'b')
    if full:
        for dtype, dim, mask in itertools.product(dtypes, range(1, 129), masks):
            yield 'bwd', dtype, 5, 7, dim, mask, 1, 2, 2
    lengths = [(63, 63), (64, 64), (65, 65), (127, 127), (128, 128), (129, 129),
               (63, 64), (64, 63), (65, 64), (64, 65), (127, 128), (128, 127),
               (129, 128), (128, 129), (63, 129), (129, 63), (65, 127), (127, 65)]
    dims = [32, 56, 57, 64, 72, 120, 121, 128] if full else [64, 120, 128]
    if not full:
        lengths = [(127, 127), (127, 65), (65, 127)]
    for dtype, dim, (sq, sk), mask in itertools.product(dtypes, dims, lengths, masks):
        yield 'bwd', dtype, sq, sk, dim, mask, 1, 2, 2
    for dtype, dim, mask in itertools.product(dtypes, [64, 120, 128], masks):
        yield 'bwd', dtype, 65, 127, dim, mask, 2, 4, 2
    fwd_dims = range(8, 129, 8) if full else [64, 120, 128]
    fwd_lengths = [(1, 1), (5, 7), (63, 65), (65, 63), (127, 65),
                   (65, 127), (127, 127), (128, 128), (129, 129)] if full else lengths
    for dtype, dim, (sq, sk), mask in itertools.product(dtypes, fwd_dims, fwd_lengths, masks):
        yield 'fwd', dtype, sq, sk, dim, mask, 1, 2, 2


TYPES = ('fp16', 'bf16')
OPS = ('fwd', 'bwd')


def varlen_cases():
    for dtype, dim, mask, op in itertools.product(TYPES, (64, 128), '0tb', OPS):
        yield op, dtype, '7,65,127', '17,129,63', dim, mask, 3, 2, 2, ()
    padding = ('-s_qpad=16,64', '-s_kpad=48,64', '-iperm=0', '-operm=0')
    for dtype in TYPES:
        yield 'bwd', dtype, 4, 4, 64, 'b', 1, 1, 1, ('-scale=-1',)
        for op in OPS:
            yield op, dtype, '13,57', '35,49', 120, 'b', 2, 4, 2, padding
        yield 'bwd', dtype, '3,61', '65,63', 57, 't', 2, 2, 1, ()
        yield 'bwd', dtype, '0,33,7', '19,0,53', 64, '0', 3, 2, 2, ()
        yield 'bwd', dtype, '31,97', '63,129', 128, 't', 2, 2, 2, ('-p_drop=0.17',)


def receipt4_cases():
    for op, dtype, dim, mask in itertools.product(OPS, TYPES, (64, 128), '0t'):
        case = (op, dtype, '7,65,127', '17,129,63', dim, mask, 3, 2, 2)
        yield (*case, ('-p_drop=0',))
        flags = ('-s_randval=0',) if op == 'bwd' else ()
        for device in (0, 1):
            yield (*case, (*flags, '-p_drop=0.22', '-drop_seed=4294967301',
                           '-drop_offset=4294967311', f'-drop_prefs={device}'))
    for op, dtype in itertools.product(OPS, TYPES):
        # These masks must reach a fallback that checks both window edges.
        yield op, dtype, 4, 4, 64, 't:1,0', 1, 1, 1, ()
        yield op, dtype, 4, 7, 64, 'b:1,0', 1, 1, 1, ()
        scale_arg = '-scale_s=-1' if op == 'fwd' else '-scale=-1'
        yield op, dtype, 4, 4, 64, 'b', 1, 1, 1, (scale_arg,)
        # Exercise high dropout with both the fused kernel and a bottom-right mask.
        for mask in ('0', 't', 'b'):
            yield op, dtype, 129, 129, 64, mask, 1, 1, 1, ('-p_drop=0.99',)

    # With seed 142 these rows distinguish sum(P * masked_dP) from
    # keep * dot(round(O), dO) at the existing BF16 DEBUG_D tolerance.
    # The short packed rows recompute D, including the cooperative gfx938
    # replay path. The bottom-right fallback still writes the ordinary dot.
    for mask in ('0', 'b'):
        yield 'bwd', 'bf16', 3, 4, 128, mask, 1, 1, 1, ('-init=ui', '-scale=0.06640625')
    yield ('bwd', 'bf16', 3, 2, 128, '0', 1, 1, 1,
           ('-init=ui', '-scale=0.2734375', '-p_drop=0.22', '-drop_seed=142', '-drop_offset=0'))
    # Ordinary and recomputed rows can share a packed launch.
    yield 'bwd', 'bf16', 22, 33, 128, 't', 1, 1, 1, ('-init=ui', '-scale=0.0087890625')


def window_cases():
    """Exercise the same fallback with simplified and generic code generation."""
    for dtype, op, mode in itertools.product(TYPES, OPS, (0, 1)):
        for sk, mask in ((4, 't:1,0'), (7, 'b:1,0')):
            yield op, dtype, 4, sk, 64, mask, 1, 1, 1, (f'-mode={mode}',)
    for dtype in TYPES:
        for flag in ('-kv_eff_lens=2', '-scale_s=-1'):
            yield 'fwd', dtype, 4, 4, 64, 't', 1, 1, 1, ('-mode=0', flag)


def replay_cases():
    # Include both automatic policy selection and explicit replay without storage.
    for dtype in TYPES:
        for flags in ((), ('-s_randval=0',)):
            yield ('bwd', dtype, 7, 17, 64, '0', 1, 1, 1,
                   ('-p_drop=0.22', '-drop_seed=1', '-drop_offset=0', *flags))


def batch_dropout_cases():
    # At seed 42 the second byte of the HCU 16x64 tile and the legacy
    # reference are on opposite sides of the keep threshold on both targets.
    for dtype, device in itertools.product(TYPES, (0, 1)):
        yield ('fwd', dtype, 4, 4, 64, '0', 1, 1, 1,
               ('-p_drop=0.5', '-drop_seed=42', '-drop_offset=0', f'-drop_prefs={device}'))


def run_packed(exe, dtype, dim, tensors, p_drop=0., seed=1, *, batch=False,
               logical_lengths=False, warmup=1, repeat=1, lengths=None, heads=1, causal=False):
    """Run [heads, sum(lengths), dim] tensors, passing device O and LSE to backward."""
    n = len(tensors[0])
    rows = n // dim
    if lengths is None:
        lengths = (rows // heads,)
    if any(len(t) != heads * sum(lengths) * dim for t in tensors):
        raise ValueError('Packed input size does not match the sequence lengths')
    with tempfile.TemporaryDirectory() as tmp:
        src, dst = Path(tmp) / 'inputs', Path(tmp) / 'outputs'
        if dtype == 'bf16':
            # All BF16 test inputs are exactly representable.
            src.write_bytes(b''.join(struct.pack('<f', x)[2:] for t in tensors for x in t))
        else:
            src.write_bytes(b''.join(struct.pack(f'<{n}e', *t) for t in tensors))
        sizes = ','.join(map(str, lengths))
        request = (f'{dtype} {heads} {dim} {int(causal)} {p_drop} {warmup} {repeat} 1 {sizes} '
                   f'"{src}" "{dst}" {seed} 0\n')
        command = [str(exe.resolve())]
        if batch:
            command.append('--batch')
        if logical_lengths:
            command.append('--logical-lengths')
        subprocess.run(command, input=request, text=True, check=True)
        data = dst.read_bytes()
    # The benchmark exports O, dQ, dK, dV, FP32 LSE and the forward random bytes.
    mask_offset = 8 * n + 4 * rows
    if len(data) != mask_offset + (rows * max(lengths) if p_drop else 0):
        raise AssertionError('Unexpected packed benchmark output size')
    if dtype == 'bf16':
        values = [struct.unpack('<f', b'\0\0' + data[i:i + 2])[0] for i in range(0, 8 * n, 2)]
    else:
        values = struct.unpack_from(f'<{4 * n}e', data)
    lse = struct.unpack_from(f'<{rows}f', data, 8 * n)
    if not all(map(math.isfinite, itertools.chain(values, lse))):
        raise AssertionError(f'Nonfinite output or gradient for {dtype} D={dim} p_drop={p_drop}')
    # The API accepts FP32 p_drop. Rounding it matters at p_drop=0.99999.
    def fp32(x):
        return struct.unpack('<f', struct.pack('<f', x))[0]

    keep = fp32(1 - fp32(p_drop))
    threshold = int(fp32(keep * 255))
    mask = [byte <= threshold for byte in data[mask_offset:]]
    return values[:n], values[n:2 * n], values[2 * n:3 * n], values[3 * n:], mask, keep


def check_values(name, actual, expected, tol):
    if len(actual) != len(expected):
        raise AssertionError(f'{name} size mismatch')
    for i, (got, ref) in enumerate(zip(actual, expected)):
        if abs(got - ref) > tol * (1 + abs(ref)):
            raise AssertionError(f'{name}[{i}]={got}, expected {ref}')


def check_batch_repeat(exe):
    # Only the first query has a gradient. P=(1/2,1/2), so dQ[0]=0.5*8/sqrt(64).
    # Use the last timed output directly, before validation could clear the workspace.
    d = 64
    q, k, v, dy = ([0.] * (2 * d) for _ in range(4))
    k[0], v[0], v[d], dy[0] = 8., 1., -1., 1.
    rows = []
    for dtype, (warmup, repeat) in itertools.product(TYPES, ((0, 1), (0, 2), (1, 2))):
        _, dq, *_ = run_packed(exe, dtype, d, (q, k, v, dy), batch=True,
                               warmup=warmup, repeat=repeat)
        check_values(f'{dtype} Batch dQ warmup={warmup} repeat={repeat}',
                     dq, [.5] + q[1:], 0.)
        rows.append({'case': f'bwd-{dtype}-warmup{warmup}-repeat{repeat}', 'valid': True,
                     'dq0': dq[0]})
    print(f'Batch backward warmup and repeat passed ({len(rows)} cases)')
    for dtype in TYPES:
        # Use a partial third K tile with sparse maxima. Only keys at indices
        # divisible by three have non-negligible probability.
        s = 257
        q = [2048.] * (s * d)
        k = q.copy()
        k[::d] = [2048. if i % 3 == 0 else 1024. for i in range(s)]
        v = [0.] * (s * d)
        dy = [float(s)] + v[1:]
        _, dq, dk, dv, *_ = run_packed(exe, dtype, d, (q, k, v, dy), batch=True, repeat=2)
        expected = [s / ((s + 2) // 3) if i % 3 == 0 else 0. for i in range(s)]
        check_values(f'{dtype} Batch multi-tile dV', dv[::d], expected,
                     5e-3 if dtype == 'fp16' else 3e-2)
        check_values(f'{dtype} Batch multi-tile dQ', dq, v, 0.)
        check_values(f'{dtype} Batch multi-tile dK', dk, v, 0.)
        rows.append({'case': f'bwd-{dtype}-multi-tile-repeat2', 'valid': True})
    print('Batch multi-tile softmax passed (2 cases)')
    for dtype in TYPES:
        check_cancelled_dot(exe, dtype, batch=True)
        rows.append({'case': f'bwd-{dtype}-cancelled-dot', 'valid': True})
    print('Batch multi-tile dK cancellation passed (2 cases)')
    return rows


def check_fp16_gradients(exe, d, p_drop):
    # Uniform attention gives dS[0] = (+1280*d, -1280*d), outside FP16 range.
    # Scaling by 1/sqrt(d) makes the final dQ representable. Q=0 requires dK=0.
    q = [0.] * (2 * d)
    k = [1.] * d + [0.] * d
    v = [40.] * d + [40. if p_drop else -40.] * d
    dout = [64.] * d + [0.] * d
    out, dq, dk, dv, mask, _ = run_packed(exe, 'fp16', d, (q, k, v, dout), p_drop)
    if p_drop and mask[:2] != [True, False]:
        raise AssertionError('Expected only the first key to survive on row zero')
    rows = [40. * sum(mask[i:i + 2]) for i in (0, 2)] if p_drop else [0., 0.]
    check_values('O', out, [x for x in rows for _ in range(d)], 2e-3)
    check_values('dQ', dq, [1280 * math.sqrt(d)] * d + [0.] * d, 5e-3)
    check_values('dK', dk, q, 5e-3)
    check_values('dV', dv, dout if p_drop else [32.] * (2 * d), 5e-3)


def check_small_gradients(exe):
    # Orthogonal Q and K give uniform attention. dS = +/-2^-20 and scaled
    # dS = +/-2^-23, but multiplication by K and Q brings dQ/dK back to 2^-13.
    d = 64
    q, k = [0.] * (2 * d), [0.] * (2 * d)
    q[0] = k[1] = 1024.
    v = [2 ** -14] * d + [-(2 ** -14)] * d
    dout = [2 ** -11] * d + [0.] * d
    _, dq, dk, _, _, _ = run_packed(exe, 'fp16', d, (q, k, v, dout))
    # A conventional absolute tolerance would also accept a zero gradient.
    for name, value in (('dQ[1]', dq[1]), ('dK[0]', dk[0]), ('-dK[D]', -dk[d])):
        if not math.isclose(value, 2 ** -13, rel_tol=5e-3):
            raise AssertionError(f'{name}={value}, expected a nonzero gradient of 2^-13')


def check_fp16_gradient_range(exe):
    d = 64
    # Even after the attention scale, dS is +/-65536. The factor 0.5 in
    # K brings dQ back into range. An infinity in dS also corrupts dK.
    q = [0.] * (2 * d)
    k = [0.5] * d + [0.] * d
    v = [4.] * d + [-4.] * d
    dout = [4096.] * d + [0.] * d
    out, dq, dk, dv, _, _ = run_packed(exe, 'fp16', d, (q, k, v, dout))
    check_values('large gradient O', out, q, 2e-3)
    check_values('large gradient dQ', dq, [32768.] * d + [0.] * d, 5e-3)
    check_values('large gradient dK', dk, q, 5e-3)
    check_values('large gradient dV', dv, [2048.] * (2 * d), 5e-3)

    # dS = +/-2^31 requires the last FP16 magnitude band. Its
    # product with a small K still gives a finite, nonzero dQ.
    k = [2 ** -14] * d + [0.] * d
    v = [2048.] * d + [-2048.] * d
    dout = [32768.] * d + [0.] * d
    _, dq, dk, _, _, _ = run_packed(exe, 'fp16', d, (q, k, v, dout))
    check_values('largest gradient dQ', dq, [16384.] * d + [0.] * d, 5e-3)
    check_values('largest gradient dK', dk, q, 5e-3)

    # Uniform P=1/512 gives dS=+/-2^-23. With scale=1/8, each term
    # underflows in FP16, but summing 512 products with Q gives +/-2^-7.
    n = 512 * d
    signs = [1.] * (n // 2) + [-1.] * (n // 2)
    q, k = [1024.] * n, [0.] * n
    v, dout = [x * 2 ** -10 for x in signs], [2 ** -10] * n
    out, dq, dk, dv, _, _ = run_packed(exe, 'fp16', d, (q, k, v, dout))
    check_values('small gradient O', out, k, 2e-3)
    check_values('small gradient dQ', dq, k, 5e-3)
    check_values('small gradient dK', dk, [x * 2 ** -7 for x in signs], 5e-3)
    check_values('small gradient dV', dv, dout, 5e-6)


def check_mixed_gradients(exe):
    # Orthogonal Q and K give P=1/4. Opposite V pairs make O=0.
    # On the same query row the scaled dS values are +/-65536 and +/-2^-26.
    d = 64
    q, k, v, dout = ([0.] * (4 * d) for _ in range(4))
    q[0], q[d + 3] = 0.5, 8192.
    k[1], k[2 * d + 2] = 0.5, 8192.
    for j in range(d // 2):
        v[j], v[d + j] = 8., -8.
        v[2 * d + 32 + j], v[3 * d + 32 + j] = 2 ** -14, -(2 ** -14)
        dout[j] = 8192.
        dout[32 + j] = dout[d + 32 + j] = 2 ** -12
    _, dq, dk, _, _, _ = run_packed(exe, 'fp16', d, (q, k, v, dout))
    # Use relative error so a lost small gradient cannot pass.
    for name, values, entries in (
        ('dQ', dq, ((1, 32768.), (2, 2 ** -13), (d + 2, 2 ** -13))),
        ('dK', dk, ((0, 32768.), (d, -32768.), (2 * d + 3, 2 ** -13), (3 * d + 3, -(2 ** -13)))),
    ):
        for i, ref in entries:
            if not math.isclose(values[i], ref, rel_tol=5e-3):
                raise AssertionError(f'mixed {name}[{i}]={values[i]}, expected {ref}')


def check_tiny_dropout_probability(exe):
    # The first row has logits (-18, 0). Its retained first weight is
    # smaller than half the smallest FP16 subnormal before inverted dropout.
    d = 64
    q, k, v, dout = ([0.] * (2 * d) for _ in range(4))
    q[0], k[0], v[0] = 1., -144., 32.
    out, _, _, _, mask, keep = run_packed(exe, 'fp16', d, (q, k, v, dout), 0.99999, 174323)
    if not mask[0]:
        raise AssertionError('Expected the tiny probability to survive dropout')
    check_values('tiny probability O', out[:1], [32 / (1 + math.exp(18)) / keep], 2e-3)


def check_tiny_probabilities(exe):
    # Tiny weights can underflow before the matrix product even when their
    # contribution to the final output or gradient is representable in FP16.
    d, s = 64, 512
    q, k, v, dy = ([0.] * (s * d) for _ in range(4))
    q[::d] = [1.] * s
    k[d::d], v[d::d] = [-144.] * (s - 1), [4096.] * (s - 1)
    out, *_ = run_packed(exe, 'fp16', d, (q, k, v, dy))
    expected = 4096 * (s - 1) / (math.exp(18) + s - 1)
    check_values('tiny probability O', out[::d], [expected] * s, 2e-3)

    s = 16
    q, k, v, dy = ([0.] * (s * d) for _ in range(4))
    q[::d], k[0], dy[::d] = [1.] * s, -120., [32768.] * s
    _, _, _, dv, *_ = run_packed(exe, 'fp16', d, (q, k, v, dy))
    expected = s * 32768 / (1 + (s - 1) * math.exp(15))
    check_values('tiny probability dV', dv[:1], [expected], 5e-3)


def check_equal_keys(exe, dtype):
    # Identical keys make O independent of Q. Use dO with cancelling signs so
    # dot(round(O), dO) loses the midpoint contribution from every even column.
    step = 2 ** (-10 if dtype == 'fp16' else -7)
    tol = 5e-3 if dtype == 'fp16' else 3e-2
    for d, s in itertools.product((64, 128), (32, 34, 64, 128, 256)):
        q, k, v, dy = ([x] * (s * d) for x in (0., 2., 1., 0.))
        v[s * d // 2::2] = [1. + step] * (s * d // 4)
        dy[:d] = [2., -2.] * (d // 2)
        _, dq, *_ = run_packed(exe, dtype, d, (q, k, v, dy))
        check_values(f'{dtype} equal keys dQ D={d} S={s}', dq, q, tol)

    # P=1/3 is inexact. Rounding each dS independently can leave a nonzero
    # row sum that overflows FP16 after multiplication by a large common key.
    d = 64
    for key, value, grad in ((1., 1., 1024.), (32768., 4., 32768.)):
        q, k, v, dy = ([0.] * (3 * d) for _ in range(4))
        k[::d], v[::d], dy[0] = [key] * 3, [value, 3 * value, 0.], grad
        _, dq, dk, dv, *_ = run_packed(exe, dtype, d, (q, k, v, dy))
        check_values(f'{dtype} three equal keys dQ K={key}', dq, q, tol)
        check_values(f'{dtype} three equal keys dK K={key}', dk, q, tol)
        check_values(f'{dtype} three equal keys dV K={key}', dv[::d], [grad / 3] * 3, tol)

    # Unlike dQ, each dK is nonzero. Every query contributes the same
    # derivative, so the factor 1/S cancels when summing over the queries.
    s = 256
    for x, key, grad in ((2., 2., 2.), (8., 2., .5), (2048., 2048., 2.)):
        q, k, v = ([a] * (s * d) for a in (x, key, 1.))
        v[s * d // 2::2] = [1. + step] * (s * d // 4)
        dy = [grad, -grad] * (s * d // 2)
        ref = x * grad * step * math.sqrt(d) / 4
        expected = [-ref] * (s * d // 2) + [ref] * (s * d // 2)
        for logical in (False, True):
            _, dq, dk, *_ = run_packed(exe, dtype, d, (q, k, v, dy), logical_lengths=logical)
            name = f'{dtype} midpoint Q={x} logical={logical}'
            check_values(name + ' dQ', dq, [0.] * (s * d), tol)
            check_values(name + ' dK', dk, expected, tol)


def check_cancelled_dot(exe, dtype, *, batch=False):
    # Every key has dot(V, dO) = 0. Rounding the midpoint in O can break
    # that identity even though both Q and dO have unit magnitude.
    d, s = 64, 256
    step = 2 ** (-10 if dtype == 'fp16' else -7)
    q = [1.] * (s * d)
    k = [0.] * (s * d)
    v = ([16., 32., 32., 16.] * (s * d // 8) +
         [16. + 32 * step, 32. + 32 * step, 32., 16.] * (s * d // 8))
    dy = [1., -1.] * (s * d // 2)
    _, dq, dk, *_ = run_packed(exe, dtype, d, (q, k, v, dy), batch=batch,
                               logical_lengths=not batch)
    check_values(f'{dtype} cancelled dot dQ', dq, k, 0.)
    check_values(f'{dtype} cancelled dot dK', dk, k, 0.)


def check_packed_cancellation(exe, dtype):
    # Use analytic gradients and elementwise tolerances even for all-zero
    # references, where a relative norm would be undefined.
    d = 64
    tol = 5e-3 if dtype == 'fp16' else 3e-2
    # Scaling K (or Q) and inversely scaling V changes the magnitude of
    # dS without changing dQ (or dK).
    for logical, scale in itertools.product((False, True), (1, 32)):
        name = f'{dtype} logical={logical} scale={scale}'
        # The third causal row has dP=(7,217,-224)/scale, O=0 and P=1/3.
        # Its dQ cancels because 217*2 = 224*1.9375. Row two has dQ=210/16.
        lengths = (64, 60, 56, 52, 48, 44, 40, 36)
        heads = 8
        zeros = [0.] * (sum(lengths) * d)
        q = zeros * heads
        x = [a * scale for a in (0., 2., 1.9375) for _ in range(d)]
        y = [a for a in (.0625, 1.9375, -2.) for _ in range(d)]
        k = (x + zeros[3 * d:]) * heads
        v = ([a / scale for a in y] + zeros[3 * d:]) * heads
        dy = ([1.75] * (3 * d) + zeros[3 * d:]) * heads
        _, dq, dk, dv, *_ = run_packed(exe, dtype, d, (q, k, v, dy), lengths=lengths,
                                       heads=heads, causal=True, logical_lengths=logical)
        expected = ([0.] * d + [210 / 16] * d + zeros[2 * d:]) * heads
        check_values(name + ' causal dQ', dq, expected, tol)
        check_values(name + ' causal dK', dk, q, tol)
        weights = [1.75 * x for x in (1 + .5 + 1 / 3, .5 + 1 / 3, 1 / 3) for _ in range(d)]
        check_values(name + ' causal dV', dv, (weights + zeros[3 * d:]) * heads, tol)

        # Transpose the cancellation into dK. K=0 gives P=1/3 in the first
        # sequence, and sum(dO)=sum(Q*dO)=0 in each sequence.
        lengths = (3, 2)
        k = [0.] * (sum(lengths) * d)
        q = x + k[3 * d:]
        v = [1.75 / scale] * d + [-1.75 / scale] * d + k[2 * d:]
        dy = y + k[3 * d:]
        _, dq, dk, dv, *_ = run_packed(exe, dtype, d, (q, k, v, dy), lengths=lengths,
                                       logical_lengths=logical)
        for label, got in (('dQ', dq), ('dK', dk), ('dV', dv)):
            check_values(name + ' uniform ' + label, got, k, tol)

    for logical, pairs in itertools.product((False, True), (1, d // 2)):
        name = f'{dtype} logical={logical} pairs={pairs}'
        # dP=1.5 at every key, so dS=0. Using rounded O to compute the
        # softmax dot product can accumulate a bias over all 1024 queries.
        lengths = (1024, 64)
        rows = sum(lengths)
        zeros = [0.] * (rows * d)
        q = [1.] * (rows * d)
        k = [1.] * d + zeros[d:]
        cols = 2 * pairs
        grad = 2. / pairs
        v = ([.875, -.125] * pairs + [0.] * (d - cols)) * rows
        v[:cols] = [1., -.25] * pairs
        dy = ([grad] * cols + [0.] * (d - cols)) * rows
        _, dq, dk, dv, *_ = run_packed(exe, dtype, d, (q, k, v, dy), lengths=lengths,
                                       logical_lengths=logical)
        check_values(name + ' constant dP dQ', dq, zeros, tol)
        check_values(name + ' constant dP dK', dk, zeros, tol)
        other = grad * lengths[0] / (math.exp(8) + lengths[0] - 1)
        weights = [other * math.exp(8)] + [other] * (lengths[0] - 1) + [grad] * lengths[1]
        expected = zeros.copy()
        for i in range(cols):
            expected[i::d] = weights
        check_values(name + ' constant dP dV', dv, expected, tol)


def check_dominant_key(exe, dtype):
    # One key receives almost half of every query's probability. The
    # derivative for this key accumulates the same rounding error S times.
    d, s = 64, 256
    step = 2 ** (-10 if dtype == 'fp16' else -7)
    tol = 5e-3 if dtype == 'fp16' else 3e-2
    k0 = 177 / 256
    p = 1 / (1 + (s - 1) * math.exp(-k0 * math.sqrt(d)))
    q = [1.] * (s * d)
    k = [k0] * d + [0.] * ((s - 1) * d)
    for alternate, grad in ((True, .5), (False, .125), (False, .03125)):
        v = [1.] * (s * d)
        stride = 2 if alternate else 1
        v[:d:stride] = [1. + step] * (d // stride)
        dy = [grad, -grad if alternate else grad] * (s * d // 2)
        ds = p * (1 - p) * (d // stride) * step * grad
        dk0 = s * ds / math.sqrt(d)
        expected = [dk0] * d + [-dk0 / (s - 1)] * ((s - 1) * d)
        for logical in (False, True):
            _, dq, dk, *_ = run_packed(exe, dtype, d, (q, k, v, dy), logical_lengths=logical)
            name = f'{dtype} dominant key grad={grad} logical={logical}'
            check_values(name + ' dQ', dq, [ds * k0 / math.sqrt(d)] * (s * d), tol)
            check_values(name + ' dK', dk, expected, tol)


def check_large_logits(exe, dtype, dropout):
    # At 2^25 the FP32 LSE loses log(2). Both probabilities remain 1/2.
    d = 64
    q = k = [2048.] * (2 * d)
    v, dy = [0.] * (2 * d), [1.] + [0.] * (2 * d - 1)
    for p in ((0., .5, .51, .99) if dropout else (0.,)):
        _, _, _, dv, mask, keep = run_packed(exe, dtype, d, (q, k, v, dy), p, 106123)
        if p and not mask[0]:
            raise AssertionError('Expected the first key to survive dropout')
        expected = [.5 / keep if not p or mask[i] else 0. for i in range(2)]
        check_values(f'{dtype} equal logits dV p={p}', dv[::d], expected,
                     5e-3 if dtype == 'fp16' else 3e-2)

    # The second K tile is partial for 129 and full for 256. Supply logical
    # lengths to exercise general Group backward as well as packed backward.
    ps = (0., .51) if dropout else (0.,)
    for d, s, p, logical in itertools.product((64, 128), (129, 256), ps, (False, True)):
        q = k = [2048.] * (s * d)
        v = [0.] * (s * d)
        dy = [float(s)] + v[1:]
        _, _, _, dv, mask, keep = run_packed(exe, dtype, d, (q, k, v, dy), p, 106123,
                                             logical_lengths=logical)
        expected = [1 / keep if not p or mask[i] else 0. for i in range(s)]
        check_values(f'{dtype} multi-tile dV D={d} S={s} p={p} logical={logical}',
                     dv[::d], expected, 5e-3 if dtype == 'fp16' else 3e-2)


def check_dropout_forward(exe, dtype, p_drop):
    d = 64
    q, k, v = ([0.] * (d * d) for _ in range(3))
    v[0] = 1.
    if p_drop == 0.99:
        # Two nearly equal weights multiply opposite V values.
        q = [1.] * (d * d)
        k = [0.] * (2 * d) + [-1.] * ((d - 2) * d)
        k[0] = -1 / 128 if dtype == 'bf16' else -1 / 512
        v[d] = -1.
    # Keep key 0 at p=0.99999, or both keys 0 and 1 at p=0.99 on either HCU.
    seed = 540314 if p_drop == 0.99 else 174323
    out, _, _, _, mask, keep = run_packed(exe, dtype, d, (q, k, v, q), p_drop, seed)
    if not mask[0] or (p_drop == 0.99 and not mask[1]):
        raise AssertionError('Unexpected dropout mask for the forward regression')
    if p_drop == 0.99:
        logit = k[0] / math.sqrt(d)
        normalizer = math.exp(logit) + 1 + (d - 2) * math.exp(-8)
        expected = math.expm1(logit) / (keep * normalizer)
    else:
        # The unnormalized weight exceeds FP16 range, the final output does not.
        expected = 1 / (d * keep)
    tol = 1e-2 if dtype == 'bf16' else 2e-3
    check_values(f'{dtype} p_drop={p_drop} O', out[:1], [expected], tol)


def check_dropout_distribution(exe):
    # Reusing a captured mask validates replay, but not its distribution. With
    # uniform P and unit V and dO, O and dV are scaled row and column counts.
    s, d = 2048, 64
    zeros, ones = [0.] * (s * d), [1.] * (s * d)
    for dtype, p_drop in itertools.product(TYPES, (0.22, 0.99, 0.99999)):
        out, _, _, dv, mask, keep = run_packed(exe, dtype, d, (zeros, zeros, ones, ones), p_drop)
        expected = s * s * keep
        count = sum(mask)
        if abs(count - expected) > 5 * math.sqrt(expected * (1 - keep)):
            raise AssertionError(f'{dtype} p={p_drop}: kept {count}, expected {expected}')
        rows = [sum(mask[i:i + s]) / (s * keep) for i in range(0, s * s, s)]
        cols = [sum(mask[i::s]) / (s * keep) for i in range(s)]
        check_values('dropout O', out[::d], rows, 2e-3 if dtype == 'fp16' else 1e-2)
        check_values('dropout dV', dv[::d], cols, 5e-3 if dtype == 'fp16' else 3e-2)
    print('Dropout distribution and replay passed (6 cases)')


def check_bf16_recompute(exe):
    # Keep some waves empty at S=3. At S=67 the first wave owns two tiles,
    # and the others have different maxima. Check the replayed dP as well
    # as the denominator when combining partial softmax statistics.
    d = 128
    scale = 1 / math.sqrt(d)
    for s in (3, 67):
        q, k, v, dy = ([0.] * (s * d) for _ in range(4))
        q[::d] = [1.] * s
        k[::d] = [float((j // 16 - 2) * 8 + j % 3) for j in range(s)]
        v[::d] = [1. + (j % 5) * .25 for j in range(s)]
        dy[::d] = [float(i % 3 + 1) for i in range(s)]
        _, dq, dk, dv, mask, keep = run_packed(exe, 'bf16', d, (q, k, v, dy), .51)
        weights = [math.exp(x * scale) for x in k[::d]]
        denom = sum(weights)
        probs = [w / denom for w in weights]
        ref_q, ref_k, ref_v = ([0.] * s for _ in range(3))
        for i, grad in enumerate(dy[::d]):
            dp = [grad * x * mask[i * s + j] / keep for j, x in enumerate(v[::d])]
            dot = sum(p * g for p, g in zip(probs, dp))
            for j, p in enumerate(probs):
                ds = scale * p * (dp[j] - dot)
                ref_q[i] += ds * k[j * d]
                ref_k[j] += ds
                ref_v[j] += p * grad * mask[i * s + j] / keep
        for name, got, ref in (('dQ', dq, ref_q), ('dK', dk, ref_k), ('dV', dv, ref_v)):
            check_values(f'BF16 replay S={s} {name}', got[::d], ref, 3e-2)


def check_bf16_dv(exe):
    d = 64
    q, k, v, dout = ([0.] * (2 * d) for _ in range(4))
    q[0], k[0], dout[0], dout[d] = 1., -1 / 32, 1., -1.
    _, _, _, dv, mask, keep = run_packed(exe, 'bf16', d, (q, k, v, dout), 0.99, 106123)
    if not (mask[0] and mask[2]):
        raise AssertionError('Expected the first key to survive on both rows')
    expected = (1 / (1 + math.exp(1 / 256)) - 0.5) / keep
    check_values('BF16 dV', dv[:1], [expected], 3e-2)


def check_softmax_rounding(exe, dtype, dropout):
    """Use the actual forward O and LSE, but derive expectations before rounding O."""
    d = 64
    tol = 5e-3 if dtype == 'fp16' else 3e-2
    q, k, v, dy = ([0.] * (2 * d) for _ in range(4))
    # The score is 2^23, so adding log(2) in FP32 rounds to adding 1.
    large = [1024.] * (2 * d)
    dy[0] = 1.
    _, _, _, dv, _, _ = run_packed(exe, dtype, d, (large, large, v, dy))
    check_values('large equal logits dV', (dv[0], dv[d]), (.5, .5), tol)

    # Softmax([z, 0])[0] - softmax([z, 0])[1] = tanh(z / 2).
    q[0], k[0] = 1., -1 / (512 if dtype == 'fp16' else 128)
    v[0], v[d] = 64., -64.
    out, *_ = run_packed(exe, dtype, d, (q, k, v, dy))
    check_values('opposite V', out[:1], [64 * math.tanh(k[0] / 16)],
                 2e-3 if dtype == 'fp16' else 1e-2)

    v[0] = v[d] = 0.
    k[0] = -1 / (512 if dtype == 'fp16' else 32)
    dy[0], dy[d] = 256., -256.
    _, _, _, dv, _, _ = run_packed(exe, dtype, d, (q, k, v, dy))
    expected = 128 * math.tanh(k[0] / 16)
    check_values('opposite dO', (dv[0], dv[d]), (expected, -expected), tol)

    # Adjacent V values have a midpoint that cannot be stored in the input type.
    step = 2 ** (-10 if dtype == 'fp16' else -7)
    q[0], k[0], v[0], v[d], dy[0], dy[d] = 0., 8., 1., 1. + step, 64., 0.
    _, dq, _, _, _, _ = run_packed(exe, dtype, d, (q, k, v, dy))
    check_values('rounded O dQ', dq[:1], [-16 * step], tol)

    # Adjacent FP32 logits at 2^23 differ by exactly one. Scaling by log2(e)
    # before subtracting the maximum would turn this into a ratio of 2, not e.
    q, k, v, dy = ([0.] * (2 * d) for _ in range(4))
    q[0] = q[1] = k[0] = k[d] = 8192.
    k[d + 1], v[d], dy[0] = 1. / 1024, 1., 1.
    out, _, _, dv, _, _ = run_packed(exe, dtype, d, (q, k, v, dy))
    prob = 1 / (1 + math.exp(-1))
    check_values('adjacent logits O', out[:1], [prob], 2e-3 if dtype == 'fp16' else 1e-2)
    check_values('adjacent logits dV', (dv[0], dv[d]), (1 - prob, prob), tol)

    # Non-power-of-two scale and unequal MMAC operands expose a fused
    # multiply-subtract, even when both keys produce the very same logit.
    d = 128
    q = [float((67 + 13 * i % 113) * 2 ** (i % 6 - 2)) for i in range(d)] * 2
    v, dy = [0.] * (2 * d), [1.] + [0.] * (2 * d - 1)
    _, _, _, dv, _, _ = run_packed(exe, dtype, d, (q, q, v, dy))
    check_values('D128 equal logits dV', (dv[0], dv[d]), (.5, .5), tol)

    # Adding a constant to every score leaves softmax unchanged, so equal
    # keys imply dQ=0, including when the same Dropout mask is replayed.
    d = 64
    q, k, v, dy = ([0.] * (32 * d) for _ in range(4))
    k[::d] = [256.] * 32
    v[::d] = [1.] * 16 + [1. + step] * 16
    dy[0] = .5
    _, dq, *_ = run_packed(exe, dtype, d, (q, k, v, dy))
    check_values('equal keys dQ', dq[:1], [0.], tol)
    if dropout:
        v[::d] = [1.] * 32
        dy[0] = 8.
        _, dq, *_ = run_packed(exe, dtype, d, (q, k, v, dy), .22)
        check_values('replayed equal keys dQ', dq[:1], [0.], tol)


def check_packed_numerics(exe, dropout):
    for dtype in TYPES:
        check_softmax_rounding(exe, dtype, dropout)
        check_equal_keys(exe, dtype)
        check_cancelled_dot(exe, dtype)
        check_packed_cancellation(exe, dtype)
        check_dominant_key(exe, dtype)
        check_large_logits(exe, dtype, dropout)
    for d in (64, 128):
        check_fp16_gradients(exe, d, 0.)
        if dropout:
            check_fp16_gradients(exe, d, 0.5)
    check_small_gradients(exe)
    check_fp16_gradient_range(exe)
    check_mixed_gradients(exe)
    check_tiny_probabilities(exe)
    if dropout:
        check_tiny_dropout_probability(exe)
        check_dropout_forward(exe, 'fp16', 0.99999)
        check_dropout_forward(exe, 'fp16', 0.99)
        check_dropout_forward(exe, 'bf16', 0.99)
        check_bf16_dv(exe)
        check_bf16_recompute(exe)
        check_dropout_distribution(exe)
        subprocess.run([str(exe.resolve()), '--check-dropout-args'], check=True)
    print(f'Packed numerical regressions passed ({154 if dropout else 115} cases)')


def check_sink_rejection(exe):
    for dtype, verify in itertools.product(TYPES, (0, 1)):
        command = [str(exe.resolve()), '-mode=1', '-b=1', '-h=1', '-s=1', '-s_k=1',
                   '-d=64', f'-prec={dtype}', '-sink_grad=1', f'-v={verify}',
                   '-warmup=0', '-repeat=1']
        result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True)
        if result.returncode <= 0 or 'only supported for FP32/TF32' not in result.stdout:
            raise AssertionError(f'Expected sink rejection for {dtype} -v={verify}\n'
                                 f'{result.stdout}')
    print('Packed sink gradient rejection passed for FP16 and BF16 with -v=0 and -v=1')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fwd', type=Path)
    parser.add_argument('--benchmark', type=Path, help='FP16/BF16 benchmark for numerical checks')
    parser.add_argument('--bwd', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--full', action='store_true')
    mode.add_argument('--varlen', action='store_true', help='packed Group cases')
    mode.add_argument('--receipt4', action='store_true', help='packed dropout replay')
    mode.add_argument('--windows', action='store_true', help='Batch and Group mask boundaries')
    mode.add_argument('--replay', action='store_true', help='backward replay policy checks')
    mode.add_argument('--batch-dropout', action='store_true', help='Batch forward dropout RNG')
    mode.add_argument('--batch-repeat', action='store_true', help='Batch backward dQ workspace reuse')
    args = parser.parse_args()
    if args.batch_repeat:
        if not args.benchmark:
            parser.error('--batch-repeat requires --benchmark')
        rows = check_batch_repeat(args.benchmark)
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / 'results.json').write_text(json.dumps(rows, indent=2))
        return 0
    if not args.batch_dropout and not args.bwd:
        parser.error('--bwd is required unless --batch-dropout is selected')
    if not args.replay and not args.fwd:
        parser.error('--fwd is required unless --replay is selected')
    if args.benchmark:
        if not (args.varlen or args.receipt4):
            parser.error('--benchmark requires --varlen, --receipt4 or --batch-repeat')
        check_packed_numerics(args.benchmark, args.receipt4)
    if args.varlen or args.receipt4:
        check_sink_rejection(args.bwd)
    args.output.mkdir(parents=True, exist_ok=True)
    rows = []
    selected = ((*c, None) for c in cases(args.full))
    if args.varlen or args.receipt4:
        selected = receipt4_cases() if args.receipt4 else varlen_cases()
    elif args.replay:
        selected = replay_cases()
    elif args.windows:
        selected = window_cases()
    elif args.batch_dropout:
        selected = batch_dropout_cases()
    for index, (op, dtype, sq, sk, dim, mask, batch, hq, hk, options) in enumerate(selected):
        name = f'{op}-{dtype}-q{sq}-k{sk}-d{dim}-m{mask}-b{batch}-h{hq}-hk{hk}'
        high_dropout = args.receipt4 and '-p_drop=0.99' in options
        replay = args.receipt4 and ('-p_drop=0.22' in options or high_dropout)
        if args.windows:
            name += ''.join(options)
        elif args.replay:
            name += '-no-store' if '-s_randval=0' in options else '-auto'
        elif high_dropout:
            name += '-drop-0.99'
        elif replay or args.batch_dropout:
            name += '-drop-device' if '-drop_prefs=1' in options else '-drop-host'
        command = [str(getattr(args, op).resolve()), '-v=1', '-p_drop=0', '-seed=142',
                   '-warmup=0', '-repeat=1', '-kname=1', f'-prec={dtype}',
                   f'-s={sq}', f'-s_k={sk}', f'-d={dim}', f'-mask={mask}',
                   f'-b={batch}', f'-h={hq}', f'-h_k={hk}']
        if op == 'fwd':
            command.append('-lse=1')
        if args.windows:
            command.extend(options)
        elif options is not None:
            command[2:3] = options
            command.append('-mode=0' if args.batch_dropout else '-mode=1')
        env = os.environ.copy()
        if op == 'bwd' and (args.receipt4 or args.replay):
            env['CK_TILE_FMHA_BWD_DEBUG_D'] = '1'
        result = subprocess.run(command, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, check=False)
        (args.output / (name + '.log')).write_text(' '.join(command) + '\n' + result.stdout)
        valid = result.returncode == 0 and 'valid:y' in result.stdout
        text = result.stdout
        marker = '_group_online_' if op == 'fwd' else '_group_fused_'
        metrics = {}
        if args.batch_dropout:
            valid &= '_batch_' in text and '_dropout_' in text
        if args.varlen:
            fast = not options and hq == hk and dim in (64, 128) and mask in ('0', 't')
            valid &= '_group_' in text and (marker in text) == fast
        elif args.receipt4:
            suffix = '_dropout' if op == 'fwd' else '_replay'
            fast = mask in ('0', 't')
            valid &= (marker in text) == fast
            if fast:
                valid &= (suffix in text) == replay
        if (args.receipt4 or args.replay) and op == 'bwd':
            tol = 5e-3 if dtype == 'fp16' else 3e-2
            for key in ('rtol', 'atol', 'dq_max_abs_error', 'dk_max_abs_error', 'dv_max_abs_error'):
                match = re.search(rf'\b{key}=([^,\s]+)', text)
                if match and math.isfinite(float(match[1])):
                    metrics[key] = float(match[1])
            if args.receipt4 or '-s_randval=0' in options:
                valid &= 's_randval:0' in text
            valid &= len(metrics) == 5
            valid &= metrics.get('rtol') == metrics.get('atol') == tol
        rows.append({'case': name, 'exit': result.returncode, 'valid': valid})
        rows[-1].update(metrics)
        if not valid or index % 100 == 0:
            print(json.dumps(rows[-1]), flush=True)
    (args.output / 'results.json').write_text(json.dumps(rows, indent=2))
    print(f'TOTAL {len(rows)} PASS {sum(r["valid"] for r in rows)}', flush=True)
    return 0 if all(r['valid'] for r in rows) else 1


if __name__ == '__main__':
    raise SystemExit(main())
