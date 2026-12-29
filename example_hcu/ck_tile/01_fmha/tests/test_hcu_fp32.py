# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT

"""Check gfx936/gfx938 training kernels with CPU references.

TF32 forward is compared to strict FP32. The standalone backward example
uses CPU TF32 GEMM operands to reconstruct matching forward statistics.
For the device pair, run example_hcu/ck_tile/01_fmha/benchmarks/benchmark_fp32.py
from the repository root to compare against strict FP32.
Build tile_fmha_fp32_benchmark to include the independent dropout sampling check.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import itertools
from pathlib import Path
import re
import subprocess


def forward_cases():
    # One representative per simplified-mask FP32 contract, independent of tiling.
    dims = [(32, 32), (48, 48), (64, 64), (96, 128), (128, 128), (192, 192), (256, 256)]
    for (d, dv), mode, mask, bias, lse, drop, sink in itertools.product(
            dims, (0, 1), ('0', 'b:7,2'), ('n', 'e:2', 'a:1'), (0, 1), (0, 0.2), (0, 1)):
        yield dict(d=d, d_v=dv, mode=mode, mask=mask, bias=bias, lse=lse, p_drop=drop,
                   init_sink=sink, pack_gqa=0, drop_prefs=mode)


def forward_edges(arch, prec='fp32'):
    # Negative scaling must leave masked entries and the initial row maximum at -inf.
    yield dict(d=64, mode=0, b=1, h=1, s=4, s_k=7, mask='t', lse=1, scale_s=-1)
    # Include enough Philox tiles to exercise both sides of the fractional threshold.
    for p_drop, device_seed in itertools.product((0.99, 0.99999), (0, 1)):
        yield dict(d=64, mode=0, b=1, h=1, s=64, s_k=128, mask='0', lse=1,
                   p_drop=p_drop, drop_seed=123456, drop_offset=0, drop_prefs=device_seed)
    for d in (64, 128):
        base = dict(d=d, mode=0, b=1, h=1, s=512, s_k=512, mask='0', lse=1, pack_gqa=0)
        for sq, sk, mask in [(128, 128, 't'), (512, 256, 'b'), (256, 512, 't'),
                             (256, 128, 'b:7,2'), (512, 512, 't:7,3'), (1088, 128, '0')]:
            if prec == 'tf32':
                if arch == 'gfx938' and d == 128 and sq >= 1024:
                    yield dict(base, s=sq, s_k=sk, mask=mask, route='batch_online_b32x16')
                    continue
                n = 16
            elif arch == 'gfx936':
                n = 16 if mask != '0' else (64 if d == 64 else 32)
            else:
                n = 16 if d == 64 else (64 if mask != '0' else 32)
            yield dict(base, s=sq, s_k=sk, mask=mask, route=f'batch_online_b16x{n}')
        for mask in ('0', 't'):
            yield dict(base, h=32, h_k=32, s=64, s_k=64, mask=mask, route='batch_online_')
        for sq, sk, mask in [(64, 128, 't'), (128, 64, 'b'), (64, 64, 't:7,3')]:
            yield dict(base, s=sq, s_k=sk, mask=mask, route='batch_online_')
        yield dict(base, s=64, s_k=63, mask='t', route='batch_b')
        for layout in (0, 1):
            yield dict(base, b=2, h=2, iperm=layout, operm=layout, route='batch_online_')
        for overrides in [dict(s=511), dict(s_k=513), dict(lse=0), dict(d_v=d-1),
                          dict(bias='a:1'), dict(p_drop=0.2), dict(init_sink=1)]:
            yield dict(base, **overrides, route='batch_b')
        if d == 64:
            online = arch == 'gfx936' or prec == 'tf32'
            yield dict(base, s=1024, route='batch_online_' if online else 'batch_b')
        # Thresholds use 256 queries per head. Test rectangular GQA, a
        # partially empty window and both sides of the K/V reuse cutoffs.
        for mask in ('0', 'b:7,2'):
            if d == 64 and arch == 'gfx938' and mask == '0':
                cases = [(31, '16x16'), (32, '32x16'), (255, '32x16'), (256, '32x64')]
            elif d == 64 and arch == 'gfx936' and prec == 'tf32' and mask == '0':
                for h, sk, tile in [(31, 64, '16x16,'), (32, 64, '16x16_w4'),
                                    (511, 512, '16x16_w4'), (512, 448, '16x16_w4'),
                                    (512, 512, '64x64')]:
                    yield dict(base, h=h, s=256, s_k=sk, route='batch_online_b' + tile)
                continue
            else:
                if prec == 'tf32':
                    heads = 16 if arch == 'gfx936' else (4 if d == 128 else 32)
                elif d == 128:
                    heads = (32 if mask == '0' else 128) if arch == 'gfx936' else (16 if mask == '0' else 32)
                else:
                    heads = (256 if mask == '0' else 128) if arch == 'gfx936' else 64
                cases = [(heads - 1, '16x'), (heads, '32x64' if d == 64 else '32x16')]
            for h, tile in cases:
                yield dict(base, h=h, s=256, s_k=64, mask=mask, route='batch_online_b' + tile)


def backward_cases():
    # With dropout, exercise both the no-storage and saved random byte paths.
    for d, mode, mask, (bias, dbias), (drop, store), det in itertools.product(
            (32, 64, 128), (0, 1), ('0', 't:7,3'), (('n', 0), ('e:2', 0), ('e:2', 1), ('a:1', 0)),
            ((0, 0), (0.2, 0), (0.2, 1)), (0, 1)):
        yield dict(d=d, mode=mode, mask=mask, bias=bias, dbias=dbias, p_drop=drop,
                   store_randval=store, deterministic=det, drop_prefs=mode, sink_grad=dbias)


def backward_edges():
    for store in (0, 1):
        yield dict(d=64, mode=0, b=1, h=1, s=64, s_k=128, mask='0', deterministic=0,
                   p_drop=0.99, store_randval=store, drop_seed=123456, drop_offset=0)
    # Exercise both sides of the independent-output kernel's length limit. A
    # neutral sink leaves probabilities unchanged but requires regular BWD.
    for d in (64, 128):
        for sq, sk, mask in [(37, 53, '0'), (64, 64, 'b'), (63, 64, 'g:4,8'),
                             (64, 65, 't:0,0'), (65, 64, 'b:2,3')]:
            short = max(sq, sk) <= 64
            case = dict(d=d, mode=0, h=1, s=sq, s_k=sk, mask=mask, deterministic=int(mask != '0'))
            yield dict(case, route='short' if short else 'batch_')
            if short:
                yield dict(case, sink_grad=1, sink_regime='neutral')
    # An all-empty K batch has no dQ partials. Mixed batches can have zero,
    # one, and multiple partials in the same padded allocation.
    for d in (32, 64, 128):
        for sq, sk in [('23,31', '0,0'), ('0,0', '19,31'), ('0,31', '17,0'), ('23,31', '0,129')]:
            yield dict(d=d, mode=1, s=sq, s_k=sk, s_qpad='32,32', s_kpad='32,144',
                       mask='b', sink_grad=1, deterministic=1)


def backward_long(arch, prec='fp32'):
    tf32 = prec == 'tf32'
    for d in (64, 128):
        # Tile selection, fully masked rows/columns, GQA and both layouts.
        base = dict(d=d, mode=0, h=1, s=512, s_k=512, mask='0', deterministic=0)
        for sq, sk, mask, rows in [
                (128, 128, '0', 16), (512, 512, '0', 16), (512, 256, 'b', 16),
                (256, 512, 't', 16), (640, 640, 't:7,3', 16), (704, 704, '0', 32),
                (1024, 1024, 't', 16), (1024, 512, 'b:7,2', 32), (1024, 1024, '0', 32)]:
            if arch == 'gfx938' and max(sq, sk) in (704, 1024):
                rows = 16
            yield dict(base, s=sq, s_k=sk, mask=mask, deterministic=int(mask != '0'),
                       route=f'long_b{rows}x64')
        yield dict(base, h=2, mask='t', deterministic=1, route='long_b16x64')
        yield dict(base, b=2, h=2, iperm=0, operm=0, deterministic=1, route='long_b32x64')
        # Length, layout and feature combinations that need the general path.
        for overrides in [dict(s=511), dict(s_k=513), dict(s=64, s_k=128),
                          dict(s=128, s_k=320), dict(d_v=d-1), dict(bias='e:2', dbias=1),
                          dict(bias='a:1'), dict(p_drop=0.2, store_randval=1),
                          dict(sink_grad=1, sink_regime='neutral')]:
            yield dict(base, **overrides)
        # Contiguous equal-length MHA. Check vector stores across heads,
        # causal tiles, and both sides of the short-grid threshold.
        n = d // 4
        heads = 8
        vec = dict(base, h=heads, h_k=heads, s=64, s_k=64, deterministic=1)
        for mask in ('0', 't', 'b'):
            yield dict(vec, mask=mask, route=f'vector_b32x{n}')
        yield dict(vec, h=heads-1, h_k=heads-1, route='short')
        for extra in [dict(iperm=0), dict(operm=0), dict(h_k=1), dict(mask='t:7,3')]:
            yield dict(vec, **extra, route='short')
        yield dict(base, b=2, h=8, h_k=8, s=256, s_k=256, route=f'vector_b32x{n}')
        if d == 128:
            # Cross the minimum grid size for each supported sequence length.
            # At S=512 on gfx936 TF32, seven heads are below both the
            # grouped and vector thresholds, so fall back to the long kernel.
            heads512 = 8 if tf32 and arch == 'gfx936' else 32
            for length, batch, count, passes in [(128, 1 if tf32 else 2, 32, 1),
                                                  (256, 4, 32, 2), (512, 1, heads512, 1),
                                                  (1024, 1, 8, 1)]:
                yield dict(base, b=batch, h=count, h_k=count, s=length, s_k=length,
                           deterministic=1, route=f'head_b32x32_p{passes}')
                if length != 1024:
                    yield dict(base, b=batch, h=count-1, h_k=count-1, s=length, s_k=length,
                               route='long_b32x64' if count == 8 else 'vector_b32x32')
            # A 256 MiB budget holds exactly 64 heads at S=1024. Check
            # the next even H across two passes and the odd-H fallback.
            for count, route in [(64, 'head_b32x32_p1'), (66, 'head_b32x32_p2'),
                                 (65, 'vector_b32x32')]:
                yield dict(base, b=1, h=count, h_k=count, s=1024, s_k=1024, route=route)
            # Odd head counts work in one pass but cannot split into two.
            yield dict(base, b=2, h=31, h_k=31, route='head_b32x32_p1')
            yield dict(base, b=5, h=31, h_k=31, s=256, s_k=256, route='vector_b32x32')
            yield dict(base, b=1, h=32, h_k=32, s=320, s_k=320, route='vector_b32x32')
            causal_heads = tf32 and arch == 'gfx938'
            yield dict(base, b=2, h=32, h_k=32, s=128, s_k=128, mask='t',
                       route='causal_head_b32x32_p1' if causal_heads else 'vector_b32x32')
            if not tf32 and arch == 'gfx938':
                # FP32 shares the triangular scratch at D128 only for S=2048.
                for length, batch, count, mask, route in [
                        (1024, 1, 8, 't', 'vector_b32x32'),
                        (2048, 1, 8, 't', 'causal_head_b32x32_p1'),
                        (2048, 2, 16, 'b', 'causal_head_b32x32_p2'),
                        (2048, 1, 33, 'b', 'vector_b32x32')]:
                    yield dict(base, b=batch, h=count, h_k=count, s=length, s_k=length, mask=mask,
                               deterministic=int(mask == 'b'), route=route)
                # At 32 contiguous heads the dense passes cover 9, 9, 14 heads.
                # A ten-head scratch buffer keeps 20 heads in two even passes.
                for batch, count, passes in [(1, 20, 2), (1, 32, 3), (2, 16, 3)]:
                    yield dict(base, b=batch, h=count, h_k=count, s=2048, s_k=2048,
                               route=f'head_b32x32_p{passes}')
            if causal_heads:
                # At S=2048 the packed triangle fits 31 heads in 256 MiB.
                # Check the diagonal, multiple passes and indivisible H.
                for length, batch, h, route in [
                        (128, 1, 31, 'vector_b32x32'), (128, 1, 32, 'causal_head_b32x32_p1'),
                        (512, 1, 31, 'vector_b32x32'), (512, 1, 32, 'causal_head_b32x32_p1'),
                        (512, 4, 33, 'causal_head_b32x32_p1'), (2048, 1, 31, 'causal_head_b32x32_p1'),
                        (2048, 2, 16, 'causal_head_b32x32_p2'), (2048, 1, 33, 'vector_b32x32')]:
                    yield dict(base, b=batch, h=h, h_k=h, s=length, s_k=length, mask='b',
                               deterministic=1, route=route)
            yield dict(base, h=8, h_k=8, s=256, s_k=256, mask='t', deterministic=1,
                       route='vector_b32x32')
            yield dict(base, h=8, h_k=8, s=256, s_k=256, mask='t:7,3',
                       route='long_b32x64')
        else:
            if arch == 'gfx938':
                # D64 can share dS for long unmasked sequences. Check the
                # 512-token threshold, an odd H, and two passes at 1024.
                for length, batch, count, route in [
                        (512, 1, 31, 'vector_b32x16'), (512, 1, 32, 'head_b32x32_p1'),
                        (1024, 1, 8, 'head_b32x32_p1'), (1024, 1, 65, 'vector_b32x16'),
                        (1024, 2, 34, 'head_b32x32_p2')]:
                    yield dict(base, b=batch, h=count, h_k=count, s=length, s_k=length,
                               deterministic=int(tf32), route=route)
                if not tf32:
                    # Each head uses 16 MiB at S=2048. Exercise the small
                    # grid and the first split above the 256 MiB budget.
                    for count, route in [(8, 'head_b32x32_p1'), (17, 'vector_b32x16'),
                                         (18, 'head_b32x32_p2')]:
                        yield dict(base, b=1, h=count, h_k=count, s=2048, s_k=2048, route=route)
            yield dict(base, h=8, h_k=8, s=256, s_k=256,
                       route='vector_b32x16' if tf32 or arch == 'gfx936' else 'long_b32x64')
            causal_heads = tf32 and arch == 'gfx938'
            if causal_heads:
                for length, batch, h, route in [
                        (512, 1, 7, 'long_b32x64'), (512, 1, 8, 'causal_head_b32x32_p1'),
                        (2048, 2, 16, 'causal_head_b32x32_p2'), (2048, 1, 33, 'vector_b32x16')]:
                    yield dict(base, b=batch, h=h, h_k=h, s=length, s_k=length, mask='b',
                               deterministic=1, route=route)
                yield dict(base, h=8, h_k=8, mask='t:7,3', route='batch_')
            else:
                yield dict(base, h=8, h_k=8, s=512, s_k=512, mask='t',
                           route='vector_b32x16' if tf32 or arch == 'gfx938' else 'long_b32x64')
            if not tf32 and arch == 'gfx938':
                yield dict(base, h=7, h_k=7, s=512, s_k=512, mask='t', route='long_b32x64')
            route = 'causal_head_b32x32_p1' if causal_heads else 'vector_b32x16'
            for h in (31, 32):
                yield dict(base, h=h, h_k=h, s=128, s_k=128, mask='t', deterministic=1,
                           route=route if h == 32 else 'long_b32x64')
            if tf32:
                # Only causal S=128 needs 32 heads. Unmasked S=128 and
                # longer causal sequences use vector tiles from eight heads.
                for length, mask in [(128, '0'), (256, 't')]:
                    yield dict(base, h=7, h_k=7, s=length, s_k=length, mask=mask,
                               route='long_b16x64' if arch == 'gfx938' else 'long_b32x64')
                    yield dict(base, h=8, h_k=8, s=length, s_k=length, mask=mask,
                               route='vector_b32x16')
    # Extra score recomputation stops paying off for large D64 grids.
    yield dict(d=64, mode=0, h=5, s=512, s_k=512, mask='0', deterministic=0)
    yield dict(d=64, mode=0, h=5, s=512, s_k=512, mask='t', deterministic=1,
               route='long_b16x64' if arch == 'gfx938' else 'long_b32x64')
    yield dict(d=128, mode=0, h=1, s=2048, s_k=2048, mask='0', deterministic=1,
               route='long_b32x64')


def run(exe, op, params, prec):
    group = params['mode']
    args = dict(prec=prec, h=2, h_k=1, v=1, kname=1, time=0, seed=142, drop_seed=31,
                drop_offset=77, iperm=1-group, operm=1-group)
    if group:
        args.update(b=2, s='21,13', s_k='137,33', s_qpad='32,16', s_kpad='144,48')
    else:
        args.update(b=1, s=21, s_k=73)
    args.update((key, value) for key, value in params.items() if key != 'route')
    cmd = [str(exe)] + [f'-{key}={value}' for key, value in args.items()]
    result = subprocess.run(cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            timeout=120, check=False)
    log = result.stdout
    route = params.get('route', 'group_' if group else 'batch_')
    expected = f"fmha_{op}_d{args['d']}_{prec}_{route}"
    ok = result.returncode == 0 and 'valid:y' in log and expected in log
    if op == 'bwd':
        if route.startswith(('vector_', 'head_', 'causal_head_')):
            ok &= f"fmha_bwd_dot_do_o_d{args['d']}_{prec}_row@" in log
        ok &= ('_storerandval' in log) == bool(args.get('store_randval'))
        ok &= ('_dropout_replay' in log) == bool(args.get('p_drop'))
        ok &= not args['deterministic'] or 'bitwise:y' in log
    return ok, ' '.join(cmd), log


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bin', type=Path, help='directory with tile_example_fmha_{fwd,bwd}')
    parser.add_argument('--prec', choices=('fp32', 'tf32'), default='fp32',
                        help='device GEMM precision; input and output tensors remain FP32')
    parser.add_argument('--arch', choices=('gfx936', 'gfx938'), default='gfx936',
                        help='target for checking architecture-specific kernel names')
    parser.add_argument('--op', choices=('fwd', 'bwd', 'both', 'edges', 'long', 'fwd_edges', 'dropout'),
                        default='both', help='dropout runs only the independent sampling check')
    parser.add_argument('--jobs', type=int, default=1, help='concurrent checks; not for benchmarking')
    args = parser.parse_args()
    failed = 0
    benchmark = args.bin / 'tile_fmha_fp32_benchmark'
    if args.op == 'dropout' or (args.op in ('both', 'fwd', 'fwd_edges') and benchmark.is_file()):
        result = subprocess.run([str(benchmark.resolve(strict=True)), '--check-dropout', args.prec],
                                timeout=120, check=False)
        failed += int(result.returncode != 0)
        print('dropout sampling', 'PASS' if result.returncode == 0 else 'FAIL', flush=True)
    for name, op, cases in [('fwd', 'fwd', forward_cases),
                            ('fwd_edges', 'fwd', lambda: forward_edges(args.arch, args.prec)),
                            ('bwd', 'bwd', backward_cases), ('edges', 'bwd', backward_edges),
                            ('long', 'bwd', lambda: backward_long(args.arch, args.prec))]:
        if args.op not in ('both', op, name):
            continue
        exe = (args.bin / ('tile_example_fmha_' + op)).resolve(strict=True)
        errors = {}
        passed = total = 0
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            results = pool.map(lambda case: run(exe, op, case, args.prec), cases())
            for ok, cmd, log in results:
                total += 1
                passed += int(ok)
                print('PASS' if ok else 'FAIL', total, cmd, '\n' + log.strip(), flush=True)
                for field, value in re.findall(r'(\w+)_max_abs_error=([^, ]+)', log):
                    errors[field] = max(float(value), errors.get(field, 0.0))
        print(f'{name} PASSED {passed}/{total}, max_abs={errors}', flush=True)
        failed += total - passed
    return int(failed != 0)


if __name__ == '__main__':
    raise SystemExit(main())
