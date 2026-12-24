# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT

"""Compare CK FP32 or TF32 with explicit Torch eager attention (O and LSE)."""

import argparse
import csv
import gc
from importlib.metadata import version
from itertools import product
import math
import os
from pathlib import Path
import random
from statistics import median
import subprocess
import sys
import tempfile

import numpy as np
import torch


SHAPES = list(product((1, 8), (8, 32), (64, 128, 512, 1024, 2048), (64, 128)))
MASKS = ('none', 'causal')
SEED = 20261215
ROUNDS = 5
TORCH_BUILD = '2.14.1+dtk2610.2611131937.gd078b0'


def iterations(b, h, s):
    elements = b * h * s * s
    if elements <= 8 * 1024**2:
        return 30, 100
    if elements <= 64 * 1024**2:
        return 10, 30
    return 5, 15


def torch_times(fn, warmup, repeat):
    samples = []
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    for _ in range(ROUNDS):
        for _ in range(warmup):
            fn()
        start.record()
        for _ in range(repeat):
            fn()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) / repeat)
    return samples


def run_ck(exe, inputs, causal, warmup, repeat, prec):
    b, h, s, d = inputs[0].shape
    with tempfile.TemporaryDirectory() as directory:
        output = Path(directory) / 'outputs.f32'
        params = (b, h, s, d, int(causal), warmup, repeat, ROUNDS)
        cmd = [exe, *map(str, params), output]
        if prec == 'tf32':
            cmd.append(prec)
        proc = subprocess.run(cmd,
                              input=b''.join(x.numpy().tobytes() for x in inputs),
                              stdout=subprocess.PIPE)
        log = proc.stdout.decode()
        print(log, end='', flush=True)
        proc.check_returncode()
        if prec == 'tf32' and any(f'fmha_{op}_d{d}_tf32_' not in log for op in ('fwd', 'bwd')):
            raise RuntimeError('Missing CK TF32 forward or backward kernel in dispatch log')
        raw = np.fromfile(output, dtype=np.float32)
    sizes = [b * h * s * n for n in (d, 1, d, d, d)]
    if raw.size != sum(sizes):
        raise RuntimeError('Incomplete CK output')
    tensors = [torch.from_numpy(x) for x in np.split(raw, np.cumsum(sizes)[:-1])]
    samples = [tuple(map(float, line.split()[1:])) for line in log.splitlines()
               if line.startswith('ck_sample_ms ')]
    if len(samples) != ROUNDS or any(len(pair) != 2 for pair in samples):
        raise RuntimeError('Incomplete CK timings')
    return tensors, list(zip(*samples))


def check_outputs(row, actual, expected, prec):
    for name, got, ref in zip(('O', 'LSE', 'dQ', 'dK', 'dV'), actual, expected):
        ref = ref.detach().cpu().flatten()
        forward = name in ('O', 'LSE')
        tol = 1e-5 if forward else 1e-4
        error = (got - ref).abs()
        row[name + '_max_abs'] = error.max().item()
        if prec == 'tf32':
            # Bound both isolated outliers and accumulated error against strict FP32.
            tol = 4e-3 if forward else 1e-2
            limit = 3e-3 if forward else 5e-3
            rel_l2 = (torch.linalg.vector_norm(error, dtype=torch.float64) /
                      torch.linalg.vector_norm(ref, dtype=torch.float64)).item()
            row[name + '_rel_l2'] = rel_l2
            print(f'{name} rel_l2={rel_l2:.8e} limit={limit:g}')
            if not math.isfinite(rel_l2) or rel_l2 > limit:
                raise AssertionError(f'{name}: invalid relative L2 error {rel_l2}, limit {limit:g}')
        print(f'{name} max_abs={row[name + "_max_abs"]:.8e} atol=rtol={tol:g}')
        torch.testing.assert_close(got, ref, atol=tol, rtol=tol, equal_nan=False)
    print('valid:y', flush=True)


def time_torch(fwd, out, qkv, do, warmup, repeat):
    # Neither graph construction nor recomputing forward is timed in backward.
    def bwd():
        return torch.autograd.grad(out, qkv, do, retain_graph=True, create_graph=False)

    with torch.no_grad():
        fwd_times = torch_times(fwd, warmup, repeat)
    return fwd_times, torch_times(bwd, warmup, repeat)


def set_matmul_mode(allow_tf32):
    torch.set_float32_matmul_precision('high' if allow_tf32 else 'highest')
    torch.backends.cuda.matmul.allow_tf32 = allow_tf32
    if torch.backends.cuda.matmul.allow_tf32 != allow_tf32:
        raise RuntimeError('Could not set Torch matmul TF32 policy')


def run_case(exe, shape, mask, prec):
    b, h, s, d = shape
    warmup, repeat = iterations(b, h, s)
    row = dict(B=b, H=h, S=s, D=d, mask=mask, warmup=warmup, repeat=repeat, rounds=ROUNDS)
    allow_tf32 = prec == 'tf32'
    row.update(prec=prec, accuracy_backend='eager_fp32',
               torch_backend='eager_allow_tf32' if allow_tf32 else 'eager_fp32')
    print('case', row, flush=True)
    gen = torch.Generator(device='cpu').manual_seed(SEED)
    inputs = [torch.randn(shape, dtype=torch.float32, generator=gen) for _ in range(4)]
    actual, ck_samples = run_ck(exe, inputs, mask == 'causal', warmup, repeat, prec)

    q, k, v = [x.to('cuda').requires_grad_(True) for x in inputs[:3]]
    do = inputs[3].to('cuda')
    del inputs
    scale = 1.0 / math.sqrt(d)
    hidden = torch.ones(s, s, dtype=torch.bool, device='cuda').triu(1) if mask == 'causal' else None

    def fwd():
        scores = torch.matmul(q, k.transpose(-2, -1)) * scale
        if hidden is not None:
            scores = scores.masked_fill(hidden, float('-inf'))
        return torch.matmul(scores.softmax(dim=-1), v), torch.logsumexp(scores, dim=-1)

    set_matmul_mode(False)
    out, lse = fwd()
    grads = torch.autograd.grad(out, (q, k, v), do)
    check_outputs(row, actual, (out, lse, *grads), prec)
    del out, lse, grads, actual

    # Build the timed backward graph under the same matmul policy as timed forward.
    try:
        set_matmul_mode(allow_tf32)
        print(f'Torch eager precision={torch.get_float32_matmul_precision()} '
              f'allow_tf32={torch.backends.cuda.matmul.allow_tf32}', flush=True)
        out, _ = fwd()
        fwd_times, bwd_times = time_torch(fwd, out, (q, k, v), do, warmup, repeat)
    finally:
        set_matmul_mode(False)
    for fwd_ms, bwd_ms in zip(fwd_times, bwd_times):
        print(f'torch_sample_ms {fwd_ms:.9f} {bwd_ms:.9f}')
    for op, ck, ref in zip(('fwd', 'bwd'), ck_samples, (fwd_times, bwd_times)):
        if not all(math.isfinite(x) and x > 0 for x in (*ck, *ref)):
            raise RuntimeError(f'Invalid {op} event timings')
        # Use the same nine-decimal samples that are recorded in the log.
        ck_ms = median(ck)
        ref_ms = round(median(ref), 9)
        row[f'ck_{op}_ms'] = ck_ms
        row[f'torch_{op}_ms'] = ref_ms
        row[f'{op}_speedup'] = ref_ms / ck_ms
        print(f'{op} CK={ck_ms:.6f} ms Torch={ref_ms:.6f} ms speedup={ref_ms/ck_ms:.3f}x')
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--exe', type=Path, required=True, help='tile_fmha_fp32_benchmark executable')
    parser.add_argument('--output', type=Path, required=True, help='destination TSV file')
    parser.add_argument('--prec', choices=('fp32', 'tf32'), default='fp32',
                        help='time Torch eager with TF32 disabled (fp32, default) or allowed (tf32); '
                             'both validate against strict FP32 eager')
    parser.add_argument('--shape', type=int, nargs=4, metavar=('B', 'H', 'S', 'D'),
                        help='one shape from the report (default: all 40)')
    parser.add_argument('--mask', choices=MASKS, help='default: run both masks')
    parser.add_argument('--check-speedup', action='store_true',
                        help='fail if any CK forward or backward median exceeds Torch Eager')
    args = parser.parse_args()
    exe = args.exe.resolve(strict=True)
    shapes = [tuple(args.shape)] if args.shape else SHAPES
    if shapes[0] not in SHAPES:
        parser.error('Expected B=1/8 H=8/32 S=64/128/512/1024/2048 D=64/128')
    if torch.cuda.device_count() != 1:
        parser.error('Select one gfx936 or gfx938 using HIP_VISIBLE_DEVICES')
    device = torch.cuda.get_device_properties(0)
    if getattr(device, 'gcnArchName', '').split(':')[0] not in ('gfx936', 'gfx938'):
        parser.error('Expected gfx936 or gfx938')
    set_matmul_mode(False)
    torch.backends.cudnn.allow_tf32 = False
    print(f'{device} HIP_VISIBLE_DEVICES={os.environ.get("HIP_VISIBLE_DEVICES")}')
    print(f'Python={sys.version.split()[0]} numpy={np.__version__} torch={version("torch")} '
          f'HIP={torch.version.hip} precision={torch.get_float32_matmul_precision()} '
          f'TF32={torch.backends.cuda.matmul.allow_tf32} seed={SEED}', flush=True)
    if version('torch') != TORCH_BUILD or torch.version.hip != '7.2.26365':
        print(f'WARNING: published measurements used torch {TORCH_BUILD} and HIP 7.2.26365')

    cases = list(product(shapes, (args.mask,) if args.mask else MASKS))
    if not args.shape and not args.mask:
        # Keep the published run order. Check the largest allocation early.
        random.Random(20261217).shuffle(cases)
        first = [((1, 8, 64, 64), 'none'), ((8, 32, 2048, 128), 'causal')]
        cases = first + [case for case in cases if case not in first]

    rows = []
    with args.output.open('w', newline='') as output:
        for i, (shape, mask) in enumerate(cases, 1):
            print(f'[{i}/{len(cases)}]', end=' ')
            row = run_case(exe, shape, mask, args.prec)
            if not rows:
                writer = csv.DictWriter(output, fieldnames=row.keys(), delimiter='\t', lineterminator='\n')
                writer.writeheader()
            writer.writerow(row)
            output.flush()
            rows.append(row)
            gc.collect()
            torch.cuda.empty_cache()

    for mask in (*MASKS, 'all'):
        group = [r for r in rows if mask == 'all' or r['mask'] == mask]
        if group:
            for op in ('fwd', 'bwd'):
                ratios = [r[f'{op}_speedup'] for r in group]
                print(f'{mask} {op} CK faster {sum(x > 1 for x in ratios)}/{len(group)} '
                      f'median speedup {median(ratios):.3f}x')
    if args.check_speedup:
        slower = [f"{op} B={r['B']} H={r['H']} S={r['S']} D={r['D']} mask={r['mask']}"
                  for r in rows for op in ('fwd', 'bwd')
                  if r[f'ck_{op}_ms'] > r[f'torch_{op}_ms']]
        if slower:
            raise SystemExit('CK exceeded Torch Eager time for\n' + '\n'.join(slower))
    print(f'PASS {len(rows)}/{len(cases)} -> {args.output}')


if __name__ == '__main__':
    main()
