# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT

"""Compare packed CK FMHA with per-sequence Torch 2.14 Eager on a single HCU."""

import argparse
import csv
from itertools import product
import math
import os
from pathlib import Path
from statistics import median
import subprocess
import tempfile

import torch

from benchmark_fp32 import MASKS, SEED, SHAPES, set_matmul_mode


DTYPES = {'fp16': torch.float16, 'bf16': torch.bfloat16}
ROUNDS = 3
OUTPUTS = ('O', 'dQ', 'dK', 'dV', 'LSE')
# (atol = rtol, relative L2 limit) against the same quantized inputs promoted to FP32.
LIMITS = {
    'fp16': {'O': (2e-3, 2e-3), 'grad': (5e-3, 4e-3)},
    'bf16': {'O': (1e-2, 1e-2), 'grad': (3e-2, 2e-2)},
}


def iterations(elements):
    if elements <= 8 * 1024**2:
        return 5, 20
    if elements <= 64 * 1024**2:
        return 2, 5
    return 1, 2


def run_ck(proc, row, inputs):
    # The peer consumes one request per line. Keep transfers outside both timers.
    h, t, d = inputs[0].shape
    with tempfile.TemporaryDirectory(dir='/tmp') as directory:
        src, dst = Path(directory) / 'inputs', Path(directory) / 'outputs'
        with src.open('wb') as handle:
            for x in inputs:
                x.view(torch.int16).numpy().tofile(handle)
        request = (row['prec'], h, d, int(row['mask'] == 'causal'), row['p_drop'], row['warmup'],
                   row['repeat'], row['rounds'], row['lengths'], src, dst)
        print(*request, file=proc.stdin, flush=True)
        for line in proc.stdout:
            if line.startswith('RESULT '):
                _, fwd, bwd = line.split()
                row['ck_fwd_ms'], row['ck_bwd_ms'] = float(fwd), float(bwd)
                break
            print(line, end='')
        else:
            raise RuntimeError(f'CK exited before reporting timings (status {proc.wait()})')

        # Four packed 16-bit tensors followed by a [H, T] FP32 LSE.
        size = 4 * h * t * d + 2 * h * t
        random_size = h * t * row['S'] if row['p_drop'] else 0
        if dst.stat().st_size != size * 2 + random_size:
            raise RuntimeError('Incorrect CK output size')
        data = torch.from_file(str(dst), dtype=torch.int16, size=size)
        values = data[:4*h*t*d].view(inputs[0].dtype).reshape(4, h, t, d)
        lse = data[4*h*t*d:].view(torch.float32).reshape(h, t)
        random = None
        if random_size:
            raw = torch.from_file(str(dst), dtype=torch.uint8, size=size * 2 + random_size)
            random = raw[size * 2:].reshape(h, t, row['S'])
        return (*values.unbind(), lse), random


def eager(qkv, lengths, hidden, p_drop, keep=None):
    """Separate attention matrices for each sequence, with no work on padding."""
    scale = 1.0 / math.sqrt(qkv[0].size(-1))
    outputs, lses = [], []
    offset = 0
    for q, k, v in zip(*(x.split(lengths, dim=1) for x in qkv)):
        scores = torch.matmul(q, k.transpose(-2, -1)) * scale
        if hidden is not None:
            n = q.size(1)
            scores = scores.masked_fill(hidden[:n, :n], float('-inf'))
        probs = scores.softmax(dim=-1)
        if keep is not None:
            # The FP32 reference must use exactly the mask replayed by CK.
            n = q.size(1)
            probs = probs * keep[:, offset:offset+n, :n] / (1 - p_drop)
            offset += n
        elif p_drop:
            probs = torch.nn.functional.dropout(probs, p=p_drop, training=True)
        outputs.append(torch.matmul(probs, v))
        lses.append(torch.logsumexp(scores.float(), dim=-1))
    if len(lengths) == 1:
        return outputs[0], lses[0]
    return torch.cat(outputs, dim=1), torch.cat(lses, dim=1)


def validate(row, actual, inputs, lengths, hidden, random):
    qkv = [x.float().requires_grad_() for x in inputs[:3]]
    keep = None
    # Match the float argument of both CK launches before forming 1 - p.
    # At e.g. p=0.99999 the difference also affects the output scale.
    p_drop = torch.tensor(row['p_drop'], dtype=torch.float32)
    if random is not None:
        threshold = int((1 - p_drop) * 255)
        keep = random.to('cuda') <= threshold
    out, lse = eager(qkv, lengths, hidden, p_drop.item(), keep)
    gradients = torch.autograd.grad(out, qkv, inputs[3].float())
    failures = []
    for name, got, ref in zip(OUTPUTS, actual, (out.detach(), *gradients, lse.detach())):
        if name == 'LSE':
            tol, limit = 1e-4, 2e-5
        else:
            tol, limit = LIMITS[row['prec']]['O' if name == 'O' else 'grad']
        error = (got.to(ref.device).float() - ref).abs()
        norm = torch.linalg.vector_norm
        rel = (norm(error) / norm(ref).clamp_min(1e-12)).item()
        row[name + '_max_abs'] = error.max().item()
        row[name + '_rel_l2'] = rel
        ratio = (error / (tol * (1 + ref.abs()))).max().item()
        row[name + '_max_ratio'] = ratio
        if not math.isfinite(rel) or rel > limit or not math.isfinite(ratio) or ratio > 1:
            failures.append(name)
    if failures:
        raise AssertionError(f'Accuracy check failed for {", ".join(failures)}')


def measure(fn, warmup, repeat):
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
    return median(samples)


def run_case(proc, row, lengths):
    shape = (row['H'], sum(lengths), row['D'])
    gen = torch.Generator(device='cpu').manual_seed(SEED)
    inputs = [torch.randn(shape, generator=gen).to(DTYPES[row['prec']]) for _ in range(4)]
    actual, random = run_ck(proc, row, inputs)
    inputs = [x.to('cuda') for x in inputs]
    hidden = None
    if row['mask'] == 'causal':
        hidden = torch.ones(row['S'], row['S'], device='cuda', dtype=torch.bool).triu(1)
    validate(row, actual, inputs, lengths, hidden, random)
    del actual, random

    qkv = [x.requires_grad_() for x in inputs[:3]]
    with torch.no_grad():
        row['torch_fwd_ms'] = measure(lambda: eager(qkv, lengths, hidden, row['p_drop']),
                                      row['warmup'], row['repeat'])
    # Build the graph once, outside backward timing. Only O receives an upstream gradient.
    out, _ = eager(qkv, lengths, hidden, row['p_drop'])
    row['torch_bwd_ms'] = measure(lambda: torch.autograd.grad(out, qkv, inputs[3], retain_graph=True),
                                  row['warmup'], row['repeat'])
    for op in ('fwd', 'bwd'):
        ck, ref = row[f'ck_{op}_ms'], row[f'torch_{op}_ms']
        if not all(math.isfinite(ms) and ms > 0 for ms in (ck, ref)):
            raise RuntimeError(f'Invalid {op} event time')
        row[f'{op}_speedup'] = ref / ck


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--exe', type=Path, required=True, help='tile_fmha_fp16_bf16_benchmark')
    parser.add_argument('--output', type=Path, required=True, help='destination TSV file')
    parser.add_argument('--prec', choices=DTYPES, required=True)
    parser.add_argument('--shape', type=int, nargs=4, metavar=('B', 'H', 'S', 'D'))
    parser.add_argument('--mask', choices=MASKS)
    parser.add_argument('--p-drop', type=float, default=0.0,
                        help='dropout probability, requires receipt 4 in both directions')
    parser.add_argument('--check-speedup', action='store_true',
                        help='fail if any CK forward or backward median exceeds Torch Eager')
    parser.add_argument('--num-shards', type=int, default=1)
    parser.add_argument('--shard-index', type=int, default=0, help='zero-based shard index')
    args = parser.parse_args()
    if not 0 <= args.p_drop < 1 or torch.tensor(args.p_drop, dtype=torch.float32).item() >= 1:
        parser.error('Expected 0 <= p-drop < 1 in FP32')
    shapes = [tuple(args.shape)] if args.shape else SHAPES
    if shapes[0] not in SHAPES:
        parser.error('Expected B=1/8 H=8/32 S=64/128/512/1024/2048 D=64/128')
    cases = list(product(shapes, [args.mask] if args.mask else MASKS))
    if not 0 <= args.shard_index < args.num_shards <= len(cases):
        parser.error('Require 0 <= shard-index < num-shards <= number of cases')
    cases = cases[args.shard_index::args.num_shards]

    if not torch.version.hip or torch.cuda.device_count() != 1:
        parser.error('Select one HCU using HIP_VISIBLE_DEVICES')
    device = torch.cuda.get_device_properties(0)
    arch = device.gcnArchName.split(':')[0]
    if arch not in ('gfx936', 'gfx938') or not torch.__version__.startswith('2.14.'):
        parser.error('Expected gfx936 or gfx938 with PyTorch 2.14')
    set_matmul_mode(False)
    torch.manual_seed(SEED)
    print(f'{device} HIP_VISIBLE_DEVICES={os.environ.get("HIP_VISIBLE_DEVICES")}')
    print(f'torch={torch.__version__} HIP={torch.version.hip} seed={SEED}', flush=True)

    fields = 'arch prec B H S D mask p_drop lengths warmup repeat rounds'.split()
    for op in ('fwd', 'bwd'):
        fields.extend((f'ck_{op}_ms', f'torch_{op}_ms', f'{op}_speedup'))
    for name in OUTPUTS:
        fields.extend((name + '_max_abs', name + '_rel_l2', name + '_max_ratio'))
    fields.extend(('valid', 'error'))
    failures = 0
    slower = []
    with args.output.open('w', newline='') as output, subprocess.Popen(
        [args.exe.resolve(strict=True)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
    ) as proc:
        writer = csv.DictWriter(output, fieldnames=fields, delimiter='\t', lineterminator='\n')
        writer.writeheader()
        for i, ((b, h, s, d), mask) in enumerate(cases, 1):
            lengths = [s * (16 - j) // 16 for j in range(b)]
            warmup, repeat = iterations(h * sum(n*n for n in lengths))
            row = dict(arch=arch, prec=args.prec, B=b, H=h, S=s, D=d, mask=mask,
                       lengths=','.join(map(str, lengths)), warmup=warmup, repeat=repeat,
                       p_drop=args.p_drop, rounds=ROUNDS, valid='n')
            print(f'[{i}/{len(cases)}] {row}', flush=True)
            try:
                run_case(proc, row, lengths)
                row['valid'] = 'y'
                if args.check_speedup:
                    for op in ('fwd', 'bwd'):
                        if row[f'ck_{op}_ms'] > row[f'torch_{op}_ms']:
                            slower.append(f'{op} B={b} H={h} S={s} D={d} mask={mask}')
            except Exception as exc:
                row['error'] = str(exc)
                failures += 1
                if not isinstance(exc, AssertionError):
                    raise
            finally:
                writer.writerow(row)
                output.flush()
                print(row, flush=True)
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError(f'CK exited with status {proc.returncode}')
    if failures:
        raise SystemExit(f'FAIL {failures}/{len(cases)} accuracy checks')
    if slower:
        raise SystemExit('CK exceeded Torch Eager time for\n' + '\n'.join(slower))
    print(f'PASS {len(cases)}/{len(cases)} -> {args.output}')


if __name__ == '__main__':
    main()
