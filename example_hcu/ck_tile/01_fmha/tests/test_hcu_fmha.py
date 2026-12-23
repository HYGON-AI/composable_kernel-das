# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT

"""Test fixed and packed FMHA on one HCU."""

import argparse
import itertools
import json
import math
from pathlib import Path
import re
import subprocess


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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fwd', type=Path, required=True)
    parser.add_argument('--bwd', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--full', action='store_true')
    mode.add_argument('--varlen', action='store_true', help='packed Group cases')
    mode.add_argument('--receipt4', action='store_true', help='packed dropout replay')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rows = []
    selected = ((*c, None) for c in cases(args.full))
    if args.varlen or args.receipt4:
        selected = receipt4_cases() if args.receipt4 else varlen_cases()
    for index, (op, dtype, sq, sk, dim, mask, batch, hq, hk, options) in enumerate(selected):
        name = f'{op}-{dtype}-q{sq}-k{sk}-d{dim}-m{mask}-b{batch}-h{hq}-hk{hk}'
        replay = args.receipt4 and '-p_drop=0' not in options
        if replay:
            name += '-drop-device' if '-drop_prefs=1' in options else '-drop-host'
        command = [str(getattr(args, op).resolve()), '-v=1', '-p_drop=0', '-seed=142',
                   '-warmup=0', '-repeat=1', '-kname=1', f'-prec={dtype}',
                   f'-s={sq}', f'-s_k={sk}', f'-d={dim}', f'-mask={mask}',
                   f'-b={batch}', f'-h={hq}', f'-h_k={hk}']
        if op == 'fwd':
            command.append('-lse=1')
        if options is not None:
            command[2:3] = options
            command.append('-mode=1')
        result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, check=False)
        (args.output / (name + '.log')).write_text(' '.join(command) + '\n' + result.stdout)
        valid = result.returncode == 0 and 'valid:y' in result.stdout
        text = result.stdout
        marker = '_group_online_' if op == 'fwd' else '_group_fused_'
        metrics = {}
        if args.varlen:
            fast = not options and hq == hk and dim in (64, 128) and mask in ('0', 't')
            valid &= '_group_' in text and (marker in text) == fast
        elif args.receipt4:
            suffix = '_dropout' if op == 'fwd' else '_replay'
            valid &= marker in text and (suffix in text) == replay
        if args.receipt4 and op == 'bwd':
            tol = 5e-3 if dtype == 'fp16' else 3e-2
            for key in ('rtol', 'atol', 'dq_max_abs_error', 'dk_max_abs_error', 'dv_max_abs_error'):
                match = re.search(rf'\b{key}=([^,\s]+)', text)
                if match and math.isfinite(float(match[1])):
                    metrics[key] = float(match[1])
            valid &= 's_randval:0' in text and len(metrics) == 5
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
