#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.

"""Batch runner for all 1191 grouped GEMM shapes across bf16/int8 x NN/NT."""

from __future__ import annotations

import argparse
import csv
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


MODE_SPECS: Dict[str, Dict[str, str]] = {
    "bf16_nn": {"dtype": "bf16", "layout": "NN", "output_dtype": "bf16", "scale": "none"},
    "bf16_nt": {"dtype": "bf16", "layout": "NT", "output_dtype": "bf16", "scale": "none"},
    "int8_nn": {"dtype": "int8", "layout": "NN", "output_dtype": "bf16", "scale": "rowcol"},
    "int8_nt": {"dtype": "int8", "layout": "NT", "output_dtype": "bf16", "scale": "rowcol"},
}


def parse_case_ids_expr(expr: str) -> set[int]:
    ids: set[int] = set()
    for part in expr.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo_s, hi_s = part.split("-", 1)
            lo, hi = int(lo_s), int(hi_s)
            ids.update(range(min(lo, hi), max(lo, hi) + 1))
        else:
            ids.add(int(part))
    return ids


def resolve_bench_bin(explicit: Optional[str]) -> Path:
    if explicit:
        p = Path(explicit)
        if not p.is_file():
            raise SystemExit(f"Benchmark binary not found: {p}")
        return p.resolve()
    repo_root = Path(__file__).resolve().parents[4]
    candidates = [
        Path.cwd() / "bin" / "tile_example_grouped_gemm_benchmark",
        repo_root / "build" / "bin" / "tile_example_grouped_gemm_benchmark",
    ]
    for c in candidates:
        if c.is_file():
            return c.resolve()
    found = shutil.which("tile_example_grouped_gemm_benchmark")
    if found:
        return Path(found).resolve()
    raise SystemExit("Cannot find tile_example_grouped_gemm_benchmark; pass --bench-bin=...")


def load_shapes(csv_path: Path, case_ids: Optional[set[int]], max_cases: Optional[int]) -> List[Dict[str, Any]]:
    if not csv_path.is_file():
        raise SystemExit(f"Shapes CSV not found: {csv_path}")
    rows: List[Dict[str, Any]] = []
    with csv_path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for raw in reader:
            cid = int(raw["ID"])
            if case_ids is not None and cid not in case_ids:
                continue
            rows.append(
                {
                    "id_num": cid,
                    "case_id": f"case_{cid:04d}",
                    "g": int(raw["G"]),
                    "m": int(raw["M"]),
                    "n": int(raw["N"]),
                    "k": int(raw["K"]),
                    "phase": raw.get("phase", "").strip(),
                }
            )
    if max_cases is not None:
        rows = rows[:max_cases]
    return rows


def parse_log(log_path: Path) -> Dict[str, Dict[str, Any]]:
    parsed: Dict[str, Dict[str, Any]] = {}
    cur_id: Optional[str] = None
    cur: Dict[str, Any] = {}
    with log_path.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            m_case = re.match(r"^CASE id=(\S+)", line)
            if m_case:
                cur_id = m_case.group(1)
                cur = {"status": "UNKNOWN", "instance_id": "", "instance_name": "", "avg_ms": "", "tflops": "", "reason": ""}
                continue
            if cur_id is None:
                continue
            if line.startswith("SELECT "):
                m_id = re.search(r"instance_id=(\S+)", line)
                m_nm = re.search(r"instance_name=(\S+)", line)
                if m_id:
                    cur["instance_id"] = m_id.group(1)
                if m_nm:
                    cur["instance_name"] = m_nm.group(1)
            elif line.startswith("PERF "):
                m_ms = re.search(r"avg_ms=([0-9.eE+-]+)", line)
                m_tf = re.search(r"tflops=([0-9.eE+-]+)", line)
                if m_ms:
                    cur["avg_ms"] = m_ms.group(1)
                if m_tf:
                    cur["tflops"] = m_tf.group(1)
            elif line.startswith("SUMMARY "):
                m_st = re.search(r"result=(\S+)", line)
                m_rs = re.search(r'reason="([^"]*)"', line)
                cur["status"] = m_st.group(1) if m_st else "UNKNOWN"
                if m_rs:
                    cur["reason"] = m_rs.group(1)
                parsed[cur_id] = cur
                cur_id = None
    return parsed


def main() -> int:
    parser = argparse.ArgumentParser(description="Run 1191 grouped GEMM cases across bf16/int8 x NN/NT.")
    default_csv = Path(__file__).resolve().parents[1] / "tuning" / "shapes_1191.csv"
    parser.add_argument("--shapes-csv", default=str(default_csv), help="Path to shapes_1191.csv")
    parser.add_argument("--bench-bin", default=None, help="Path to tile_example_grouped_gemm_benchmark")
    parser.add_argument("--modes", default="bf16_nn,bf16_nt,int8_nn,int8_nt", help="Comma-separated modes")
    parser.add_argument("--gpu", default="0", help="HIP_VISIBLE_DEVICES value (default: 0)")
    parser.add_argument(
        "--v",
        "--validate",
        dest="validate",
        type=int,
        default=0,
        choices=[0, 1, 2],
        help="Validation mode: 0=none, 1=GPU ref, 2=CPU ref (default: 0)",
    )
    parser.add_argument(
        "--init",
        default="rand",
        choices=["rand", "fast", "zero"],
        help="Input init method: rand (CPU mt19937 random, default), fast (GPU non-zero +/-0.25 or +/-1), zero (all zeros via hipMemsetAsync)",
    )
    parser.add_argument("--warmup", type=int, default=10, help="Warmup iterations")
    parser.add_argument("--repeat", type=int, default=20, help="Timing repeat iterations")
    parser.add_argument("--case-ids", default=None, help="Optional subset, e.g. 1-10,620")
    parser.add_argument("--max-cases", type=int, default=None, help="Optional cap on number of cases")
    parser.add_argument("--tuning-table", default=None, help="Optional tuning_table.csv path")
    parser.add_argument("--out-dir", default="./grouped_gemm_1191_run", help="Output directory (default: ./grouped_gemm_1191_run)")
    args = parser.parse_args()

    modes = [m.strip().lower() for m in args.modes.split(",") if m.strip()]
    for m in modes:
        if m not in MODE_SPECS:
            raise SystemExit(f"Unknown mode '{m}'. Supported: {', '.join(MODE_SPECS)}")

    bench_bin = resolve_bench_bin(args.bench_bin)
    case_ids = parse_case_ids_expr(args.case_ids) if args.case_ids else None
    shapes = load_shapes(Path(args.shapes_csv), case_ids, args.max_cases)
    if not shapes:
        raise SystemExit("No shapes matched selection.")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["HIP_VISIBLE_DEVICES"] = str(args.gpu)

    mode_results: Dict[str, Dict[str, Dict[str, Any]]] = {}
    any_fail = False

    for mode in modes:
        spec = MODE_SPECS[mode]
        cases_file = out_dir / f"cases_{mode}.txt"
        log_file = out_dir / f"run_{mode}.log"
        with cases_file.open("w", encoding="utf-8", newline="\n") as f:
            for row in shapes:
                f.write(
                    f"{row['case_id']} {spec['dtype']} {spec['layout']} "
                    f"{row['g']} {row['m']} {row['n']} {row['k']}\n"
                )

        cmd = [
            str(bench_bin),
            f"--cases-file={cases_file}",
            f"--output-dtype={spec['output_dtype']}",
            f"--scale={spec['scale']}",
            f"--validate={args.validate}",
            f"--init={args.init}",
            "--correctness-repeats=1",
            f"--warmup={args.warmup}",
            f"--repeat={args.repeat}",
            "--time=1",
        ]
        if args.tuning_table:
            cmd.append(f"--tuning-table={args.tuning_table}")

        total = len(shapes)
        print(f"[{mode}] Running {total} cases on HIP_VISIBLE_DEVICES={args.gpu} ...", flush=True)
        import time
        t0 = time.monotonic()
        done_cnt = 0
        ok_cnt = 0
        fail_cnt = 0
        bar_w = 30
        with log_file.open("w", encoding="utf-8") as lf:
            proc = subprocess.Popen(
                cmd,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            assert proc.stdout is not None
            for line in proc.stdout:
                lf.write(line)
                if line.startswith("SUMMARY "):
                    done_cnt += 1
                    if "result=PASS" in line:
                        ok_cnt += 1
                    else:
                        fail_cnt += 1
                    elapsed = time.monotonic() - t0
                    pct = 100.0 * done_cnt / total if total else 100.0
                    filled = int(bar_w * done_cnt / total) if total else bar_w
                    bar = "#" * filled + "-" * (bar_w - filled)
                    eta = (elapsed / done_cnt) * (total - done_cnt) if done_cnt else 0.0
                    sys.stdout.write(
                        f"\r[{mode}] [{bar}] {done_cnt}/{total} ({pct:5.1f}%) "
                        f"PASS={ok_cnt} FAIL={fail_cnt} {elapsed:.0f}s ETA {eta:.0f}s"
                    )
                    sys.stdout.flush()
            proc.wait()
        if done_cnt > 0:
            sys.stdout.write("\n")
            sys.stdout.flush()

        parsed = parse_log(log_file)
        mode_results[mode] = parsed
        passed = sum(1 for r in shapes if parsed.get(r["case_id"], {}).get("status") == "PASS")
        failed = len(shapes) - passed
        if failed > 0 or proc.returncode != 0:
            any_fail = True
        print(f"[{mode}] rc={proc.returncode} PASS={passed} FAIL={failed} log={log_file}", flush=True)

        per_csv = out_dir / f"summary_{mode}.csv"
        with per_csv.open("w", newline="", encoding="utf-8") as cf:
            writer = csv.writer(cf)
            writer.writerow(["case_id", "g", "m", "n", "k", "phase", "status", "instance_id", "instance_name", "avg_ms", "tflops", "reason"])
            for row in shapes:
                res = parsed.get(row["case_id"], {})
                writer.writerow([
                    row["case_id"], row["g"], row["m"], row["n"], row["k"], row["phase"],
                    res.get("status", "MISSING"), res.get("instance_id", ""), res.get("instance_name", ""),
                    res.get("avg_ms", ""), res.get("tflops", ""), res.get("reason", ""),
                ])

    all_csv = out_dir / "summary_all.csv"
    with all_csv.open("w", newline="", encoding="utf-8") as af:
        header = ["case_id", "g", "m", "n", "k", "phase"]
        for mode in modes:
            header.extend([f"{mode}_status", f"{mode}_id", f"{mode}_ms", f"{mode}_tflops"])
        writer = csv.writer(af)
        writer.writerow(header)
        for row in shapes:
            out_row: List[Any] = [row["case_id"], row["g"], row["m"], row["n"], row["k"], row["phase"]]
            for mode in modes:
                res = mode_results[mode].get(row["case_id"], {})
                out_row.extend([
                    res.get("status", "MISSING"),
                    res.get("instance_id", ""),
                    res.get("avg_ms", ""),
                    res.get("tflops", ""),
                ])
            writer.writerow(out_row)

    print(f"Combined summary written to: {all_csv}")
    return 1 if any_fail else 0


if __name__ == "__main__":
    sys.exit(main())
