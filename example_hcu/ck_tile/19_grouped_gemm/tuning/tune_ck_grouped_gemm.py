#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.

"""Offline two-stage autotuner for CK grouped_gemm across all integrated families."""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


# These registry entries share the exact same cooperative template and launch path.
# Keep their public IDs for default selection and tuning-table playback.
INT8_NT_TUNING_ALIASES = {
    "RawSmallM16N32K512": "int8_nt_small_m_n32_k512_direct",
    "int8_nt_small_g_n32_k512": "int8_nt_small_m_n32_k512_direct",
    "int8_nt_small_m_n32_k512_direct": "int8_nt_small_m_n32_k512_direct",
    "int8_nt_direct_m16": "int8_nt_small_m_n64_k128",
    "int8_nt_small_m_n64_k128": "int8_nt_small_m_n64_k128",
}


RESULT_FIELDS = [
    "case_id",
    "phase",
    "arch",
    "a_dtype",
    "b_dtype",
    "c_dtype",
    "layout",
    "quant_mode",
    "groups",
    "m",
    "n",
    "k",
    "uniform_dense",
    "total_candidates",
    "supported_candidates",
    "screen_passed",
    "winner_instance_id",
    "winner_canonical_name",
    "winner_instance_name",
    "winner_avg_ms",
    "winner_tflops",
    "default_instance_id",
    "default_canonical_name",
    "default_avg_ms",
    "default_tflops",
    "speedup_vs_default",
    "status",
    "error",
]

TABLE_FIELDS = [
    "case_id",
    "arch",
    "a_dtype",
    "b_dtype",
    "c_dtype",
    "layout",
    "quant_mode",
    "groups",
    "m",
    "n",
    "k",
    "uniform_dense",
    "winner_instance_id",
    "winner_canonical_name",
    "winner_instance_name",
    "winner_avg_ms",
    "winner_tflops",
    "default_instance_id",
    "default_avg_ms",
    "speedup_vs_default",
    "status",
]


def parse_case_ids_expr(expr: str) -> List[int]:
    ids: List[int] = []
    for part in expr.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo_s, hi_s = part.split("-", 1)
            lo, hi = int(lo_s), int(hi_s)
            ids.extend(range(min(lo, hi), max(lo, hi) + 1))
        else:
            ids.append(int(part))
    return sorted(set(ids))


def default_shapes_csv() -> Path:
    return Path(__file__).resolve().parent / "shapes_1191.csv"


def load_shapes(args: argparse.Namespace) -> List[Dict[str, Any]]:
    if args.m is not None or args.n is not None or args.k is not None:
        if args.m is None or args.n is None or args.k is None:
            raise SystemExit("Must pass all of --m, --n, --k (and optionally --groups)")
        cid = args.case_id if args.case_id is not None else 1
        return [
            {
                "case_id": str(cid),
                "m": int(args.m),
                "n": int(args.n),
                "k": int(args.k),
                "groups": int(args.groups),
                "phase": args.phase if args.phase != "all" else "custom",
            }
        ]

    csv_path = Path(args.shapes_csv) if args.shapes_csv else default_shapes_csv()
    if not csv_path.exists():
        raise SystemExit(f"Shapes CSV not found: {csv_path}")

    want_ids: Optional[set[int]] = None
    if args.case_ids:
        want_ids = set(parse_case_ids_expr(args.case_ids))
    elif not args.all:
        raise SystemExit("Specify --all, --case-ids=..., or explicit --m --n --k --groups")

    rows: List[Dict[str, Any]] = []
    with csv_path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        norm_fields = {k.lower(): k for k in (reader.fieldnames or [])}
        for idx, raw in enumerate(reader, 1):
            cid_raw = raw.get(norm_fields.get("id", "ID"), "") or raw.get(
                norm_fields.get("case_id", "case_id"), str(idx)
            )
            cid_int = int(cid_raw)
            if want_ids is not None and cid_int not in want_ids:
                continue
            phase = (raw.get(norm_fields.get("phase", "phase"), "") or "").strip()
            if args.phase != "all" and phase.lower() != args.phase.lower():
                continue
            m = int(raw[norm_fields.get("m", "M")])
            n = int(raw[norm_fields.get("n", "N")])
            k = int(raw[norm_fields.get("k", "K")])
            g = int(raw[norm_fields.get("g", norm_fields.get("groups", "G"))])
            rows.append(
                {
                    "case_id": str(cid_int),
                    "m": m,
                    "n": n,
                    "k": k,
                    "groups": g,
                    "phase": phase or "unknown",
                }
            )
    if args.max_cases is not None:
        rows = rows[: args.max_cases]
    return rows


def apply_shard(rows: List[Dict[str, Any]], shard_spec: Optional[str]) -> List[Dict[str, Any]]:
    if not shard_spec:
        return rows
    idx_s, total_s = shard_spec.split("/", 1)
    idx, total = int(idx_s), int(total_s)
    if idx < 1 or total < 1 or idx > total:
        raise SystemExit(f"Invalid --shard={shard_spec}; expected 1..N/N")
    return [r for i, r in enumerate(rows) if (i % total) == (idx - 1)]


def resolve_bench_bin(explicit: Optional[str]) -> Path:
    if explicit:
        p = Path(explicit)
        if not p.is_file():
            raise SystemExit(f"--bench-bin does not exist: {p}")
        return p.resolve()
    env_bin = os.environ.get("CK_GROUPED_GEMM_BENCH_BIN")
    if env_bin and Path(env_bin).is_file():
        return Path(env_bin).resolve()
    which_bin = shutil.which("tile_example_grouped_gemm_benchmark")
    if which_bin:
        return Path(which_bin).resolve()
    raise SystemExit("Pass --bench-bin=/path/to/tile_example_grouped_gemm_benchmark")


def run_subprocess(
    cmd: List[str],
    env: Dict[str, str],
    timeout_sec: int,
) -> Tuple[int, str, str, float]:
    t0 = time.monotonic()
    try:
        proc = subprocess.run(
            cmd,
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
        return proc.returncode, proc.stdout, proc.stderr, time.monotonic() - t0
    except subprocess.TimeoutExpired as exc:
        out = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        err = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        return -9, out, f"timeout after {timeout_sec}s\n{err}", time.monotonic() - t0


def parse_prefixed_json_lines(stdout: str, prefix: str) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    for line in stdout.splitlines():
        if line.startswith(prefix):
            payload = line[len(prefix) :].strip()
            items.append(json.loads(payload))
    return items


def base_bench_cmd(bench_bin: Path, args: argparse.Namespace, shape: Dict[str, Any]) -> List[str]:
    out_dtype = args.output_dtype if args.dtype == "int8" else args.dtype
    cmd = [
        str(bench_bin),
        f"--dtype={args.dtype}",
        f"--output-dtype={out_dtype}",
        f"--layout={args.layout}",
        f"--scale={args.scale}",
        f"--groups={shape['groups']}",
        f"--m={shape['m']}",
        f"--n={shape['n']}",
        f"--k={shape['k']}",
        f"--output-redzone={args.output_redzone}",
        f"--validation-elements={args.validation_elements}",
    ]
    return cmd


def run_candidate(
    bench_bin: Path,
    args: argparse.Namespace,
    shape: Dict[str, Any],
    env: Dict[str, str],
    instance_id: int,
    warmup: int,
    repeat: int,
    validate: int,
    capture: int,
) -> Dict[str, Any]:
    cmd = base_bench_cmd(bench_bin, args, shape) + [
        f"--instance-id={instance_id}",
        f"--warmup={warmup}",
        f"--repeat={repeat}",
        f"--validate={validate}",
        "--correctness-repeats=1",
        f"--capture={capture}",
        "--contract-tests=0",
        "--time=1",
        "--json=1",
    ]
    rc, stdout, stderr, wall_s = run_subprocess(cmd, env, args.timeout_sec)
    parsed = parse_prefixed_json_lines(stdout, "TUNING_RESULT ")
    if rc == 0 and parsed:
        res = parsed[-1]
        res["wall_sec"] = round(wall_s, 4)
        res["returncode"] = rc
        return res
    reason = ""
    for line in (stderr + "\n" + stdout).splitlines():
        if "reason=" in line or "FAIL" in line:
            reason = line.strip()
    if not reason:
        reason = f"exit={rc}"
    return {
        "status": "FAIL",
        "instance_id": instance_id,
        "returncode": rc,
        "wall_sec": round(wall_s, 4),
        "reason": reason[:300],
    }


def run_candidates_batch(
    bench_bin: Path,
    args: argparse.Namespace,
    shape: Dict[str, Any],
    env: Dict[str, str],
    instance_ids: List[int],
    warmup: int,
    repeat: int,
    validate: int,
    capture: int,
) -> List[Dict[str, Any]]:
    if not instance_ids:
        return []
    ids_arg = ",".join(str(cid) for cid in instance_ids)
    cmd = base_bench_cmd(bench_bin, args, shape) + [
        f"--instance-ids={ids_arg}",
        f"--warmup={warmup}",
        f"--repeat={repeat}",
        f"--validate={validate}",
        "--correctness-repeats=1",
        f"--capture={capture}",
        "--contract-tests=0",
        "--time=1",
        "--json=1",
    ]
    batch_timeout = max(args.timeout_sec, len(instance_ids) * 15)
    rc, stdout, _stderr, wall_s = run_subprocess(cmd, env, batch_timeout)
    parsed = parse_prefixed_json_lines(stdout, "TUNING_RESULT ")
    by_id: Dict[int, Dict[str, Any]] = {}
    for item in parsed:
        if "instance_id" in item:
            item["wall_sec"] = round(wall_s / max(1, len(instance_ids)), 4)
            item["returncode"] = rc
            by_id[int(item["instance_id"])] = item
    results: List[Dict[str, Any]] = []
    for cid in instance_ids:
        if cid in by_id:
            results.append(by_id[cid])
        else:
            results.append(
                run_candidate(bench_bin, args, shape, env, cid, warmup, repeat, validate, capture)
            )
    return results


def export_csvs(out_dir: Path, cases: List[Dict[str, Any]]) -> None:
    result_rows: List[Dict[str, Any]] = []
    table_rows: List[Dict[str, Any]] = []
    done_ok = 0
    done_fail = 0

    for shape in cases:
        res_file = out_dir / "cases" / shape["case_id"] / "result.json"
        if not res_file.exists():
            continue
        data = json.loads(res_file.read_text(encoding="utf-8"))
        if data.get("status") == "ok":
            done_ok += 1
        else:
            done_fail += 1
        result_rows.append({k: data.get(k, "") for k in RESULT_FIELDS})
        if data.get("status") == "ok" and data.get("winner_instance_id"):
            table_rows.append({k: data.get(k, "") for k in TABLE_FIELDS})

    with (out_dir / "results.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=RESULT_FIELDS)
        w.writeheader()
        w.writerows(result_rows)

    with (out_dir / "tuning_table.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=TABLE_FIELDS)
        w.writeheader()
        w.writerows(table_rows)

    progress = {
        "updated_at": dt.datetime.now().isoformat(timespec="seconds"),
        "total_cases": len(cases),
        "completed_ok": done_ok,
        "completed_fail": done_fail,
        "pending": max(0, len(cases) - done_ok - done_fail),
    }
    (out_dir / "progress.json").write_text(
        json.dumps(progress, indent=2) + "\n", encoding="utf-8"
    )


def timing_candidate_ids(
    supported: List[Dict[str, Any]], meta: Dict[str, Any], default_id: int
) -> List[int]:
    prefix = f"gfx936_w8a8_int8_nt_{meta.get('c_dtype', '')}_"

    def kernel_key(instance_id: int, canonical_name: str) -> object:
        if canonical_name.startswith(prefix):
            return INT8_NT_TUNING_ALIASES.get(canonical_name[len(prefix):]) or instance_id
        return instance_id

    representatives: Dict[object, int] = {}
    for candidate in supported:
        instance_id = int(candidate["instance_id"])
        key = kernel_key(instance_id, candidate.get("canonical_name") or "")
        if key not in representatives or instance_id == default_id:
            representatives[key] = instance_id

    if default_id and default_id not in representatives.values():
        key = kernel_key(default_id, meta.get("default_canonical_name") or "")
        if key not in representatives:
            return [default_id, *representatives.values()]
        representatives[key] = default_id
    return list(representatives.values())


def tune_single_case(
    bench_bin: Path,
    args: argparse.Namespace,
    shape: Dict[str, Any],
    case_dir: Path,
    env: Dict[str, str],
) -> Dict[str, Any]:
    case_dir.mkdir(parents=True, exist_ok=True)
    res_file = case_dir / "result.json"
    if res_file.exists() and not args.force:
        return json.loads(res_file.read_text(encoding="utf-8"))

    # 1. Enumerate compiled candidates & probe support
    enum_cmd = base_bench_cmd(bench_bin, args, shape) + ["--tune-enumerate=1"]
    rc, stdout, stderr, _ = run_subprocess(enum_cmd, env, args.timeout_sec)
    enum_headers = parse_prefixed_json_lines(stdout, "ENUMERATE ")
    candidates = parse_prefixed_json_lines(stdout, "CANDIDATE ")
    if rc != 0 or not enum_headers:
        err_msg = (stderr or stdout).strip()[:300]
        record = {
            "case_id": shape["case_id"],
            "phase": shape["phase"],
            "arch": "",
            "a_dtype": args.dtype,
            "b_dtype": args.dtype,
            "c_dtype": args.output_dtype if args.dtype == "int8" else args.dtype,
            "layout": args.layout,
            "quant_mode": "rowcol" if args.dtype == "int8" else "none",
            "groups": shape["groups"],
            "m": shape["m"],
            "n": shape["n"],
            "k": shape["k"],
            "uniform_dense": 1,
            "status": "enum_failed",
            "error": err_msg or f"enum rc={rc}",
        }
        res_file.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        return record

    meta = enum_headers[0]
    supported = [c for c in candidates if c.get("support_status") == 0]
    default_id = int(meta.get("default_instance_id", 0))
    timing_ids = timing_candidate_ids(supported, meta, default_id)
    supported_ids = {int(c["instance_id"]) for c in supported}
    if default_id:
        supported_ids.add(default_id)

    (case_dir / "enumeration.json").write_text(
        json.dumps(
            {"meta": meta, "candidates": candidates, "timing_candidate_ids": timing_ids},
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )

    base_record = {
        "case_id": shape["case_id"],
        "phase": shape["phase"],
        "arch": meta.get("arch", ""),
        "a_dtype": meta.get("a_dtype", args.dtype),
        "b_dtype": meta.get("b_dtype", args.dtype),
        "c_dtype": meta.get("c_dtype", args.output_dtype if args.dtype == "int8" else args.dtype),
        "layout": meta.get("layout", args.layout),
        "quant_mode": meta.get("quant_mode", "rowcol" if args.dtype == "int8" else "none"),
        "groups": shape["groups"],
        "m": shape["m"],
        "n": shape["n"],
        "k": shape["k"],
        "uniform_dense": 1,
        "total_candidates": len(candidates),
        "supported_candidates": len(supported_ids),
        "default_instance_id": default_id,
        "default_canonical_name": meta.get("default_canonical_name", ""),
    }

    if args.dry_run:
        record = {**base_record, "status": "dry_run", "screen_passed": 0}
        res_file.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        return record

    # 2. Stage 1 Screening
    stage1_results: List[Dict[str, Any]] = run_candidates_batch(
        bench_bin,
        args,
        shape,
        env,
        timing_ids,
        warmup=args.screen_warmup,
        repeat=args.screen_repeat,
        validate=args.screen_validate,
        capture=0,
    )
    for r1 in stage1_results:
        cid = int(r1["instance_id"])
        (case_dir / f"stage1_{cid}.json").write_text(
            json.dumps(r1, indent=2) + "\n", encoding="utf-8"
        )

    valid_s1 = [
        r
        for r in stage1_results
        if r.get("status") == "PASS"
        and r.get("failed", 0) == 0
        and r.get("redzone_failed", 0) == 0
        and float(r.get("avg_ms", 0.0)) > 0.0
    ]
    valid_s1.sort(key=lambda r: float(r["avg_ms"]))

    if not valid_s1:
        record = {
            **base_record,
            "screen_passed": 0,
            "status": "no_passing_candidate",
            "error": "all supported candidates failed Stage 1 screening",
        }
        res_file.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        return record

    # 3. Stage 2 Formal Refine (Top-K + always default selector baseline)
    refine_ids: List[int] = [int(r["instance_id"]) for r in valid_s1[: args.top_k]]
    if default_id and default_id not in refine_ids and default_id in timing_ids:
        refine_ids.append(default_id)

    stage2_results: List[Dict[str, Any]] = run_candidates_batch(
        bench_bin,
        args,
        shape,
        env,
        refine_ids,
        warmup=args.warmup,
        repeat=args.repeat,
        validate=args.validate,
        capture=1,
    )
    for r2 in stage2_results:
        cid = int(r2["instance_id"])
        (case_dir / f"stage2_{cid}.json").write_text(
            json.dumps(r2, indent=2) + "\n", encoding="utf-8"
        )

    valid_s2 = [
        r
        for r in stage2_results
        if r.get("status") == "PASS"
        and r.get("failed", 0) == 0
        and r.get("redzone_failed", 0) == 0
        and float(r.get("avg_ms", 0.0)) > 0.0
    ]
    valid_s2.sort(key=lambda r: float(r["avg_ms"]))

    if not valid_s2:
        record = {
            **base_record,
            "screen_passed": len(valid_s1),
            "status": "stage2_failed",
            "error": "candidates passed Stage 1 but failed Stage 2 refine",
        }
        res_file.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        return record

    winner = valid_s2[0]
    default_s2 = next((r for r in valid_s2 if int(r["instance_id"]) == default_id), None)
    default_avg = float(default_s2["avg_ms"]) if default_s2 else ""
    default_tflops = float(default_s2["tflops"]) if default_s2 else ""
    winner_avg = float(winner["avg_ms"])
    speedup = (
        round(float(default_avg) / winner_avg, 4)
        if default_s2 and winner_avg > 0
        else ""
    )

    record = {
        **base_record,
        "screen_passed": len(valid_s1),
        "winner_instance_id": int(winner["instance_id"]),
        "winner_canonical_name": winner.get("canonical_name", ""),
        "winner_instance_name": winner.get("instance_name", ""),
        "winner_avg_ms": round(winner_avg, 6),
        "winner_tflops": round(float(winner.get("tflops", 0.0)), 4),
        "default_avg_ms": round(default_avg, 6) if default_avg != "" else "",
        "default_tflops": round(default_tflops, 4) if default_tflops != "" else "",
        "speedup_vs_default": speedup,
        "status": "ok",
        "error": "",
        "stage2": stage2_results,
    }
    res_file.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return record


def maybe_detach(args: argparse.Namespace, out_dir: Path) -> None:
    if not args.detach or os.environ.get("CK_TUNING_DETACHED") == "1":
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "runner.log"
    child_env = os.environ.copy()
    child_env["CK_TUNING_DETACHED"] = "1"
    argv = [sys.executable, str(Path(__file__).resolve())] + [
        a for a in sys.argv[1:] if a != "--detach"
    ]
    with log_path.open("ab") as logf:
        proc = subprocess.Popen(
            argv,
            env=child_env,
            stdin=subprocess.DEVNULL,
            stdout=logf,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    print(f"DETACHED pid={proc.pid} log={log_path}")
    sys.exit(0)


def main() -> int:
    parser = argparse.ArgumentParser(description="Offline autotuner for CK grouped_gemm")
    parser.add_argument("--bench-bin", default=None, help="Path to tile_example_grouped_gemm_benchmark")
    parser.add_argument("--dtype", required=True, choices=["bf16", "fp16", "int8"])
    parser.add_argument("--output-dtype", default="bf16", choices=["bf16", "fp16"])
    parser.add_argument("--layout", required=True, choices=["NN", "NT"])
    parser.add_argument("--scale", default="rowcol", choices=["rowcol"])
    parser.add_argument("--shapes-csv", default=None, help="CSV with ID,M,N,K,G,phase")
    parser.add_argument("--all", action="store_true", help="Tune all shapes in --shapes-csv")
    parser.add_argument("--case-ids", default=None, help="Comma/range list of IDs, e.g. 1,2,10-15")
    parser.add_argument("--phase", default="all", help="Filter CSV rows by phase (prefill|decode|all)")
    parser.add_argument("--max-cases", type=int, default=None)
    parser.add_argument("--case-id", type=int, default=None)
    parser.add_argument("--m", type=int, default=None)
    parser.add_argument("--n", type=int, default=None)
    parser.add_argument("--k", type=int, default=None)
    parser.add_argument("--groups", type=int, default=8)
    parser.add_argument("--gpu", default="0", help="HIP_VISIBLE_DEVICES device index")
    parser.add_argument("--shard", default=None, help="1-based shard i/N for parallel multi-GPU tuning")
    parser.add_argument("--out", required=True, help="Output directory for results.csv & tuning_table.csv")
    parser.add_argument("--force", action="store_true", help="Re-run cases even if result.json exists")
    parser.add_argument("--dry-run", action="store_true", help="Only enumerate & probe candidates")
    parser.add_argument("--detach", action="store_true", help="Run detached in background writing runner.log")
    parser.add_argument("--screen-warmup", type=int, default=3)
    parser.add_argument("--screen-repeat", type=int, default=5)
    parser.add_argument("--screen-validate", type=int, choices=(0, 1, 2), default=1,
                        help="Validation mode: 0=none, 1=GPU ref (default), 2=CPU ref")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeat", type=int, default=20)
    parser.add_argument("--v", "--validate", dest="validate", type=int, choices=(0, 1, 2), default=1,
                        help="Validation mode: 0=none, 1=GPU ref (default), 2=CPU ref")
    parser.add_argument("--validation-elements", type=int, default=4096)
    parser.add_argument("--output-redzone", type=int, default=1)
    parser.add_argument("--timeout-sec", type=int, default=120)
    args = parser.parse_args()

    out_dir = Path(args.out).resolve()
    maybe_detach(args, out_dir)

    bench_bin = resolve_bench_bin(args.bench_bin)
    cases = apply_shard(load_shapes(args), args.shard)
    if not cases:
        raise SystemExit("No matching cases to tune")

    out_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["HIP_VISIBLE_DEVICES"] = str(args.gpu)

    print(
        f"START cases={len(cases)} dtype={args.dtype} out={args.output_dtype if args.dtype == 'int8' else args.dtype} "
        f"layout={args.layout} gpu={args.gpu} shard={args.shard or '1/1'} bench={bench_bin}"
    )
    for idx, shape in enumerate(cases, 1):
        case_dir = out_dir / "cases" / shape["case_id"]
        rec = tune_single_case(bench_bin, args, shape, case_dir, env)
        export_csvs(out_dir, cases)
        print(
            f"[{idx}/{len(cases)}] case={shape['case_id']} ({shape['phase']}) "
            f"G={shape['groups']} M={shape['m']} N={shape['n']} K={shape['k']} "
            f"status={rec.get('status')} supported={rec.get('supported_candidates', 0)}/{rec.get('total_candidates', 0)} "
            f"winner={rec.get('winner_instance_id', '-')} ({rec.get('winner_avg_ms', '-')} ms, "
            f"default={rec.get('default_instance_id', '-')} @ {rec.get('default_avg_ms', '-')} ms, "
            f"speedup={rec.get('speedup_vs_default', '-')})"
        )
        sys.stdout.flush()

    print(f"DONE results={out_dir / 'results.csv'} tuning_table={out_dir / 'tuning_table.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
