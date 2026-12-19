#!/usr/bin/env python3
"""Checkpointed full Caltech-101 (1,500 cases: 500 Gram + 500 Sobel + 500 Gaussian)
paired T vs L benchmark following testbench/st/PROTOCOL.md.

- Pre-compiles unique (M, K, N) shapes for T and L in parallel into fast local /tmp cache
  using the exact testbench/st/io.c kernel-only CLOCK_MONOTONIC timer.
- Executes QEMU runs strictly sequentially (1 thread, alternating T/L order) with zero CPU
  contention, verifying every output against NumPy FP32 (abs <= 1e-4 + 1e-4*|ref|) and
  pairing T vs L outputs.
- Atomic per-case JSON checkpoints allow safe resume via the same --out directory.

Run from sysycompiler/:
    python3 -B testbench/stage_b/full_caltech.py --out target/st/v2-full-caltech
"""
import argparse
import concurrent.futures
import csv
import hashlib
import json
import os
import statistics
import struct
import subprocess as sp
import sys
import tempfile
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from string import Template
from zoneinfo import ZoneInfo

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
REPO = ROOT.parent
ST = ROOT / "testbench/st"
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(ST))
from operations import record
import inputs

COMPILER = ROOT / "target/release/compiler"
IO_C = ST / "io.c"
TENSOR_TMPL = Template((ST / "tensor.sy").read_text())
CC = "aarch64-linux-gnu-gcc"
QEMU = "qemu-aarch64"
CLOCK = ZoneInfo("Asia/Shanghai")


def now_str() -> str:
    return datetime.now(CLOCK).isoformat(timespec="seconds")


def compiler_tag() -> str:
    h = hashlib.sha256()
    h.update(COMPILER.read_bytes())
    h.update(IO_C.read_bytes())
    return h.hexdigest()[:12]


def compile_one(task: tuple) -> tuple[str, bool, str]:
    bin_root, m, k, n, variant, mode = task
    folder = bin_root / f"{m}-{k}-{n}"
    folder.mkdir(parents=True, exist_ok=True)
    exe = folder / f"{variant}-{mode}"
    if exe.exists():
        return (f"{m}-{k}-{n}/{variant}", True, "cached")
    src = exe.with_suffix(".sy")
    asm = exe.with_suffix(".s")
    tmp = exe.with_suffix(".tmp")
    src.write_text(TENSOR_TMPL.substitute(M=m, K=k, N=n))
    flags = ["-tensor"] if variant == "T" else ["-tensor-opt", variant.lower()]
    if mode == "O1":
        flags.append("-O1")
    try:
        sp.run([str(COMPILER), *flags, "-S", "-o", str(asm), str(src)],
               check=True, stdout=sp.DEVNULL, stderr=sp.PIPE, timeout=120)
        sp.run([CC, "-static", "-O2", f"-DM={m}", f"-DK={k}", f"-DN={n}",
                str(IO_C), str(asm), "-o", str(tmp)],
               check=True, stdout=sp.DEVNULL, stderr=sp.PIPE, timeout=120)
        tmp.replace(exe)
        # Keep only executable to save /tmp space
        src.unlink(missing_ok=True)
        asm.unlink(missing_ok=True)
        return (f"{m}-{k}-{n}/{variant}", True, "built")
    except Exception as e:
        return (f"{m}-{k}-{n}/{variant}", False, str(e))


def run_qemu(exe: Path, stream, ref: np.ndarray, timeout: float) -> tuple[dict, np.ndarray]:
    stream.seek(0)
    t0 = time.monotonic_ns()
    p = sp.run([QEMU, str(exe)], stdin=stream, capture_output=True, check=True, timeout=timeout)
    wall_ns = time.monotonic_ns() - t0
    kernel_ns = int(p.stderr.decode().strip())
    if not (0 < kernel_ns <= wall_ns):
        raise ValueError(f"invalid kernel timer: kernel_ns={kernel_ns}, wall_ns={wall_ns}")
    actual = np.frombuffer(p.stdout, dtype="<f4")
    chk = inputs.check(actual, ref)
    row = dict(
        kernel_ns=kernel_ns,
        wall_ns=wall_ns,
        output_sha256=hashlib.sha256(actual).hexdigest(),
        **chk,
    )
    return row, actual


def write_reports(out: Path, cases: list[dict], results: list[dict], variants: tuple[str, ...]):
    all_rows = [r for info in results for r in info["rows"]]
    failed = [info["case_id"] for info in results if not info["passed"]]
    (out / "failed.txt").write_text("".join(f"{x}\n" for x in failed))

    if all_rows:
        with (out / "results.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()), lineterminator="\n")
            w.writeheader()
            w.writerows(all_rows)

    by_op = defaultdict(lambda: dict(
        cases=0, passed=0, macs=0,
        kernel_ns=defaultdict(int), wall_ns=defaultdict(int),
        speedups=[], max_abs=defaultdict(float),
    ))

    summary_rows = []
    for info in results:
        if not info["passed"]:
            continue
        rmap = {r["variant"]: r for r in info["rows"]}
        if not set(variants) <= set(rmap):
            continue
        first = rmap[variants[0]]
        op = first["op"]
        m, k, n = first["m"], first["k"], first["n"]
        mac = m * k * n
        t_ns = rmap["T"]["kernel_ns"]
        l_ns = rmap["L"]["kernel_ns"]
        speedup = t_ns / l_ns
        summary_rows.append(dict(
            case_id=info["case_id"], op=op, m=m, k=k, n=n, macs=mac,
            T_kernel_ns=t_ns, L_kernel_ns=l_ns, T_over_L=round(speedup, 4),
            T_wall_ns=rmap["T"]["wall_ns"], L_wall_ns=rmap["L"]["wall_ns"],
            T_max_abs=rmap["T"]["max_abs"], L_max_abs=rmap["L"]["max_abs"],
            pair_max_abs=rmap["L"]["pair_max_abs"],
        ))
        for bucket in (op, "ALL"):
            b = by_op[bucket]
            b["cases"] += 1
            b["passed"] += 1
            b["macs"] += mac
            for v in variants:
                b["kernel_ns"][v] += rmap[v]["kernel_ns"]
                b["wall_ns"][v] += rmap[v]["wall_ns"]
                b["max_abs"][v] = max(b["max_abs"][v], float(rmap[v]["max_abs"]))
            b["speedups"].append(speedup)

    if summary_rows:
        with (out / "summary.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()), lineterminator="\n")
            w.writeheader()
            w.writerows(summary_rows)

    agg = {}
    for bucket in ("gram", "sobel", "gauss5x5", "ALL"):
        if bucket not in by_op:
            continue
        b = by_op[bucket]
        t_s = b["kernel_ns"]["T"] / 1e9
        l_s = b["kernel_ns"]["L"] / 1e9
        sp_arr = np.array(b["speedups"], dtype=np.float64)
        q1, med, q3 = np.percentile(sp_arr, [25, 50, 75])
        agg[bucket] = dict(
            cases=b["cases"],
            passed=b["passed"],
            total_macs=b["macs"],
            T_kernel_s=round(t_s, 3),
            L_kernel_s=round(l_s, 3),
            T_wall_s=round(b["wall_ns"]["T"] / 1e9, 3),
            L_wall_s=round(b["wall_ns"]["L"] / 1e9, 3),
            total_kernel_speedup_T_over_L=round(t_s / l_s, 4) if l_s > 0 else 0.0,
            T_MMAC_per_s=round(b["macs"] / 1e6 / t_s, 2) if t_s > 0 else 0.0,
            L_MMAC_per_s=round(b["macs"] / 1e6 / l_s, 2) if l_s > 0 else 0.0,
            case_speedup_median=round(float(med), 4),
            case_speedup_q1=round(float(q1), 4),
            case_speedup_q3=round(float(q3), 4),
            case_speedup_min=round(float(sp_arr.min()), 4),
            case_speedup_max=round(float(sp_arr.max()), 4),
            T_worst_max_abs=b["max_abs"]["T"],
            L_worst_max_abs=b["max_abs"]["L"],
        )

    (out / "aggregate.json").write_text(json.dumps(agg, indent=2, ensure_ascii=False))
    return agg, len(failed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mode", choices=("O1", "default"), default="O1")
    parser.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 4))
    parser.add_argument("--limit", type=int, default=0, help="Optional cap on cases for smoke testing")
    parser.add_argument("--timeout", type=float, default=600.0)
    args = parser.parse_args()

    variants = ("T", "L")
    out = args.out
    cases_dir = out / "cases"
    cases_dir.mkdir(parents=True, exist_ok=True)
    bin_root = Path("/tmp/stage_b_caltech_bin") / compiler_tag()
    bin_root.mkdir(parents=True, exist_ok=True)

    with (ST / "inputs.csv").open() as f:
        expected_sha = {r["case_id"]: r["input_sha256"] for r in csv.DictReader(f)}

    caltech_cases = [c for c in inputs.cases() if c["op"] != "cifar"]
    if args.limit > 0:
        caltech_cases = caltech_cases[:args.limit]

    total = len(caltech_cases)
    total_macs = sum(c["m"] * c["k"] * c["n"] for c in caltech_cases)
    print(f"[{now_str()}] Stage B Full Caltech-101: {total} cases, {total_macs/1e9:.2f}G MAC/variant, variants={variants}, mode={args.mode}", flush=True)
    if args.limit == 0:
        record("Stage B full-caltech start", json.dumps(dict(out=str(out), cases=total, variants=list(variants), mode=args.mode), ensure_ascii=False))

    # Phase 1: Parallel pre-compilation of all unique (M, K, N) shapes
    unique_shapes = sorted({(c["m"], c["k"], c["n"]) for c in caltech_cases})
    tasks = [(bin_root, m, k, n, v, args.mode) for (m, k, n) in unique_shapes for v in variants]
    t_build = time.monotonic()
    print(f"[{now_str()}] Phase 1: Compiling {len(unique_shapes)} unique shapes x {len(variants)} variants ({len(tasks)} binaries) with {args.jobs} workers...", flush=True)
    built_cnt = cached_cnt = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as pool:
        for i, (key, ok, msg) in enumerate(pool.map(compile_one, tasks), 1):
            if not ok:
                raise RuntimeError(f"Compile failed for {key}: {msg}")
            if msg == "built":
                built_cnt += 1
            else:
                cached_cnt += 1
            if i % 500 == 0 or i == len(tasks):
                print(f"[{now_str()}]   compiled {i}/{len(tasks)} (built={built_cnt}, cached={cached_cnt}, elapsed={time.monotonic()-t_build:.1f}s)", flush=True)
    build_s = time.monotonic() - t_build
    print(f"[{now_str()}] Phase 1 done in {build_s:.1f}s.", flush=True)

    # Phase 2: Strictly sequential QEMU execution with atomic per-case checkpointing
    t_run = time.monotonic()
    results = []
    passed_cnt = failed_cnt = cached_cases = 0
    cum_t_ns = cum_l_ns = 0

    for idx, c in enumerate(caltech_cases, 1):
        cid = c["case_id"]
        ck_path = cases_dir / f"{cid}.json"
        if ck_path.exists():
            old = json.loads(ck_path.read_text())
            if old.get("passed"):
                results.append(old)
                passed_cnt += 1
                cached_cases += 1
                rmap = {r["variant"]: r for r in old["rows"]}
                cum_t_ns += rmap["T"]["kernel_ns"]
                cum_l_ns += rmap["L"]["kernel_ns"]
                continue

        x, b = inputs.load_case(c)
        digest = inputs.input_sha256(x, b)
        if digest != expected_sha[cid]:
            raise ValueError(f"input_sha256 mismatch on {cid}")
        ref = x @ b
        m, k, n = c["m"], c["k"], c["n"]

        rows = []
        actuals = {}
        order = variants if (idx % 2 == 1) else variants[::-1]
        with tempfile.TemporaryFile(dir="/tmp") as stream:
            stream.write(struct.pack("<3i", m, k, n))
            stream.write(x)
            stream.write(b)
            del x, b
            for v in order:
                exe = bin_root / f"{m}-{k}-{n}" / f"{v}-{args.mode}"
                res, act = run_qemu(exe, stream, ref, args.timeout)
                actuals[v] = act
                rows.append(dict(
                    **c, input_sha256=digest, variant=v, mode=args.mode, repeat=1,
                    **res,
                    pair_passed=None, pair_max_abs=None, pair_max_rel=None,
                ))

        pair = inputs.check(actuals["L"], actuals["T"].reshape(ref.shape))
        for r in rows:
            r["pair_passed"] = pair["passed"]
            r["pair_max_abs"] = pair["max_abs"]
            r["pair_max_rel"] = pair["max_rel"]

        case_passed = all(r["passed"] and r["pair_passed"] for r in rows)
        info = dict(case_id=cid, passed=case_passed, finished=now_str(), rows=rows)
        tmp_ck = ck_path.with_suffix(".tmp")
        tmp_ck.write_text(json.dumps(info))
        tmp_ck.replace(ck_path)
        results.append(info)

        if case_passed:
            passed_cnt += 1
            rmap = {r["variant"]: r for r in rows}
            cum_t_ns += rmap["T"]["kernel_ns"]
            cum_l_ns += rmap["L"]["kernel_ns"]
        else:
            failed_cnt += 1
            print(f"[{now_str()}] FAILED {cid}: {rows}", file=sys.stderr, flush=True)

        fresh = (passed_cnt + failed_cnt) - cached_cases
        elapsed = time.monotonic() - t_run
        eta = 0.0 if fresh == 0 else elapsed * (total - idx) / fresh
        if idx % 25 == 0 or idx == total or not case_passed:
            sp_now = (cum_t_ns / cum_l_ns) if cum_l_ns > 0 else 0.0
            prog = dict(
                updated=now_str(), done=idx, total=total, passed=passed_cnt, failed=failed_cnt,
                cached=cached_cases, elapsed_s=round(elapsed, 1), eta_s=round(eta, 1),
                cum_T_kernel_s=round(cum_t_ns / 1e9, 2), cum_L_kernel_s=round(cum_l_ns / 1e9, 2),
                cum_T_over_L=round(sp_now, 4), last_case=cid,
            )
            (out / "progress.json").write_text(json.dumps(prog, ensure_ascii=False))
            print(
                f"[{now_str()}] {idx:4d}/{total} ({idx*100.0/total:5.1f}%) {cid:14s} "
                f"pass={passed_cnt} fail={failed_cnt} | cum T={cum_t_ns/1e9:6.2f}s L={cum_l_ns/1e9:6.2f}s "
                f"(T/L={sp_now:.3f}x) | elapsed={elapsed:.1f}s ETA={eta:.0f}s",
                flush=True,
            )

    run_s = time.monotonic() - t_run
    agg, n_failed = write_reports(out, caltech_cases, results, variants)
    print("\n=== FULL CALTECH-101 SUMMARY ===")
    print(json.dumps(agg, indent=2, ensure_ascii=False))
    print(f"Total phase1 build: {build_s:.1f}s | phase2 run: {run_s:.1f}s | failed: {n_failed}")
    if args.limit == 0:
        record(
            "Stage B full-caltech complete",
            json.dumps(dict(out=str(out), cases=total, passed=passed_cnt, failed=n_failed, cached=cached_cases,
                            build_s=round(build_s, 1), run_s=round(run_s, 1), all=agg.get("ALL")), ensure_ascii=False),
        )
    sys.exit(1 if n_failed else 0)


if __name__ == "__main__":
    main()
