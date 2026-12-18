#!/usr/bin/env python3
"""Formal Stage B/C benchmark runner complying with PROJECT_PLAN Section 4.

Features:
- Pure MatMul cases: S, T, T0, L (no fusion group on pure MatMul)
- Fused FC & 2-layer MLP cases: S, T, T0, F, L, FL
- Pre-timing numerical verification against NumPy FP32 (abs <= 1e-4 + 1e-4*|ref|)
- Auto-calibrated in-process batch repetition (`inner_reps`) for short kernels
- 3 warmups + 10 formal repeats, interleaved across variants with rotating order
- Saves raw samples CSV, summary CSV (median, Q1, Q3, IQR, speedups, IR temp bytes, ASM stats),
  and appends an audit record to OPERATIONS.md.

Run from sysycompiler/:
    python3 -B testbench/stage_b/bench.py --out target/stage_b/bench_v2
"""
import argparse
import csv
import json
import os
import re
import statistics
import subprocess as sp
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
REPO = ROOT.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE))
from operations import record
import verify as vb

COMPILER = ROOT / "target/release/compiler"
IO_C = HERE / "io_bench.c"
CC = "aarch64-linux-gnu-gcc"
QEMU = "qemu-aarch64"

PURE_VARIANTS = ("S", "T", "T0", "L")
FUSED_VARIANTS = ("S", "T", "T0", "F", "L", "FL")


def parse_loop_ir_bytes(loop_ir_text: str) -> tuple[int, int]:
    m_t = re.search(r"temp_bytes=(\d+)", loop_ir_text)
    m_tot = re.search(r"total_buffer_bytes=(\d+)", loop_ir_text)
    return (int(m_t.group(1)) if m_t else -1, int(m_tot.group(1)) if m_tot else -1)


def parse_analysis_bytes(analysis_text: str) -> tuple[int, int]:
    m = re.search(r"all Cost \{([^}]+)\}", analysis_text)
    if not m:
        return (-1, -1)
    body = m.group(1)
    mt = re.search(r"temp_bytes:\s*(\d+)", body)
    mb = re.search(r"buffer_bytes:\s*(\d+)", body)
    return (int(mt.group(1)) if mt else -1, int(mb.group(1)) if mb else -1)


def asm_stats(asm_text: str) -> dict:
    lines = asm_text.splitlines()
    insts = sum(1 for ln in lines if re.match(r"^\s+[a-z]", ln))
    stack_refs = sum(1 for ln in lines if re.search(r"\[sp|\[x29|\[fp", ln))
    fmul = sum(1 for ln in lines if re.match(r"^\s+fmul\b", ln))
    fadd = sum(1 for ln in lines if re.match(r"^\s+fadd\b", ln))
    adrp = sum(1 for ln in lines if re.match(r"^\s+adrp\b", ln))
    return dict(asm_insts=insts, asm_stack_refs=stack_refs, asm_fmul=fmul, asm_fadd=fadd, asm_adrp=adrp)


def build_variant(work: Path, src_s: str, src_t: str, variant: str, inputs: dict, out_size: int,
                  compiler: Path = COMPILER) -> dict:
    src = work / f"{variant}.sy"
    asm = work / f"{variant}.s"
    asm_k = work / f"{variant}_k.s"
    exe = work / f"{variant}.exe"
    src.write_text(src_s if variant == "S" else src_t)

    flags = ["-O1"]
    temp_bytes = -1
    total_buffer_bytes = -1

    if variant == "S":
        pass
    elif variant == "T":
        ana = work / f"{variant}_analysis.txt"
        flags.extend(["-tensor", "-tensor-analysis", str(ana)])
    else:
        lir = work / f"{variant}_loop_ir.txt"
        flags.extend(["-tensor-opt", "v" if variant == "V30" else variant.lower(), "-loop-ir", str(lir)])

    sp.run([compiler, *flags, "-S", "-o", asm, src], check=True, stdout=sp.DEVNULL, timeout=60)
    asm_text = asm.read_text()
    stats = asm_stats(asm_text)

    if variant == "T":
        temp_bytes, total_buffer_bytes = parse_analysis_bytes((work / f"{variant}_analysis.txt").read_text())
    elif variant != "S":
        temp_bytes, total_buffer_bytes = parse_loop_ir_bytes((work / f"{variant}_loop_ir.txt").read_text())
    else:
        # S allocates the same intermediate arrays as unfused T
        temp_bytes, total_buffer_bytes = -1, -1

    asm_k.write_text(vb.rename_main_to_kernel(asm_text))
    sizes = ",".join(str(a.size) for a in inputs.values())
    sp.run(
        [CC, "-static", "-O2", f"-DINPUTS={sizes}", f"-DOUTPUT={out_size}", IO_C, asm_k, "-o", exe],
        check=True,
        timeout=60,
    )
    return dict(exe=exe, temp_bytes=temp_bytes, total_buffer_bytes=total_buffer_bytes, **stats)


def run_once(exe: Path, payload: bytes, ref: np.ndarray, reps: int, capture: Path | None = None) -> dict:
    t0 = time.monotonic_ns()
    p = sp.run([QEMU, str(exe), str(reps)], input=payload, capture_output=True, check=True, timeout=300)
    wall_ns = time.monotonic_ns() - t0
    actual = np.frombuffer(p.stdout, dtype="<f4")
    if actual.size != ref.size:
        raise AssertionError(f"size mismatch {actual.size} != {ref.size}")
    actual = actual.reshape(ref.shape)
    if not np.isfinite(actual).all() or not np.isfinite(ref).all():
        raise AssertionError("non-finite output")
    diff = np.abs(actual - ref)
    tol = 1e-4 + 1e-4 * np.abs(ref)
    passed = bool(np.all(diff <= tol))
    if capture is not None and passed:
        np.save(capture, actual, allow_pickle=False)
    idx_flat = int(np.argmax(diff))
    row, col = np.unravel_index(idx_flat, ref.shape)
    max_abs = float(diff[row, col])
    rel = diff / np.maximum(np.abs(ref), 1e-12)
    max_rel = float(np.max(rel))
    parts = p.stderr.decode().strip().split()
    avg_ns = float(parts[0])
    total_ns = int(parts[1])
    got_reps = int(parts[2])
    if got_reps != reps:
        raise AssertionError(f"reps mismatch {got_reps} != {reps}")
    return dict(
        kernel_ns=avg_ns,
        batch_total_ns=total_ns,
        wall_ns=wall_ns,
        passed=passed,
        max_abs=max_abs,
        max_rel=max_rel,
        max_row=int(row),
        max_col=int(col),
    )


def choose_inner_reps(exe: Path, payload: bytes, ref: np.ndarray, target_ms: float = 10.0) -> int:
    probe = run_once(exe, payload, ref, reps=1)
    if not probe["passed"]:
        raise AssertionError(f"probe verification failed: max_abs={probe['max_abs']}")
    single_ns = max(probe["kernel_ns"], 100.0)
    target_ns = target_ms * 1e6
    if single_ns >= target_ns:
        return 1
    reps = int(round(target_ns / single_ns))
    # Cap inner_reps so even tiny kernels finish quickly and deterministically.
    return max(1, min(reps, 500))


def build_benchmark_cases():
    rng = np.random.default_rng(2026)

    def rand(*shape):
        return rng.uniform(-1.0, 1.0, shape).astype(np.float32)

    cases = []

    # 1. Pure MatMul: boundary + square 32, 128, 256
    for label, (m, k, n) in [
        ("boundary-33x37x35", (33, 37, 35)),
        ("square-32", (32, 32, 32)),
        ("square-128", (128, 128, 128)),
        ("square-256", (256, 256, 256)),
    ]:
        x, w = rand(m, k), rand(k, n)
        cases.append(dict(
            case_id=label,
            category="pure_matmul",
            shape_desc=f"{m}x{k}x{n}",
            inputs=dict(X=x, W=w),
            steps=[("Y", "X @ W")],
            ref=x @ w,
            variants=PURE_VARIANTS,
        ))

    # 2. Fused FC: (1, 128, 64), (16, 128, 64), (64, 128, 64)
    w_fc, b_fc = rand(128, 64), rand(64)
    for b in (1, 16, 64):
        x = rand(b, 128)
        cases.append(dict(
            case_id=f"fc-b{b}-128x64",
            category="fused_fc",
            shape_desc=f"({b},128,64)",
            inputs=dict(X=x, W=w_fc, b=b_fc),
            steps=[("P", "X @ W"), ("A", "P + b"), ("Y", "relu(A)")],
            ref=np.maximum(x @ w_fc + b_fc, 0.0),
            variants=FUSED_VARIANTS,
        ))

    # 3. Two-layer MLP: batch 1, 16, 64; 128 -> 64 -> 10
    w1, b1 = rand(128, 64), rand(64)
    w2, b2 = rand(64, 10), rand(10)
    for b in (1, 16, 64):
        x = rand(b, 128)
        h = np.maximum(x @ w1 + b1, 0.0)
        y = h @ w2 + b2
        cases.append(dict(
            case_id=f"mlp-b{b}-128-64-10",
            category="two_layer_mlp",
            shape_desc=f"b={b},128->64->10",
            inputs=dict(X=x, W1=w1, b1=b1, W2=w2, b2=b2),
            steps=[("P1", "X @ W1"), ("A1", "P1 + b1"), ("H", "relu(A1)"), ("P2", "H @ W2"), ("Y", "P2 + b2")],
            ref=y,
            variants=FUSED_VARIANTS,
        ))

    return cases


def caltech_cases():
    """One fixed real image, three matrix shapes from the Stage A manifest."""
    sys.path.insert(0, str(ROOT / "testbench/st"))
    import inputs

    for c in inputs.cases():
        if not c["case_id"].endswith("-0001"):
            continue
        x, w = inputs.load_case(c)
        yield dict(case_id=c["case_id"], category="caltech", shape_desc=f"{x.shape[0]}x{x.shape[1]}x{w.shape[1]}",
                   inputs=dict(X=x, W=w), steps=[("Y", "X @ W")], ref=x @ w, variants=PURE_VARIANTS)


def quartiles(values: list[float]) -> tuple[float, float, float, float]:
    arr = np.array(values, dtype=np.float64)
    q1, med, q3 = np.percentile(arr, [25, 50, 75])
    return float(med), float(q1), float(q3), float(q3 - q1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--neon", action="store_true", help="Stage C: include V and save checked outputs")
    parser.add_argument("--previous-compiler", type=Path, help="V3.0 compiler for same-run V30 comparison")
    parser.add_argument("--caltech", action="store_true", help="also measure Gram, Sobel and Gaussian on image 0001")
    parser.add_argument("--out", type=Path, default=ROOT / "target/stage_b/bench_v2")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeat", type=int, default=10)
    parser.add_argument("--target-ms", type=float, default=10.0)
    args = parser.parse_args()

    if args.previous_compiler and not args.neon:
        parser.error("--previous-compiler requires --neon")
    stage = "C" if args.neon else "B"
    if args.neon and (args.warmup < 3 or args.repeat < 10 or args.target_ms <= 0):
        parser.error("Stage C requires >=3 warmups, >=10 samples and a positive target")
    out = args.out
    if args.neon and out == ROOT / "target/stage_b/bench_v2":
        out = ROOT / "target/stage_c/bench"
    if args.neon and out.exists() and any(out.iterdir()):
        parser.error("choose a fresh --out directory for Stage C")
    out.mkdir(parents=True, exist_ok=True)
    bin_root = out / "bin"
    bin_root.mkdir(parents=True, exist_ok=True)

    cases = build_benchmark_cases()
    if args.caltech:
        cases.extend(caltech_cases())
    raw_rows = []
    summary_rows = []
    t_all = time.monotonic_ns()
    record(f"Stage {stage} bench start", json.dumps(dict(out=str(out), warmup=args.warmup, repeat=args.repeat, cases=len(cases)), ensure_ascii=False))

    for c in cases:
        cid = c["case_id"]
        cdir = bin_root / cid
        cdir.mkdir(parents=True, exist_ok=True)
        src_s = vb.emit_source(c["inputs"], c["steps"], tensor=False)
        src_t = vb.emit_source(c["inputs"], c["steps"], tensor=True)
        payload = b"".join(a.astype("<f4").tobytes() for a in c["inputs"].values())

        if args.neon:
            if args.previous_compiler:
                c["variants"] += ("V30",)
            c["variants"] += ("V", "VF")
            np.save(cdir / "reference.npy", c["ref"], allow_pickle=False)
            np.savez(cdir / "inputs.npz", **c["inputs"])
        built = {}
        for v in c["variants"]:
            compiler = args.previous_compiler.resolve() if v == "V30" else COMPILER
            built[v] = build_variant(cdir, src_s, src_t, v, c["inputs"], c["ref"].size, compiler)
        # Copy T's temp/buffer bytes to S for completeness (same logical arrays)
        built["S"]["temp_bytes"] = built["T"]["temp_bytes"]
        built["S"]["total_buffer_bytes"] = built["T"]["total_buffer_bytes"]

        # Validate every configuration before collecting any samples for this case.
        fastest = "FL" if "FL" in built else "L"
        if args.neon:
            probes = {}
            for v, binary in built.items():
                probe = run_once(binary["exe"], payload, c["ref"], 1, cdir / f"{v}.npy")
                if not probe["passed"]:
                    raise AssertionError(f"{cid} {v} failed before timing: {probe}")
                probes[v] = probe["kernel_ns"]
                assembly = (cdir / f"{v}.s").read_text()
                binary["vector_ops"] = len(re.findall(r"(?m)^\s+f(?:mul|add|max|mla) v\d+\.4s", assembly))
                binary["vector_slots"] = len(re.findall(r"(?m)^\s+str q\d+, \[sp", assembly))
                if v in ("V30", "V", "VF"):
                    wide = c["ref"].shape[1] >= 4
                    if bool(binary["vector_ops"]) != wide or ("fmla " in assembly) != (wide and v == "VF"):
                        raise AssertionError(f"{cid} {v} unexpected NEON code")
            strict = np.load(cdir / "V.npy")
            if args.previous_compiler and not np.array_equal(strict, np.load(cdir / "V30.npy")):
                raise AssertionError(f"{cid} strict output changed")
            fma_delta = float(np.max(np.abs(np.load(cdir / "VF.npy") - strict)))
            fastest = min(probes, key=probes.get)
        inner_reps = choose_inner_reps(built[fastest]["exe"], payload, c["ref"], target_ms=args.target_ms)
        print(f"[BENCH] {cid} ({c['shape_desc']}) variants={c['variants']} inner_reps={inner_reps}", flush=True)

        # Interleaved warmup + formal measurement rounds
        total_rounds = args.warmup + args.repeat
        formal_samples = {v: [] for v in c["variants"]}
        worst_err = {v: (0.0, 0.0, 0, 0) for v in c["variants"]}

        for r_idx in range(total_rounds):
            is_warmup = r_idx < args.warmup
            repeat_num = (r_idx - args.warmup + 1) if not is_warmup else -(args.warmup - r_idx)
            # Rotate order across rounds to eliminate drift bias
            shift = r_idx % len(c["variants"])
            order = c["variants"][shift:] + c["variants"][:shift]
            for v in order:
                res = run_once(built[v]["exe"], payload, c["ref"], reps=inner_reps)
                if not res["passed"]:
                    raise AssertionError(f"{cid} {v} failed verification: max_abs={res['max_abs']}")
                if res["max_abs"] >= worst_err[v][0]:
                    worst_err[v] = (res["max_abs"], res["max_rel"], res["max_row"], res["max_col"])
                raw_rows.append(dict(
                    case_id=cid,
                    category=c["category"],
                    shape=c["shape_desc"],
                    variant=v,
                    mode="O1",
                    repeat=repeat_num,
                    is_warmup=int(is_warmup),
                    inner_reps=inner_reps,
                    **res,
                ))
                if not is_warmup:
                    formal_samples[v].append(res["kernel_ns"])

        medians = {}
        stats_by_v = {}
        for v in c["variants"]:
            med, q1, q3, iqr = quartiles(formal_samples[v])
            medians[v] = med
            stats_by_v[v] = (med, q1, q3, iqr, min(formal_samples[v]), max(formal_samples[v]))

        for v in c["variants"]:
            med, q1, q3, iqr, mn, mx = stats_by_v[v]
            b = built[v]
            row = dict(
                case_id=cid,
                category=c["category"],
                shape=c["shape_desc"],
                variant=v,
                mode="O1",
                inner_reps=inner_reps,
                median_ns=round(med, 2),
                q1_ns=round(q1, 2),
                q3_ns=round(q3, 2),
                iqr_ns=round(iqr, 2),
                min_ns=round(mn, 2),
                max_ns=round(mx, 2),
                temp_bytes=b["temp_bytes"],
                total_buffer_bytes=b["total_buffer_bytes"],
                asm_insts=b["asm_insts"],
                asm_stack_refs=b["asm_stack_refs"],
                asm_fmul=b["asm_fmul"],
                asm_fadd=b["asm_fadd"],
                max_abs=worst_err[v][0],
                max_rel=worst_err[v][1],
                speedup_vs_S=round(medians["S"] / med, 4),
                speedup_vs_T=round(medians["T"] / med, 4),
                speedup_vs_T0=round(medians["T0"] / med, 4),
                speedup_vs_F=round(medians["F"] / med, 4) if "F" in medians else "",
                speedup_vs_L=round(medians["L"] / med, 4) if "L" in medians else "",
            )
            if args.neon:
                row.update(asm_vector_arithmetic=b["vector_ops"], asm_q_stack_stores=b["vector_slots"],
                           delta_vs_V=fma_delta if v == "VF" else "",
                           speedup_vs_V30=round(medians["V30"] / med, 4) if "V30" in medians else "",
                           speedup_vs_V=round(medians["V"] / med, 4),
                           speedup_vs_FL=round(medians["FL"] / med, 4) if "FL" in medians else "")
            summary_rows.append(row)
            print(
                f"  {v:2s}: median={med/1e6:8.3f} ms (IQR={iqr/1e6:6.3f} ms) | "
                f"vsS={row['speedup_vs_S']:.2f}x vsT={row['speedup_vs_T']:.2f}x vsT0={row['speedup_vs_T0']:.2f}x | "
                f"temp={b['temp_bytes']}B insts={b['asm_insts']} max_abs={worst_err[v][0]:.2e}",
                flush=True,
            )

    with (out / "raw_samples.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(raw_rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(raw_rows)

    with (out / "summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(summary_rows)

    elapsed_s = (time.monotonic_ns() - t_all) / 1e9
    record(
        f"Stage {stage} bench complete",
        json.dumps(dict(out=str(out), cases=len(cases), raw_samples=len(raw_rows), elapsed_s=round(elapsed_s, 2)), ensure_ascii=False),
    )
    print(f"STAGE_{stage}_BENCH_COMPLETE: {len(cases)} cases, {len(raw_rows)} samples, elapsed={elapsed_s:.1f}s -> {out}")


if __name__ == "__main__":
    main()
