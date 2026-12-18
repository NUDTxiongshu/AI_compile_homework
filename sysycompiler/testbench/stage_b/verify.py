#!/usr/bin/env python3
"""Comprehensive Stage B correctness verification across S, T, T0, F, L, FL.

Run from sysycompiler/:
    python3 -B testbench/stage_b/verify.py
"""
import re
import subprocess as sp
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
COMPILER = ROOT / "target/release/compiler"
IO_C = HERE / "io_bench.c"
CC = "aarch64-linux-gnu-gcc"
QEMU = "qemu-aarch64"

ALL_VARIANTS = ("S", "T", "T0", "F", "L", "FL")


def emit_source(inputs, steps, tensor: bool) -> str:
    shapes = {k: a.shape for k, a in inputs.items()}
    decls, body = [], []

    def declare(name, expr=None):
        shape = shapes[name]
        if tensor:
            dims = "".join(f"[{n}]" for n in shape)
            init = f" = {expr}" if expr else ""
            decls.append(f"tensor {name}{dims}{init};")
        else:
            decls.append(f"float {name}[{int(np.prod(shape))}];")

    for name in inputs:
        declare(name)
        body.append(f"getfarray({name});")

    for name, expr in steps:
        if expr.startswith("relu("):
            arg = expr[5:-1]
            shapes[name] = shapes[arg]
            n_el = int(np.prod(shapes[name]))
            declare(name, expr)
            body.append(
                f"{{ int i = 0; while (i < {n_el}) {{ "
                f"float v = {arg}[i]; if (v < 0.0) v = 0.0; {name}[i] = v; i = i + 1; }} }}"
            )
        else:
            parts = expr.split()
            if len(parts) == 1:
                arg = parts[0]
                shapes[name] = shapes[arg]
                n_el = int(np.prod(shapes[name]))
                declare(name, expr)
                body.append(
                    f"{{ int i = 0; while (i < {n_el}) {{ {name}[i] = {arg}[i]; i = i + 1; }} }}"
                )
            else:
                a, kind, b = parts
                m, k = shapes[a]
                n = shapes[b][-1]
                shapes[name] = (m, n)
                declare(name, expr)
                if kind == "+":
                    body.append(
                        f"{{ int i = 0; while (i < {m}) {{ int j = 0; while (j < {n}) {{ "
                        f"{name}[i * {n} + j] = {a}[i * {n} + j] + {b}[j]; j = j + 1; }} i = i + 1; }} }}"
                    )
                elif kind == "@":
                    body.append(
                        f"{{ int i = 0; while (i < {m}) {{ int j = 0; while (j < {n}) {{ "
                        f"float s = 0.0; int k = 0; while (k < {k}) {{ "
                        f"s = s + {a}[i * {k} + k] * {b}[k * {n} + j]; k = k + 1; }} "
                        f"{name}[i * {n} + j] = s; j = j + 1; }} i = i + 1; }} }}"
                    )
                else:
                    raise ValueError(f"unsupported op {expr}")

    out_name = steps[-1][0]
    if not tensor:
        out_el = int(np.prod(shapes[out_name]))
        body.append(f"putfarray({out_el}, {out_name}); return 0;")
        decls.extend(["int main() {", *body, "}"])
    return "\n".join(decls) + "\n"


def rename_main_to_kernel(asm_text: str) -> str:
    asm_text = re.sub(r"(?m)^\s*\.global\s+main\b", ".global tensor_kernel", asm_text)
    asm_text = re.sub(r"(?m)^main:", "tensor_kernel:", asm_text)
    return asm_text


def compile_and_run(
    work: Path,
    src_text: str,
    variant: str,
    o1: bool,
    inputs: dict,
    ref: np.ndarray,
    tile_override: str | None = None,
    reps: int = 1,
):
    tag = f"{variant}_{'O1' if o1 else 'O0'}" + (f"_{tile_override.replace(',', 'x')}" if tile_override else "")
    src = work / f"{tag}.sy"
    asm = work / f"{tag}.s"
    asm_k = work / f"{tag}_k.s"
    exe = work / f"{tag}.exe"
    src.write_text(src_text)

    flags = []
    if variant == "S":
        pass
    elif variant == "T":
        flags.append("-tensor")
    else:
        flags.extend(["-tensor-opt", variant.lower()])
        if tile_override and variant in ("L", "FL", "V", "VF"):
            flags.extend(["-tensor-tile", tile_override])
    if o1:
        flags.append("-O1")

    sp.run([COMPILER, *flags, "-S", "-o", asm, src], check=True, stdout=sp.DEVNULL, timeout=30)
    asm_k.write_text(rename_main_to_kernel(asm.read_text()))

    sizes = ",".join(str(a.size) for a in inputs.values())
    sp.run(
        [CC, "-static", "-O2", f"-DINPUTS={sizes}", f"-DOUTPUT={ref.size}", IO_C, asm_k, "-o", exe],
        check=True,
        timeout=30,
    )

    payload = b"".join(a.astype("<f4").tobytes() for a in inputs.values())
    proc = sp.run([QEMU, exe, str(reps)], input=payload, capture_output=True, check=True, timeout=60)
    actual = np.frombuffer(proc.stdout, dtype="<f4")
    if actual.size != ref.size:
        raise AssertionError(f"{tag}: output length {actual.size} != {ref.size}")
    actual = actual.reshape(ref.shape)
    if not np.isfinite(actual).all() or not np.isfinite(ref).all():
        raise AssertionError(f"{tag}: non-finite values")
    diff = np.abs(actual - ref)
    tol = 1e-4 + 1e-4 * np.abs(ref)
    if np.any(diff > tol):
        idx = np.unravel_index(int(np.argmax(diff - tol)), ref.shape)
        raise AssertionError(
            f"{tag}: mismatch at {idx}: actual={actual[idx]} ref={ref[idx]} diff={diff[idx]}"
        )
    max_abs = float(np.max(diff))
    return actual, max_abs


def build_cases():
    rng = np.random.default_rng(42)

    def fp32_small_int(*shape):
        return rng.integers(-6, 7, shape).astype(np.float32)

    def fp32_rand(*shape):
        return rng.uniform(-1.5, 1.5, shape).astype(np.float32)

    cases = []

    # 1. Boundary MatMul (small exact integers + non-divisible tails)
    for label, (m, k, n), gen, tiles in [
        ("boundary-mm-1x1x1", (1, 1, 1), fp32_small_int, [None]),
        ("boundary-mm-3x5x7", (3, 5, 7), fp32_small_int, [None, "2,4,2"]),
        ("boundary-mm-33x37x35", (33, 37, 35), fp32_rand, [None, "16,16,16"]),
    ]:
        x, w = gen(m, k), gen(k, n)
        cases.append((label, dict(X=x, W=w), [("Y", "X @ W")], x @ w, ("S", "T", "T0", "L"), (False, True), tiles))

    # 2. Boundary Fused FC (tail rows, tail cols, tail K-blocks, post-reduction epilogue)
    for label, (m, k, n), gen, tiles in [
        ("boundary-fc-1x1x1", (1, 1, 1), fp32_small_int, [None]),
        ("boundary-fc-3x5x7-int", (3, 5, 7), fp32_small_int, [None, "2,4,2"]),
        ("boundary-fc-33x37x35", (33, 37, 35), fp32_rand, [None, "16,16,16"]),
    ]:
        x, w, b = gen(m, k), gen(k, n), gen(n)
        ref = np.maximum(x @ w + b, 0.0)
        steps = [("P", "X @ W"), ("A", "P + b"), ("Y", "relu(A)")]
        cases.append((label, dict(X=x, W=w, b=b), steps, ref, ALL_VARIANTS, (False, True), tiles))

    # 3. Other fused patterns: MatMul+Bias, MatMul+ReLU, Bias+ReLU
    x, w, b = fp32_rand(9, 13), fp32_rand(13, 11), fp32_rand(11)
    cases.append((
        "fused-mm-bias-9x13x11",
        dict(X=x, W=w, b=b),
        [("P", "X @ W"), ("Y", "P + b")],
        x @ w + b,
        ALL_VARIANTS,
        (False, True),
        [None, "4,8,5"],
    ))
    cases.append((
        "fused-mm-relu-9x13x11",
        dict(X=x, W=w),
        [("P", "X @ W"), ("Y", "relu(P)")],
        np.maximum(x @ w, 0.0),
        ALL_VARIANTS,
        (False, True),
        [None, "4,8,5"],
    ))
    x2, b2 = fp32_rand(5, 11), fp32_rand(11)
    cases.append((
        "fused-bias-relu-5x11",
        dict(X=x2, b=b2),
        [("A", "X + b"), ("Y", "relu(A)")],
        np.maximum(x2 + b2, 0.0),
        ALL_VARIANTS,
        (False, True),
        [None],
    ))

    # 4. Cross-K-tile positive/negative partial sum regression (must NOT ReLU early!)
    u = np.array([[-2.0, 3.0]], dtype=np.float32)
    v = np.ones((2, 1), dtype=np.float32)
    bz = np.zeros((1,), dtype=np.float32)
    cases.append((
        "partial-k2-cross-tile",
        dict(X=u, W=v, b=bz),
        [("P", "X @ W"), ("A", "P + b"), ("Y", "relu(A)")],
        np.array([[1.0]], dtype=np.float32),
        ALL_VARIANTS,
        (False, True),
        [None, "1,4,1"],
    ))

    # Multi-column (N=7: 4 main + 3 tail) cross-K-tile at default Tk=64:
    # First 64 K-terms sum to -2.0, next 64 K-terms sum to +3.0 => true=1.0, premature ReLU=3.0!
    xk = np.zeros((3, 128), dtype=np.float32)
    xk[:, :64] = -2.0 / 64.0
    xk[:, 64:] = 3.0 / 64.0
    wk = np.ones((128, 7), dtype=np.float32)
    bk = np.zeros((7,), dtype=np.float32)
    cases.append((
        "partial-k128-cross-tk64",
        dict(X=xk, W=wk, b=bk),
        [("P", "X @ W"), ("A", "P + b"), ("Y", "relu(A)")],
        np.ones((3, 7), dtype=np.float32),
        ALL_VARIANTS,
        (False, True),
        [None],
    ))

    # 5. Negative / sharing edge cases
    xs, ws, bs = fp32_rand(7, 9), fp32_rand(9, 7), fp32_rand(7)
    ps = xs @ ws
    rs, qs = np.maximum(ps, 0.0), ps + bs
    ys = rs @ qs
    cases.append((
        "shared-intermediate-7x9x7",
        dict(X=xs, W=ws, b=bs),
        [("P", "X @ W"), ("R", "relu(P)"), ("Q", "P + b"), ("Y", "R @ Q")],
        ys,
        ALL_VARIANTS,
        (False, True),
        [None, "4,4,4"],
    ))

    xr = fp32_rand(5, 5)
    pr = xr @ xr
    cases.append((
        "repeated-slot-p-at-p",
        dict(X=xr),
        [("P", "X @ X"), ("Y", "P @ P")],
        pr @ pr,
        ALL_VARIANTS,
        (False, True),
        [None],
    ))

    xd = fp32_rand(5, 5)
    cases.append((
        "dead-branch-then-fuse",
        dict(X=xd),
        [("P", "X @ X"), ("A", "relu(P)"), ("D", "relu(P)"), ("Y", "A")],
        np.maximum(xd @ xd, 0.0),
        ALL_VARIANTS,
        (False, True),
        [None],
    ))

    # 6. Square MatMul (32, 128, 256)
    for n in (32, 128, 256):
        xa, xb = fp32_rand(n, n), fp32_rand(n, n)
        modes = (True,) if n >= 128 else (False, True)
        cases.append((f"square-{n}", dict(X=xa, W=xb), [("Y", "X @ W")], xa @ xb, ("S", "T", "T0", "L"), modes, [None]))

    # 7. Fused FC: (1, 128, 64), (16, 128, 64), (64, 128, 64)
    w_fc, b_fc = fp32_rand(128, 64), fp32_rand(64)
    for batch in (1, 16, 64):
        x_fc = fp32_rand(batch, 128)
        ref = np.maximum(x_fc @ w_fc + b_fc, 0.0)
        modes = (True,) if batch == 64 else (False, True)
        cases.append((
            f"fc-b{batch}-128x64",
            dict(X=x_fc, W=w_fc, b=b_fc),
            [("P", "X @ W"), ("A", "P + b"), ("Y", "relu(A)")],
            ref,
            ALL_VARIANTS,
            modes,
            [None],
        ))

    # 8. Two-layer MLP: batch 1, 16, 64; 128 -> 64 -> 10 (N=10 exercises 8 main + 2 tail!)
    w1, b1 = fp32_rand(128, 64), fp32_rand(64)
    w2, b2 = fp32_rand(64, 10), fp32_rand(10)
    for batch in (1, 16, 64):
        x_m = fp32_rand(batch, 128)
        h = np.maximum(x_m @ w1 + b1, 0.0)
        y = h @ w2 + b2
        modes = (True,) if batch == 64 else (False, True)
        cases.append((
            f"mlp-b{batch}-128-64-10",
            dict(X=x_m, W1=w1, b1=b1, W2=w2, b2=b2),
            [("P1", "X @ W1"), ("A1", "P1 + b1"), ("H", "relu(A1)"), ("P2", "H @ W2"), ("Y", "P2 + b2")],
            y,
            ALL_VARIANTS,
            modes,
            [None],
        ))

    return cases


def verify_diagnostics_and_ir_dumps(work: Path):
    sample_dir = ROOT / "target/stage_b/ir_samples"
    sample_dir.mkdir(parents=True, exist_ok=True)

    # 1. Invalid inputs rejected
    bad_cases = [
        ("tensor X[3][5]; tensor Y[3][5] = X @ X;", ["-tensor-ir", str(work / "bad1.ir")], "MatMul"),
        ("tensor X[3][5]; tensor b[3]; tensor Y[3][5] = X + b;", ["-tensor-ir", str(work / "bad2.ir")], "BiasAdd"),
        ("tensor X[3][5]; tensor W[5][7]; tensor Y[3][7] = X @ W;", ["-tensor-opt", "bogus", "-tensor-ir", str(work / "bad3.ir")], "unknown -tensor-opt"),
        ("tensor X[3][5]; tensor W[5][7]; tensor Y[3][7] = X @ W;", ["-tensor-opt", "l", "-tensor-tile", "32,5,32", "-tensor-ir", str(work / "bad4.ir")], "multiple of 4"),
    ]
    for i, (code, extra_flags, expect) in enumerate(bad_cases):
        p = work / f"bad_{i}.sy"
        p.write_text(code)
        res = sp.run([COMPILER, *extra_flags, p], capture_output=True, text=True, timeout=15)
        if res.returncode == 0 or expect not in res.stderr:
            raise AssertionError(f"bad case {i} expected `{expect}` error, got rc={res.returncode} stderr={res.stderr}")
    print(f"PASS: {len(bad_cases)} invalid input / CLI rejections verified")

    # 2. Dump IR samples for (3,5,7) FC, shared反例, and 2-layer MLP (b=16)
    fc_sy = sample_dir / "fc_3x5x7.sy"
    fc_sy.write_text(
        "tensor X[3][5];\ntensor W[5][7];\ntensor b[7];\n"
        "tensor P[3][7] = X @ W;\ntensor A[3][7] = P + b;\ntensor Y[3][7] = relu(A);\n"
    )
    shared_sy = sample_dir / "shared_3x3.sy"
    shared_sy.write_text(
        "tensor X[3][3];\ntensor W[3][3];\ntensor b[3];\n"
        "tensor P[3][3] = X @ W;\ntensor R[3][3] = relu(P);\ntensor Q[3][3] = P + b;\ntensor Y[3][3] = R @ Q;\n"
    )
    mlp_sy = sample_dir / "mlp_b16_128_64_10.sy"
    mlp_sy.write_text(
        "tensor X[16][128];\ntensor W1[128][64];\ntensor b1[64];\ntensor W2[64][10];\ntensor b2[10];\n"
        "tensor P1[16][64] = X @ W1;\ntensor A1[16][64] = P1 + b1;\ntensor H[16][64] = relu(A1);\n"
        "tensor P2[16][10] = H @ W2;\ntensor Y[16][10] = P2 + b2;\n"
    )

    for stem, sy in [("fc_3x5x7", fc_sy), ("shared_3x3", shared_sy), ("mlp_b16", mlp_sy)]:
        for mode in ("t0", "f", "l", "fl"):
            sp.run(
                [
                    COMPILER,
                    "-tensor-opt", mode,
                    "-tensor-fuse-report", str(sample_dir / f"{stem}_{mode}_fuse_report.txt"),
                    "-tensor-ir", str(sample_dir / f"{stem}_{mode}_tensor_ir.txt"),
                    "-tensor-analysis", str(sample_dir / f"{stem}_{mode}_analysis.txt"),
                    "-loop-ir", str(sample_dir / f"{stem}_{mode}_loop_ir.txt"),
                    str(sy),
                ],
                check=True,
                timeout=15,
            )

    # Assert key properties in dumped IR/reports
    fc_fl_loop = (sample_dir / "fc_3x5x7_fl_loop_ir.txt").read_text()
    assert "temp_bytes=0" in fc_fl_loop, fc_fl_loop
    assert "main=[0..4) tail=3" in fc_fl_loop, fc_fl_loop
    assert "eligible=true" in fc_fl_loop, fc_fl_loop

    shared_rep = (sample_dir / "shared_3x3_f_fuse_report.txt").read_text()
    assert "MultipleUsers" in shared_rep, shared_rep
    assert "maximal_chains (0):" in shared_rep, shared_rep
    shared_f_ir = (sample_dir / "shared_3x3_f_tensor_ir.txt").read_text()
    assert "%3 = MatMul" in shared_f_ir, shared_f_ir

    mlp_t0_loop = (sample_dir / "mlp_b16_t0_loop_ir.txt").read_text()
    mlp_fl_loop = (sample_dir / "mlp_b16_fl_loop_ir.txt").read_text()
    assert "temp_bytes=12928" in mlp_t0_loop, mlp_t0_loop
    assert "temp_bytes=4096" in mlp_fl_loop, mlp_fl_loop
    assert "main=[0..8) tail=2" in mlp_fl_loop, mlp_fl_loop
    print(f"PASS: IR dumps, fusion reports, and Stage C vec_hint contracts verified ({sample_dir})")


def main():
    if not COMPILER.exists():
        sp.run(["cargo", "build", "--release", "--locked", "--offline"], cwd=ROOT, check=True)

    with tempfile.TemporaryDirectory() as tmpdir:
        work = Path(tmpdir)
        verify_diagnostics_and_ir_dumps(work)

        total_runs = 0
        worst_abs = 0.0
        for label, inputs, steps, ref, variants, o1_modes, tiles in build_cases():
            case_dir = work / label
            case_dir.mkdir()
            src_s = emit_source(inputs, steps, tensor=False)
            src_t = emit_source(inputs, steps, tensor=True)
            for o1 in o1_modes:
                for tile in tiles:
                    # Only re-run L/FL when testing non-default tile overrides
                    active_variants = ("L", "FL") if tile is not None else variants
                    active_variants = tuple(v for v in active_variants if v in variants)
                    for variant in active_variants:
                        # Also test reps=2 on multi-K/tiled cases to verify zero BSS-zero dependence!
                        reps = 2 if (variant in ("L", "FL") and ref.size <= 4096) else 1
                        _, max_abs = compile_and_run(
                            case_dir,
                            src_s if variant == "S" else src_t,
                            variant,
                            o1,
                            inputs,
                            ref,
                            tile_override=tile,
                            reps=reps,
                        )
                        worst_abs = max(worst_abs, max_abs)
                        total_runs += 1
            print(f"PASS: {label} ({len(variants)} variants, o1={o1_modes}, tiles={tiles})", flush=True)

        print(f"ALL_STAGE_B_CORRECTNESS_PASS: {total_runs} guest runs, worst max_abs={worst_abs:.3e}")


if __name__ == "__main__":
    main()
