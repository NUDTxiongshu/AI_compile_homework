"""Run V and VF with Stage B inputs and validate both numerical results and generated code."""
import argparse
import csv
from pathlib import Path
import re
import subprocess
import sys
import tempfile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "stage_b"))
import verify


def cases():
    yield from verify.build_cases()
    # Minimal four lanes, including a negative first sum and nonzero bias.
    x = np.array([[-2, 3]], dtype=np.float32)
    w = np.array([[1, 1, 1, 1], [1, 0, -1, 2]], dtype=np.float32)
    b = np.array([0, 1, 7, -1], dtype=np.float32)
    yield ("four-lane", dict(X=x, W=w, b=b),
           [("P", "X @ W"), ("A", "P + b"), ("Y", "relu(A)")],
           np.array([[1, 0, 2, 3]], dtype=np.float32), (), (False, True), [None, "1,4,1"])
    for n in (2, 3, 5, 8):
        w = np.ones((2, n), dtype=np.float32)
        yield (f"width-{n}", dict(X=x, W=w), [("Y", "X @ W")],
               x @ w, (), (False, True), [None])


    # Mixed full and partial tiles exercise grouping, reloads, and scalar tails.
    rng = np.random.default_rng(310)
    for n in (6, 12, 19, 31, 33, 36, 43, 68):
        x = rng.uniform(-1, 1, (3, 67)).astype(np.float32)
        w = rng.uniform(-1, 1, (67, n)).astype(np.float32)
        b = rng.uniform(-1, 1, n).astype(np.float32)
        yield (f"partial-{n}", dict(X=x, W=w, b=b),
               [("P", "X @ W"), ("A", "P + b"), ("Y", "relu(A)")],
               np.maximum(x @ w + b, 0), (), (True,), [None, "2,12,17"])


def check_asm(asm, steps, n, variant):
    matmul = any("@" in expr for _, expr in steps)
    contract = variant == "VF" and matmul and n >= 4
    if ("fmla " in asm) != contract or "fmadd " in asm:
        raise AssertionError("incorrect contraction mode")
    if n < 4:
        if ".4s" in asm or ".Lsysy_vec_" in asm:
            raise AssertionError("expected scalar fallback")
        return
    expected = ["ldr q", "str q", "bl .Lsysy_vec_"]
    if matmul:
        expected += ["ld1r", "fmla v"] if contract else ["ld1r", "fmul v", "fadd v"]
        if n % 4:
            expected += ["fmul s"]
    if any("relu" in expr for _, expr in steps):
        expected += ["fmax v"]
    for token in expected:
        if token not in asm:
            raise AssertionError(f"missing {token}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        for label, inputs, steps, ref, _, modes, tiles in cases():
            source = verify.emit_source(inputs, steps, True)
            for opt in modes:
                for tile in tiles:
                    mode = "O1" if opt else "O0"
                    for variant in ("V", "VF"):
                        tag = f"{variant}_{mode}" + ("_" + tile.replace(",", "x") if tile else "")
                        actual, err = verify.compile_and_run(
                            work, source, variant, opt, inputs, ref, tile, reps=2)
                        asm = (work / f"{tag}.s").read_text()
                        check_asm(asm, steps, ref.shape[1], variant)
                        if variant == "V":
                            strict = actual
                        row, col = np.unravel_index(np.argmax(np.abs(actual - ref)), ref.shape)
                        rows.append(dict(case_id=label, variant=variant, mode=mode, tile=tile or "32,32,64",
                                         max_abs=err, row=row, col=col, actual=actual[row, col],
                                         reference=ref[row, col], neon=".4s" in asm,
                                         fmla="fmla " in asm, delta_v=float(np.max(np.abs(actual-strict)))))
            print("PASS", label, flush=True)
        for expr, reason in [("tensor X[3][5]; tensor Y[3][5] = X @ X;", "MatMul"),
                             ("tensor X[3][5]; tensor b[3]; tensor Y[3][5] = X + b;", "BiasAdd")]:
            src = work / "bad.sy"
            src.write_text(expr)
            for variant in ("v", "vf"):
                p = subprocess.run([verify.COMPILER, "-tensor-opt", variant, "-S", "-o", work / "bad.s", src],
                                   text=True, capture_output=True, timeout=15)
                if p.returncode == 0 or reason not in p.stderr:
                    raise AssertionError(f"expected {reason} diagnostic, got {p.stderr}")
    with (args.out / "neon_checks.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"PASS V/VF: {len(rows)} guest runs, 4 invalid shapes, worst max_abs={max(r['max_abs'] for r in rows)}")


if __name__ == "__main__":
    main()
