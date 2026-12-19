#!/usr/bin/env bash
# One FC, five K terms, seven columns. Use the normal SysY runtime over stdin.
set -euo pipefail
cd "$(dirname "$0")/../.."
cargo build --release --locked
out=target/stage_c/demo
mkdir -p "$out"
cat > "$out/input.txt" <<'DATA'
15 1 0 0 0 0  0 1 0 0 0  0 0 1 1 1
35 1 2 3 4 5 6 7  -1 -2 -3 -4 -5 -6 -7  0 1 2 3 4 5 6  2 2 2 2 2 2 2  1 1 1 1 1 1 1
7 -2 1 -1 0 2 -3 1
DATA
for mode in fl v; do
    target/release/compiler -O1 -tensor-opt "$mode" -S -o "$out/$mode.s" \
        -ir "$out/$mode.ir" -loop-ir "$out/$mode.loop" testbench/stage_c/fc.sy > "$out/$mode.log"
    aarch64-linux-gnu-gcc -static "$out/$mode.s" testcase/sylib.c -o "$out/$mode"
    qemu-aarch64 "$out/$mode" < "$out/input.txt" > "$out/$mode.out"
done
grep 'vec_hint:' "$out/v.loop"
grep -E 'ld1r|fmul [vs]|fadd v|fmax v|str q' "$out/v.s"
python3 - "$out" <<'PY'
import sys
from pathlib import Path

expected = [[0, 3, 2, 4, 7, 3, 8], [0]*7, [1, 5, 4, 6, 9, 5, 10]]
for mode in ("fl", "v"):
    count, *tokens = (Path(sys.argv[1]) / (mode + ".out")).read_text().split()
    values = [float.fromhex(t) for t in tokens]
    rows = [values[i:i+7] for i in range(0, len(values), 7)]
    if count != "21:" or rows != expected:
        raise SystemExit(f"{mode} mismatch: {rows}")
    print(f"{mode} PASS", rows)
PY
