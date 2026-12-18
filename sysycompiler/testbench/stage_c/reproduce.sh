#!/usr/bin/env bash
# Run from a clean Linux checkout. Keep old evidence and build products separate.
set -euo pipefail
cd "$(dirname "$0")/../.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
out="target/stage_c/$(date +%Y%m%d-%H%M%S)"
mkdir -p target/stage_c
mkdir "$out"
echo "Evidence: $out"
exec > >(tee "$out/run.log") 2>&1
date -Is
uname -srmo
lscpu | grep -E 'Model name|^CPU\(s\):' || true
rustc -V
cargo -V
python3 -c 'import sys, numpy; print(sys.version, "NumPy", numpy.__version__)'
aarch64-linux-gnu-gcc -dumpfullversion
qemu-aarch64 --version
cargo build --locked --release
sha256sum target/release/compiler
cargo test --locked --bin compiler
aarch64-linux-gnu-gcc -static testbench/stage_c/smoke.s -o "$out/smoke"
qemu-aarch64 "$out/smoke"
echo "PASS 4xFP32 smoke"
for mode in fl v; do
    target/release/compiler -O1 -tensor-opt "$mode" -S -o "$out/$mode.s" \
        -ir "$out/$mode.ir" -loop-ir "$out/$mode.loop" testbench/stage_c/fc.sy
done
python3 -B testbench/semantics/run.py
python3 -B testbench/stage_b/verify.py
python3 -B testbench/stage_c/verify_neon.py --out "$out"
make test-regression > "$out/regression.log" 2>&1 || { tail -n 30 "$out/regression.log"; exit 1; }
grep 'Passed:' "$out/regression.log"
python3 -B testbench/stage_b/bench.py --neon --out "$out/bench" --warmup 3 --repeat 10 --target-ms 15
date -Is
