//! AArch64 selection for leaf regions. No vector can cross a call. S/D/Q
//! share a register number: only caller-clobbered V0..7 and V16..18 are used.
//! x0=dst, x1=src/X. MatMul also takes x2=W, w3=count, w4=row stride
//! (floats), w5=k_start. Optional bias is x6 (MatMul) or x2 (elementwise).
use crate::frontend::ir::vector::{Block, F32x4, Op, Region};
use std::fmt::Write;

const DIRECT: usize = 8;

fn spill_bytes(block: &Block) -> usize {
    block.result().0.saturating_sub(DIRECT) * 16
}

fn read(asm: &mut String, value: F32x4, scratch: usize) -> usize {
    if value.0 < DIRECT {
        return value.0;
    }
    writeln!(asm, "\tldr q{scratch}, [sp, #{}]", (value.0 - DIRECT) * 16).unwrap();
    scratch
}

// Keep the block argument and yield in v0. The last definition can directly
// overwrite v0, including when it reads the previous accumulator.
fn select(asm: &mut String, block: &Block, bias: usize) {
    for (id, op) in block.definitions() {
        let d = if id == block.result() {
            0
        } else if id.0 < DIRECT {
            id.0
        } else {
            18
        };
        match op {
            Op::Zero => writeln!(asm, "\tmovi v{d}.4s, #0").unwrap(),
            Op::LoadBias => writeln!(asm, "\tldr q{d}, [x{bias}]").unwrap(),
            Op::BroadcastX => writeln!(asm, "\tld1r {{v{d}.4s}}, [x1], #4").unwrap(),
            Op::LoadW => writeln!(asm, "\tldr q{d}, [x2]\n\tadd x2, x2, w4, uxtw #2").unwrap(),
            Op::Add(a, b) | Op::Mul(a, b) | Op::Max(a, b) => {
                let opcode = match op {
                    Op::Add(..) => "fadd",
                    Op::Mul(..) => "fmul",
                    Op::Max(..) => "fmax",
                    _ => unreachable!(),
                };
                let l = read(asm, a, 16);
                let r = read(asm, b, 17);
                writeln!(asm, "\t{opcode} v{d}.4s, v{l}.4s, v{r}.4s").unwrap();
            }
        }
        if d == 18 {
            writeln!(asm, "\tstr q18, [sp, #{}]", (id.0 - DIRECT) * 16).unwrap();
        }
    }
}

pub fn emit(asm: &mut String, regions: &[Region]) {
    for region in regions {
        let name = &region.name;
        let frame = spill_bytes(&region.finish).max(region.step.as_ref().map_or(0, spill_bytes));
        writeln!(
            asm,
            "\n\t.text\n\t.p2align 4\n\t.type {name}, %function\n{name}:"
        )
        .unwrap();
        if frame != 0 {
            writeln!(asm, "\tsub sp, sp, #{frame}").unwrap();
        }
        if let Some(step) = &region.step {
            // Each emitted tile has at least one k. Never reuse stale Y on tile 0.
            writeln!(
                asm,
                "\tmovi v0.4s, #0\n\tcbz w5, {name}_k\n\tldr q0, [x0]\n{name}_k:"
            )
            .unwrap();
            select(asm, step, 6);
            writeln!(asm, "\tsubs w3, w3, #1\n\tb.ne {name}_k").unwrap();
        } else {
            asm.push_str("\tldr q0, [x1]\n");
        }
        select(
            asm,
            &region.finish,
            if region.step.is_some() { 6 } else { 2 },
        );
        asm.push_str("\tstr q0, [x0]\n");
        if frame != 0 {
            writeln!(asm, "\tadd sp, sp, #{frame}").unwrap();
        }
        writeln!(asm, "\tret\n\t.size {name}, .-{name}").unwrap();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frontend::loop_ir::Epilogue;

    #[test]
    fn vector_slots_preserve_all_lanes() {
        let mut r = Region::new(0, false, Epilogue::None);
        for _ in 0..9 {
            r.finish.define(Op::Zero);
        }
        r.finish.define(Op::Add(F32x4(8), F32x4(9)));
        let mut asm = String::new();
        emit(&mut asm, &[r]);
        assert!(asm.contains("str q18, [sp, #16]"));
        assert!(asm.contains("ldr q16, [sp, #0]"));
        assert!(asm.contains("ldr q17, [sp, #16]"));
        assert!(asm.contains("fadd v0.4s, v16.4s, v17.4s"));
        assert!(!asm.contains("\tbl "));
    }
}
