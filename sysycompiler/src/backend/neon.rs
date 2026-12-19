//! AArch64 selection for leaf regions. No vector can cross a call. S/D/Q
//! share a register number: only caller-clobbered V0..7 and V16..26 are used.
//! x0=dst, x1=src/X. MatMul also takes x2=W, w3=count, w4=row stride
//! (floats), w5=k_start. Optional bias is x6 (MatMul) or x2 (elementwise).
use crate::frontend::ir::vector::{Block, F32x4, Op, Region, ScalarTail};
use std::fmt::Write;

const DIRECT: usize = 8;

fn spill_bytes(block: &Block) -> usize {
    block.result().0.saturating_sub(DIRECT) * 16
}

fn read(asm: &mut String, value: F32x4, acc: usize, scratch: usize) -> usize {
    if value.0 == 0 {
        return acc;
    }
    if value.0 < DIRECT {
        return value.0;
    }
    writeln!(asm, "\tldr q{scratch}, [sp, #{}]", (value.0 - DIRECT) * 16).unwrap();
    scratch
}

// Each group has a persistent accumulator in V16..23. V1..7 hold
// temporaries reused by successive groups, including the shared broadcast.
fn select(asm: &mut String, block: &Block, bias: usize, group: usize) {
    let acc = 16 + group;
    let offset = 16 * group;
    for (id, op) in block.definitions() {
        let d = if id == block.result() {
            acc
        } else if id.0 < DIRECT {
            id.0
        } else {
            26
        };
        match op {
            Op::Zero => writeln!(asm, "\tmovi v{d}.4s, #0").unwrap(),
            Op::LoadBias => writeln!(asm, "\tldr q{d}, [x{bias}, #{offset}]").unwrap(),
            Op::BroadcastX => {
                // The step begins with BroadcastX; no later definition reuses its register.
                if group == 0 {
                    writeln!(asm, "\tld1r {{v{d}.4s}}, [x1], #4").unwrap();
                }
            }
            Op::LoadW => writeln!(asm, "\tldr q{d}, [x2, #{offset}]").unwrap(),
            Op::MulAddAcc(a, b) => {
                let l = read(asm, a, acc, 24);
                let r = read(asm, b, acc, 25);
                writeln!(asm, "\tfmla v{acc}.4s, v{l}.4s, v{r}.4s").unwrap();
            }
            Op::Add(a, b) | Op::Mul(a, b) | Op::Max(a, b) => {
                let opcode = match op {
                    Op::Add(..) => "fadd",
                    Op::Mul(..) => "fmul",
                    Op::Max(..) => "fmax",
                    _ => unreachable!(),
                };
                let l = read(asm, a, acc, 24);
                let r = read(asm, b, acc, 25);
                writeln!(asm, "\t{opcode} v{d}.4s, v{l}.4s, v{r}.4s").unwrap();
            }
        }
        if d == 26 {
            writeln!(asm, "\tstr q26, [sp, #{}]", (id.0 - DIRECT) * 16).unwrap();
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
        let groups = region.groups;
        assert!((1..=8).contains(&groups));
        if let Some(step) = &region.step {
            writeln!(asm, "\tcbnz w5, {name}_reload").unwrap();
            for g in 0..groups {
                writeln!(asm, "\tmovi v{}.4s, #0", 16 + g).unwrap();
            }
            writeln!(asm, "\tb {name}_k\n{name}_reload:").unwrap();
            for g in 0..groups {
                writeln!(asm, "\tldr q{}, [x0, #{}]", 16 + g, 16 * g).unwrap();
            }
            writeln!(asm, "{name}_k:").unwrap();
            for g in 0..groups {
                select(asm, step, 6, g);
            }
            writeln!(
                asm,
                "\tadd x2, x2, w4, uxtw #2\n\tsubs w3, w3, #1\n\tb.ne {name}_k"
            )
            .unwrap();
        }
        for g in 0..groups {
            if region.step.is_none() {
                writeln!(asm, "\tldr q{}, [x1, #{}]", 16 + g, 16 * g).unwrap();
            }
            select(
                asm,
                &region.finish,
                if region.step.is_some() { 6 } else { 2 },
                g,
            );
            writeln!(asm, "\tstr q{}, [x0, #{}]", 16 + g, 16 * g).unwrap();
        }
        if frame != 0 {
            writeln!(asm, "\tadd sp, sp, #{frame}").unwrap();
        }
        writeln!(asm, "\tret\n\t.size {name}, .-{name}").unwrap();
    }
}

/// Scalar suffix uses the same ABI as the vector reduction, but loads
/// exactly one S register per column. Keep separate rounding even in VF.
pub fn emit_tails(asm: &mut String, tails: &[ScalarTail]) {
    for tail in tails {
        let name = &tail.name;
        assert!((1..=3).contains(&tail.cols));
        writeln!(
            asm,
            "\n\t.text\n\t.p2align 4\n\t.type {name}, %function\n{name}:"
        )
        .unwrap();
        writeln!(asm, "\tcbnz w5, {name}_reload").unwrap();
        for c in 0..tail.cols {
            writeln!(asm, "\tfmov s{}, wzr", 16 + c).unwrap();
        }
        writeln!(asm, "\tb {name}_k\n{name}_reload:").unwrap();
        for c in 0..tail.cols {
            writeln!(asm, "\tldr s{}, [x0, #{}]", 16 + c, 4 * c).unwrap();
        }
        writeln!(asm, "{name}_k:\n\tldr s0, [x1], #4").unwrap();
        for c in 0..tail.cols {
            let acc = 16 + c;
            writeln!(
                asm,
                "\tldr s1, [x2, #{}]\n\tfmul s1, s0, s1\n\tfadd s{acc}, s{acc}, s1",
                4 * c
            )
            .unwrap();
        }
        writeln!(
            asm,
            "\tadd x2, x2, w4, uxtw #2\n\tsubs w3, w3, #1\n\tb.ne {name}_k"
        )
        .unwrap();
        if tail.epilogue.has_relu() {
            asm.push_str("\tfmov s0, wzr\n");
        }
        for c in 0..tail.cols {
            let acc = 16 + c;
            if tail.epilogue.bias_buf().is_some() {
                writeln!(asm, "\tldr s1, [x6, #{}]\n\tfadd s{acc}, s{acc}, s1", 4 * c).unwrap();
            }
            if tail.epilogue.has_relu() {
                writeln!(asm, "\tfmax s{acc}, s{acc}, s0").unwrap();
            }
            writeln!(asm, "\tstr s{acc}, [x0, #{}]", 4 * c).unwrap();
        }
        writeln!(asm, "\tret\n\t.size {name}, .-{name}").unwrap();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frontend::loop_ir::Epilogue;

    #[test]
    fn wide_reduction_shares_broadcast_and_preserves_rounding_mode() {
        for contract in [false, true] {
            let r = Region::new(0, true, Epilogue::None, 8, contract);
            let mut asm = String::new();
            emit(&mut asm, &[r]);
            assert_eq!(asm.matches("ld1r").count(), 1);
            assert_eq!(asm.matches("add x2, x2").count(), 1);
            assert_eq!(asm.matches("fmul ").count(), if contract { 0 } else { 8 });
            assert_eq!(asm.matches("fmla ").count(), if contract { 8 } else { 0 });
            assert!(asm.contains("str q23, [x0, #112]"));
            assert!(!asm.contains("[sp"));
        }
    }

    #[test]
    fn vector_slots_preserve_all_lanes() {
        let mut r = Region::new(0, false, Epilogue::None, 1, false);
        for _ in 0..9 {
            r.finish.define(Op::Zero);
        }
        r.finish.define(Op::Add(F32x4(8), F32x4(9)));
        let mut asm = String::new();
        emit(&mut asm, &[r]);
        assert!(asm.contains("str q26, [sp, #16]"));
        assert!(asm.contains("ldr q24, [sp, #0]"));
        assert!(asm.contains("ldr q25, [sp, #16]"));
        assert!(asm.contains("fadd v16.4s, v24.4s, v25.4s"));
        assert!(!asm.contains("\tbl "));
    }
}
