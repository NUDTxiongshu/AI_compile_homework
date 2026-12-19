//! Region-local 4 x FP32 SSA. The enclosing scalar CFG passes only pointers
//! and loop bounds. A block takes %0 and yields its last value (or %0).
use crate::frontend::loop_ir::{
    Epilogue, LanePattern, LoopProgram, LoopStmt, ScheduleKind, VEC_LANES, VecHint,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct F32x4(pub usize);

#[derive(Clone, Copy, Debug)]
pub enum Op {
    BroadcastX,
    LoadW,
    LoadBias,
    Zero,
    Mul(F32x4, F32x4),
    MulAddAcc(F32x4, F32x4),
    Add(F32x4, F32x4),
    Max(F32x4, F32x4),
}

#[derive(Default, Debug)]
pub struct Block(Vec<Op>);

impl Block {
    pub fn define(&mut self, op: Op) -> F32x4 {
        self.0.push(op);
        F32x4(self.0.len())
    }

    pub fn definitions(&self) -> impl Iterator<Item = (F32x4, Op)> + '_ {
        self.0
            .iter()
            .copied()
            .enumerate()
            .map(|(i, op)| (F32x4(i + 1), op))
    }

    pub fn result(&self) -> F32x4 {
        F32x4(self.0.len())
    }
}

/// A 1..3 column scalar reduction. No Q load is legal for this suffix.
#[derive(Debug)]
pub struct ScalarTail {
    pub name: String,
    pub cols: usize,
    pub epilogue: Epilogue,
}

#[derive(Debug)]
pub struct Region {
    pub name: String,
    pub groups: usize,
    // Some: %0 = phi(first_k ? zero : load(Y), step.yield), for each k.
    // None: %0 = load(src). Finish always yields the value stored to Y.
    pub step: Option<Block>,
    pub finish: Block,
}

impl Region {
    pub fn new(index: usize, matmul: bool, ep: Epilogue, groups: usize, contract: bool) -> Self {
        let step = matmul.then(|| {
            let mut body = Block::default();
            let x = body.define(Op::BroadcastX);
            let w = body.define(Op::LoadW);
            if contract {
                body.define(Op::MulAddAcc(x, w));
            } else {
                let p = body.define(Op::Mul(x, w));
                body.define(Op::Add(F32x4(0), p));
            }
            body
        });
        let mut finish = Block::default();
        if ep.bias_buf().is_some() {
            let acc = finish.result();
            let bias = finish.define(Op::LoadBias);
            finish.define(Op::Add(acc, bias));
        }
        if ep.has_relu() {
            let acc = finish.result();
            let zero = finish.define(Op::Zero);
            finish.define(Op::Max(acc, zero));
        }
        Self {
            name: format!(".Lsysy_vec_{index}"),
            groups,
            step,
            finish,
        }
    }
}

// A fixed step must divide both full tiles and the last vector prefix.
// If the whole row fits in one tile, only the prefix constrains the choice.
fn pack_width(cols: usize, tj: usize) -> usize {
    let vectors = cols / VEC_LANES;
    (1..=vectors.min(8))
        .rev()
        .find(|g| vectors % g == 0 && (cols <= tj || tj % (g * VEC_LANES) == 0))
        .unwrap_or(1)
}

pub fn plan(program: &mut LoopProgram, contract: bool) {
    for stmt in &mut program.stmts {
        let (hint, axes, n, tile_width, mm, ep) = match stmt {
            LoopStmt::MatMul(m) => {
                let ScheduleKind::Tiled1x4(tile) = m.schedule else {
                    continue;
                };
                (
                    &mut m.vec_hint,
                    &mut m.loops,
                    m.n,
                    tile.tj,
                    true,
                    m.epilogue,
                )
            }
            LoopStmt::Elemwise(e) => (
                &mut e.vec_hint,
                &mut e.loops,
                e.cols,
                e.cols,
                false,
                e.epilogue,
            ),
            _ => continue,
        };
        if mm && hint.disjoint_output && hint.tail_len > 0 {
            if let Some(axis) = axes.iter_mut().find(|a| a.var == "j_tail") {
                axis.step = hint.tail_len;
                axis.note = format!("scalar tail ({} cols, shared X)", hint.tail_len);
            }
        }
        if !legal(hint, n, mm, ep) {
            continue;
        }
        hint.groups = pack_width(n, tile_width);
        hint.allow_fma_contraction = mm && contract;
        if let Some(axis) = axes.iter_mut().find(|a| a.var == "j_vec") {
            axis.step = hint.groups * VEC_LANES;
            axis.note = format!("NEON: {} independent 4xFP32 groups", hint.groups);
        }
    }
}

pub fn legal(h: &VecHint, cols: usize, matmul: bool, ep: Epilogue) -> bool {
    use LanePattern::*;
    h.eligible
        && h.disjoint_output
        && h.axis == "j"
        && h.lanes == 4
        && h.stride == 1
        && cols >= 4
        && h.total_cols == cols
        && h.main_end == cols / 4 * 4
        && h.tail_len == cols % 4
        && h.out_pattern == Contiguous
        && h.lhs_pattern == if matmul { Broadcast } else { Contiguous }
        && h.rhs_pattern == matmul.then_some(Contiguous)
        && h.bias_pattern == ep.bias_buf().map(|_| Contiguous)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frontend::{loop_ir::*, tensor};

    #[test]
    fn groups_fit_all_column_tiles() {
        assert_eq!(pack_width(64, 32), 8);
        assert_eq!(pack_width(10, 32), 2);
        assert_eq!(pack_width(35, 32), 8);
        for n in 4..150 {
            for tj in (4..=80).step_by(4) {
                let g = pack_width(n, tj);
                assert!((1..=8).contains(&g));
                for j in (0..n).step_by(tj) {
                    let complete = (n - j).min(tj) / 4;
                    assert_eq!(complete % g, 0);
                }
            }
        }
    }

    #[test]
    fn refuse_unproven_columns() {
        let g = tensor::parse("tensor X[2][3]; tensor W[3][7]; tensor Y[2][7] = X @ W;").unwrap();
        let p = LoopProgram::from_graph(&g, ScheduleKind::Tiled1x4(TileConfig::default())).unwrap();
        let mm = p
            .stmts
            .iter()
            .find_map(|s| {
                if let LoopStmt::MatMul(m) = s {
                    Some(m)
                } else {
                    None
                }
            })
            .unwrap();
        let h = &mm.vec_hint;
        let ok = |v: &VecHint| legal(v, 7, true, mm.epilogue);
        assert!(ok(h));
        assert!(!ok(&VecHint {
            disjoint_output: false,
            ..h.clone()
        }));
        assert!(!ok(&VecHint {
            stride: 2,
            ..h.clone()
        }));
        assert!(!ok(&VecHint {
            eligible: false,
            ..h.clone()
        }));
        assert!(!ok(&VecHint {
            main_end: 8,
            ..h.clone()
        }));
    }
}
