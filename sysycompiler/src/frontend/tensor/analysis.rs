//! Read-only FP32 estimates. Call `graph.analyze()?` again after every edit.
//! IDs are topological positions. `all` models the existing unfused T schedule;
//! `reachable` counts only output dependencies (not a change to input I/O).
//! Logical tensor bytes exclude I/O, scalar temporaries, conditional extra ReLU
//! stores and caching. They do not predict hardware traffic or execution time.
use super::{Graph, Op, ValueId};
use std::fmt;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Analysis {
    pub values: Vec<ValueInfo>,
    pub all: Cost,
    pub reachable: Cost,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Cost {
    pub matmuls: usize,
    pub bias_adds: usize,
    pub relus: usize,
    pub macs: u128,
    pub read_bytes: u128,
    pub write_bytes: u128,
    pub buffer_bytes: u128,
    /// Excludes inputs and the designated output.
    pub temp_bytes: u128,
    pub peak_temp_bytes: u128,
    /// Includes inputs and output; allocate before retiring last uses.
    pub peak_live_bytes: u128,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ValueInfo {
    pub topo: ValueId,
    pub reachable: bool,
    /// Operand slots, including repeated edges, excluding the output root.
    pub uses: usize,
    pub reachable_uses: usize,
    /// Inclusive interval [topo, last_use]; unused values die at definition.
    /// The external output read is at position graph.values.len().
    pub last_use: usize,
    pub reachable_last_use: Option<usize>,
    pub spatial: Vec<usize>,
    pub reduction: Option<usize>,
    pub strides: Vec<usize>,
    pub accesses: Vec<Access>,
    pub bytes: u128,
    pub macs: u128,
    pub fusion: Fusion,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Access {
    pub operand: ValueId,
    /// Element increments in spatial then reduction order. Zero means reuse.
    pub steps: Vec<usize>,
    pub inner_contiguous: bool,
    pub broadcast_row: bool,
}

/// Conservative producer -> epilogue hint. Dead users must be removed before
/// a producer can be folded; the candidate is not permission to mutate the graph.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Fusion {
    Candidate(ValueId),
    Dead,
    Output,
    Input,
    MultipleUses,
    UnsupportedPair,
}

impl Graph {
    pub fn analyze(&self) -> Result<Analysis, String> {
        self.verify()?;
        let mut live = vec![false; self.values.len()];
        live[self.output] = true;
        for (id, v) in self.values.iter().enumerate().rev() {
            if live[id] {
                for &arg in &v.operands {
                    live[arg] = true;
                }
            }
        }
        let mut values = Vec::with_capacity(self.values.len());
        for (id, v) in self.values.iter().enumerate() {
            let output = id == self.output;
            let last = if output { self.values.len() } else { id };
            let mut reachable_uses = 0;
            let mut reachable_last = last;
            for &user in &v.users {
                if live[user] {
                    reachable_uses += 1;
                    reachable_last = reachable_last.max(user);
                }
            }
            let fusion = if !live[id] {
                Fusion::Dead
            } else if output {
                Fusion::Output
            } else if v.op == Op::Input {
                Fusion::Input
            } else if let &[user] = v.users.as_slice() {
                match (v.op, self.values[user].op) {
                    (Op::MatMul, Op::BiasAdd | Op::Relu)
                    | (Op::BiasAdd, Op::Relu)
                    | (Op::FusedMatMul { has_bias: true, has_relu: false }, Op::Relu) =>
                        Fusion::Candidate(user),
                    _ => Fusion::UnsupportedPair,
                }
            } else {
                Fusion::MultipleUses
            };
            let elements = v.shape.iter().product::<usize>() as u128;
            let n = *v.shape.last().unwrap();
            let strides = if v.shape.len() == 1 { vec![1] } else { vec![n, 1] };
            let reduction = matches!(v.op, Op::MatMul | Op::FusedMatMul { .. })
                .then(|| self.values[v.operands[0]].shape[1]);
            let accesses = v.operands.iter().enumerate().map(|(slot, &operand)| {
                let broadcast_row = matches!(
                    (v.op, slot),
                    (Op::BiasAdd | Op::FusedBiasRelu, 1)
                    | (Op::FusedMatMul { has_bias: true, .. }, 2)
                );
                let steps = match reduction {
                    Some(k) if slot == 0 => vec![k, 0, 1],
                    Some(_) if slot == 1 => vec![0, 1, n],
                    Some(_) => vec![0, 1],
                    None if broadcast_row => vec![0, 1],
                    None => strides.clone(),
                };
                Access { operand, inner_contiguous: steps.last() == Some(&1), steps, broadcast_row }
            }).collect();
            values.push(ValueInfo {
                topo: id, reachable: live[id], uses: v.use_count(), reachable_uses,
                last_use: last.max(v.users.last().copied().unwrap_or(id)),
                reachable_last_use: live[id].then_some(reachable_last),
                spatial: v.shape.clone(), reduction, strides, accesses,
                bytes: elements * 4, macs: elements * reduction.unwrap_or(0) as u128, fusion,
            });
        }
        Ok(Analysis {
            all: self.cost(&values, false),
            reachable: self.cost(&values, true),
            values,
        })
    }

    fn cost(&self, values: &[ValueInfo], reachable_only: bool) -> Cost {
        let mut cost = Cost::default();
        let mut retire = vec![(0u128, 0u128); values.len() + 1];
        let (mut live, mut temps) = (0, 0);
        for v in values {
            let last = if reachable_only { v.reachable_last_use } else { Some(v.last_use) };
            let Some(last) = last else { continue };
            let op = self.values[v.topo].op;
            match op {
                Op::MatMul => cost.matmuls += 1,
                Op::BiasAdd => cost.bias_adds += 1,
                Op::Relu => cost.relus += 1,
                Op::FusedMatMul { has_bias, has_relu } => {
                    cost.matmuls += 1;
                    if has_bias {
                        cost.bias_adds += 1;
                    }
                    if has_relu {
                        cost.relus += 1;
                    }
                }
                Op::FusedBiasRelu => {
                    cost.bias_adds += 1;
                    cost.relus += 1;
                }
                Op::Input => (),
            }
            cost.macs += v.macs;
            let read_units: u128 = match op {
                Op::FusedMatMul { has_bias, .. } => {
                    2 * v.reduction.unwrap_or(1) as u128 + u128::from(has_bias)
                }
                _ => v.accesses.len() as u128 * v.reduction.unwrap_or(1) as u128,
            };
            cost.read_bytes += v.bytes * read_units;
            if op != Op::Input {
                cost.write_bytes += v.bytes;
            }
            let temp = if op != Op::Input && v.topo != self.output { v.bytes } else { 0 };
            cost.buffer_bytes += v.bytes;
            cost.temp_bytes += temp;
            live += v.bytes;
            temps += temp;
            cost.peak_live_bytes = cost.peak_live_bytes.max(live);
            cost.peak_temp_bytes = cost.peak_temp_bytes.max(temps);
            retire[last].0 += v.bytes;
            retire[last].1 += temp;
            live -= retire[v.topo].0;
            temps -= retire[v.topo].1;
        }
        cost
    }
}

impl fmt::Display for Analysis {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "static FP32 estimates (logical bytes, not hardware traffic)")?;
        for v in &self.values {
            writeln!(f, "%{} {v:?}", v.topo)?;
        }
        writeln!(f, "all {:?}", self.all)?;
        writeln!(f, "reachable {:?}", self.reachable)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frontend::tensor::parse;

    #[test]
    fn rectangular_chain() {
        let g = parse("tensor x[3][5]; tensor w[5][7]; tensor b[7];
            tensor y[3][7]=relu(x@w+b);").unwrap();
        let a = g.analyze().unwrap();
        assert_eq!(a.all, a.reachable);
        assert_eq!(a.all, Cost {
            matmuls: 1, bias_adds: 1, relus: 1, macs: 105,
            read_bytes: 840 + 168 + 84, write_bytes: 252,
            buffer_bytes: 480, temp_bytes: 168, peak_temp_bytes: 168,
            peak_live_bytes: 60 + 140 + 28 + 84,
        });
        let p = &a.values[3];
        assert_eq!(p.spatial, [3, 7]);
        assert_eq!(p.strides, [7, 1]);
        assert_eq!(p.reduction, Some(5));
        assert_eq!(p.accesses[0].steps, [5, 0, 1]);
        assert!(p.accesses[0].inner_contiguous);
        assert_eq!(p.accesses[1].steps, [0, 1, 7]);
        assert!(!p.accesses[1].inner_contiguous);
        assert!(a.values[4].accesses[1].broadcast_row);
        assert_eq!(p.fusion, Fusion::Candidate(4));
        assert_eq!(a.values[4].fusion, Fusion::Candidate(5));
        assert_eq!(a.values[5].last_use, 6);
    }

    #[test]
    fn shared_and_repeated_edges() {
        let g = parse("tensor x[2][2]; tensor p[2][2]=x@x;
            tensor a[2][2]=relu(p); tensor y[2][2]=p@a;").unwrap();
        let a = g.analyze().unwrap();
        assert_eq!(a.values[0].reachable_uses, 2);
        assert_eq!(a.values[1].reachable_uses, 2);
        assert_eq!(a.values[1].last_use, 3);
        assert_eq!(a.values[1].fusion, Fusion::MultipleUses);
        assert_eq!(a.values[2].fusion, Fusion::UnsupportedPair);
        assert_eq!(a.all.peak_live_bytes, 48);
        assert_eq!(a.all.macs, 16);
    }

    #[test]
    fn alias_dead_branch_and_reanalysis() {
        let mut g = parse("tensor x[2][2]; tensor p[2][2]=x@x;
            tensor a[2][2]=relu(p); tensor b[2][2]=relu(p); tensor y[2][2]=a;").unwrap();
        let a = g.analyze().unwrap();
        assert_eq!(a.values[1].uses, 2);
        assert_eq!(a.values[1].reachable_uses, 1);
        assert_eq!(a.values[1].reachable_last_use, Some(2));
        assert_eq!(a.values[1].last_use, 3);
        assert_eq!(a.values[1].fusion, Fusion::MultipleUses);
        assert_eq!(a.values[2].last_use, 4);
        assert_eq!(a.values[3].fusion, Fusion::Dead);
        assert_eq!(a.values[3].reachable_last_use, None);
        assert_eq!(a.all.peak_live_bytes, 48);
        assert_eq!(a.reachable.peak_live_bytes, 32);
        g.erase_unused(3).unwrap();
        assert_eq!(g.analyze().unwrap().values[1].fusion, Fusion::Candidate(2));
        g.set_output(0).unwrap();
        let b = g.analyze().unwrap();
        assert_eq!(b.reachable.buffer_bytes, 16);
        assert_eq!(b.reachable.macs, 0);
        assert_eq!(b.values[0].last_use, 3);
        g.values[0].users.clear();
        assert!(g.analyze().is_err());
    }

    #[test]
    fn temporary_peak_is_not_total_allocation() {
        let g = parse("tensor x[3]; tensor y[3]=relu(relu(relu(relu(x))));").unwrap();
        let a = g.analyze().unwrap();
        assert_eq!(a.all.temp_bytes, 36);
        assert_eq!(a.all.peak_temp_bytes, 24);
        assert_eq!(a.values[1].strides, [1]);
    }
}
