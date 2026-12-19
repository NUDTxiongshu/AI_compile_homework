//! Tensor graph dead-code elimination, read-only fusion diagnostics, and fusion rewriting.
//!
//! Supported maximal producer -> epilogue chains:
//! - `MatMul -> BiasAdd -> Relu` => `FusedMatMul { has_bias: true, has_relu: true }`
//! - `MatMul -> BiasAdd`         => `FusedMatMul { has_bias: true, has_relu: false }`
//! - `MatMul -> Relu`            => `FusedMatMul { has_bias: false, has_relu: true }`
//! - `BiasAdd -> Relu`           => `FusedBiasRelu`
//!
//! Safety invariants:
//! 1. An intermediate tensor is eliminated ONLY if it is NOT `graph.output`,
//!    NOT `Op::Input`, reachable, and has `use_count() == 1` (single operand slot,
//!    not merely `user_count() == 1`, so repeated slots like `P @ P` are rejected).
//! 2. Shared intermediate tensors (e.g. `R = relu(P); Q = P + b; Y = R @ Q`) are
//!    preserved; neither branch may fold away `P`.
//! 3. Post-reduction ordering: in `FusedMatMul`, bias addition and ReLU occur strictly
//!    AFTER the entire K reduction completes (never inside partial K sums).
use super::{analysis::Analysis, Graph, Op, ValueId};
use std::fmt;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RejectReason {
    InputNode,
    OutputProtected,
    DeadNode,
    NoUses,
    RepeatedOperandSlot { user: ValueId, slots: usize },
    MultipleUsers { users: Vec<ValueId>, reachable_uses: usize },
    UnsupportedConsumer { consumer: ValueId, consumer_op: Op, slot: usize },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum NodeFusionStatus {
    /// Producer node can be folded into its unique consumer `consumer`.
    EligibleProducer { consumer: ValueId, consumer_op: Op },
    /// Node cannot be eliminated as a fused producer for the given reason.
    Rejected(RejectReason),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChainMatch {
    pub tail: ValueId,
    pub eliminated: Vec<ValueId>,
    pub fused_op: Op,
    pub operands: Vec<ValueId>,
    pub saved_temp_bytes: u128,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FusionReport {
    pub nodes: Vec<(ValueId, Op, NodeFusionStatus)>,
    pub chains: Vec<ChainMatch>,
    pub total_saved_temp_bytes: u128,
}

fn can_fuse_pair(graph: &Graph, producer: ValueId, consumer: ValueId) -> Option<usize> {
    let v = &graph.values[producer];
    let c = &graph.values[consumer];
    let slot = c.operands.iter().position(|&arg| arg == producer)?;
    let valid = match (v.op, c.op, slot) {
        (Op::MatMul, Op::BiasAdd, 0) => true,
        (Op::MatMul, Op::Relu, 0) => true,
        (Op::BiasAdd, Op::Relu, 0) => true,
        (Op::FusedMatMul { has_bias: true, has_relu: false }, Op::Relu, 0) => true,
        _ => false,
    };
    valid.then_some(slot)
}

fn is_single_slot_eliminable(graph: &Graph, info: &Analysis, id: ValueId) -> Option<ValueId> {
    let v = &graph.values[id];
    let vi = &info.values[id];
    if !vi.reachable || id == graph.output || v.op == Op::Input {
        return None;
    }
    // Crucial: check use_count() (operand slots), not just user_count() (distinct consumers).
    if v.use_count() != 1 {
        return None;
    }
    Some(v.users[0])
}

/// Inspect the graph and report per-node fusion eligibility, rejection reasons, and
/// maximal fusible chains without mutating the graph.
pub fn diagnose(graph: &Graph, info: &Analysis) -> FusionReport {
    let mut nodes = Vec::with_capacity(graph.values.len());
    for (id, v) in graph.values.iter().enumerate() {
        let vi = &info.values[id];
        let status = if v.op == Op::Input {
            NodeFusionStatus::Rejected(RejectReason::InputNode)
        } else if !vi.reachable {
            NodeFusionStatus::Rejected(RejectReason::DeadNode)
        } else if id == graph.output {
            NodeFusionStatus::Rejected(RejectReason::OutputProtected)
        } else if v.use_count() == 0 {
            NodeFusionStatus::Rejected(RejectReason::NoUses)
        } else if v.user_count() == 1 && v.use_count() > 1 {
            NodeFusionStatus::Rejected(RejectReason::RepeatedOperandSlot {
                user: v.users[0],
                slots: v.use_count(),
            })
        } else if v.use_count() > 1 {
            NodeFusionStatus::Rejected(RejectReason::MultipleUsers {
                users: v.users.clone(),
                reachable_uses: vi.reachable_uses,
            })
        } else {
            let consumer = v.users[0];
            if can_fuse_pair(graph, id, consumer).is_some() {
                NodeFusionStatus::EligibleProducer {
                    consumer,
                    consumer_op: graph.values[consumer].op,
                }
            } else {
                let slot = graph.values[consumer]
                    .operands
                    .iter()
                    .position(|&arg| arg == id)
                    .unwrap_or(0);
                NodeFusionStatus::Rejected(RejectReason::UnsupportedConsumer {
                    consumer,
                    consumer_op: graph.values[consumer].op,
                    slot,
                })
            }
        };
        nodes.push((id, v.op, status));
    }

    let chains = find_maximal_chains(graph, info);
    let total_saved_temp_bytes = chains.iter().map(|c| c.saved_temp_bytes).sum();
    FusionReport { nodes, chains, total_saved_temp_bytes }
}

/// Find all maximal non-overlapping fusion chains in `graph`.
fn find_maximal_chains(graph: &Graph, info: &Analysis) -> Vec<ChainMatch> {
    let mut chains = Vec::new();
    let mut consumed = vec![false; graph.values.len()];

    // Scan in reverse topological order so a 3-op chain (MatMul -> BiasAdd -> Relu)
    // rooted at Relu is claimed before checking BiasAdd as a 2-op tail.
    for tail in (0..graph.values.len()).rev() {
        if consumed[tail] || !info.values[tail].reachable {
            continue;
        }
        let v = &graph.values[tail];
        let matched = match v.op {
            Op::Relu => {
                let src = v.operands[0];
                if !consumed[src] && is_single_slot_eliminable(graph, info, src) == Some(tail) {
                    match graph.values[src].op {
                        Op::BiasAdd => {
                            let mm = graph.values[src].operands[0];
                            let bias = graph.values[src].operands[1];
                            if !consumed[mm]
                                && graph.values[mm].op == Op::MatMul
                                && is_single_slot_eliminable(graph, info, mm) == Some(src)
                            {
                                let x = graph.values[mm].operands[0];
                                let w = graph.values[mm].operands[1];
                                Some(ChainMatch {
                                    tail,
                                    eliminated: vec![src, mm],
                                    fused_op: Op::FusedMatMul { has_bias: true, has_relu: true },
                                    operands: vec![x, w, bias],
                                    saved_temp_bytes: info.values[src].bytes + info.values[mm].bytes,
                                })
                            } else {
                                Some(ChainMatch {
                                    tail,
                                    eliminated: vec![src],
                                    fused_op: Op::FusedBiasRelu,
                                    operands: vec![mm, bias],
                                    saved_temp_bytes: info.values[src].bytes,
                                })
                            }
                        }
                        Op::MatMul => {
                            let x = graph.values[src].operands[0];
                            let w = graph.values[src].operands[1];
                            Some(ChainMatch {
                                tail,
                                eliminated: vec![src],
                                fused_op: Op::FusedMatMul { has_bias: false, has_relu: true },
                                operands: vec![x, w],
                                saved_temp_bytes: info.values[src].bytes,
                            })
                        }
                        Op::FusedMatMul { has_bias: true, has_relu: false } => {
                            let ops = graph.values[src].operands.clone();
                            Some(ChainMatch {
                                tail,
                                eliminated: vec![src],
                                fused_op: Op::FusedMatMul { has_bias: true, has_relu: true },
                                operands: ops,
                                saved_temp_bytes: info.values[src].bytes,
                            })
                        }
                        _ => None,
                    }
                } else {
                    None
                }
            }
            Op::BiasAdd => {
                let mm = v.operands[0];
                let bias = v.operands[1];
                if !consumed[mm]
                    && graph.values[mm].op == Op::MatMul
                    && is_single_slot_eliminable(graph, info, mm) == Some(tail)
                {
                    let x = graph.values[mm].operands[0];
                    let w = graph.values[mm].operands[1];
                    Some(ChainMatch {
                        tail,
                        eliminated: vec![mm],
                        fused_op: Op::FusedMatMul { has_bias: true, has_relu: false },
                        operands: vec![x, w, bias],
                        saved_temp_bytes: info.values[mm].bytes,
                    })
                } else {
                    None
                }
            }
            _ => None,
        };

        if let Some(m) = matched {
            consumed[m.tail] = true;
            for &e in &m.eliminated {
                consumed[e] = true;
            }
            chains.push(m);
        }
    }

    chains.reverse();
    chains
}

impl fmt::Display for FusionReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "tensor fusion diagnostic report")?;
        writeln!(f, "nodes:")?;
        for (id, op, status) in &self.nodes {
            writeln!(f, "  %{id} ({op:?}): {status:?}")?;
        }
        writeln!(f, "maximal_chains ({}):", self.chains.len())?;
        for c in &self.chains {
            writeln!(
                f,
                "  tail=%{} -> {:?} operands={:?} eliminate={:?} saved_temp_bytes={}",
                c.tail, c.fused_op, c.operands, c.eliminated, c.saved_temp_bytes
            )?;
        }
        writeln!(f, "total_saved_temp_bytes: {}", self.total_saved_temp_bytes)
    }
}

/// Read-only diagnostic pass: validates report generation without mutating the graph.
pub fn diagnostic_pass(graph: &mut Graph, info: &Analysis) -> Result<(), String> {
    let _report = diagnose(graph, info);
    Ok(())
}

/// Remove unreachable non-input compute nodes in reverse topological order.
/// Preserves all Input nodes (so input I/O order is unchanged) and `graph.output`.
pub fn dce_pass(graph: &mut Graph, _info: &Analysis) -> Result<(), String> {
    loop {
        let cur = graph.analyze()?;
        let dead = (0..graph.values.len())
            .rev()
            .find(|&id| !cur.values[id].reachable && graph.values[id].op != Op::Input && id != graph.output);
        let Some(id) = dead else { break };
        graph.erase_unused(id)?;
    }
    Ok(())
}

/// Fuse eligible producer -> epilogue chains into `FusedMatMul` / `FusedBiasRelu`,
/// eliminating intermediate buffers via verified atomic edits and re-analyzing after each edit.
pub fn fuse_pass(graph: &mut Graph, _info: &Analysis) -> Result<(), String> {
    loop {
        let cur = graph.analyze()?;
        let chains = find_maximal_chains(graph, &cur);
        let Some(chain) = chains.into_iter().next() else {
            break;
        };
        // Step 1: replace tail in-place (preserves topological IDs and shape).
        graph.replace_op(chain.tail, chain.fused_op, chain.operands)?;
        // Step 2: erase eliminated intermediate producers in strictly descending ID order.
        let mut to_erase = chain.eliminated;
        to_erase.sort_unstable_by(|a, b| b.cmp(a));
        for id in to_erase {
            graph.erase_unused(id)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frontend::tensor::{parse, pass};

    #[test]
    fn diagnostic_pass_does_not_mutate_graph() {
        let mut g = parse(
            "tensor X[3][5]; tensor W[5][7]; tensor b[7]; tensor Y[3][7] = relu(X @ W + b);",
        )
        .unwrap();
        let before = g.clone();
        let info = pass::run(&mut g, &[diagnostic_pass]).unwrap();
        assert_eq!(g, before);
        let rep = diagnose(&g, &info);
        assert_eq!(rep.chains.len(), 1);
        assert_eq!(rep.chains[0].fused_op, Op::FusedMatMul { has_bias: true, has_relu: true });
        assert_eq!(rep.total_saved_temp_bytes, 168);
    }

    #[test]
    fn fuse_matmul_bias_relu_eliminates_all_temps() {
        let mut g = parse(
            "tensor X[3][5]; tensor W[5][7]; tensor b[7]; tensor Y[3][7] = relu(X @ W + b);",
        )
        .unwrap();
        let before = g.analyze().unwrap();
        assert_eq!(before.all.temp_bytes, 168);

        let after = pass::run(&mut g, &[dce_pass, fuse_pass]).unwrap();
        assert_eq!(g.values.len(), 4);
        assert_eq!(g.output, 3);
        assert_eq!(g.values[3].op, Op::FusedMatMul { has_bias: true, has_relu: true });
        assert_eq!(g.values[3].operands, [0, 1, 2]);
        assert_eq!(after.all.temp_bytes, 0);
        assert_eq!(after.all.peak_temp_bytes, 0);
        assert_eq!(after.all.write_bytes, 84);
        assert_eq!(after.all.read_bytes, 840 + 84);
        assert_eq!(after.all.macs, 105);
        assert_eq!(after.all.matmuls, 1);
        assert_eq!(after.all.bias_adds, 1);
        assert_eq!(after.all.relus, 1);
    }

    #[test]
    fn fuse_two_layer_mlp() {
        let mut g = parse(
            "tensor X[16][128]; tensor W1[128][64]; tensor b1[64];
             tensor W2[64][10]; tensor b2[10];
             tensor P1[16][64] = X @ W1;
             tensor A1[16][64] = P1 + b1;
             tensor H[16][64] = relu(A1);
             tensor P2[16][10] = H @ W2;
             tensor Y[16][10] = P2 + b2;",
        )
        .unwrap();
        let before = g.analyze().unwrap();
        // Temps before: P1 (4096B) + A1 (4096B) + H (4096B) + P2 (640B) = 12928 B
        assert_eq!(before.all.temp_bytes, 12928);

        let after = pass::run(&mut g, &[dce_pass, fuse_pass]).unwrap();
        // Only 5 inputs + H (FusedMatMul bias+relu) + Y (FusedMatMul bias)
        assert_eq!(g.values.len(), 7);
        assert_eq!(g.values[5].op, Op::FusedMatMul { has_bias: true, has_relu: true });
        assert_eq!(g.values[6].op, Op::FusedMatMul { has_bias: true, has_relu: false });
        assert_eq!(g.values[6].operands, [5, 3, 4]);
        // Only H (4096 B) remains as a temporary buffer between layer 1 and layer 2!
        assert_eq!(after.all.temp_bytes, 4096);
        assert_eq!(after.all.macs, before.all.macs);
    }

    #[test]
    fn shared_intermediate_is_not_eliminated() {
        let mut g = parse(
            "tensor X[3][3]; tensor W[3][3]; tensor b[3];
             tensor P[3][3] = X @ W;
             tensor R[3][3] = relu(P);
             tensor Q[3][3] = P + b;
             tensor Y[3][3] = R @ Q;",
        )
        .unwrap();
        let before = g.clone();
        let info = g.analyze().unwrap();
        let rep = diagnose(&g, &info);
        assert!(matches!(
            rep.nodes[3].2,
            NodeFusionStatus::Rejected(RejectReason::MultipleUsers { .. })
        ));
        assert!(rep.chains.is_empty());

        pass::run(&mut g, &[dce_pass, fuse_pass]).unwrap();
        assert_eq!(g, before);
    }

    #[test]
    fn repeated_operand_slot_is_rejected() {
        let mut g = parse(
            "tensor X[2][2]; tensor P[2][2] = X @ X; tensor Y[2][2] = P @ P;",
        )
        .unwrap();
        let info = g.analyze().unwrap();
        let rep = diagnose(&g, &info);
        assert!(matches!(
            rep.nodes[1].2,
            NodeFusionStatus::Rejected(RejectReason::RepeatedOperandSlot { user: 2, slots: 2 })
        ));
        let before = g.clone();
        pass::run(&mut g, &[dce_pass, fuse_pass]).unwrap();
        assert_eq!(g, before);
    }

    #[test]
    fn dead_branch_eliminated_then_live_chain_fuses() {
        let mut g = parse(
            "tensor X[2][2]; tensor P[2][2] = X @ X;
             tensor A[2][2] = relu(P);
             tensor dead_b[2][2] = relu(P);
             tensor Y[2][2] = A;",
        )
        .unwrap();
        let before_info = g.analyze().unwrap();
        let rep = diagnose(&g, &before_info);
        // Before DCE, P has 2 users (one dead), so diagnose rejects P.
        assert!(matches!(
            rep.nodes[1].2,
            NodeFusionStatus::Rejected(RejectReason::MultipleUsers { reachable_uses: 1, .. })
        ));
        assert!(matches!(rep.nodes[3].2, NodeFusionStatus::Rejected(RejectReason::DeadNode)));

        // After DCE + fuse_pass, dead_b is removed and P -> A fuses cleanly.
        let after = pass::run(&mut g, &[dce_pass, fuse_pass]).unwrap();
        assert_eq!(g.values.len(), 2);
        assert_eq!(g.values[1].op, Op::FusedMatMul { has_bias: false, has_relu: true });
        assert_eq!(after.all.temp_bytes, 0);
    }

    #[test]
    fn shared_matmul_still_allows_bias_relu_fusion_on_one_branch() {
        let mut g = parse(
            "tensor X[3][3]; tensor W[3][3]; tensor b[3];
             tensor P[3][3] = X @ W;
             tensor A[3][3] = P + b;
             tensor R[3][3] = relu(A);
             tensor Q[3][3] = relu(P);
             tensor Y[3][3] = R @ Q;",
        )
        .unwrap();
        pass::run(&mut g, &[dce_pass, fuse_pass]).unwrap();
        // P is preserved (shared by FusedBiasRelu and Q), while A -> R fused into FusedBiasRelu.
        assert_eq!(g.values[3].op, Op::MatMul);
        assert_eq!(g.values[4].op, Op::FusedBiasRelu);
        assert_eq!(g.values[4].operands, [3, 2]);
        assert_eq!(g.values[5].op, Op::Relu);
        assert_eq!(g.values[5].operands, [3]);
    }

    #[test]
    fn output_node_is_never_eliminated() {
        let mut g = parse("tensor X[3][5]; tensor W[5][7]; tensor P[3][7] = X @ W;").unwrap();
        let info = g.analyze().unwrap();
        let rep = diagnose(&g, &info);
        assert!(matches!(rep.nodes[2].2, NodeFusionStatus::Rejected(RejectReason::OutputProtected)));
        let before = g.clone();
        pass::run(&mut g, &[dce_pass, fuse_pass]).unwrap();
        assert_eq!(g, before);
    }
}
