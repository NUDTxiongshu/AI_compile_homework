//! Atomic edits. A successful edit invalidates analyses; erasure also shifts IDs.
use super::{check_size, Graph, Op, ValueId};

impl Graph {
    fn edit<T>(&mut self, f: impl FnOnce(&mut Graph) -> Result<T, String>) -> Result<T, String> {
        if !self.values.is_empty() || self.output != 0 {
            self.verify()?;
        }
        let mut next = self.clone();
        let result = f(&mut next)?;
        let users = next.expected_users()?;
        for (v, edges) in next.values.iter_mut().zip(users) {
            v.users = edges;
        }
        next.verify()?;
        *self = next;
        Ok(result)
    }

    /// The first input initializes the output. Further appends preserve it.
    pub fn add_input(&mut self, shape: Vec<usize>) -> Result<ValueId, String> {
        check_size(&shape)?;
        self.edit(|g| Ok(g.push(Op::Input, shape, vec![])))
    }

    pub fn add_op(&mut self, op: Op, operands: Vec<ValueId>) -> Result<ValueId, String> {
        self.edit(|g| {
            let shape = g.infer_shape(op, &operands)?;
            Ok(g.push(op, shape, operands))
        })
    }

    pub fn set_output(&mut self, id: ValueId) -> Result<(), String> {
        self.edit(|g| {
            g.output = id;
            Ok(())
        })
    }

    /// Replace every slot and the output root. Reject forward edges; keep old IDs.
    pub fn replace_all_uses(&mut self, old: ValueId, new: ValueId) -> Result<(), String> {
        self.edit(|g| {
            let get = |id| g.values.get(id).ok_or_else(|| format!("invalid value %{id}"));
            let (a, b): (&super::Value, &super::Value) = (get(old)?, get(new)?);
            if a.dtype != b.dtype || a.shape != b.shape {
                return Err(format!("incompatible replacement %{old} -> %{new}"));
            }
            for v in &mut g.values {
                for arg in &mut v.operands {
                    if *arg == old {
                        *arg = new;
                    }
                }
            }
            if g.output == old {
                g.output = new;
            }
            Ok(())
        })
    }

    /// Replace node `id` in-place with a new op and operands while preserving its
    /// topological slot and shape. Rejects input nodes, shape changes, and non-topological edges.
    pub fn replace_op(&mut self, id: ValueId, op: Op, operands: Vec<ValueId>) -> Result<(), String> {
        self.edit(|g| {
            let cur = g.values.get(id).ok_or_else(|| format!("invalid value %{id}"))?;
            if cur.op == Op::Input || op == Op::Input {
                return Err(format!("cannot replace input node %{id} or replace with Input"));
            }
            let expected_shape = cur.shape.clone();
            let new_shape = g.infer_shape(op, &operands)?;
            if new_shape != expected_shape {
                return Err(format!(
                    "incompatible in-place replacement at %{id}: expected {expected_shape:?}, got {new_shape:?}"
                ));
            }
            g.values[id].op = op;
            g.values[id].operands = operands;
            Ok(())
        })
    }

    /// Only unused computations can be erased. IDs above `id` decrease by one.
    pub fn erase_unused(&mut self, id: ValueId) -> Result<(), String> {
        self.edit(|g| {
            let v = g.values.get(id).ok_or_else(|| format!("invalid value %{id}"))?;
            if v.op == Op::Input || g.output == id || !v.users.is_empty() {
                return Err(format!("cannot erase input, output or live value %{id}"));
            }
            g.values.remove(id);
            for v in &mut g.values {
                for arg in &mut v.operands {
                    if *arg > id {
                        *arg -= 1;
                    }
                }
            }
            if g.output > id {
                g.output -= 1;
            }
            Ok(())
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frontend::tensor::parse;

    #[test]
    fn repeated_slots_and_output_alias() {
        let mut g = Graph::default();
        let a = g.add_input(vec![2, 2]).unwrap();
        let b = g.add_input(vec![2, 2]).unwrap();
        let p = g.add_op(Op::MatMul, vec![a, a]).unwrap();
        assert_eq!(g.values[a].use_count(), 2);
        assert_eq!(g.values[a].user_count(), 1);
        g.replace_all_uses(a, b).unwrap();
        assert_eq!(g.output, b);
        assert_eq!(g.values[p].operands, [b, b]);
        assert_eq!(g.values[b].users, [p, p]);
        assert!(g.values[a].users.is_empty());
        g.set_output(p).unwrap();
        g.verify().unwrap();
    }

    #[test]
    fn erase_remaps_edges_and_early_output() {
        let mut g = parse("tensor x[2]; tensor a[2]=relu(x); tensor b[2]=relu(x);
            tensor c[2]=relu(b); tensor y[2]=b;").unwrap();
        g.erase_unused(1).unwrap();
        assert_eq!(g.output, 1);
        assert_eq!(g.values[2].operands, [1]);
        assert_eq!(g.values[1].users, [2]);
        g.verify().unwrap();
    }

    #[test]
    fn invalid_edits_are_atomic() {
        let mut g = parse("tensor x[2]; tensor b[3]; tensor a[2]=relu(x); tensor y[2]=relu(a);").unwrap();
        let original = g.clone();
        assert!(g.replace_all_uses(0, 2).is_err());
        assert!(g.replace_all_uses(0, 1).is_err());
        assert!(g.replace_all_uses(0, 99).is_err());
        assert!(g.erase_unused(1).is_err());
        assert!(g.erase_unused(2).is_err());
        assert!(g.erase_unused(3).is_err());
        assert!(g.add_op(Op::Relu, vec![99]).is_err());
        assert!(g.add_op(Op::MatMul, vec![0]).is_err());
        assert!(g.set_output(99).is_err());
        assert_eq!(g, original);
    }

    #[test]
    fn reject_corrupt_ir_without_panicking_or_repairing_it() {
        assert!(Graph::default().verify().is_err());
        let graph = parse("tensor x[2][2]; tensor p[2][2]=x@x; tensor y[2][2]=relu(p);").unwrap();
        let corruptions: &[fn(&mut Graph)] = &[
            |g| g.output = usize::MAX,
            |g| g.values[0].shape.clear(),
            |g| g.values[0].shape = vec![usize::MAX],
            |g| g.values[0].shape[0] = 0,
            |g| g.values[1].operands[0] = 2,
            |g| g.values[1].operands[0] = usize::MAX,
            |g| g.values[1].shape[0] = 1,
            |g| g.values[1].operands.clear(),
            |g| g.values[0].users.truncate(1),
            |g| g.values[1].users.push(99),
            |g| g.values[2].op = Op::Input,
        ];
        for corrupt in corruptions {
            let mut g = graph.clone();
            corrupt(&mut g);
            let original = g.clone();
            assert!(g.verify().is_err());
            assert!(g.set_output(0).is_err());
            assert_eq!(g, original);
        }
    }

    #[test]
    fn result_can_overflow_even_when_inputs_fit() {
        let mut g = Graph::default();
        let a = g.add_input(vec![65536, 1]).unwrap();
        let b = g.add_input(vec![1, 65536]).unwrap();
        let err = g.add_op(Op::MatMul, vec![a, b]).unwrap_err();
        assert!(err.contains("oversized"));
        assert_eq!(g.values.len(), 2);
    }
}
