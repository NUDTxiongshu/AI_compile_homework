//! Validate even manually assembled graphs before analysis or scalar lowering.
use super::{check_size, DType, Graph, Op, Value, ValueId};

impl Value {
    /// Counts operand slots, excluding the separate output root.
    pub fn use_count(&self) -> usize {
        self.users.len()
    }

    pub fn user_count(&self) -> usize {
        self.users.iter().collect::<std::collections::HashSet<_>>().len()
    }
}

impl Graph {
    pub(super) fn infer_shape(&self, op: Op, args: &[ValueId]) -> Result<Vec<usize>, String> {
        let get = |id: usize| self.values.get(id).map(|v| v.shape.as_slice())
            .ok_or_else(|| format!("{op:?}: invalid operand %{id}"));
        let shape = match (op, args) {
            (Op::Relu, &[a]) => get(a)?.to_vec(),
            (Op::MatMul, &[a, b]) => match (get(a)?, get(b)?) {
                ([m, k], [l, n]) if k == l => vec![*m, *n],
                (a, b) => return Err(format!("MatMul expected [M,K] @ [K,N], got {a:?} and {b:?}")),
            },
            (Op::BiasAdd, &[a, b]) | (Op::FusedBiasRelu, &[a, b]) => match (get(a)?, get(b)?) {
                ([m, n], [len]) if n == len => vec![*m, *n],
                (a, b) => return Err(format!("{op:?} expected [M,N] + [N], got {a:?} and {b:?}")),
            },
            (Op::FusedMatMul { has_bias: false, has_relu: true }, &[a, b]) => match (get(a)?, get(b)?) {
                ([m, k], [l, n]) if k == l => vec![*m, *n],
                (a, b) => return Err(format!("{op:?} expected [M,K] @ [K,N], got {a:?} and {b:?}")),
            },
            (Op::FusedMatMul { has_bias: true, .. }, &[a, b, bias]) => match (get(a)?, get(b)?, get(bias)?) {
                ([m, k], [l, n], [len]) if k == l && n == len => vec![*m, *n],
                (a, b, bias) => return Err(format!(
                    "{op:?} expected [M,K] @ [K,N] + [N], got {a:?}, {b:?} and {bias:?}"
                )),
            },
            _ => return Err(format!("{op:?}: invalid operands {args:?}")),
        };
        check_size(&shape).map_err(|e| format!("{op:?}: {e}"))?;
        Ok(shape)
    }

    pub(super) fn expected_users(&self) -> Result<Vec<Vec<ValueId>>, String> {
        let mut users = vec![Vec::new(); self.values.len()];
        for (id, value) in self.values.iter().enumerate() {
            for &arg in &value.operands {
                // Strictly descending IDs on every dependency path rule out all cycles.
                if arg >= id {
                    return Err(format!("%{id}: operand %{arg} out of range, non-topological or cyclic"));
                }
                users[arg].push(id);
            }
        }
        Ok(users)
    }

    pub fn verify(&self) -> Result<(), String> {
        if self.output >= self.values.len() {
            return Err(format!("invalid output %{}", self.output));
        }
        let users = self.expected_users()?;
        for (id, v) in self.values.iter().enumerate() {
            if v.dtype != DType::F32 {
                return Err(format!("%{id}: expected FP32"));
            }
            check_size(&v.shape).map_err(|e| format!("%{id}: {e}"))?;
            if v.op == Op::Input {
                if !v.operands.is_empty() {
                    return Err(format!("%{id}: Input cannot have operands"));
                }
            } else {
                let expected = self.infer_shape(v.op, &v.operands)
                    .map_err(|e| format!("%{id}: {e}"))?;
                if expected != v.shape {
                    return Err(format!("%{id}: expected {expected:?}, got {:?}", v.shape));
                }
            }
            // Canonical order is graph order, including repeated operand slots.
            if users[id] != v.users {
                return Err(format!("%{id}: expected users {:?}, got {:?}", users[id], v.users));
            }
        }
        Ok(())
    }
}
