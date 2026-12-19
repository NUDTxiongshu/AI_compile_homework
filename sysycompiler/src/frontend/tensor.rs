//! Static row-major FP32 graphs. Uninitialized declarations are inputs in
//! declaration order. The last binding is the result; names may alias values.
use std::{collections::HashMap, fmt};
use lalrpop_util::lalrpop_mod;

lalrpop_mod!(grammar, "/frontend/grammar.rs");

mod verify;
mod rewrite;
pub mod analysis;
pub mod fusion;
pub mod pass;

struct Decl {
    pos: usize,
    name: String,
    dims: Vec<String>,
    init: Option<Expr>,
}

enum Expr {
    Name(usize, String),
    Apply(usize, Op, Vec<Expr>),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Op {
    Input,
    MatMul,
    BiasAdd,
    Relu,
    /// Fused MatMul with optional row-broadcast BiasAdd and/or post-reduction ReLU.
    /// Operands: [X, W] if !has_bias, or [X, W, bias] if has_bias.
    FusedMatMul { has_bias: bool, has_relu: bool },
    /// Fused BiasAdd followed by ReLU. Operands: [X, bias].
    FusedBiasRelu,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DType { F32 }

pub type ValueId = usize;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Value {
    pub op: Op,
    pub dtype: DType,
    pub shape: Vec<usize>,
    pub operands: Vec<ValueId>,
    pub users: Vec<ValueId>,
}

#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct Graph {
    // A value ID is its index in this topologically ordered vector.
    pub values: Vec<Value>,
    pub output: ValueId,
}

fn check_size(shape: &[usize]) -> Result<(), String> {
    if !(1..=2).contains(&shape.len()) {
        return Err(format!("expected rank 1 or 2, got {shape:?}"));
    }
    // The scalar path indexes buffers with signed 32-bit offsets.
    let mut bytes = 4usize;
    for &dim in shape {
        if dim == 0 || dim > i32::MAX as usize / bytes {
            return Err(format!("invalid or oversized FP32 shape {shape:?}"));
        }
        bytes *= dim;
    }
    Ok(())
}

impl Graph {
    fn push(&mut self, op: Op, shape: Vec<usize>, operands: Vec<ValueId>) -> ValueId {
        let id = self.values.len();
        for &arg in &operands {
            self.values[arg].users.push(id);
        }
        self.values.push(Value { op, dtype: DType::F32, shape, operands, users: vec![] });
        id
    }

    fn build(&mut self, expr: Expr, names: &HashMap<String, ValueId>) -> Result<ValueId, String> {
        let (pos, op, args) = match expr {
            Expr::Name(pos, name) => return names.get(&name).copied()
                .ok_or_else(|| format!("byte {pos}: undefined tensor {name}")),
            Expr::Apply(pos, op, args) => (pos, op, args),
        };
        let ids = args.into_iter().map(|arg| self.build(arg, names))
            .collect::<Result<Vec<_>, _>>()?;
        let shape = self.infer_shape(op, &ids).map_err(|e| format!("byte {pos}: {e}"))?;
        Ok(self.push(op, shape, ids))
    }
}

pub fn parse(src: &str) -> Result<Graph, String> {
    let decls = grammar::ProgramParser::new().parse(src).map_err(|e| e.to_string())?;
    let mut names = HashMap::new();
    let mut graph = Graph::default();
    for Decl { pos, name, dims, init } in decls {
        if names.contains_key(&name) {
            return Err(format!("byte {pos}: duplicate tensor {name}"));
        }
        let shape = dims.iter().map(|s| s.parse::<usize>())
            .collect::<Result<Vec<_>, _>>()
            .map_err(|_| format!("byte {pos}: invalid dimensions for {name}"))?;
        if shape.len() > 2 {
            return Err(format!("byte {pos}: {name} must have rank 1 or 2"));
        }
        check_size(&shape).map_err(|e| format!("byte {pos}: {name}: {e}"))?;
        let id = if let Some(expr) = init {
            let id = graph.build(expr, &names)?;
            let actual = &graph.values[id].shape;
            if actual != &shape {
                return Err(format!("byte {pos}: {name} expected {shape:?}, got {actual:?}"));
            }
            id
        } else {
            graph.push(Op::Input, shape, vec![])
        };
        names.insert(name, id);
        graph.output = id;
    }
    graph.verify()?;
    Ok(graph)
}

impl fmt::Display for Graph {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (id, v) in self.values.iter().enumerate() {
            writeln!(f, "%{id} = {:?} {:?} {:?} row-major operands={:?} users={:?}",
                v.op, v.dtype, v.shape, v.operands, v.users)?;
        }
        writeln!(f, "output %{}", self.output)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const INPUTS: &str = "tensor X[3][5]; tensor W[5][7]; tensor b[7];";

    #[test]
    fn precedence_and_output() {
        let graph = parse(&format!("{INPUTS} tensor Y[3][7] = relu(X @ W + b);")).unwrap();
        assert_eq!(graph.values[3].op, Op::MatMul);
        assert_eq!(graph.values[4].operands, [3, 2]);
        assert_eq!(graph.values[graph.output].shape, [3, 7]);
        assert!(graph.to_string().contains("%5 = Relu F32 [3, 7] row-major operands=[4] users=[]"));
    }

    #[test]
    fn shared_product() {
        let graph = parse(&format!("{INPUTS} tensor P[3][7] = X @ W;
            tensor A[3][7] = relu(P); tensor B[3][7] = P + b;")).unwrap();
        assert_eq!(graph.values[3].users, [4, 5]);
    }

    #[test]
    fn diagnostics() {
        for (stmt, reason) in [
            ("tensor Y[3][7] = X @ X;", "MatMul"),
            ("tensor Y[3][5] = X + b;", "BiasAdd"),
            ("tensor Y[3] = X;", "expected"),
            ("tensor X[1];", "duplicate"),
            ("tensor Y[3] = Z;", "undefined"),
            ("tensor Z[0];", "invalid"),
            ("tensor Z[65536][65536];", "oversized"),
        ] {
            let err = parse(&format!("{INPUTS} {stmt}")).unwrap_err();
            assert!(err.contains(reason), "{err}");
        }
    }
}
