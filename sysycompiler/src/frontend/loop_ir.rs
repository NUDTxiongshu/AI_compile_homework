//! Lightweight Loop IR for Stage B tensor optimization and Stage C NEON handoff.
//!
//! Design goals:
//! - Explicitly separate spatial axes (`i`, `j`) from reduction axes (`k`).
//! - Record buffer declarations, roles (Input/Temp/Output), and total/temporary bytes.
//! - Represent both default schedule (`T0` / `F`) and macro-tiled `1x4` contiguous-`j`
//!   microkernel schedule (`L` / `FL`) with tail handling for non-divisible `M`, `N`, `K`.
//! - Carry explicit Stage C vectorization metadata (`VecHint`): contiguous `j` axis,
//!   4-lane main loop bounds `[0, main_end)`, scalar tail length `N % 4`, stride-1 access,
//!   disjoint output buffer proof, and per-operand lane access patterns.
use super::tensor::{Graph, Op, ValueId};
use std::fmt;

pub type BufferId = ValueId;

pub const DEFAULT_TI: usize = 32;
pub const DEFAULT_TJ: usize = 32;
pub const DEFAULT_TK: usize = 64;
pub const VEC_LANES: usize = 4;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BufferRole {
    Input,
    Temp,
    Output,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BufferDecl {
    pub id: BufferId,
    pub name: String,
    pub shape: Vec<usize>,
    pub elements: usize,
    pub bytes: usize,
    pub role: BufferRole,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AxisKind {
    Spatial,
    Reduction,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoopAxis {
    pub var: String,
    pub kind: AxisKind,
    pub lower: String,
    pub upper: String,
    pub step: usize,
    pub note: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TileConfig {
    pub ti: usize,
    pub tj: usize,
    pub tk: usize,
}

impl Default for TileConfig {
    fn default() -> Self {
        Self { ti: DEFAULT_TI, tj: DEFAULT_TJ, tk: DEFAULT_TK }
    }
}

impl TileConfig {
    pub fn validate(&self) -> Result<(), String> {
        if self.ti == 0 || self.tj == 0 || self.tk == 0 {
            return Err(format!("tile sizes must be positive, got {:?}", self));
        }
        if self.tj < VEC_LANES || self.tj % VEC_LANES != 0 {
            return Err(format!(
                "tile tj must be a positive multiple of {VEC_LANES} for 1x4 microkernel, got {}",
                self.tj
            ));
        }
        Ok(())
    }

    pub fn parse(spec: &str) -> Result<Self, String> {
        let parts: Vec<&str> = spec.split(',').collect();
        if parts.len() != 3 {
            return Err(format!("expected -tensor-tile Ti,Tj,Tk, got `{spec}`"));
        }
        let ti = parts[0].trim().parse::<usize>().map_err(|_| format!("invalid Ti in `{spec}`"))?;
        let tj = parts[1].trim().parse::<usize>().map_err(|_| format!("invalid Tj in `{spec}`"))?;
        let tk = parts[2].trim().parse::<usize>().map_err(|_| format!("invalid Tk in `{spec}`"))?;
        let cfg = Self { ti, tj, tk };
        cfg.validate()?;
        Ok(cfg)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScheduleKind {
    /// T0 / F: naive i-j-k (or i-j), no tiling/reordering.
    Default,
    /// L / FL: macro-tiled (Ti, Tj, Tk) + 1x4 contiguous-j microkernel + scalar tail.
    Tiled1x4(TileConfig),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Epilogue {
    None,
    Bias { bias_buf: BufferId },
    Relu,
    BiasRelu { bias_buf: BufferId },
}

impl Epilogue {
    pub fn bias_buf(&self) -> Option<BufferId> {
        match *self {
            Self::Bias { bias_buf } | Self::BiasRelu { bias_buf } => Some(bias_buf),
            Self::None | Self::Relu => None,
        }
    }

    pub fn has_relu(&self) -> bool {
        matches!(self, Self::Relu | Self::BiasRelu { .. })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LanePattern {
    Broadcast,
    Contiguous,
}

/// Vectorization contract handed from Stage B to Stage C (NEON 4xFP32).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VecHint {
    pub eligible: bool,
    pub axis: &'static str,
    pub lanes: usize,
    pub stride: usize,
    pub total_cols: usize,
    pub main_end: usize,
    pub tail_len: usize,
    pub disjoint_output: bool,
    pub lhs_pattern: LanePattern,
    pub rhs_pattern: Option<LanePattern>,
    pub bias_pattern: Option<LanePattern>,
    pub out_pattern: LanePattern,
    /// Independent four-lane accumulators sharing a single X broadcast.
    pub groups: usize,
    pub allow_fma_contraction: bool,
    pub fallback_reason: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MatMulKernel {
    pub dst: BufferId,
    pub lhs: BufferId,
    pub rhs: BufferId,
    pub m: usize,
    pub k: usize,
    pub n: usize,
    pub epilogue: Epilogue,
    pub schedule: ScheduleKind,
    pub loops: Vec<LoopAxis>,
    pub vec_hint: VecHint,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ElemwiseKernel {
    pub dst: BufferId,
    pub src: BufferId,
    pub rows: usize,
    pub cols: usize,
    pub epilogue: Epilogue,
    pub schedule: ScheduleKind,
    pub loops: Vec<LoopAxis>,
    pub vec_hint: VecHint,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LoopStmt {
    ReadInput { buf: BufferId },
    MatMul(MatMulKernel),
    Elemwise(ElemwiseKernel),
    WriteOutput { buf: BufferId },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoopProgram {
    pub buffers: Vec<BufferDecl>,
    pub stmts: Vec<LoopStmt>,
    pub schedule: ScheduleKind,
    pub output: BufferId,
    pub temp_bytes: usize,
    pub total_buffer_bytes: usize,
}

fn build_matmul_loops(m: usize, k: usize, n: usize, schedule: ScheduleKind) -> Vec<LoopAxis> {
    match schedule {
        ScheduleKind::Default => vec![
            LoopAxis {
                var: "i".into(),
                kind: AxisKind::Spatial,
                lower: "0".into(),
                upper: m.to_string(),
                step: 1,
                note: "output row".into(),
            },
            LoopAxis {
                var: "j".into(),
                kind: AxisKind::Spatial,
                lower: "0".into(),
                upper: n.to_string(),
                step: 1,
                note: "output col (stride=1 in Y, stride=N in W)".into(),
            },
            LoopAxis {
                var: "k".into(),
                kind: AxisKind::Reduction,
                lower: "0".into(),
                upper: k.to_string(),
                step: 1,
                note: "inner reduction".into(),
            },
        ],
        ScheduleKind::Tiled1x4(tile) => {
            let mut loops = Vec::new();
            let n_vec = (n / VEC_LANES) * VEC_LANES;
            if m > tile.ti {
                loops.push(LoopAxis {
                    var: "i0".into(),
                    kind: AxisKind::Spatial,
                    lower: "0".into(),
                    upper: m.to_string(),
                    step: tile.ti,
                    note: format!("row tile (tail={})", m % tile.ti),
                });
            }
            if n > tile.tj {
                loops.push(LoopAxis {
                    var: "j0".into(),
                    kind: AxisKind::Spatial,
                    lower: "0".into(),
                    upper: n.to_string(),
                    step: tile.tj,
                    note: format!("col tile (tail={})", n % tile.tj),
                });
            }
            if k > tile.tk {
                loops.push(LoopAxis {
                    var: "k0".into(),
                    kind: AxisKind::Reduction,
                    lower: "0".into(),
                    upper: k.to_string(),
                    step: tile.tk,
                    note: format!("reduction tile (tail={}; epilogue only at k_end=={k})", k % tile.tk),
                });
            }
            loops.push(LoopAxis {
                var: "i".into(),
                kind: AxisKind::Spatial,
                lower: if m > tile.ti { "i0".into() } else { "0".into() },
                upper: if m > tile.ti { format!("min(i0+{}, {m})", tile.ti) } else { m.to_string() },
                step: 1,
                note: "row within tile".into(),
            });
            loops.push(LoopAxis {
                var: "j_vec".into(),
                kind: AxisKind::Spatial,
                lower: if n > tile.tj { "j0".into() } else { "0".into() },
                upper: if n > tile.tj { format!("min(j_end, {n_vec})") } else { n_vec.to_string() },
                step: VEC_LANES,
                note: "1x4 contiguous-j main loop (Stage C 4xFP32 NEON candidate)".into(),
            });
            loops.push(LoopAxis {
                var: "k".into(),
                kind: AxisKind::Reduction,
                lower: if k > tile.tk { "k0".into() } else { "0".into() },
                upper: if k > tile.tk { format!("min(k0+{}, {k})", tile.tk) } else { k.to_string() },
                step: 1,
                note: "inner reduction (X[i,k] broadcast x W[k,j..j+4] contiguous)".into(),
            });
            if n % VEC_LANES != 0 {
                loops.push(LoopAxis {
                    var: "j_tail".into(),
                    kind: AxisKind::Spatial,
                    lower: if n > tile.tj { "j_vec_end".into() } else { n_vec.to_string() },
                    upper: if n > tile.tj { "j_end".into() } else { n.to_string() },
                    step: 1,
                    note: format!("scalar tail ({} cols)", n % VEC_LANES),
                });
            }
            loops
        }
    }
}

fn build_elemwise_loops(rows: usize, cols: usize, schedule: ScheduleKind) -> Vec<LoopAxis> {
    let mut loops = vec![LoopAxis {
        var: "i".into(),
        kind: AxisKind::Spatial,
        lower: "0".into(),
        upper: rows.to_string(),
        step: 1,
        note: "row".into(),
    }];
    match schedule {
        ScheduleKind::Default => {
            loops.push(LoopAxis {
                var: "j".into(),
                kind: AxisKind::Spatial,
                lower: "0".into(),
                upper: cols.to_string(),
                step: 1,
                note: "contiguous col".into(),
            });
        }
        ScheduleKind::Tiled1x4(_) => {
            let n_vec = (cols / VEC_LANES) * VEC_LANES;
            loops.push(LoopAxis {
                var: "j_vec".into(),
                kind: AxisKind::Spatial,
                lower: "0".into(),
                upper: n_vec.to_string(),
                step: VEC_LANES,
                note: "4-wide contiguous-j main loop".into(),
            });
            if cols % VEC_LANES != 0 {
                loops.push(LoopAxis {
                    var: "j_tail".into(),
                    kind: AxisKind::Spatial,
                    lower: n_vec.to_string(),
                    upper: cols.to_string(),
                    step: 1,
                    note: format!("scalar tail ({} cols)", cols % VEC_LANES),
                });
            }
        }
    }
    loops
}

fn build_matmul_vec_hint(
    dst: BufferId,
    lhs: BufferId,
    rhs: BufferId,
    n: usize,
    epilogue: Epilogue,
    schedule: ScheduleKind,
) -> VecHint {
    let main_end = (n / VEC_LANES) * VEC_LANES;
    let tail_len = n % VEC_LANES;
    let bias_disjoint = epilogue.bias_buf().map_or(true, |b| b != dst);
    let disjoint_output = dst != lhs && dst != rhs && bias_disjoint;
    let (eligible, fallback_reason) = match schedule {
        ScheduleKind::Default => (
            false,
            Some("default i-j-k schedule (enable -tensor-opt=l|fl for contiguous-j 1x4 loop)".into()),
        ),
        ScheduleKind::Tiled1x4(_) => {
            if !disjoint_output {
                (false, Some("output aliases an input buffer".into()))
            } else if n < VEC_LANES {
                (false, Some(format!("N={n} < {VEC_LANES} (scalar tail only)")))
            } else {
                (true, None)
            }
        }
    };
    VecHint {
        eligible,
        axis: "j",
        lanes: VEC_LANES,
        stride: 1,
        total_cols: n,
        main_end,
        tail_len,
        disjoint_output,
        lhs_pattern: LanePattern::Broadcast,
        rhs_pattern: Some(LanePattern::Contiguous),
        bias_pattern: epilogue.bias_buf().map(|_| LanePattern::Contiguous),
        out_pattern: LanePattern::Contiguous,
        groups: 1,
        allow_fma_contraction: false,
        fallback_reason,
    }
}

fn build_elemwise_vec_hint(
    dst: BufferId,
    src: BufferId,
    cols: usize,
    epilogue: Epilogue,
    schedule: ScheduleKind,
) -> VecHint {
    let main_end = (cols / VEC_LANES) * VEC_LANES;
    let tail_len = cols % VEC_LANES;
    let bias_disjoint = epilogue.bias_buf().map_or(true, |b| b != dst);
    let disjoint_output = dst != src && bias_disjoint;
    let (eligible, fallback_reason) = match schedule {
        ScheduleKind::Default => (false, Some("default scalar schedule".into())),
        ScheduleKind::Tiled1x4(_) => {
            if !disjoint_output {
                (false, Some("output aliases an input buffer".into()))
            } else if cols < VEC_LANES {
                (false, Some(format!("cols={cols} < {VEC_LANES} (scalar tail only)")))
            } else {
                (true, None)
            }
        }
    };
    VecHint {
        eligible,
        axis: "j",
        lanes: VEC_LANES,
        stride: 1,
        total_cols: cols,
        main_end,
        tail_len,
        disjoint_output,
        lhs_pattern: LanePattern::Contiguous,
        rhs_pattern: None,
        bias_pattern: epilogue.bias_buf().map(|_| LanePattern::Contiguous),
        out_pattern: LanePattern::Contiguous,
        groups: 1,
        allow_fma_contraction: false,
        fallback_reason,
    }
}

impl LoopProgram {
    pub fn from_graph(graph: &Graph, schedule: ScheduleKind) -> Result<Self, String> {
        graph.verify()?;
        if let ScheduleKind::Tiled1x4(tile) = schedule {
            tile.validate()?;
        }

        let mut buffers = Vec::with_capacity(graph.values.len());
        let mut stmts = Vec::with_capacity(graph.values.len() + 1);
        let mut temp_bytes = 0usize;
        let mut total_buffer_bytes = 0usize;

        for (id, v) in graph.values.iter().enumerate() {
            let elements: usize = v.shape.iter().product();
            let bytes = elements * 4;
            let role = if v.op == Op::Input {
                BufferRole::Input
            } else if id == graph.output {
                BufferRole::Output
            } else {
                BufferRole::Temp
            };
            total_buffer_bytes += bytes;
            if role == BufferRole::Temp {
                temp_bytes += bytes;
            }
            buffers.push(BufferDecl {
                id,
                name: format!("tensor_{id}"),
                shape: v.shape.clone(),
                elements,
                bytes,
                role,
            });

            match v.op {
                Op::Input => {
                    stmts.push(LoopStmt::ReadInput { buf: id });
                }
                Op::MatMul => {
                    let lhs = v.operands[0];
                    let rhs = v.operands[1];
                    let m = graph.values[lhs].shape[0];
                    let k = graph.values[lhs].shape[1];
                    let n = graph.values[rhs].shape[1];
                    let epilogue = Epilogue::None;
                    stmts.push(LoopStmt::MatMul(MatMulKernel {
                        dst: id,
                        lhs,
                        rhs,
                        m,
                        k,
                        n,
                        epilogue,
                        schedule,
                        loops: build_matmul_loops(m, k, n, schedule),
                        vec_hint: build_matmul_vec_hint(id, lhs, rhs, n, epilogue, schedule),
                    }));
                }
                Op::FusedMatMul { has_bias, has_relu } => {
                    let lhs = v.operands[0];
                    let rhs = v.operands[1];
                    let m = graph.values[lhs].shape[0];
                    let k = graph.values[lhs].shape[1];
                    let n = graph.values[rhs].shape[1];
                    let epilogue = match (has_bias, has_relu) {
                        (true, true) => Epilogue::BiasRelu { bias_buf: v.operands[2] },
                        (true, false) => Epilogue::Bias { bias_buf: v.operands[2] },
                        (false, true) => Epilogue::Relu,
                        (false, false) => Epilogue::None,
                    };
                    stmts.push(LoopStmt::MatMul(MatMulKernel {
                        dst: id,
                        lhs,
                        rhs,
                        m,
                        k,
                        n,
                        epilogue,
                        schedule,
                        loops: build_matmul_loops(m, k, n, schedule),
                        vec_hint: build_matmul_vec_hint(id, lhs, rhs, n, epilogue, schedule),
                    }));
                }
                Op::BiasAdd | Op::Relu | Op::FusedBiasRelu => {
                    let src = v.operands[0];
                    let cols = *v.shape.last().unwrap();
                    let rows = if v.shape.len() == 1 { 1 } else { v.shape[0] };
                    let epilogue = match v.op {
                        Op::BiasAdd => Epilogue::Bias { bias_buf: v.operands[1] },
                        Op::Relu => Epilogue::Relu,
                        Op::FusedBiasRelu => Epilogue::BiasRelu { bias_buf: v.operands[1] },
                        _ => unreachable!(),
                    };
                    stmts.push(LoopStmt::Elemwise(ElemwiseKernel {
                        dst: id,
                        src,
                        rows,
                        cols,
                        epilogue,
                        schedule,
                        loops: build_elemwise_loops(rows, cols, schedule),
                        vec_hint: build_elemwise_vec_hint(id, src, cols, epilogue, schedule),
                    }));
                }
            }
        }

        stmts.push(LoopStmt::WriteOutput { buf: graph.output });

        let prog = Self {
            buffers,
            stmts,
            schedule,
            output: graph.output,
            temp_bytes,
            total_buffer_bytes,
        };
        prog.verify()?;
        Ok(prog)
    }

    pub fn verify(&self) -> Result<(), String> {
        if self.output >= self.buffers.len() {
            return Err(format!("invalid output buffer {}", self.output));
        }
        for stmt in &self.stmts {
            match stmt {
                LoopStmt::ReadInput { buf } | LoopStmt::WriteOutput { buf } => {
                    if *buf >= self.buffers.len() {
                        return Err(format!("invalid buffer reference {buf}"));
                    }
                }
                LoopStmt::MatMul(mm) => {
                    if mm.dst >= self.buffers.len()
                        || mm.lhs >= self.buffers.len()
                        || mm.rhs >= self.buffers.len()
                    {
                        return Err(format!("invalid buffer in MatMul dst={}", mm.dst));
                    }
                    if let Some(b) = mm.epilogue.bias_buf() {
                        if b >= self.buffers.len() || self.buffers[b].shape != [mm.n] {
                            return Err(format!("invalid bias buffer {b} for N={}", mm.n));
                        }
                    }
                    if mm.vec_hint.main_end + mm.vec_hint.tail_len != mm.n {
                        return Err("vec_hint main_end + tail_len != N".into());
                    }
                }
                LoopStmt::Elemwise(ew) => {
                    if ew.dst >= self.buffers.len() || ew.src >= self.buffers.len() {
                        return Err(format!("invalid buffer in Elemwise dst={}", ew.dst));
                    }
                    if let Some(b) = ew.epilogue.bias_buf() {
                        if b >= self.buffers.len() || self.buffers[b].shape != [ew.cols] {
                            return Err(format!("invalid bias buffer {b} for cols={}", ew.cols));
                        }
                    }
                    if ew.vec_hint.main_end + ew.vec_hint.tail_len != ew.cols {
                        return Err("vec_hint main_end + tail_len != cols".into());
                    }
                }
            }
        }
        Ok(())
    }
}

fn fmt_epilogue(ep: Epilogue, buffers: &[BufferDecl]) -> String {
    match ep {
        Epilogue::None => "none".into(),
        Epilogue::Bias { bias_buf } => format!("bias({})", buffers[bias_buf].name),
        Epilogue::Relu => "relu".into(),
        Epilogue::BiasRelu { bias_buf } => format!("bias({})+relu", buffers[bias_buf].name),
    }
}

fn fmt_vec_hint(h: &VecHint) -> String {
    let mut s = format!(
        "eligible={} axis={} lanes={} stride={} main=[0..{}) tail={} disjoint_out={} lhs={:?}",
        h.eligible, h.axis, h.lanes, h.stride, h.main_end, h.tail_len, h.disjoint_output, h.lhs_pattern
    );
    if let Some(r) = h.rhs_pattern {
        s.push_str(&format!(" rhs={r:?}"));
    }
    if let Some(b) = h.bias_pattern {
        s.push_str(&format!(" bias={b:?}"));
    }
    s.push_str(&format!(" out={:?} fma_contract={}", h.out_pattern, h.allow_fma_contraction));
    if h.groups > 1 {
        s.push_str(&format!(" groups={}", h.groups));
    }
    if let Some(ref reason) = h.fallback_reason {
        s.push_str(&format!(" fallback=\"{reason}\""));
    }
    s
}

impl fmt::Display for LoopProgram {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "LoopProgram schedule={:?} output={} temp_bytes={} total_buffer_bytes={}",
            self.schedule, self.buffers[self.output].name, self.temp_bytes, self.total_buffer_bytes)?;
        writeln!(f, "buffers:")?;
        for b in &self.buffers {
            writeln!(
                f,
                "  {} {:?} shape={:?} elements={} bytes={}",
                b.name, b.role, b.shape, b.elements, b.bytes
            )?;
        }
        writeln!(f, "kernels:")?;
        for (idx, stmt) in self.stmts.iter().enumerate() {
            match stmt {
                LoopStmt::ReadInput { buf } => {
                    writeln!(f, "  [{idx}] read_input {}", self.buffers[*buf].name)?;
                }
                LoopStmt::WriteOutput { buf } => {
                    writeln!(f, "  [{idx}] write_output {}", self.buffers[*buf].name)?;
                }
                LoopStmt::MatMul(mm) => {
                    writeln!(
                        f,
                        "  [{idx}] matmul {} = {} @ {} shape=[{}, {}, {}] epilogue={} (post-reduction K=={})",
                        self.buffers[mm.dst].name,
                        self.buffers[mm.lhs].name,
                        self.buffers[mm.rhs].name,
                        mm.m,
                        mm.k,
                        mm.n,
                        fmt_epilogue(mm.epilogue, &self.buffers),
                        mm.k,
                    )?;
                    for l in &mm.loops {
                        writeln!(
                            f,
                            "      for {} in [{}..{}) step={} [{:?}] // {}",
                            l.var, l.lower, l.upper, l.step, l.kind, l.note
                        )?;
                    }
                    writeln!(f, "      vec_hint: {}", fmt_vec_hint(&mm.vec_hint))?;
                }
                LoopStmt::Elemwise(ew) => {
                    writeln!(
                        f,
                        "  [{idx}] elemwise {} = {}( {} ) shape=[{}, {}]",
                        self.buffers[ew.dst].name,
                        fmt_epilogue(ew.epilogue, &self.buffers),
                        self.buffers[ew.src].name,
                        ew.rows,
                        ew.cols,
                    )?;
                    for l in &ew.loops {
                        writeln!(
                            f,
                            "      for {} in [{}..{}) step={} [{:?}] // {}",
                            l.var, l.lower, l.upper, l.step, l.kind, l.note
                        )?;
                    }
                    writeln!(f, "      vec_hint: {}", fmt_vec_hint(&ew.vec_hint))?;
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frontend::tensor::{fusion, parse, pass};

    #[test]
    fn loop_ir_reflects_temp_elimination_and_stage_c_hints() {
        let mut g = parse(
            "tensor X[3][5]; tensor W[5][7]; tensor b[7]; tensor Y[3][7] = relu(X @ W + b);",
        )
        .unwrap();
        let t0 = LoopProgram::from_graph(&g, ScheduleKind::Default).unwrap();
        assert_eq!(t0.temp_bytes, 168);

        pass::run(&mut g, &[fusion::dce_pass, fusion::fuse_pass]).unwrap();
        let fl = LoopProgram::from_graph(&g, ScheduleKind::Tiled1x4(TileConfig::default())).unwrap();
        assert_eq!(fl.temp_bytes, 0);
        let mm = fl
            .stmts
            .iter()
            .find_map(|s| match s {
                LoopStmt::MatMul(k) => Some(k),
                _ => None,
            })
            .unwrap();
        assert_eq!(mm.epilogue, Epilogue::BiasRelu { bias_buf: 2 });
        assert!(mm.vec_hint.eligible);
        assert_eq!(mm.vec_hint.main_end, 4);
        assert_eq!(mm.vec_hint.tail_len, 3);
        assert!(mm.vec_hint.disjoint_output);
        assert_eq!(mm.vec_hint.lhs_pattern, LanePattern::Broadcast);
        assert_eq!(mm.vec_hint.rhs_pattern, Some(LanePattern::Contiguous));
        assert_eq!(mm.vec_hint.bias_pattern, Some(LanePattern::Contiguous));
    }

    #[test]
    fn small_n_forces_scalar_fallback_in_vec_hint() {
        let g = parse("tensor X[3][5]; tensor W[5][3]; tensor Y[3][3] = X @ W;").unwrap();
        let l = LoopProgram::from_graph(&g, ScheduleKind::Tiled1x4(TileConfig::default())).unwrap();
        let mm = l
            .stmts
            .iter()
            .find_map(|s| match s {
                LoopStmt::MatMul(k) => Some(k),
                _ => None,
            })
            .unwrap();
        assert!(!mm.vec_hint.eligible);
        assert_eq!(mm.vec_hint.main_end, 0);
        assert_eq!(mm.vec_hint.tail_len, 3);
        assert!(mm.vec_hint.fallback_reason.as_deref().unwrap().contains("N=3 < 4"));
    }

    #[test]
    fn odd_33x37x35_creates_row_col_k_tile_loops() {
        let g = parse("tensor X[33][37]; tensor W[37][35]; tensor Y[33][35] = X @ W;").unwrap();
        let tile = TileConfig { ti: 32, tj: 32, tk: 32 };
        let l = LoopProgram::from_graph(&g, ScheduleKind::Tiled1x4(tile)).unwrap();
        let text = l.to_string();
        assert!(text.contains("for i0 in [0..33) step=32 [Spatial]"));
        assert!(text.contains("for j0 in [0..35) step=32 [Spatial]"));
        assert!(text.contains("for k0 in [0..37) step=32 [Reduction]"));
        assert!(text.contains("main=[0..32) tail=3"));
    }
}
