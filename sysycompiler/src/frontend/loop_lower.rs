//! Lower `LoopProgram` to the scalar SSA with optional four-lane vector regions.
//!
//! Supports:
//! - `ScheduleKind::Default` (`T0` and `F`): naive `i-j-k` with post-reduction epilogue.
//! - `ScheduleKind::Tiled1x4` (`L` and `FL`): `(Ti, Tj, Tk)` macro-tiling + `1x4` contiguous-`j`
//!   register-accumulated microkernel + scalar tail for remaining `< 4` columns, with
//!   strength-reduced inner indexing (`x_idx += 1`, `w_idx += N`, zero inner multiplies) and
//!   post-reduction epilogue guaranteed to execute ONLY when `k_end == K`.
use super::{
    ir::{
        basicblock::BasicBlock,
        context::{Context, FunctionDecl},
        vector::{self, Region},
        function::Function,
        global::Global,
        instruction::{BinaryOp, FCompCond, ICompCond, Instruction, MemAccessOp},
        typ::Typ,
        value::{ConstantValue, Value},
    },
    irgen::IrGenContext,
    loop_ir::{ElemwiseKernel, Epilogue, LoopProgram, LoopStmt, MatMulKernel, ScheduleKind, TileConfig, VecHint, VEC_LANES},
};
use crate::utils::linked_list::LinkedListContainer;

type BufferRef = (Value, Typ);

struct Builder {
    neon: bool,
    ctx: Context,
    func: Function,
    block: BasicBlock,
    entry: BasicBlock,
    int: Typ,
    float: Typ,
    void: Typ,
    fzero: Value,
}

impl Builder {
    fn emit(&mut self, inst: Instruction) {
        self.block.push_back(&mut self.ctx, inst).unwrap();
    }

    fn result(&mut self, inst: Instruction) -> Value {
        self.emit(inst);
        inst.get_result(&self.ctx).unwrap()
    }

    fn number(&mut self, n: usize) -> Value {
        let c = ConstantValue::int32(&mut self.ctx, n as i32);
        Value::constant(&mut self.ctx, c)
    }

    /// Allocate a scalar slot in the function entry block so Mem2Reg promotes it to a register.
    fn slot(&mut self, typ: Typ) -> Value {
        let inst = Instruction::memaccess(&mut self.ctx, MemAccessOp::Alloca { typ }, typ, vec![]);
        self.entry.push_front(&mut self.ctx, inst).unwrap();
        inst.get_result(&self.ctx).unwrap()
    }

    fn load(&mut self, ptr: Value, typ: Typ) -> Value {
        let inst = Instruction::memaccess(&mut self.ctx, MemAccessOp::Load, typ, vec![ptr]);
        self.result(inst)
    }

    fn store(&mut self, ptr: Value, v: Value, typ: Typ) {
        let inst = Instruction::memaccess(&mut self.ctx, MemAccessOp::Store, typ, vec![v, ptr]);
        self.emit(inst);
    }

    fn binary(&mut self, op: BinaryOp, typ: Typ, a: Value, b: Value) -> Value {
        let inst = Instruction::binary(&mut self.ctx, op, typ, a, b);
        self.result(inst)
    }

    // Outlined vector regions are effectful calls in the scalar CFG. This
    // keeps scalar liveness, scheduling and AAPCS64 argument moves intact.
    fn vector_call(
        &mut self, hint: &VecHint, matmul: bool, ep: Epilogue,
        mut args: Vec<Value>, buffers: &[BufferRef], j: Value,
    ) {
        if let Some(bias) = ep.bias_buf() {
            args.push(self.address(buffers[bias], j));
        }
        let region = Region::new(
            self.ctx.vector_regions.len(), matmul, ep, hint.groups, hint.allow_fma_contraction,
        );
        let name = region.name.clone();
        self.ctx.vector_regions.push(region);
        self.kernel_call(name, args);
    }

    fn kernel_call(&mut self, name: String, args: Vec<Value>) {
        let parameters_typ = args.iter().map(|a| a.kind(&self.ctx)).collect();
        self.ctx.add_funcdecl(FunctionDecl { name: name.clone(), parameters_typ, return_type: self.void });
        let inst = Instruction::call(&mut self.ctx, self.void, name, args);
        self.emit(inst);
    }

    fn reduction_args(
        &mut self, mm: &MatMulKernel, buffers: &[BufferRef], y: Value, x: Value,
        w: Value, k_start: Value, k_end: Value,
    ) -> Vec<Value> {
        vec![
            self.address(buffers[mm.dst], y),
            self.address(buffers[mm.lhs], x),
            self.address(buffers[mm.rhs], w),
            self.binary(BinaryOp::Sub, self.int, k_end, k_start),
            self.number(mm.n),
            k_start,
        ]
    }

    fn enter(&mut self, block: BasicBlock) {
        self.func.push_back(&mut self.ctx, block).unwrap();
        self.block = block;
    }

    fn jump(&mut self, dest: BasicBlock) {
        let inst = Instruction::br(&mut self.ctx, dest);
        self.emit(inst);
    }

    fn address(&mut self, buffer: BufferRef, index: Value) -> Value {
        let (base, typ) = buffer;
        let zero = self.number(0);
        let gep = Instruction::memaccess(
            &mut self.ctx,
            MemAccessOp::GetElementPtr { typ },
            typ,
            vec![base, zero, index],
        );
        self.result(gep)
    }

    fn load_elem(&mut self, buffer: BufferRef, index: Value) -> Value {
        let ptr = self.address(buffer, index);
        self.load(ptr, self.float)
    }

    fn store_elem(&mut self, buffer: BufferRef, index: Value, val: Value) {
        let ptr = self.address(buffer, index);
        self.store(ptr, val, self.float);
    }

    fn offset(&mut self, i: Value, width: usize, j: Value) -> Value {
        let stride = self.number(width);
        let row = self.binary(BinaryOp::Mul, self.int, i, stride);
        self.binary(BinaryOp::Add, self.int, row, j)
    }

    fn for_range(&mut self, start: Value, end: Value, step: usize, body: impl FnOnce(&mut Self, Value)) {
        let var = self.slot(self.int);
        self.store(var, start, self.int);
        let head = BasicBlock::new(&mut self.ctx);
        let work = BasicBlock::new(&mut self.ctx);
        let done = BasicBlock::new(&mut self.ctx);
        self.jump(head);
        self.enter(head);
        let idx = self.load(var, self.int);
        let cmp = Instruction::icmp(&mut self.ctx, ICompCond::Slt, self.int, idx, end);
        let cond = self.result(cmp);
        let br = Instruction::icbr(&mut self.ctx, cond, work, done);
        self.emit(br);
        self.enter(work);
        body(self, idx);
        let st = self.number(step);
        let next = self.binary(BinaryOp::Add, self.int, idx, st);
        self.store(var, next, self.int);
        self.jump(head);
        self.enter(done);
    }

    fn min_val(&mut self, a: Value, b: Value) -> Value {
        let res = self.slot(self.int);
        self.store(res, b, self.int);
        let cmp = Instruction::icmp(&mut self.ctx, ICompCond::Slt, self.int, a, b);
        let cond = self.result(cmp);
        let take_a = BasicBlock::new(&mut self.ctx);
        let done = BasicBlock::new(&mut self.ctx);
        let br = Instruction::icbr(&mut self.ctx, cond, take_a, done);
        self.emit(br);
        self.enter(take_a);
        self.store(res, a, self.int);
        self.jump(done);
        self.enter(done);
        self.load(res, self.int)
    }

    fn if_then(&mut self, cond: Value, then_fn: impl FnOnce(&mut Self)) {
        let then_bb = BasicBlock::new(&mut self.ctx);
        let done_bb = BasicBlock::new(&mut self.ctx);
        let br = Instruction::icbr(&mut self.ctx, cond, then_bb, done_bb);
        self.emit(br);
        self.enter(then_bb);
        then_fn(self);
        self.jump(done_bb);
        self.enter(done_bb);
    }

    fn if_else(
        &mut self,
        cond: Value,
        then_fn: impl FnOnce(&mut Self),
        else_fn: impl FnOnce(&mut Self),
    ) {
        let then_bb = BasicBlock::new(&mut self.ctx);
        let else_bb = BasicBlock::new(&mut self.ctx);
        let done_bb = BasicBlock::new(&mut self.ctx);
        let br = Instruction::icbr(&mut self.ctx, cond, then_bb, else_bb);
        self.emit(br);
        self.enter(then_bb);
        then_fn(self);
        self.jump(done_bb);
        self.enter(else_bb);
        else_fn(self);
        self.jump(done_bb);
        self.enter(done_bb);
    }

    /// Apply post-reduction epilogue (`BiasAdd` and/or `ReLU`) directly to a promoted scalar slot.
    fn apply_epilogue_slot(
        &mut self,
        slot: Value,
        epilogue: Epilogue,
        buffers: &[BufferRef],
        col_idx: Value,
    ) {
        if let Some(bias_id) = epilogue.bias_buf() {
            let bval = self.load_elem(buffers[bias_id], col_idx);
            let cur = self.load(slot, self.float);
            let added = self.binary(BinaryOp::Fadd, self.float, cur, bval);
            self.store(slot, added, self.float);
        }
        if epilogue.has_relu() {
            let cur = self.load(slot, self.float);
            let cmp = Instruction::fcmp(&mut self.ctx, FCompCond::Ult, self.float, cur, self.fzero);
            let cond = self.result(cmp);
            let zero = self.fzero;
            self.if_then(cond, |b| {
                b.store(slot, zero, b.float);
            });
        }
    }

    fn lower_matmul_default(&mut self, mm: &MatMulKernel, buffers: &[BufferRef]) {
        let dst = buffers[mm.dst];
        let lhs = buffers[mm.lhs];
        let rhs = buffers[mm.rhs];
        let zero_i = self.number(0);
        let m_val = self.number(mm.m);
        let n_val = self.number(mm.n);
        let k_val = self.number(mm.k);
        let sum = self.slot(self.float);

        self.for_range(zero_i, m_val, 1, |b, i| {
            b.for_range(zero_i, n_val, 1, |b, j| {
                b.store(sum, b.fzero, b.float);
                b.for_range(zero_i, k_val, 1, |b, k| {
                    let x_idx = b.offset(i, mm.k, k);
                    let w_idx = b.offset(k, mm.n, j);
                    let x = b.load_elem(lhs, x_idx);
                    let w = b.load_elem(rhs, w_idx);
                    let prod = b.binary(BinaryOp::Fmul, b.float, x, w);
                    let acc = b.load(sum, b.float);
                    let next = b.binary(BinaryOp::Fadd, b.float, acc, prod);
                    b.store(sum, next, b.float);
                });
                // Post-reduction epilogue after full K loop completes.
                b.apply_epilogue_slot(sum, mm.epilogue, buffers, j);
                let out_val = b.load(sum, b.float);
                let y_idx = b.offset(i, mm.n, j);
                b.store_elem(dst, y_idx, out_val);
            });
        });
    }

    /// Lower a single `i0..i_end`, `j0..j_end`, `k0..k_end` tile block with:
    /// - 4-column contiguous `j` microkernel (`1x4`, register-promoted `acc0..acc3`)
    /// - scalar tail loop for remaining `< 4` columns
    /// - strength-reduced `x_idx += 1`, `w_idx += N` (zero multiplications inside `k` loop)
    /// - when `!multi_k`, applies epilogue directly in registers before storing `Y`;
    ///   when `multi_k`, epilogue runs once after the entire `k0` loop completes (`emit_tile_epilogue`).
    #[allow(clippy::too_many_arguments)]
    fn emit_matmul_tile_body(
        &mut self,
        mm: &MatMulKernel,
        buffers: &[BufferRef],
        i_start: Value,
        i_end: Value,
        j_start: Value,
        j_vec_end: Value,
        j_end: Value,
        k_start: Value,
        k_end: Value,
        multi_k: bool,
    ) {
        let dst = buffers[mm.dst];
        let lhs = buffers[mm.lhs];
        let rhs = buffers[mm.rhs];
        let one = self.number(1);
        let two = self.number(2);
        let three = self.number(3);
        let n_const = self.number(mm.n);
        let k_const = self.number(mm.k);
        let zero_i = self.number(0);

        // Precompute k_start * N once per K-tile.
        let k0_n = self.binary(BinaryOp::Mul, self.int, k_start, n_const);

        // Allocate scalar slots once outside inner loops so Mem2Reg promotes all of them.
        let acc0 = self.slot(self.float);
        let acc1 = self.slot(self.float);
        let acc2 = self.slot(self.float);
        let acc3 = self.slot(self.float);
        let acc_tail = self.slot(self.float);
        let x_idx_slot = self.slot(self.int);
        let w_idx_slot = self.slot(self.int);

        let is_first_k = if multi_k {
            let cmp = Instruction::icmp(&mut self.ctx, ICompCond::Eq, self.int, k_start, zero_i);
            Some(self.result(cmp))
        } else {
            None
        };
        let inline_epilogue = !multi_k && mm.epilogue != Epilogue::None;

        self.for_range(i_start, i_end, 1, |b, i| {
            let x_row = b.binary(BinaryOp::Mul, b.int, i, k_const);
            let y_row = b.binary(BinaryOp::Mul, b.int, i, n_const);
            let x_tile_start = b.binary(BinaryOp::Add, b.int, x_row, k_start);
            let x_tile_end = b.binary(BinaryOp::Add, b.int, x_row, k_end);

            // 1) 4-column contiguous main loop (optional 4xFP32 NEON region).
            if mm.vec_hint.main_end > 0 {
                let vectorize = b.neon && vector::legal(&mm.vec_hint, mm.n, true, mm.epilogue);
                let groups = if vectorize { mm.vec_hint.groups } else { 1 };
                b.for_range(j_start, j_vec_end, VEC_LANES * groups, |b, j| {
                    let y0 = b.binary(BinaryOp::Add, b.int, y_row, j);
                    if vectorize {
                        let w_start = b.binary(BinaryOp::Add, b.int, k0_n, j);
                        let args = b.reduction_args(mm, buffers, y0, x_tile_start, w_start, k_start, k_end);
                        let ep = if multi_k { Epilogue::None } else { mm.epilogue };
                        b.vector_call(&mm.vec_hint, true, ep, args, buffers, j);
                        return;
                    }
                    let y1 = b.binary(BinaryOp::Add, b.int, y0, one);
                    let y2 = b.binary(BinaryOp::Add, b.int, y0, two);
                    let y3 = b.binary(BinaryOp::Add, b.int, y0, three);

                    if let Some(first_cond) = is_first_k {
                        b.if_else(
                            first_cond,
                            |b| {
                                b.store(acc0, b.fzero, b.float);
                                b.store(acc1, b.fzero, b.float);
                                b.store(acc2, b.fzero, b.float);
                                b.store(acc3, b.fzero, b.float);
                            },
                            |b| {
                                let v0 = b.load_elem(dst, y0);
                                let v1 = b.load_elem(dst, y1);
                                let v2 = b.load_elem(dst, y2);
                                let v3 = b.load_elem(dst, y3);
                                b.store(acc0, v0, b.float);
                                b.store(acc1, v1, b.float);
                                b.store(acc2, v2, b.float);
                                b.store(acc3, v3, b.float);
                            },
                        );
                    } else {
                        b.store(acc0, b.fzero, b.float);
                        b.store(acc1, b.fzero, b.float);
                        b.store(acc2, b.fzero, b.float);
                        b.store(acc3, b.fzero, b.float);
                    }

                    let w_start = b.binary(BinaryOp::Add, b.int, k0_n, j);
                    b.store(x_idx_slot, x_tile_start, b.int);
                    b.store(w_idx_slot, w_start, b.int);

                    // Clean 1x4 inner reduction loop using x_idx directly as loop counter
                    // (zero multiplications inside k-loop; fits in a single compact TCG TB;
                    // direct 1-to-1 replacement point for Stage C 4xFP32 NEON lowering).
                    {
                        let head = BasicBlock::new(&mut b.ctx);
                        let work = BasicBlock::new(&mut b.ctx);
                        let done = BasicBlock::new(&mut b.ctx);
                        b.jump(head);
                        b.enter(head);
                        let xi = b.load(x_idx_slot, b.int);
                        let cmp = Instruction::icmp(&mut b.ctx, ICompCond::Slt, b.int, xi, x_tile_end);
                        let cond = b.result(cmp);
                        let br = Instruction::icbr(&mut b.ctx, cond, work, done);
                        b.emit(br);
                        b.enter(work);

                        let wi0 = b.load(w_idx_slot, b.int);
                        let wi1 = b.binary(BinaryOp::Add, b.int, wi0, one);
                        let wi2 = b.binary(BinaryOp::Add, b.int, wi0, two);
                        let wi3 = b.binary(BinaryOp::Add, b.int, wi0, three);

                        // X[i, k] loaded once and broadcast across 4 contiguous W columns.
                        let xv = b.load_elem(lhs, xi);
                        let w0 = b.load_elem(rhs, wi0);
                        let w1 = b.load_elem(rhs, wi1);
                        let w2 = b.load_elem(rhs, wi2);
                        let w3 = b.load_elem(rhs, wi3);

                        let p0 = b.binary(BinaryOp::Fmul, b.float, xv, w0);
                        let a0 = b.load(acc0, b.float);
                        let s0 = b.binary(BinaryOp::Fadd, b.float, a0, p0);
                        b.store(acc0, s0, b.float);

                        let p1 = b.binary(BinaryOp::Fmul, b.float, xv, w1);
                        let a1 = b.load(acc1, b.float);
                        let s1 = b.binary(BinaryOp::Fadd, b.float, a1, p1);
                        b.store(acc1, s1, b.float);

                        let p2 = b.binary(BinaryOp::Fmul, b.float, xv, w2);
                        let a2 = b.load(acc2, b.float);
                        let s2 = b.binary(BinaryOp::Fadd, b.float, a2, p2);
                        b.store(acc2, s2, b.float);

                        let p3 = b.binary(BinaryOp::Fmul, b.float, xv, w3);
                        let a3 = b.load(acc3, b.float);
                        let s3 = b.binary(BinaryOp::Fadd, b.float, a3, p3);
                        b.store(acc3, s3, b.float);

                        let xi_next = b.binary(BinaryOp::Add, b.int, xi, one);
                        let wi_next = b.binary(BinaryOp::Add, b.int, wi0, n_const);
                        b.store(x_idx_slot, xi_next, b.int);
                        b.store(w_idx_slot, wi_next, b.int);
                        b.jump(head);
                        b.enter(done);
                    }

                    if inline_epilogue {
                        let j1 = b.binary(BinaryOp::Add, b.int, j, one);
                        let j2 = b.binary(BinaryOp::Add, b.int, j, two);
                        let j3 = b.binary(BinaryOp::Add, b.int, j, three);
                        b.apply_epilogue_slot(acc0, mm.epilogue, buffers, j);
                        b.apply_epilogue_slot(acc1, mm.epilogue, buffers, j1);
                        b.apply_epilogue_slot(acc2, mm.epilogue, buffers, j2);
                        b.apply_epilogue_slot(acc3, mm.epilogue, buffers, j3);
                    }

                    let o0 = b.load(acc0, b.float);
                    let o1 = b.load(acc1, b.float);
                    let o2 = b.load(acc2, b.float);
                    let o3 = b.load(acc3, b.float);
                    b.store_elem(dst, y0, o0);
                    b.store_elem(dst, y1, o1);
                    b.store_elem(dst, y2, o2);
                    b.store_elem(dst, y3, o3);
                });
            }

            // A tile ends on a four-column boundary or at N. Thus the
            // last partial tile has exactly N % 4 scalar outputs.
            let cols = mm.vec_hint.tail_len;
            if cols > 0 && b.neon && mm.vec_hint.disjoint_output {
                b.for_range(j_vec_end, j_end, cols, |b, j| {
                    let y = b.binary(BinaryOp::Add, b.int, y_row, j);
                    let w = b.binary(BinaryOp::Add, b.int, k0_n, j);
                    let mut args = b.reduction_args(mm, buffers, y, x_tile_start, w, k_start, k_end);
                    let epilogue = if multi_k { Epilogue::None } else { mm.epilogue };
                    if let Some(bias) = epilogue.bias_buf() {
                        args.push(b.address(buffers[bias], j));
                    }
                    let name = format!(".Lsysy_tail_{}", b.ctx.scalar_tails.len());
                    b.ctx.scalar_tails.push(vector::ScalarTail { name: name.clone(), cols, epilogue });
                    b.kernel_call(name, args);
                });
            } else if cols > 0 {
                b.for_range(j_vec_end, j_end, 1, |b, j| {
                    let y_idx = b.binary(BinaryOp::Add, b.int, y_row, j);
                    if let Some(first_cond) = is_first_k {
                        b.if_else(
                            first_cond,
                            |b| b.store(acc_tail, b.fzero, b.float),
                            |b| {
                                let prev = b.load_elem(dst, y_idx);
                                b.store(acc_tail, prev, b.float);
                            },
                        );
                    } else {
                        b.store(acc_tail, b.fzero, b.float);
                    }

                    let w_start = b.binary(BinaryOp::Add, b.int, k0_n, j);
                    b.store(x_idx_slot, x_tile_start, b.int);
                    b.store(w_idx_slot, w_start, b.int);

                    {
                        let head = BasicBlock::new(&mut b.ctx);
                        let work = BasicBlock::new(&mut b.ctx);
                        let done = BasicBlock::new(&mut b.ctx);
                        b.jump(head);
                        b.enter(head);
                        let xi = b.load(x_idx_slot, b.int);
                        let cmp = Instruction::icmp(&mut b.ctx, ICompCond::Slt, b.int, xi, x_tile_end);
                        let cond = b.result(cmp);
                        let br = Instruction::icbr(&mut b.ctx, cond, work, done);
                        b.emit(br);
                        b.enter(work);

                        let wi = b.load(w_idx_slot, b.int);
                        let xv = b.load_elem(lhs, xi);
                        let wv = b.load_elem(rhs, wi);
                        let prod = b.binary(BinaryOp::Fmul, b.float, xv, wv);
                        let acc = b.load(acc_tail, b.float);
                        let next = b.binary(BinaryOp::Fadd, b.float, acc, prod);
                        b.store(acc_tail, next, b.float);

                        let xi_next = b.binary(BinaryOp::Add, b.int, xi, one);
                        let wi_next = b.binary(BinaryOp::Add, b.int, wi, n_const);
                        b.store(x_idx_slot, xi_next, b.int);
                        b.store(w_idx_slot, wi_next, b.int);
                        b.jump(head);
                        b.enter(done);
                    }

                    if inline_epilogue {
                        b.apply_epilogue_slot(acc_tail, mm.epilogue, buffers, j);
                    }

                    let out_v = b.load(acc_tail, b.float);
                    b.store_elem(dst, y_idx, out_v);
                });
            }
        });
    }

    /// Apply fused post-reduction epilogue in-place on the L1-resident `(i_start..i_end, j_start..j_end)`
    /// output tile strictly AFTER the `k0` reduction loop completes (zero extra temporary buffers).
    #[allow(clippy::too_many_arguments)]
    fn emit_tile_epilogue(
        &mut self,
        mm: &MatMulKernel,
        buffers: &[BufferRef],
        i_start: Value,
        i_end: Value,
        j_start: Value,
        j_vec_end: Value,
        j_end: Value,
    ) {
        let dst = buffers[mm.dst];
        let n_const = self.number(mm.n);
        let one = self.number(1);
        let two = self.number(2);
        let three = self.number(3);
        let s0 = self.slot(self.float);
        let s1 = self.slot(self.float);
        let s2 = self.slot(self.float);
        let s3 = self.slot(self.float);
        let st = self.slot(self.float);

        self.for_range(i_start, i_end, 1, |b, i| {
            let y_row = b.binary(BinaryOp::Mul, b.int, i, n_const);
            if mm.vec_hint.main_end > 0 {
                let vectorize = b.neon && vector::legal(&mm.vec_hint, mm.n, true, mm.epilogue);
                let groups = if vectorize { mm.vec_hint.groups } else { 1 };
                b.for_range(j_start, j_vec_end, VEC_LANES * groups, |b, j| {
                    let y0 = b.binary(BinaryOp::Add, b.int, y_row, j);
                    if vectorize {
                        let ptr = b.address(dst, y0);
                        b.vector_call(&mm.vec_hint, false, mm.epilogue, vec![ptr, ptr], buffers, j);
                        return;
                    }
                    let y1 = b.binary(BinaryOp::Add, b.int, y0, one);
                    let y2 = b.binary(BinaryOp::Add, b.int, y0, two);
                    let y3 = b.binary(BinaryOp::Add, b.int, y0, three);
                    let j1 = b.binary(BinaryOp::Add, b.int, j, one);
                    let j2 = b.binary(BinaryOp::Add, b.int, j, two);
                    let j3 = b.binary(BinaryOp::Add, b.int, j, three);

                    let v0 = b.load_elem(dst, y0);
                    let v1 = b.load_elem(dst, y1);
                    let v2 = b.load_elem(dst, y2);
                    let v3 = b.load_elem(dst, y3);
                    b.store(s0, v0, b.float);
                    b.store(s1, v1, b.float);
                    b.store(s2, v2, b.float);
                    b.store(s3, v3, b.float);

                    b.apply_epilogue_slot(s0, mm.epilogue, buffers, j);
                    b.apply_epilogue_slot(s1, mm.epilogue, buffers, j1);
                    b.apply_epilogue_slot(s2, mm.epilogue, buffers, j2);
                    b.apply_epilogue_slot(s3, mm.epilogue, buffers, j3);

                    let o0 = b.load(s0, b.float);
                    let o1 = b.load(s1, b.float);
                    let o2 = b.load(s2, b.float);
                    let o3 = b.load(s3, b.float);
                    b.store_elem(dst, y0, o0);
                    b.store_elem(dst, y1, o1);
                    b.store_elem(dst, y2, o2);
                    b.store_elem(dst, y3, o3);
                });
            }
            if mm.vec_hint.tail_len > 0 {
                b.for_range(j_vec_end, j_end, 1, |b, j| {
                    let y_idx = b.binary(BinaryOp::Add, b.int, y_row, j);
                    let v = b.load_elem(dst, y_idx);
                    b.store(st, v, b.float);
                    b.apply_epilogue_slot(st, mm.epilogue, buffers, j);
                    let o = b.load(st, b.float);
                    b.store_elem(dst, y_idx, o);
                });
            }
        });
    }

    fn lower_matmul_tiled(&mut self, mm: &MatMulKernel, tile: TileConfig, buffers: &[BufferRef]) {
        let zero_i = self.number(0);
        let m_val = self.number(mm.m);
        let n_val = self.number(mm.n);
        let k_val = self.number(mm.k);
        let n_vec_val = self.number(mm.vec_hint.main_end);
        let ti_val = self.number(tile.ti);
        let tj_val = self.number(tile.tj);
        let tk_val = self.number(tile.tk);

        let multi_i = mm.m > tile.ti;
        let multi_j = mm.n > tile.tj;
        let multi_k = mm.k > tile.tk;

        let emit_k_and_body = |b: &mut Builder, i_s: Value, i_e: Value, j_s: Value, j_e: Value| {
            // Because tj is a multiple of 4, j_s is always a multiple of 4,
            // so j_vec_end = min(j_e, (N/4)*4) cleanly splits full 4-col chunks and tail.
            let j_ve = if multi_j { b.min_val(j_e, n_vec_val) } else { n_vec_val };
            if multi_k {
                b.for_range(zero_i, k_val, tile.tk, |b, k0| {
                    let k0_plus = b.binary(BinaryOp::Add, b.int, k0, tk_val);
                    let k_e = b.min_val(k0_plus, k_val);
                    b.emit_matmul_tile_body(mm, buffers, i_s, i_e, j_s, j_ve, j_e, k0, k_e, true);
                });
                if mm.epilogue != Epilogue::None {
                    b.emit_tile_epilogue(mm, buffers, i_s, i_e, j_s, j_ve, j_e);
                }
            } else {
                b.emit_matmul_tile_body(mm, buffers, i_s, i_e, j_s, j_ve, j_e, zero_i, k_val, false);
            }
        };

        let emit_j_and_inner = |b: &mut Builder, i_s: Value, i_e: Value| {
            if multi_j {
                b.for_range(zero_i, n_val, tile.tj, |b, j0| {
                    let j0_plus = b.binary(BinaryOp::Add, b.int, j0, tj_val);
                    let j_e = b.min_val(j0_plus, n_val);
                    emit_k_and_body(b, i_s, i_e, j0, j_e);
                });
            } else {
                emit_k_and_body(b, i_s, i_e, zero_i, n_val);
            }
        };

        if multi_i {
            self.for_range(zero_i, m_val, tile.ti, |b, i0| {
                let i0_plus = b.binary(BinaryOp::Add, b.int, i0, ti_val);
                let i_e = b.min_val(i0_plus, m_val);
                emit_j_and_inner(b, i0, i_e);
            });
        } else {
            emit_j_and_inner(self, zero_i, m_val);
        }
    }

    fn lower_elemwise(&mut self, ew: &ElemwiseKernel, buffers: &[BufferRef]) {
        let dst = buffers[ew.dst];
        let src = buffers[ew.src];
        let zero_i = self.number(0);
        let rows_val = self.number(ew.rows);
        let cols_val = self.number(ew.cols);
        let val_slot = self.slot(self.float);

        match ew.schedule {
            ScheduleKind::Default => {
                self.for_range(zero_i, rows_val, 1, |b, i| {
                    b.for_range(zero_i, cols_val, 1, |b, j| {
                        let idx = b.offset(i, ew.cols, j);
                        let x = b.load_elem(src, idx);
                        b.store(val_slot, x, b.float);
                        b.apply_epilogue_slot(val_slot, ew.epilogue, buffers, j);
                        let out = b.load(val_slot, b.float);
                        b.store_elem(dst, idx, out);
                    });
                });
            }
            ScheduleKind::Tiled1x4(_) => {
                let one = self.number(1);
                let two = self.number(2);
                let three = self.number(3);
                let n_vec = self.number(ew.vec_hint.main_end);
                let s0 = self.slot(self.float);
                let s1 = self.slot(self.float);
                let s2 = self.slot(self.float);
                let s3 = self.slot(self.float);

                self.for_range(zero_i, rows_val, 1, |b, i| {
                    let row_base = b.binary(BinaryOp::Mul, b.int, i, cols_val);
                    if ew.vec_hint.main_end > 0 {
                        let vectorize = b.neon && vector::legal(&ew.vec_hint, ew.cols, false, ew.epilogue);
                        let groups = if vectorize { ew.vec_hint.groups } else { 1 };
                        b.for_range(zero_i, n_vec, VEC_LANES * groups, |b, j| {
                            let idx0 = b.binary(BinaryOp::Add, b.int, row_base, j);
                            if vectorize {
                                let args = vec![b.address(dst, idx0), b.address(src, idx0)];
                                b.vector_call(&ew.vec_hint, false, ew.epilogue, args, buffers, j);
                                return;
                            }
                            let idx1 = b.binary(BinaryOp::Add, b.int, idx0, one);
                            let idx2 = b.binary(BinaryOp::Add, b.int, idx0, two);
                            let idx3 = b.binary(BinaryOp::Add, b.int, idx0, three);
                            let j1 = b.binary(BinaryOp::Add, b.int, j, one);
                            let j2 = b.binary(BinaryOp::Add, b.int, j, two);
                            let j3 = b.binary(BinaryOp::Add, b.int, j, three);

                            let x0 = b.load_elem(src, idx0);
                            let x1 = b.load_elem(src, idx1);
                            let x2 = b.load_elem(src, idx2);
                            let x3 = b.load_elem(src, idx3);
                            b.store(s0, x0, b.float);
                            b.store(s1, x1, b.float);
                            b.store(s2, x2, b.float);
                            b.store(s3, x3, b.float);

                            b.apply_epilogue_slot(s0, ew.epilogue, buffers, j);
                            b.apply_epilogue_slot(s1, ew.epilogue, buffers, j1);
                            b.apply_epilogue_slot(s2, ew.epilogue, buffers, j2);
                            b.apply_epilogue_slot(s3, ew.epilogue, buffers, j3);

                            let o0 = b.load(s0, b.float);
                            let o1 = b.load(s1, b.float);
                            let o2 = b.load(s2, b.float);
                            let o3 = b.load(s3, b.float);
                            b.store_elem(dst, idx0, o0);
                            b.store_elem(dst, idx1, o1);
                            b.store_elem(dst, idx2, o2);
                            b.store_elem(dst, idx3, o3);
                        });
                    }
                    if ew.vec_hint.tail_len > 0 {
                        b.for_range(n_vec, cols_val, 1, |b, j| {
                            let idx = b.binary(BinaryOp::Add, b.int, row_base, j);
                            let x = b.load_elem(src, idx);
                            b.store(val_slot, x, b.float);
                            b.apply_epilogue_slot(val_slot, ew.epilogue, buffers, j);
                            let out = b.load(val_slot, b.float);
                            b.store_elem(dst, idx, out);
                        });
                    }
                });
            }
        }
    }
}

pub fn lower(prog: &LoopProgram, neon: bool) -> Context {
    let mut gen_ctx = IrGenContext::default();
    gen_ctx.ctx.set_target(8);
    gen_ctx.symboltable.enter_scope();
    gen_ctx.gen_sysylib();
    let mut ctx = gen_ctx.context();
    let int = Typ::int32(&mut ctx);
    let float = Typ::float32(&mut ctx);
    let void = Typ::void(&mut ctx);
    let func = Function::new(&mut ctx, "main".into(), int);
    let entry = BasicBlock::new(&mut ctx);
    func.push_back(&mut ctx, entry).unwrap();
    let fzero_c = ConstantValue::float32(&mut ctx, 0.0);
    let fzero = Value::constant(&mut ctx, fzero_c);
    let mut b = Builder { neon, ctx, func, entry, block: entry, int, float, void, fzero };

    let mut buffers = Vec::with_capacity(prog.buffers.len());
    for decl in &prog.buffers {
        let typ = Typ::array(&mut b.ctx, float, decl.elements);
        Global::new(&mut b.ctx, decl.name.clone(), ConstantValue::zero(typ));
        buffers.push((Value::global_ptr(&mut b.ctx, decl.name.clone(), typ), typ));
    }

    for stmt in &prog.stmts {
        match stmt {
            LoopStmt::ReadInput { buf } => {
                let start = b.number(0);
                let ptr = b.address(buffers[*buf], start);
                let call = Instruction::call(&mut b.ctx, int, "getfarray".into(), vec![ptr]);
                b.emit(call);
            }
            LoopStmt::MatMul(mm) => match mm.schedule {
                ScheduleKind::Default => b.lower_matmul_default(mm, &buffers),
                ScheduleKind::Tiled1x4(tile) => b.lower_matmul_tiled(mm, tile, &buffers),
            },
            LoopStmt::Elemwise(ew) => b.lower_elemwise(ew, &buffers),
            LoopStmt::WriteOutput { buf } => {
                let n = b.number(prog.buffers[*buf].elements);
                let start = b.number(0);
                let ptr = b.address(buffers[*buf], start);
                let call = Instruction::call(&mut b.ctx, b.void, "putfarray".into(), vec![n, ptr]);
                b.emit(call);
            }
        }
    }

    let zero_ret = b.number(0);
    let ret = Instruction::ret(&mut b.ctx, Some(zero_ret));
    b.emit(ret);
    b.ctx
}
