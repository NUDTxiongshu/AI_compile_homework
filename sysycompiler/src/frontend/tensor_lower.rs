//! T baseline: materialize each value in a distinct flat global buffer.
use super::{
    ir::{basicblock::BasicBlock, context::Context, function::Function, global::Global,
        instruction::{BinaryOp, FCompCond, ICompCond, Instruction, MemAccessOp},
        typ::Typ, value::{ConstantValue, Value}},
    irgen::IrGenContext,
    tensor::{Graph, Op},
};
use crate::utils::linked_list::LinkedListContainer;

struct Builder {
    ctx: Context,
    func: Function,
    block: BasicBlock,
    entry: BasicBlock,
    int: Typ,
    float: Typ,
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

    fn enter(&mut self, block: BasicBlock) {
        self.func.push_back(&mut self.ctx, block).unwrap();
        self.block = block;
    }

    fn jump(&mut self, dest: BasicBlock) {
        let inst = Instruction::br(&mut self.ctx, dest);
        self.emit(inst);
    }

    // Match the scalar frontend: entry allocas can be promoted by Mem2Reg.
    fn repeat(&mut self, n: usize, body: impl FnOnce(&mut Self, Value)) {
        let var = self.slot(self.int);
        let zero = self.number(0);
        self.store(var, zero, self.int);
        let head = BasicBlock::new(&mut self.ctx);
        let work = BasicBlock::new(&mut self.ctx);
        let done = BasicBlock::new(&mut self.ctx);
        self.jump(head);
        self.enter(head);
        let idx = self.load(var, self.int);
        let limit = self.number(n);
        let cmp = Instruction::icmp(&mut self.ctx, ICompCond::Slt, self.int, idx, limit);
        let cond = self.result(cmp);
        let br = Instruction::icbr(&mut self.ctx, cond, work, done);
        self.emit(br);
        self.enter(work);
        body(self, idx);
        let one = self.number(1);
        let next = self.binary(BinaryOp::Add, self.int, idx, one);
        self.store(var, next, self.int);
        self.jump(head);
        self.enter(done);
    }

    fn address(&mut self, buffer: (Value, Typ), index: Value) -> Value {
        let (base, typ) = buffer;
        let zero = self.number(0);
        let gep = Instruction::memaccess(&mut self.ctx, MemAccessOp::GetElementPtr { typ },
            typ, vec![base, zero, index]);
        self.result(gep)
    }

    fn offset(&mut self, i: Value, width: usize, j: Value) -> Value {
        let stride = self.number(width);
        let row = self.binary(BinaryOp::Mul, self.int, i, stride);
        self.binary(BinaryOp::Add, self.int, row, j)
    }
}

pub fn lower(graph: &Graph) -> Context {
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
    let mut b = Builder { ctx, func, entry, block: entry, int, float };
    let c = ConstantValue::float32(&mut b.ctx, 0.0);
    let zero = Value::constant(&mut b.ctx, c);
    let mut buffers = Vec::new();
    for (id, v) in graph.values.iter().enumerate() {
        let typ = Typ::array(&mut b.ctx, float, v.shape.iter().product());
        let name = format!("tensor_{id}");
        Global::new(&mut b.ctx, name.clone(), ConstantValue::zero(typ));
        let out = (Value::global_ptr(&mut b.ctx, name, typ), typ);
        buffers.push(out);
        if v.op == Op::Input {
            let start = b.number(0);
            let ptr = b.address(out, start);
            let call = Instruction::call(&mut b.ctx, int, "getfarray".into(), vec![ptr]);
            b.emit(call);
            continue;
        }
        let a = buffers[v.operands[0]];
        let cols = *v.shape.last().unwrap();
        let rows = if v.shape.len() == 1 { 1 } else { v.shape[0] };
        b.repeat(rows, |b, i| b.repeat(cols, |b, j| {
            let idx = b.offset(i, cols, j);
            let dest = b.address(out, idx);
            match v.op {
                Op::MatMul => {
                    let rhs = buffers[v.operands[1]];
                    let inner = graph.values[v.operands[0]].shape[1];
                    let sum = b.slot(float);
                    b.store(sum, zero, float);
                    b.repeat(inner, |b, k| {
                        let x = b.offset(i, inner, k);
                        let y = b.offset(k, cols, j);
                        let px = b.address(a, x);
                        let py = b.address(rhs, y);
                        let lhs = b.load(px, float);
                        let rhs = b.load(py, float);
                        let product = b.binary(BinaryOp::Fmul, float, lhs, rhs);
                        let acc = b.load(sum, float);
                        let next = b.binary(BinaryOp::Fadd, float, acc, product);
                        b.store(sum, next, float);
                    });
                    let result = b.load(sum, float);
                    b.store(dest, result, float);
                }
                Op::BiasAdd => {
                    let src = b.address(a, idx);
                    let bias = b.address(buffers[v.operands[1]], j);
                    let x = b.load(src, float);
                    let y = b.load(bias, float);
                    let result = b.binary(BinaryOp::Fadd, float, x, y);
                    b.store(dest, result, float);
                }
                Op::Relu => {
                    let src = b.address(a, idx);
                    let x = b.load(src, float);
                    b.store(dest, x, float);
                    let cmp = Instruction::fcmp(&mut b.ctx, FCompCond::Ult, float, x, zero);
                    let cond = b.result(cmp);
                    let clamp = BasicBlock::new(&mut b.ctx);
                    let done = BasicBlock::new(&mut b.ctx);
                    let branch = Instruction::icbr(&mut b.ctx, cond, clamp, done);
                    b.emit(branch);
                    b.enter(clamp);
                    b.store(dest, zero, float);
                    b.jump(done);
                    b.enter(done);
                }
                Op::FusedMatMul { .. } | Op::FusedBiasRelu => {
                    panic!("T baseline (tensor_lower) expects an unfused tensor graph; use Loop IR (-tensor-opt=f|fl) for fused ops");
                }
                Op::Input => unreachable!(),
            }
        }));
    }
    let n = b.number(graph.values[graph.output].shape.iter().product());
    let start = b.number(0);
    let ptr = b.address(buffers[graph.output], start);
    let call = Instruction::call(&mut b.ctx, void, "putfarray".into(), vec![n, ptr]);
    b.emit(call);
    let ret = Instruction::ret(&mut b.ctx, Some(start));
    b.emit(ret);
    b.ctx
}
