# SysY-AI｜B → C 开发交接（V2.0）

**交接基线**：分支 `b/optimize-v2` · 代码与实测证据提交 `96f6e4aef4c2b14ac5513ef5035dd42261e8ee17`（基于 A 阶段 `0e91621`）　｜　**编写日期**：2026-12-15（北京时间）

**接手目标**：V2.0 已完成图融合（`F`）、轻量 Loop IR 默认降级（`T0`）、三维分块 + `1×4` 连续 `j` 轴标量微核（`L`）以及联合优化（`FL`），全部五条标量路径（`T / T0 / F / L / FL`）均可独立开关与回退，**V2.0 本身可作为课程保底提交版**。C 阶段先在不改前端和 Loop IR 的前提下复现 `T0 / F / L / FL` 标量结果，再基于 B 留下的 `VecHint` 契约与 `1×4` 连续列主循环切入 ARMv8 NEON（`V` 组）。

---

## 1. 接手第一天：环境核对与最短复现路径

### 1.1 验证环境与工具链
- 系统：WSL 2 / Ubuntu 26.04.1 LTS（x86_64 宿主 CPU：AMD Ryzen 7 9700X 8-Core / 16-Thread）
- 已验证工具链：`rustc 1.93.1`、`cargo 1.93.1`、`aarch64-linux-gnu-gcc 15.2.0`（含静态 libc）、`qemu-aarch64 10.2.1`、`git-lfs 3.7.1`、`Python 3.14.4`、`NumPy 2.3.5`
- 提示：如果在 Windows 下克隆，上游历史中含 `sysycompiler/testcase/functional/.gitkeep:Zone.Identifier`，建议使用 WSL Linux 文件系统操作或通过 `core.protectNTFS=false` + `sparse-checkout`（`/*` 与 `!*:*`）跳过含冒号路径，并将 `core.autocrlf` 设为 `false` 保持 LF。

### 1.2 获取基线并建 C 开发分支
```bash
git checkout b/optimize-v2
git rev-parse HEAD
git status -sb
# 复现通过后再新建 C 阶段分支：
git switch -c c/neon-v3
```

### 1.3 最短验收路径（全部从 `sysycompiler/` 执行）
```bash
cd sysycompiler
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

# 1. 构建 release 并运行全部 25 项 Rust 单元测试（含图融合与 Loop IR 单测）
cargo build --release --locked
cargo test --bin compiler

# 2. 运行 B 阶段全矩阵端到端正确性验证（260 次 QEMU 运行 + 4 项非法输入拒绝 + IR 样例转储）
python3 -B testbench/stage_b/verify.py

# 3. 运行 A 阶段原语义集（24 次 QEMU 运行 + 2 项非法形状 + 2 项分支敏感性）
python3 -B testbench/semantics/run.py

# 4. 运行 B 阶段 10 组 3+10 轮交错正式计时（输出写入新目录，不覆盖已冻结证据）
python3 -B testbench/stage_b/bench.py --out target/stage_b/c-repro --warmup 3 --repeat 10 --target-ms 15.0

# 5. 运行原 SysY 360 项功能回归（从仓库根目录执行）
cd .. && make test-regression
```

---

## 2. B 阶段交付清单与命令行开关

### 2.1 新增与修改模块（相对 `sysycompiler/src/`）

| 能力 | 入口文件 | 核心职责 |
|---|---|---|
| 张量融合算子扩展 | `frontend/tensor.rs`<br>`frontend/tensor/verify.rs`<br>`frontend/tensor/rewrite.rs`<br>`frontend/tensor/analysis.rs` | 新增 `Op::FusedMatMul { has_bias, has_relu }` 与 `Op::FusedBiasRelu`；新增拓扑原地替换原子编辑 `Graph::replace_op`；同步扩展静态形状校验与成本分析（准确反映临时缓冲 `temp_bytes` 与读写字节数下降） |
| 融合诊断、DCE 与改写 Pass | `frontend/tensor/fusion.rs` | 只读诊断 `diagnose()` / `diagnostic_pass`（显式报告 7 类拒绝原因）；死代码消除 `dce_pass`（保留所有 `Input` 顺序）；最大链融合 `fuse_pass`（支持 `MatMul+Bias+ReLU`、`MatMul+Bias`、`MatMul+ReLU`、`Bias+ReLU`） |
| 轻量 Loop IR 与 C 契约 | `frontend/loop_ir.rs` | 显式区分 `AxisKind::{Spatial, Reduction}`、记录 `BufferDecl` 角色与字节数、`Epilogue` 后处理、`TileConfig(ti, tj, tk)` 与供 C 使用的 `VecHint` 向量化契约 |
| Loop IR 标量 SSA 降级 | `frontend/loop_lower.rs` | 支持 `ScheduleKind::Default`（`T0 / F`）与 `ScheduleKind::Tiled1x4`（`L / FL`，三维分块 + `1×4` 连续 `j` 微核 + 标量尾部 + 跨 `K` 块后置原地 Epilogue） |
| 命令行独立开关 | `main.rs` | 100% 兼容原有 `-tensor`（`T` 组），新增 `-tensor-opt`、`-tensor-tile`、`-tensor-fuse-report`、`-loop-ir` |
| 原 T 基线（未改动） | `frontend/tensor_lower.rs` | 原样保留作为 `T` 对照与紧急回退路径 |
| 验证与基准框架 | `testbench/stage_b/io_bench.c`<br>`testbench/stage_b/verify.py`<br>`testbench/stage_b/bench.py`<br>`testbench/stage_b/full_caltech.py` | 通用多输入 C 计时驱动（Pass 0 校验并预热 QEMU TCG，支持进程内批量重复 `inner_reps` 与重复确定性校验）、260 项端到端验证脚本、3 预热 + 10 正式交错计时脚本，以及支持 8 线程预编译与逐例断点续跑的全量 1,500 例 Caltech-101 对比脚本 |
| V2.0 冻结证据 | `testbench/stage_b/v2_results/` | 已冻结的 `summary.csv`、`raw_samples.csv`、`caltech_spotcheck.csv`、全量 1,500 例 Caltech-101 证据（`full_caltech_aggregate.json`、`full_caltech_summary.csv`、`full_caltech_results.csv`）与 `ir_samples/` |

### 2.2 命令行独立开关与标量回退命令

| 组别 | 编译命令 | 说明 |
|---|---|---|
| **T（A 基线回退）** | `compiler -tensor -O1 -S -o out.s in.sy` | 完全走原 `tensor_lower.rs`，不经过融合和 Loop IR |
| **T0（Loop IR 基线）** | `compiler -tensor-opt t0 -O1 -S -o out.s in.sy` | Loop IR 默认 `i-j-k` 调度，不开融合/分块，用于隔离降级路径差异 |
| **F（仅图融合）** | `compiler -tensor-opt f -O1 -S -o out.s in.sy` | `dce_pass + fuse_pass` + Loop IR 默认调度 |
| **L（仅重排分块）** | `compiler -tensor-opt l -O1 -S -o out.s in.sy` | 无图融合 + `Ti=32, Tj=32, Tk=64` 分块 + `1×4` 微核 + 标量尾部 |
| **FL（融合 + 分块，V2 推荐）** | `compiler -tensor-opt fl -O1 -S -o out.s in.sy` | 图融合 + 三维分块 + `1×4` 微核 + 跨 `K` 块安全后处理 |
| **自定义分块** | 追加 `-tensor-tile <Ti>,<Tj>,<Tk>` | 要求 `Ti >= 1`, `Tj >= 4 && Tj % 4 == 0`, `Tk >= 1`（如 `-tensor-tile 1,4,1` 用于测试跨 K 块） |
| **仅导出 IR/诊断** | `compiler -tensor-opt fl -tensor-fuse-report rep.txt -tensor-ir g.txt -tensor-analysis a.txt -loop-ir l.txt in.sy` | 不加 `-S/-ir/-asm` 时只写出诊断和 IR 文本后正常退出 |

---

## 3. 给 C 阶段的 NEON 向量化契约与后端实测注意事项

### 3.1 可向量化循环的充要条件（`loop_ir::VecHint`）

`LoopProgram` 中的每一个 `MatMulKernel` 与 `ElemwiseKernel` 都直接携带 `vec_hint: VecHint`，C 阶段无需再从底层标量 SSA 逆向恢复循环信息：

```rust
pub struct VecHint {
    pub eligible: bool,                 // true 才可进入 4 路 NEON 主循环
    pub axis: &'static str,             // 固定 "j"（最内层连续空间列轴）
    pub lanes: usize,                   // 4（4xFP32 = 128-bit Q 寄存器）
    pub stride: usize,                  // 1（沿 j 方向单位步长连续访存）
    pub total_cols: usize,              // N（总列数）
    pub main_end: usize,                // (N / 4) * 4，四路主循环上界
    pub tail_len: usize,                // N % 4，标量尾部列数（0..3）
    pub disjoint_output: bool,          // 已证明输出缓冲与所有输入/偏置缓冲无别名
    pub lhs_pattern: LanePattern,       // MatMul: Broadcast (X[i,k]); Elemwise: Contiguous
    pub rhs_pattern: Option<LanePattern>,  // MatMul: Some(Contiguous) (W[k, j..j+4])
    pub bias_pattern: Option<LanePattern>, // 有偏置时 Some(Contiguous) (bias[j..j+4])
    pub out_pattern: LanePattern,       // Contiguous (Y[i, j..j+4])
    pub allow_fma_contraction: bool,    // 默认 false（未允许浮点收缩时不自动启用 FMLA）
    pub fallback_reason: Option<String>,// 不可向量化原因（如 "N=3 < 4 (scalar tail only)"）
}
```

**C 阶段向量化判定规则**：
1. 仅当 `kernel.vec_hint.eligible == true`（即处于 `Tiled1x4` 调度、`disjoint_output == true`、`N >= 4`）时启用四路 NEON 主循环；
2. 当 `N < 4`（例如 `1×1×1`、`sobel-0001` 的 `N=2`、`gauss5x5-0001` 的 `N=1`）或无法证明写独立时，自动走标量尾部；
3. 当 `N % 4 != 0` 时（例如 **7 列样例 `3×5×7`**：`main=[0..4)` + `tail=3`；**两层 MLP 第 2 层 `N=10`**：`main=[0..8)` + `tail=2`），主循环与标量尾部已在 `LoopProgram` 和 `loop_lower.rs` 中严格分离，**不需要 C 阶段重新做边界切分**。

### 3.2 `loop_lower.rs` 中 C 阶段的精确代码切入点

在 `sysycompiler/src/frontend/loop_lower.rs` 中，所有适合四路 NEON 替换的循环都集中在这 3 处：
1. **`emit_matmul_tile_body`（`1) 4-column contiguous main loop`）**：
   - 循环范围：`j` 从 `j_start` 到 `j_vec_end = min(j_end, (N/4)*4)`，步长 `4`；
   - 替换映射：
     - 4 个累加器槽 `acc0..acc3` → 1 个 `<4 x f32>` 向量累加器（`v_acc`）；
     - `is_first_k == false` 时从 `Y[y0..y0+4]` 做 1 次 `ld1/ldr q`，否则置零；
     - 内层 `x_idx` 循环中：`xv = X[xi]` 做 1 次标量加载并广播（`dup v_x.4s, s_x` / 向量乘标量元素），`W[wi0..wi0+4]` 做 1 次连续 128-bit 加载（`ldr q_w`），执行 `fmul v_p.4s, v_x.4s, v_w.4s` + `fadd v_acc.4s, v_acc.4s, v_p.4s`（仅在明确开启允许收缩的选项时改为 `fmla` 并单独记录舍入误差）；
     - `!multi_k` 且存在 `epilogue` 时，在 `x_idx` 循环结束后直接对 `v_acc` 做 `fadd v_acc.4s, v_acc.4s, v_bias.4s` 和 `fmax v_acc.4s, v_acc.4s, v_zero.4s`，再 1 次 128-bit 写回 `Y[y0..y0+4]`。
2. **`emit_tile_epilogue`（多 K 块时 `k0` 结束后的原地后处理）**：
   - 仅在 `K > Tk` 且存在 `epilogue` 时调用，对 L1 驻留块 `Y[i_start..i_end, j_start..j_vec_end]` 按步长 4 做原地 `ldr q` → `fadd bias` → `fmax 0.0` → `str q`，保证跨 K 块后处理绝对不提前触发。
3. **`lower_elemwise`（`ScheduleKind::Tiled1x4` 的 `j_vec` 主循环）**：
   - 单独 `BiasAdd / Relu / FusedBiasRelu` 节点的 4 列主循环，同样可直接替换为 `ldr q` + `fadd`/`fmax` + `str q`。

### 3.3 B 阶段审阅后端源码提前为 C 探明的 3 条关键约束

1. **`-O1` 末尾固定执行 `Reg2Mem`（`main.rs:267`）**：
   - 原编译器后端 `codegen.rs` 不直接降级 SSA `Phi`，而是依赖 `Reg2Mem` 将每个循环头/尾的 Phi 退化为栈上 `alloca + load/store`。
   - **对 C 的影响**：引入 `<4 x f32>` 向量类型后，**必须**同步检查 `Alloca`、`Load`、`Store`、`Reg2Mem` 与栈帧布局（`codegen.rs:2081`）对 **16 字节大小及 16 字节对齐溢出槽**的支持；如果 `Reg2Mem` 仍按 4 字节或 8 字节给向量 Phi 分配栈槽，会直接踩坏相邻栈变量。
2. **浮点寄存器别名与调用保存规则（`backend/mir/regs.rs`）**：
   - 当前仅定义了 `RegKind::Float`（`s0..s31`，其中 `s8..s15` 为 callee-saved，`s16..s31` 为 caller-saved）。
   - AArch64 上 `s_k` 与 `v_k / q_k` 共享同一硬件 SIMD&FP 寄存器文件，`gcregalloc` 的冲突图必须让同编号的 `s_k` 与 `q_k` 互斥；此外 AAPCS64 仅要求被调用者保存 `v8..v15` 的**低 64 位（`d8..d15`）**，高 64 位属于 caller-saved，跨 `getfarray`/`putfarray` 调用的 128-bit 向量不能只靠 `d8..d15` 保存。
3. **单基本块尺寸与 QEMU TCG 翻译块上限**：
   - B 阶段实测发现：若内层 `k` 循环手工 4 路展开（单基本块达 ~124 条 ARMv8 指令），会超过 QEMU 10.2 TCG 单翻译块（TB）尺寸阈值并被拆成 2,476 B + 1,777 B 两个 TB，引发 2× 双峰耗时抖动；收敛为紧凑单 `k` 循环后（单基本块 ~45 条 ARMv8 指令），IQR 稳定降至 ~1%。C 阶段做 NEON 时建议同样保持内层 `k` 循环紧凑，并在实测前先通过 `qemu-aarch64 -d out_asm` 核查 TB 尺寸。

---

## 4. V2.0 验收结果与核心性能汇总

### 4.1 正确性与回归验收（100% 通过，零新增警告/失败）

| 验收项 | 命令 | 结果 | 误差/说明 |
|---|---|---|---|
| Rust 单元测试 | `cargo test --bin compiler` | **25 / 25 通过** | 覆盖原 14 项 + 8 项融合（共享、重复槽、死分支、MLP）+ 3 项 Loop IR |
| B 阶段全矩阵端到端验证 | `python3 -B testbench/stage_b/verify.py` | **260 / 260 通过** | 覆盖 `S/T/T0/F/L/FL` × `默认/-O1`，含 `(1,1,1)/(3,5,7)/(33,37,35)`、方阵、FC、两层 MLP、跨 K 块 `[-2,+3]`（默认 `Tk=64` 与强制 `1,4,1`）、共享中间值、重复槽位 `P@P`、死分支、4 项非法输入拒绝；**`worst max_abs = 0.000e+00`** |
| A 阶段原语义集 | `python3 -B testbench/semantics/run.py` | **24 / 24 通过** | 最大绝对误差 `0.0`，含 2 项非法形状与 2 项分支敏感性检测 |
| Caltech-101 全量真实数据集 | `python3 -B testbench/stage_b/full_caltech.py --out target/st/v2-full-caltech --mode O1 --jobs 8` | **1,500 / 1,500 通过**（3,000 次 QEMU 运行） | 500 Gram + 500 Sobel + 500 Gaussian（67.72G MAC/组），`T` 与 `L` 全部 `worst max_abs = 0.0` 且配对逐元素一致；证据见 `v2_results/full_caltech_{aggregate.json,summary.csv,results.csv}` |
| 原 SysY 功能回归 | `make test-regression` | **360 / 360 通过** | `functional` 默认/`-O1` 各 140/140；`hidden_functional` 默认/`-O1` 各 40/40 |

### 4.2 正式性能对照汇总（`-O1`，QEMU 10.2 用户态，3 预热 + 10 正式交错，中位数与 IQR）

完整 676 条原始样本见 `testbench/stage_b/v2_results/raw_samples.csv`，完整统计见 `testbench/stage_b/v2_results/summary.csv`。全部 676 个样本的 `max_abs = 0.0`。

#### （1）纯矩阵乘对照（仅比较 `S / T / T0 / L`，不参与融合对照）

| 用例 | 形状 | `S` (ms) | `T` (ms) | `T0` (ms) | `L` (ms, IQR) | `L / S` | `L / T` | `L / T0` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `boundary-33x37x35` | `33×37×35` | 0.224 | 0.223 | 0.223 | **0.174** (±0.006) | **1.28×** | **1.28×** | **1.28×** |
| `square-32` | `32×32×32` | 0.173 | 0.173 | 0.175 | **0.130** (±0.004) | **1.33×** | **1.32×** | **1.34×** |
| `square-128` | `128×128×128` | 10.416 | 10.380 | 10.496 | **8.712** (±0.171) | **1.20×** | **1.19×** | **1.20×** |
| `square-256` | `256×256×256` | 82.445 | 82.818 | 83.336 | **70.359** (±1.598) | **1.17×** | **1.18×** | **1.18×** |

#### （2）融合全连接与两层 MLP 对照（`S / T / T0 / F / L / FL`）

| 用例 | 临时缓冲 (`T0→FL`) | `S` (ms) | `T` (ms) | `T0` (ms) | `F` (ms) | `L` (ms) | `FL` (ms, IQR) | `FL / T` | `FL / T0` | `FL / L` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `fc-b1` `(1,128,64)` | `512 B → 0 B` (-100%) | 0.043 | 0.043 | 0.044 | 0.042 | 0.035 | **0.034** (±0.0005) | **1.29×** | **1.30×** | **1.03×** |
| `fc-b16` `(16,128,64)` | `8,192 B → 0 B` (-100%) | 0.662 | 0.660 | 0.665 | 0.653 | 0.523 | **0.520** (±0.026) | **1.27×** | **1.28×** | **1.01×** |
| `fc-b64` `(64,128,64)` | `32,768 B → 0 B` (-100%) | 2.671 | 2.723 | 2.658 | 2.623 | 2.140 | **2.104** (±0.031) | **1.29×** | **1.26×** | **1.02×** |
| `mlp-b1` `128→64→10` | `808 B → 256 B` (-68.3%) | 0.046 | 0.046 | 0.046 | 0.046 | 0.039 | **0.039** (±0.0004) | **1.19×** | **1.17×** | **1.01×** |
| `mlp-b16` `128→64→10` | `12,928 B → 4,096 B` (-68.3%) | 0.739 | 0.743 | 0.751 | 0.743 | 0.609 | **0.623** (±0.006) | **1.19×** | **1.21×** | 0.98× |
| `mlp-b64` `128→64→10` | `51,712 B → 16,384 B` (-68.3%) | 2.963 | 2.948 | 2.994 | 2.972 | 2.277 | **2.376** (±0.033) | **1.24×** | **1.26×** | 0.96× |

#### （3）Caltech-101 全量 1,500 例真实数据配对对比（`T` vs `L`，`-O1`，QEMU 10.2）

复用 A 阶段 `testbench/st/io.c`、`inputs.py`、`inputs.csv` SHA256 与 NumPy 误差判据，单线程交替顺序运行全部 1,500 例（3,000 次 QEMU，总端到端耗时 16 分 54 秒：阶段 1 8 线程预编译 2,676 个二进制耗时 59.0 s，阶段 2 顺序运行耗时 950.4 s；4 例 CIFAR 因无本地 `CIFAR_DIR` 未计入）。全部 1,500 例通过，**`T` 与 `L` 最大绝对误差均为 `0.0`**。完整数据见 `testbench/stage_b/v2_results/full_caltech_{aggregate.json,summary.csv,results.csv}`：

| 类别 | 用例数 | 总 MAC | `T` 累计内核 (s) | `L` 累计内核 (s) | `T` 吞吐 (MMAC/s) | `L` 吞吐 (MMAC/s) | 累计加速比 (`T/L`) | 单例中位数 `[Q1, Q3]` | 最小 / 最大 | 说明 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`gram`** (`N ≥ 100`) | 500 | 61.61G | 368.297 | **297.966** | 167.28 | **206.76** | **1.236×** (-70.33s) | **1.215×** `[1.161×, 1.256×]` | 0.939× / 1.541× | 占总 MAC 91.0%，完整命中 `1×4` 主循环与三维分块 |
| **`sobel`** (`N = 2`) | 500 | 2.58G | 33.854 | 35.814 | 76.07 | 71.90 | 0.945× (+1.96s) | 0.943× `[0.932×, 0.957×]` | 0.720× / 1.334× | `N < 4`，全量回退标量尾部且承担 `i0` 分块控制 |
| **`gauss5x5`** (`N = 1`) | 500 | 3.53G | 47.607 | 49.450 | 74.21 | 71.45 | 0.963× (+1.84s) | 0.964× `[0.949×, 0.978×]` | 0.440× / 1.178× | `N < 4`，全量回退标量尾部且承担 `i0/k0` 分块控制 |
| **全量总计 (`ALL`)** | **1,500** | **67.72G** | **449.757** | **383.230** | **150.56** | **176.70** | **1.174× (-66.53s)** | 0.970× `[0.944×, 1.161×]` | 0.440× / 1.541× | QEMU wall 合计 `474.164 s → 407.557 s` (-66.61s) |

> 说明：以上耗时均为 QEMU 10.2 用户态模拟结果，仅说明模拟环境下的表现，不等同于 ARM 真机加速比；全量 `sobel`/`gauss5x5`（`N < 4`）的轻微回退已如实保留，直接为 C 阶段以 `N >= 4` 作为 NEON 门控（以及可选对 `N < 4` 跳过外层分块）提供定量依据。

---

## 5. 未支持范围、故障排查与回退策略

- **未支持情况（沿用 V1/V2 约定范围）**：静态 FP32 行优先 1D/2D 张量（不支持动态形状、3D+ 卷积、多线程并行、自动调优、普通 SysY 与张量混写）；NEON 向量化留待 C 阶段完成。
- **快速隔离与回退**：
  - 若 C 阶段向量路径出错，直接加 `-tensor-opt fl` 回退至 V2 标量最优版，或加 `-tensor` 回退至 A 阶段原始 `T` 基线；
  - 若需对比 A 阶段原始二进制，可在仓库根目录执行 `git worktree add --detach ../tensor-v11-base 0e91621`；
  - 若遇到多 `K` 块融合误差，首先运行 `python3 -B testbench/stage_b/verify.py` 中的 `partial-k2-cross-tile`（`-tensor-tile 1,4,1`）和 `partial-k128-cross-tk64` 检查后处理是否越界提前执行。
- **操作日志**：后续 C 阶段实验与提交继续按北京时间追加至仓库根目录 `OPERATIONS.md`。
