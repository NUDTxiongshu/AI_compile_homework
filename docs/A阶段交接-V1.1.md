# SysY-AI｜A → B 开发交接

**交接基线**：[a/tensor-v1 · 0e91621](https://github.com/NUDTxiongshu/AI_compile_homework/tree/0e9162128f2225f45e20915a67e735a095019fd3)　｜　**编写日期**：2026-12-15（北京时间）

接手目标：先在不改变张量图的情况下复现 T 组，再加入自己的优化。遇到数值差异，始终能用同一份输入退回 T 组定位。开发分支含张量实现，main 已快进合并至 0e91621，复现以固定提交为准。

## 接手先读：从统一操作日志确认基线

B 同学，第一次运行前，请打开仓库根目录的 **[OPERATIONS.md（A、B、C 共用的操作日志）](https://github.com/NUDTxiongshu/AI_compile_homework/blob/a/tensor-v1/OPERATIONS.md)**。先从末尾往前找最近一次成功记录，核对提交号、命令和输出目录，再按日期从前往后看问题是怎样解决的。网页只显示已推送的记录；正在运行的实验以运行机器的进度和结果为准。

| 要解决的问题 | 在日志里搜什么 | 接手时怎么判断 |
|---|---|---|
| 为什么只有 500 份数据？ | `selected.txt`、`500` | 9,145 是转换前的全量清点数。现在按固定名单核对 450 份列对齐和 50 份尾列样例，不要重新抽样。 |
| 改图前要复现哪些结果？ | `MultipleUses`、`24/24`、`48`、`360` | 分别核对共享分支、复合语义、快速集和原 SysY 回归。快速集通过不能代替融合语义验证。 |
| 哪一条记录能作性能基线？ | `全量基线`、`0e91621`、`v11-full-0e91621-1904` | 先找启动命令，再找同一目录的完成记录和逐例 CSV。必须确认 1,504 对 S/T 的覆盖、失败与复用数。只有启动记录时写“待核验”，不能拿 48 对快速集耗时代替。 |

### 从第一次复现开始续写

在自己的开发分支上，按北京时间从早到晚向根目录同一份日志追加。运行前记下 `git rev-parse HEAD`；运行后先用 `git diff -- OPERATIONS.md` 检查脚本自动写入的记录，只补缺项。逐例数据放 CSV，在日志里用仓库相对路径引用。提交时把日志和对应改动一起提交，合并时按时间保留双方记录。

**填写模板（用实测值替换方括号）：** [日期 时间到秒 +08:00]｜为了[目的]，在[相对目录]基于[提交号]执行[完整命令和参数]，使用[输入清单及摘要]，结果存放于[相对路径]。耗时[秒]，通过[数量]，失败[数量]，复用[数量]，最大误差[数值]。异常及处理：[首个失败用例、原因、处理方法]。

例如首次复现 T 组时，使用新的输出目录，核对 48 对输入摘要和复用数。若复用数不为零，记录这次运行的实际情况，再另起一条记录换目录重跑后的结果。保留失败记录，不用成功结果覆盖。只写方法、命令和结果，不贴源码、凭据或执行者身份。

## 1. 接手第一天：先复现，再开分支

本机使用 Ubuntu 24.04.5 / WSL 2。开发副本在 `~/projects/AI_compile_homework`。已验证版本：Rust/Cargo 1.91.1、AArch64 GCC 13.3（含静态 libc）、QEMU 8.2.2、Python 3.12.3、NumPy 1.26.4。矩阵重新制备另用数据目录锁定的依赖。新机器需准备 Git LFS、GNU Make 及以上工具。

**后续复测计时期间**，只查看进度。不要在同一工作区切换分支、重建 release、清理 target 或启动另一轮测试。其他电脑可独立复现。

新机器首次获取固定版本：

```bash
git clone --branch a/tensor-v1 https://github.com/NUDTxiongshu/AI_compile_homework.git
cd AI_compile_homework
git switch --detach 0e9162128f2225f45e20915a67e735a095019fd3
git status -sb
```

已有副本先核对 `git rev-parse HEAD` 和 `git status -sb`。如有未提交修改，请使用独立工作目录，不要强制重置。完成基线复现后可从上述提交新建自己的开发分支，例如 `git switch -c b/optimize-v2`。

### 最短验收路径

以下命令从仓库根目录开始。首次构建可能联网下载 Rust 依赖，已有完整缓存时可加 `--offline`。

```bash
cd sysycompiler
cargo build --release --locked
cargo test --bin compiler tensor
python3 -B testbench/semantics/run.py
cd ..
```

再准备快速集。500 份 Caltech 矩阵已经随 Git 提交，不需要重新下载图片。CIFAR 权重和输入另行准备：按 [S/T 使用说明](https://github.com/NUDTxiongshu/AI_compile_homework/blob/0e91621/sysycompiler/testbench/st/README.md) 核对文件和哈希，设置 `CIFAR_DIR` 指向存放原始数组的目录。不要依赖上一台电脑的 D 盘路径。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
make -C datasets/caltech101 test
make test-compare ARGS="--out target/st/quick-$(date +%Y%m%d-%H%M%S)"
make test-regression
```

快速集要使用新的输出目录，核对复用数为 0。若缺少 CIFAR 文件，先修正目录和文件摘要，不能把跳过的样例算作通过。

## 2. A 阶段交付了什么

| 能力 | 接手入口（相对 sysycompiler） | B 可以直接使用的行为 |
|---|---|---|
| 张量语法、图与验证器 | [tensor.rs](https://github.com/NUDTxiongshu/AI_compile_homework/blob/0e91621/sysycompiler/src/frontend/tensor.rs) | 静态 FP32，按行连续存储；输入按声明顺序，最后绑定是唯一可观察输出 |
| 编译期分析 | [analysis.rs](https://github.com/NUDTxiongshu/AI_compile_homework/blob/0e91621/sysycompiler/src/frontend/tensor/analysis.rs) | 图的可达性、使用关系、活跃区间、轴、访存与计算量；分析结果按值编号查询 |
| 图变换入口 | [pass.rs](https://github.com/NUDTxiongshu/AI_compile_homework/blob/0e91621/sysycompiler/src/frontend/tensor/pass.rs) | 默认空管线；每步校验并重算，失败时保留原图 |
| 标量降级 T | [tensor_lower.rs](https://github.com/NUDTxiongshu/AI_compile_homework/blob/0e91621/sysycompiler/src/frontend/tensor_lower.rs) | MatMul 使用 i-j-k，BiasAdd 与 ReLU 各自写回；复用原有优化及 ARM 后端 |
| 实验与调试 | [S/T 框架](https://github.com/NUDTxiongshu/AI_compile_homework/tree/0e91621/sysycompiler/testbench/st) | 同输入、同优化档，对照手写 SysY、自动降级与 NumPy |

目前用独立 `-tensor` 入口，未支持普通 SysY 与张量语句混写。图分析提供融合判断依据，尚未实现融合、分块或 NEON。课程对混写及并行优化的最终要求仍需向老师确认。

## 3. B 如何接入第一个优化

建议从 `MatMul → BiasAdd → ReLU` 开始。先让新 Pass 只报告候选与拒绝原因，确认输出不变后再进行改写。保持原 T 路径不变，给优化单独开关。

1. **判断能否消除中间值。** `use_count` 数的是操作数槽位，`user_count` 数的是不同消费节点。即使只有一个消费者，它也可能读同一结果两次。两项都不统计外部输出，必须另查 `graph.output`。`Candidate` 是提示，不能替代合法性判断。
2. **检查计算顺序。** 对每个输出元素，必须在 K 维归约全部完成后加一次列偏置、再做 ReLU。部分和为 −2、+3 且偏置为零时，正确值为 1；若提前截断负数会变成 3。
3. **通过受控接口改图。** 用 `add_input`、`add_op`、`set_output` 建图。`replace_all_uses` 同时修改输出引用，拒绝异形及前向引用。不要把新节点简单追加到图尾后强行替换更早的使用者。`erase_unused` 只能删无使用者且非输出的计算节点；删除后更大编号减一，旧编号不能继续使用。
4. **重新分析。** `pass::run` 在入口及每步后验证并重算。单个 Pass 内若连续改图，每次编辑后先重新调用 `Graph::analyze()`。`all` 描述整图，`reachable` 只描述最终输出所依赖的部分。原 T 路径仍按整图降级，不要用可达统计冒充实际已删除的计算。
5. **检查共享分支。** 当 P 同时用于 R=relu(P) 和 Q=P+b，最终输出为 R@Q 时，两条分支均有效。应看到 `MultipleUses`，不能因某一条链匹配成功就消除 P。

### 最小手算对照

输入 X[3,5]、W[5,7]、b[7]，输出 relu(X@W+b)。期望输出形状 [3,7]、105 次乘加、21 次偏置加法、21 次 ReLU 比较。两个中间张量各 84 B，合计 168 B；此版本分析的峰值活跃空间为 312 B。峰值计入最后使用端点，临时量排除输入与最终输出。上述字节数是静态估计，不是硬件实测流量。

在 `sysycompiler` 中把 `input.sy` 换成实际张量源文件，执行：

```bash
target/release/compiler -tensor-ir /tmp/graph.txt -tensor-analysis /tmp/cost.txt -tensor -S -o /tmp/t.s input.sy
```

先核对节点、操作数与输出，再检查分析信息，最后看汇编。仅打印图和分析时省略 `-tensor -S -o /tmp/t.s`。不要仅凭优化后的 `-ir` 判断是否生成 SSA：原有优化流程包含 Reg2Mem。

## 4. 已验证结果与在跑实验

| 验收项 | V1.1 已确认结果 | 解释 |
|---|---:|---|
| Rust 张量单测 | 14/14 | 验证、分析、改写与回滚 |
| 复合语义 | 24/24 | 6 例 × S/T × 默认和 -O1；另有 2 个非法形状及分支敏感性检查 |
| 快速集 | 48/48 对，96 次运行 | -O1，复用 0；26 Gram、10 Sobel、10 Gaussian、2 CIFAR |
| 原 SysY 功能回归 | 360/360 | 140 普通 + 40 隐藏，分别跑两档 |
| 全量耗时基线 | 1,504/1,504 对通过 | 1,504 对，完成 3,008 次，单轮 -O1 |

复合语义和快速集的最大绝对误差均为 0。验收要求输出长度与形状正确、数值有限，每个元素满足 `|实际值−参考值| ≤ 1e−4 + 1e−4 × |参考值|`。证据：[96 行快速集结果](https://github.com/NUDTxiongshu/AI_compile_homework/blob/0e91621/sysycompiler/testbench/st/v11-quick.csv) · [统一操作日志](https://github.com/NUDTxiongshu/AI_compile_homework/blob/a/tensor-v1/OPERATIONS.md)。

**全量基线已完成** · 测试版本 `0e91621`，单线程 `-O1` 一轮。1,504 对输入、3,008 次有效运行均通过，最终失败和超时均为 0。与 NumPy 及 S/T 互比的最大绝对误差均为 0。第 52 对运行时中断，续跑保留前 51 对同轮结果，没有重复计数。

| 累计耗时 | 手写 S | 自动降级 T |
|---|---:|---:|
| 核心计算 | 1,380.327 秒 | 1,425.356 秒 |
| QEMU 执行 | 1,410.794 秒 | 1,455.329 秒 |

配对端到端累计 3,373.452 秒（约 56 分 13 秒）。T 核心计算比 S 多 45.029 秒，约 3.26%。单轮模拟器测量只作后续同环境对照。B 接手时保留 T 作为参照，先验证 T0，再逐项开启融合和分块。

[分类汇总与复现方法](https://github.com/NUDTxiongshu/AI_compile_homework/blob/4c6ec1b73e91a8a8d102c756949bd10f671c8b42/sysycompiler/testbench/st/v11-full.md) · [逐例 CSV](https://github.com/NUDTxiongshu/AI_compile_homework/blob/4c6ec1b73e91a8a8d102c756949bd10f671c8b42/sysycompiler/testbench/st/v11-full.csv) · [统一操作日志](https://github.com/NUDTxiongshu/AI_compile_homework/blob/4c6ec1b73e91a8a8d102c756949bd10f671c8b42/OPERATIONS.md)

**全量基线的读取方式。** 500 份 Gram、500 份 Sobel、500 份 Gaussian 和 4 份 CIFAR。图像滤波先展开成矩阵，当前计时对象是矩阵乘法；CIFAR 的纯乘法不能代替融合链验证。运行记录来自 0e91621。以下命令只查看本机本轮进度：

```bash
cd ~/projects/AI_compile_homework
watch -n 2 make -s progress REPORT_ARGS='--out target/st/v11-full-0e91621-1904'
```

若显示 quick 或其他目录，先核对参数。`make full` 仅预览。确需独立复跑时，在原测试结束后使用新目录：

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 /usr/bin/time -v make test-compare ARGS="--suite full --mode O1 --repeat 1 --out target/st/full-$(date +%Y%m%d-%H%M%S)"
```

汇总前检查每个 ID 都有 S 和 T 两条有效结果，输入摘要相同，明确失败、补跑和复用数。内核时间用于同环境比较；QEMU 时间还含模拟运行开销，端到端时间还包括编译和数据处理。单轮只能作为基线，不能推断稳定加速，更不能等同 ARM 真机性能。

## 5. 下一阶段的对照和回退

先复现 T，再加入默认调度的 Loop IR 路径 T0，与 T 对比隔离降级方式变化。然后分别增加仅融合 F、仅重排分块 L、两者同时开启 FL。只对确实存在可融合链的程序评价融合；给 C 保留连续 j 轴、步长、边界和标量回退信息。NEON 交由 C 验证。

| 现象 | 优先排查 |
|---|---|
| 图验证失败或输出引用错误 | 退回空 Pass 列表，检查节点重编号、输出保护和重复使用边 |
| 纯乘法通过但复合链错误 | 查偏置是否按列、是否重复加、ReLU 是否过早，重跑语义集 |
| 快速集几乎瞬间通过 | 核对复用数，指定从未用过的输出目录 |
| 更换机器后找不到输入 | 检查开发分支、500 份矩阵校验、CIFAR_DIR 与输入文件摘要 |

需要隔离比对时，在仓库根目录执行 `git worktree add --detach ../tensor-v11-base 0e91621`，在新目录独立构建，不覆盖当前工作。后续操作继续追加到仓库根目录的统一日志，按北京时间记录方法、命令、参数、耗时、结果与异常处理。交接文档只维护当前有效结论和证据入口。
