# Tensor V1.1 交接

在 Ubuntu 24.04 仓库根使用 Rust/Cargo、Python 3.11+、NumPy、AArch64 GCC 静态库和 qemu-aarch64。快速集另需设置 CIFAR_DIR，见 [S/T 验收](st/README.md)。[操作日志](../../OPERATIONS.md) 统一使用北京时间，逐例原始数据另存。

## 接手先读：从统一操作日志确认基线

B 同学，第一次运行前，请打开仓库根目录的 **[OPERATIONS.md（A、B、C 共用的操作日志）](../../OPERATIONS.md)**。先从末尾往前找最近一次成功记录，核对提交号、命令和输出目录，再按日期从前往后看问题是怎样解决的。网页只显示已推送的记录；正在运行的实验以运行机器的进度和结果为准。

| 要解决的问题 | 在日志里搜什么 | 接手时怎么判断 |
|---|---|---|
| 为什么只有 500 份数据？ | `selected.txt`、`500` | 9,145 是转换前的全量清点数。现在按固定名单核对 450 份列对齐和 50 份尾列样例，不要重新抽样。 |
| 改图前要复现哪些结果？ | `MultipleUses`、`24/24`、`48`、`360` | 分别核对共享分支、复合语义、快速集和原 SysY 回归。快速集通过不能代替融合语义验证。 |
| 哪一条记录能作性能基线？ | `全量基线`、`0e91621`、`v11-full-0e91621-1904` | 先找启动命令，再找同一目录的完成记录和逐例 CSV。必须确认 1,504 对 S/T 的覆盖、失败与复用数。只有启动记录时写“待核验”，不能拿 48 对快速集耗时代替。 |

### 从第一次复现开始续写

在自己的开发分支上，按北京时间从早到晚向根目录同一份日志追加。运行前记下 `git rev-parse HEAD`；运行后先用 `git diff -- OPERATIONS.md` 检查脚本自动写入的记录，只补缺项。逐例数据放 CSV，在日志里用仓库相对路径引用。提交时把日志和对应改动一起提交，合并时按时间保留双方记录。

**填写模板（用实测值替换方括号）：** [日期 时间到秒 +08:00]｜为了[目的]，在[相对目录]基于[提交号]执行[完整命令和参数]，使用[输入清单及摘要]，结果存放于[相对路径]。耗时[秒]，通过[数量]，失败[数量]，复用[数量]，最大误差[数值]。异常及处理：[首个失败用例、原因、处理方法]。

例如首次复现 T 组时，使用新的输出目录，核对 48 对输入摘要和复用数。若复用数不为零，记录这次运行的实际情况，再另起一条记录换目录重跑后的结果。保留失败记录，不用成功结果覆盖。只写方法、命令和结果，不贴源码、凭据或执行者身份。

## 复现

```bash
cd sysycompiler
cargo test --bin compiler
python3 -B testbench/semantics/run.py
target/release/compiler -tensor-ir /tmp/graph.txt -tensor-analysis /tmp/cost.txt -tensor -S -o /tmp/t.s input.sy
make test-compare ARGS="--out target/st/new-check"
make test-regression
```

将 input.sy 换成静态张量源文件。只查看图与分析可省去 -tensor -S -o /tmp/t.s。快速集指定未用过的输出目录，以免复用旧结果。make full 只预览。

## B 接口与回退

输入按声明顺序读取，FP32 连续行优先，支持一、二维。最后绑定是唯一输出，可指向早期值。独立 -tensor 入口支持张量程序；与普通语句混写不在此版本内。
在 src/frontend/tensor/pass.rs 查看只读示例。pass::run 以空列表为默认；每个 Pass 接收可变 Graph 和输入 Analysis，返回 Result。入口及各步结束验证并重算，任一步失败保留原图。若在一个 Pass 内连续决策，编辑后先重新 analyze。
用 add_input、add_op、set_output 构图。replace_all_uses 替换全部槽位和输出，拒绝异形及前向引用；erase_unused 仅删除无使用者的非输出计算，之后更大的 ID 减一。use_count 计槽，user_count 计不同消费者，均不包含输出。仅一个槽且不是输出才考虑消除；Candidate 仅为提示。共享 P 的两支最终参与 R@Q，P 必须保留。
all 为原 T 全图，reachable 为输出闭包。最后使用含端点，输出外部读取位置为节点数。临时量排除输入与输出。3×5×7 加偏置和 ReLU：105 MAC、168 B 临时、312 B 峰值活跃。逻辑字节不是硬件流量。
保留原 T 逐算子写回与 i-j-k 次序；接入新 Pass 后先以空列表复验，失败时停止发布并回退空列表。必要时用 git worktree add --detach ../tensor-base 374247d 单独构建旧 T。

## 验收结果

Rust 14/14；双档 S/T 6×4 共 24 次 QEMU、2 个非法形状和 2 个分支敏感性检查通过。基线与集成版均通过。另有 [快速集原始结果](st/v11-quick.csv) 48 对 O1、复用 0，和原回归 360/360。两套张量测试最大绝对误差为 0，要求有限、形状一致、逐元素误差不超过 1e-4 + 1e-4 × |参考值|。单轮仅供正确性复核。

## V1.1 全量基线

**全量基线已完成** · 测试版本 `0e91621`，单线程 `-O1` 一轮。1,504 对输入、3,008 次有效运行均通过，最终失败和超时均为 0。与 NumPy 及 S/T 互比的最大绝对误差均为 0。第 52 对运行时中断，续跑保留前 51 对同轮结果，没有重复计数。

| 累计耗时 | 手写 S | 自动降级 T |
|---|---:|---:|
| 核心计算 | 1,380.327 秒 | 1,425.356 秒 |
| QEMU 执行 | 1,410.794 秒 | 1,455.329 秒 |

配对端到端累计 3,373.452 秒（约 56 分 13 秒）。T 核心计算比 S 多 45.029 秒，约 3.26%。单轮模拟器测量只作后续同环境对照。B 接手时保留 T 作为参照，先验证 T0，再逐项开启融合和分块。

[分类汇总与复现方法](https://github.com/NUDTxiongshu/AI_compile_homework/blob/4c6ec1b73e91a8a8d102c756949bd10f671c8b42/sysycompiler/testbench/st/v11-full.md) · [逐例 CSV](https://github.com/NUDTxiongshu/AI_compile_homework/blob/4c6ec1b73e91a8a8d102c756949bd10f671c8b42/sysycompiler/testbench/st/v11-full.csv) · [统一操作日志](https://github.com/NUDTxiongshu/AI_compile_homework/blob/4c6ec1b73e91a8a8d102c756949bd10f671c8b42/OPERATIONS.md)

[完整交接文档](../../docs/A阶段交接-V1.1.md)
