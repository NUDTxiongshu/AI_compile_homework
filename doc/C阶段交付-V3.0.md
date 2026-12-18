# SysY-AI 第三部分交付说明 · V3.0

**交付版本**　`c/neon-v3` 分支，代码提交 `47a244f9c32e301d75a79304c15a6842174e4159`，接手版本 `05f8d8c`。项目目录为 `C:\Users\26379\Desktop\project\AI_compile_homework`。V 是显式开启的单线程 ARMv8-A NEON 路径。

本轮 10 个形状中，V 的耗时中位数均低于同分块标量组，增量加速比为 1.03–1.09×。相对手写 SysY（S）为 1.28–1.37×，相对默认张量降级（T）为 1.32–1.46×。 结果来自 QEMU 用户态模拟，覆盖方阵、奇数边界、全连接层和两层 MLP。每种配置都使用同一轮重新测得的对照数据。

## 1　复现入口

本机 WSL 2 Ubuntu 26.04.1 已配置 Rust/Cargo 1.93.1、GCC 15.2.0 AArch64 交叉工具链、静态 libc、QEMU 10.2.1、Python 3.14.4 和 NumPy 2.3.5。推荐在 WSL Linux 文件系统中解压源码包，进入 `SysY-AI-V3` 根目录运行。新机器的安装命令见包内 README.md。

~~~bash
sha256sum --quiet -c SHA256SUMS
python3 -B evidence/check_results.py
bash sysycompiler/testbench/stage_c/demo.sh
bash sysycompiler/testbench/stage_c/reproduce.sh
~~~

前两条检查冻结记录，后两条分别运行课堂演示和全套评测。若从桌面仓库直接运行，在 WSL 进入 `/mnt/c/Users/26379/Desktop/project/AI_compile_homework` 后执行最后两条。Windows 挂载盘的构建和文件访问可能更慢。完整记录放入 `sysycompiler/target/stage_c/<时间戳>/`。初次执行需要可用的 Cargo 依赖缓存或网络连接。

## 2　课堂演示

1. 说明 `fc.sy` 的输入为 X[3,5]、W[5,7]、b[7]，演示脚本把同一份数据送入两个独立的 AArch64 可执行文件。
2. 展示 `v.loop` 中的 `main=[0..4) tail=3`。在 `v.s` 中找到 `ld1r`、`ldr q`、`fmul v`、`fadd v`、`fmax v`、`str q` 与处理后三列的 `fmul s`。
3. 两个程序均应打印 PASS。第 2 行的负值被 ReLU 置零，第 3 行涵盖三个非零的归约项。预期输出如下。
4. 打开第三章表 3-2，纯 MatMul 看 L/V，FC 和 MLP 看 FL/V，再对照表 3-3 的临时缓冲和栈访问。

~~~text
0 3 2 4 7 3 8
0 0 0 0 0 0 0
1 5 4 6 9 5 10
~~~

## 3　编译开关与回退

以下命令从 `sysycompiler/` 执行。用 `-tensor-tile 1,4,1` 可强制跨 K 块；Tj 必须是 4 的倍数。

~~~bash
cargo build --release --locked
target/release/compiler -O1 -tensor-opt v -S -o target/v.s -ir target/v.ir -loop-ir target/v.loop testbench/stage_c/fc.sy
target/release/compiler -O1 -tensor-opt fl -S -o target/fl.s testbench/stage_c/fc.sy
python3 -B testbench/stage_c/verify_neon.py --out target/neon-check
~~~

V 复用 FL 的图融合和分块，只在连续、四路、独立写入条件满足时生成向量叶函数。N 小于 4 或条件不满足时走标量。FL 为 B 的标量回退，`-tensor` 为 A 的 T 基线。保持原始浮点计算顺序，未开启 FMLA。当前范围是静态 FP32、行优先、矩阵乘、列偏置与 ReLU；向量 SSA 限于编译器生成的无嵌套调用区域。

## 4　验收记录

|项目|通过情况|核对内容|
|---|---|---|
|Rust 单测|27/27|含向量门控、两个 16 字节溢出槽|
|A 语义集|24/24|另有 2 个非法形状、2 项分支敏感性检查|
|B 标量集|260/260|另有 4 个拒绝用例和 IR 契约检查|
|V 端到端|70/70|58 次生成 NEON，12 次回退，另有 2 个非法形状，最大绝对误差 0|
|原 SysY|360/360|默认与 -O1 各 140 项普通、40 项隐藏，新增失败 0|
|正式计时|62 个配置全部通过|186 次预热、620 次正式，共 806 个样本|

每个形状使用同一套输入，3 轮预热、10 轮正式交错执行。误差门槛为 `1e-4 + 1e-4 × |参考值|`，出现非有限值立即失败。基线数据另存，性能表使用 V3 同轮数据。压缩包包含完成本次验收所需的编译器源码和功能用例，仓库中的大规模图像矩阵与历史性能数据另行保留。

## 5　文件定位

|用途|相对路径|
|---|---|
|编译入口与三处向量降级|sysycompiler/src/main.rs、sysycompiler/src/frontend/loop_lower.rs|
|向量定义与 NEON 选择|sysycompiler/src/frontend/ir/vector.rs、sysycompiler/src/backend/neon.rs|
|复现、演示、向量校验|sysycompiler/testbench/stage_c/|
|同轮对照驱动|sysycompiler/testbench/stage_b/bench.py 的 --neon 参数|
|仓库内冻结摘要|sysycompiler/testbench/stage_c/v3_results/|
|压缩包完整证据|evidence/v3/run.log、regression.log、neon_checks.csv、bench/summary.csv、bench/raw_samples.csv|
|每组源程序、汇编、实际输出和输入|evidence/v3/bench/bin/ 下的用例目录|
|报告|包内 SysY-AI-V3.html、doc/项目报告-V3.0.md、doc/C阶段技术细节与报告第三章.md|

第一章由 A 交接稿和代码整理，第二章沿用 B 的原稿，第三章记录本次实现和复测。A、B 原始交接材料在包内 doc/ 保存，便于核对历史版本。
