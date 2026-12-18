# C 阶段性能优化交付 · V3.1

**代码版本**　分支 `c/neon-v3`，本轮实现 `6f9855d`，V3.0 编译器 `47a244f`。本机 WSL 2 Ubuntu 26.04.1 已完成配置。正式结果为 QEMU AArch64 用户态模拟数据。

在原计划的 10 个形状上，对每个形状分别计算 V3.0 耗时中位数与新版之比，再取等权几何平均。严格模式 V 获得 **1.093×** 加速，等效耗时降低 8.5%，其中 10/10 个形状的中位数下降。允许乘加收缩的 VF 获得 **1.206×** 加速，等效耗时降低 17.1%，其中 10/10 个形状的中位数下降。3 个 Caltech 样例另列，未计入上述平均值。

## 如何选择

- 要保留旧版乘法、加法分开舍入的行为，用 `-tensor-opt v`。本轮 86 项校验最大绝对误差 0。
- 允许乘加收缩时用 `-tensor-opt vf`。最大绝对误差 2.28882×10⁻⁵，满足计划中的逐元素容差。尾列继续用标量实现。
- 做消融实验时，纯 MatMul 的标量分块对照为 `-tensor-opt l`，融合模型的对照为 `-tensor-opt fl`。为兼容 A 阶段，`-tensor` 仍选择原始 T。

## 使用边界与回退

V3.1 的向量路径限于编译器已验证的静态 FP32 张量和连续、独立的输出列。N 小于 4 或缺少向量化所需证明时走标量路径。VF 不保证与 V 逐位一致。若精度要求不允许乘加收缩，请使用 V。需要完全关闭向量化时可用 L 或 FL。上一版可复核的严格向量实现为 47a244f，源码随包提供。

## 在桌面项目中运行

打开 WSL 后执行。下面的指令会先跑 7 列演示，再用 128 阶方阵展示分组和 FMLA。若目录中还没有 target/release/compiler，请先执行 cargo build --release --locked。

~~~bash
cd /mnt/c/Users/26379/Desktop/project/AI_compile_homework/sysycompiler
bash testbench/stage_c/demo.sh
echo 'tensor X[128][128]; tensor W[128][128]; tensor Y[128][128] = X @ W;' > target/wide.sy
target/release/compiler -O1 -tensor-opt vf -S -o target/wide.s -loop-ir target/wide.loop target/wide.sy
grep 'groups=' target/wide.loop
grep -E 'ld1r|fmla' target/wide.s
~~~

预期 `groups=8` 和 `fma_contract=true`。每次 K 更新用一次广播驱动 8 个四路累加器，生成 8 条 fmla。换成 v 后得到分开的 fmul 和 fadd。

## 从交付包复现

在 WSL Linux 文件系统中解压 `SysY-AI-V3.1.tar.gz` 并进入 `SysY-AI-V3.1`。新机器需安装 build-essential、rustc、cargo、gcc-aarch64-linux-gnu、libc6-dev-arm64-cross、qemu-user、python3-numpy，首次构建需网络或 Cargo 依赖缓存。

~~~bash
sha256sum --quiet -c SHA256SUMS
python3 -B evidence/check_results.py
bash sysycompiler/testbench/stage_c/reproduce.sh
~~~

交付包中 `baseline-v30/` 只含旧编译器的构建源码。复现脚本会编译两版，也可通过 V30_COMPILER 指向已有 V3.0 编译器。新记录位于 sysycompiler/target/stage_c/ 时间戳子目录。

## 验收与材料

29 项 Rust 测试、A 的 24 次语义运行、B 的 260 次标量运行、172 次 V/VF 数值和汇编校验、360 项 SysY 功能回归通过。13 个形状共 103 组配置，3 轮预热、10 轮正式交错运行。正式计时驱动使用单线程，稳态计时包含输出消费与最后一次一致性核对。全部结果均经 NumPy 校验。

|材料|位置|
|---|---|
|完整报告与图表|SysY-AI-V3.1.html、doc/项目报告-V3.1.md|
|个人报告|doc/C阶段技术细节与报告第三章-V3.1.md|
|证据复核|evidence/check_results.py、evidence/recheck.log|
|原始数据|evidence/bench/raw_samples.csv、summary.csv|
|代码与数值证据|evidence/bench/bin/ 每个子目录含各组 .sy、.s、.npy 和共同的 inputs.npz|
|精度与回归|evidence/neon_checks.csv、regression.log、verify31.log、verifyb.log、test2.log|
|仓库冻结摘要|sysycompiler/testbench/stage_c/v31_results/|

交付包精简了与本轮无关的数据和编译缓存。Caltech 只包含本次使用的第一个矩阵及清单。第一章依据 A 的交接文档整理，第二章保留原稿，第三章替换为本轮新版实测。
