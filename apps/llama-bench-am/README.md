# llama-bench-am：单核 GGML 图回放

主机运行 `llama-bench`，按 Qwen3-0.6B 模型元数据导出计算图。裸机程序在
`ggml-xsai` 和 CPU 间调度，链接同一份 `xsai-blas` 源码的裸机版本。
这里测的是合成输入下的图执行，不包括 Linux、读取真实权重或文本生成。

## 单层数值检查

在已初始化的 `xsai-env` 根目录运行。需要支持 Zames/Zmasync 的
`LLVM_HOME`、含 sysroot 的 GNU 工具链 `RISCV`、主机 C++ 编译器、
CMake、Python 3 和 NumPy。首次在干净的父仓中用 `make xsai-software-init`
取所需子模块。默认模型模板为 rootfs 的 `models/qwen3_0.6b_q8.gguf.om`。

```sh
source env.sh
mkdir -p build
set -eo pipefail
for fmt in channel tensor group; do
    make -j8 llama-bench-am WEIGHTS="$fmt" \
        2>&1 | tee "build/layer-$fmt.log"
done
```

默认硬件是 `RTL_CONFIG=DefaultMatrixConfig`，`MATRIX` 日志应包含
`rows=128 core=DefaultMatrixConfig` 和 `pe=8`。`ROWS=128` 是 BLAS 软件分块；
单独调成 64 不会改变硬件配置。`DefaultMatrix2TopsConfig` 为 4×4 PE，不等价。
顶层入口固定 `PP=256 TG=0 KV=xsai SCOPE=layer FIXTURE=dense`，
不预热，执行一次。`channel` 按输出通道缩放，`tensor` 共用一个权重尺度，
`group` 使用每 32 个元素一组的 Q8_0。三者不能只换名字来比较。
`oracle.py` 生成非零输入和参考结果，模拟器用 `--verify` 执行矩阵运算。
检查 `DIFF`、`SCHEDULE`、`COMPUTE`、`ROUTE` 和最终的 `llama-bench-am PASS`。
仅看到模拟器正常退出不能证明算子走了 AME。

## 整图回放

```sh
app=nexus-am/apps/llama-bench-am
make -j8 -C "$app" check PP=256 TG=0 RTL_CONFIG=DefaultMatrixConfig ROWS=128 KV=xsai \
    WEIGHTS=channel SCOPE=model FIXTURE=zero WARMUP=0 REPS=1 \
    2>&1 | tee build/model.log
python3 -B "$app/test_replay.py" build/layer-{channel,tensor,group}.log build/model.log
```

整图执行全部 28 层，使用零权重。检查器对比 `--zero-matrix-stores` 和
`--verify` 两次回放。看 `MEASURE` 的图内周期，不要用模拟器运行耗时。
`TPS_MHZ` 默认 2000，换算为 `256 × TPS_MHZ × 10^6 / 整图周期`。
这是给定频率的仿真估计，不是板端实测；单层周期也不包含整图的首尾算子。
`test_replay.py` 在本地复核产物哈希，并测试篡改路由、计时、数值等字段会被拒绝。
运行前保留原构建目录；更换频率后用 `--tps-mhz` 指定相同值。默认检查
`DefaultMatrixConfig`；其他硬件用 `--rtl-config` 指定，旧的 `CORE=minimal`
日志需显式传 `--rtl-config minimal`。

## 更换输入和构建固件

直接在应用目录调用 `make check` 时，可用绝对路径设置 `LLAMA`、`BLAS`、
`MODEL` 和模拟器源码 `MODEL_SRC`，或用 `XSAI_PERF_SIM` 指定已编译的
可执行文件。ISA 自检仍需 `MODEL_SRC/tests/isa.S`。同一输出目录不要并发构建。

```sh
make -j8 -C nexus-am/apps/llama-bench-am image FIRMWARE=1 \
    PP=256 TG=0 ROWS=64 KV=xsai FIXTURE=dense WEIGHTS=channel \
    SCOPE=layer FUSED_Q8=0 EXPOSE_GLU=0 WARMUP=0 REPS=1
```

固件只支持上述配置。`image` 生成 `build/*-firmware/llama-bench-am.bin`，
不会自动上传或启动硬件。
