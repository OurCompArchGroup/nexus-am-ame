# llama-bench-am

Replay a `llama-bench` graph on one RISC-V hart. The host exports the graph
from Qwen3-0.6B metadata. The bare-metal scheduler runs it on `ggml-xsai`
and the CPU, using a freestanding build of `xsai-blas`.

Use a dense layer to check numerical accuracy and dispatch. Use the full
zero-weight graph to estimate prefill cycles. Neither run loads trained
weights, boots Linux or measures text generation.

## Requirements

Run the examples in Bash from the `xsai-env` root. In a fresh checkout,
run `make xsai-software-init` to fetch the dependencies. Set `LLVM_HOME` to
an LLVM installation with Zames and Zmasync support and `RISCV` to a GNU
toolchain containing `sysroot`. The host needs a C++ compiler, CMake,
Python 3 and NumPy. The default metadata file is
`firmware/riscv-rootfs/apps/llama.cpp/models/qwen3_0.6b_q8.gguf.om`.

## Check one layer

```bash
source env.sh
set -eo pipefail
mkdir -p build
for fmt in channel tensor group; do
    make -j8 llama-bench-am WEIGHTS="$fmt" 2>&1 | tee "build/layer-$fmt.log"
done
```

The parent target selects `PP=256 TG=0 KV=xsai SCOPE=layer FIXTURE=dense`
with no warm-up and one repetition. The three weight formats differ in
where they apply a scale:

| `WEIGHTS` | Scale granularity |
| --- | --- |
| `channel` | One per output channel |
| `tensor` | One for the weight tensor |
| `group` | One per block of 32 values (Q8_0) |

`host/oracle.py` generates nonzero inputs and reference outputs. The simulator
runs with `--verify`. Check `DIFF` for numerical errors, `SCHEDULE` for graph
splits, and `COMPUTE` and `ROUTE` for actual GEMM dispatch. Look for the final
`llama-bench-am PASS`; a successful simulator exit alone does not prove AME ran.

The default `MATRIX` record should show `rows=128 core=DefaultMatrixConfig`
and `pe=8` (an 8×8 array). `ROWS` sets the BLAS tile size. Changing it to 64
does not select different hardware. `DefaultMatrix2TopsConfig` uses a 4×4 array.

## Replay all 28 layers

Keep the layer logs and build directories from the previous step:

```bash
app=nexus-am/apps/llama-bench-am
make -j8 -C "$app" check PP=256 TG=0 RTL_CONFIG=DefaultMatrixConfig ROWS=128 \
    KV=xsai WEIGHTS=channel SCOPE=model FIXTURE=zero WARMUP=0 REPS=1 \
    2>&1 | tee build/model.log
python3 -B "$app/host/test_replay.py" build/layer-{channel,tensor,group}.log build/model.log
```

The checker compares `--zero-matrix-stores` and `--verify` runs. Use the
`MEASURE` cycles for the model graph, not the simulator total or host wall
time. Estimated tokens/s = `256 × TPS_MHZ × 1,000,000 / model_cycles`.
`TPS_MHZ` defaults to 2000. This is a simulation at an assumed clock, not
a board measurement. Multiplying a single layer by 28 omits operations at
the start and end of the graph.

`host/test_replay.py` verifies artifact hashes and checks that corrupted
timings, routes and numerical results are rejected. If you change the clock
or hardware profile, pass the matching `--tps-mhz` or `--rtl-config` to this
script. For older `CORE=minimal` logs, use `--rtl-config minimal`.

## Build options

When calling `make -C "$app" check` directly, specify the workload as in the
example above. Override `LLAMA`, `BLAS`, `MODEL` or `MODEL_SRC` with absolute
paths to use other source trees or model metadata. `XSAI_PERF_SIM` selects
a prebuilt simulator; the ISA check still needs `MODEL_SRC/tests/isa.S`.
Do not run parallel builds in the same `OUT` directory.

The firmware target supports only the following workload:

```bash
make -j8 -C nexus-am/apps/llama-bench-am image FIRMWARE=1 \
    PP=256 TG=0 ROWS=64 KV=xsai FIXTURE=dense WEIGHTS=channel \
    SCOPE=layer FUSED_Q8=0 EXPOSE_GLU=0 WARMUP=0 REPS=1
```

This produces `build/*-firmware/llama-bench-am.bin` under the app directory.
It does not upload the image or start hardware.

## Source layout

| Directory | Responsibility |
| --- | --- |
| `host/` | Graph exporter, fixtures, manifests, result checks and tests |
| `include/` | Graph format shared by the exporter and target |
| `src/` | Target entry points, scheduler, operators, runtime and linker script |
| `mk/` | CPU and XSAI build rules included by the app Makefile |
