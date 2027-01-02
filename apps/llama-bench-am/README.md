# llama-bench-am

Replay a `llama-bench` graph on one RISC-V hart. The host exports the graph
from Qwen3-0.6B metadata. The bare-metal scheduler runs it on `ggml-xsai`
and the CPU, using a freestanding build of `xsai-blas`.

Use a dense layer to check numerical accuracy and dispatch. This does not
load trained weights, boot Linux or measure text generation.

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
app=nexus-am/apps/llama-bench-am
for fmt in channel tensor group; do
    make -j8 -C "$app" check PP=256 TG=0 SCOPE=layer FIXTURE=dense WEIGHTS="$fmt" \
        RTL_CONFIG=DefaultMatrix2TopsConfig 2>&1 | tee "build/layer-$fmt.log"
done
```

The app and parent target default to `PP=256 TG=0 KV=xsai SCOPE=model
FIXTURE=zero`. Select the dense layer explicitly. The three weight formats
differ in where they apply a scale:

| `WEIGHTS` | Scale granularity |
| --- | --- |
| `channel` | One per output channel |
| `tensor` | One for the weight tensor |
| `group` | One per block of 32 values (Q8_0) |

`host/oracle.py` generates nonzero inputs and reference outputs. The simulator
runs with `--verify`. Check `DIFF` for numerical errors, `SCHEDULE` for graph
splits, and `COMPUTE` and `ROUTE` for actual GEMM dispatch. Look for the final
`llama-bench-am PASS`; a successful simulator exit alone does not prove AME ran.

The app defaults to `DefaultMatrix2TopsConfig` (`MATRIX`: `rows=128 pe=4`).
The parent wrapper may pass a different preset; specify it explicitly there.
`ROWS` sets the software tile, not the physical row count. Dense replay
includes reference work inside the measured interval (including an extra
V projection when checking the direct V write). Do not use it to rank
optimized implementations by throughput.

## Recheck the layer logs offline

Keep the layer logs and build directories from the previous step:

```bash
app=nexus-am/apps/llama-bench-am
python3 -B "$app/host/test_replay.py" --rtl-config DefaultMatrix2TopsConfig \
    build/layer-{channel,tensor,group}.log
```

Use `MEASURE stage=pp256 part=layer` for layer cycles, not the simulator
total or host wall time. Do not extrapolate full-model throughput. GEMM
samples can differ from projection counts: shared projections bypass the
generic GEMM path, and a panelized SwiGLU records one sample per panel.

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

## One bare-metal image

The app always starts on hart 0. Other harts park before touching the stack,
TLS or UART. `AM_BOOT` reports physical matrix geometry and the linked RAM
window. `XSAI llama-bench-am PASS` is the single guest completion line,
after the workload and KV checks. The host still checks the simulator trap,
matrix counters and workload independently.

Remove `FIRMWARE=0` or `FIRMWARE=1` from old commands and the environment.
Both are rejected so that an old recipe cannot silently change the memory
layout. For the old dense smoke workload use `SCOPE=layer FIXTURE=dense
ROWS=64 FUSED_Q8=0` on a compatible target. `FUSED_Q8=1` (default) enables
activation sharing and eligible projection fast paths; `0` disables them,
not AME. Use a `ggml-xsai` revision supporting both paths.

`PRELOAD_MIB` sets the linker RAM limit, device pool and simulator RAM
together. The window starts at `0x80000000` and must cover the live arena
and zero-filled regions, not just the bytes in the raw image.

| Workload | Default MiB | Allowed MiB |
| --- | ---: | --- |
| `layer/dense` | 1024 | 1024 or 2048 |
| `layer/zero`, `model/zero` (include the vocabulary head) | 2048 | 2048 |
| `kernel`, `op` | 2048 | 1024 or 2048 if the workspace fits |

The small layout has a 64 MiB device pool, the large one 864 MiB. Keep the
same image, input, hardware preset and RAM window for a cross-platform check.
Use the verified log and unchanged build directory from **Check one layer**:

```bash
python3 -B "$app/host/test_config.py" -v
python3 -B "$app/host/test_replay.py" --loader-mib 1024 build/layer-channel.log
```

`image` builds `build/*/llama-bench-am.bin`; `check` also runs PSIM. No
command above uploads anything. Preflight rejects mismatched or legacy
layouts and prints the verified binary path, SHA-256 and success marker.
For an authorized Z1 run use that exact binary with `--zero-mib 1024
--success 'XSAI llama-bench-am PASS'`. Append `--uart <log>` to the replay
command to verify its receipt, timings and dispatch against PSIM. Without
`--uart` the UART controls are synthetic, not hardware evidence. Omit
`--loader-mib` for offline review of archived logs.

## Source layout

| Directory | Responsibility |
| --- | --- |
| `host/` | Graph exporter, fixtures, manifests, result checks and tests |
| `include/` | Graph format shared by the exporter and target |
| `src/` | Target entry points, scheduler, operators, runtime and linker script |
| `mk/` | CPU and XSAI build rules included by the app Makefile |
