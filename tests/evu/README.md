# EVU guest software

The XSAI EVU executes custom0 vector instructions with a private register file. Ordinary XSAI builds leave it disabled. Choose matching RTL and NEMU profiles for these programs.

| XSAI configuration | NEMU options in addition to `CUSTOM_EVU=y` |
| --- | --- |
| `DefaultExternalVectorMatrixConfig` | Base profile |
| `MatrixOperandExternalVectorMatrixConfig` | `CUSTOM_EVU_MATRIX_OPERANDS=y` |
| `PackedE4M3ExternalVectorMatrixConfig` | `CUSTOM_EVU_MATRIX_OPERANDS=y` and `CUSTOM_EVU_PACKED_E4M3_PRODUCT=y` |

## Build and run

From the nexus-am root, set `LLVM_HOME` to the RISC-V LLVM installation. Programs using CUTE need LLVM with the `zames` and `zmasync` extensions. Set `NOOP_HOME` to the built XSAI checkout and `NEMU_HOME` to the checkout containing the matching shared reference.

```sh
export AM_HOME="$PWD"
make -C apps/evu-vector-add ARCH=riscv64-xs TOOLCHAIN=LLVM
make -C tests/evu ARCH=riscv64-xs TOOLCHAIN=LLVM NAME=vector_add_evu_test
"$NOOP_HOME/build/emu" --diff "$NEMU_HOME/build/riscv64-nemu-interpreter-so" \
  -i "$AM_HOME/tests/evu/build/vector_add_evu_test-riscv64-xs.bin" -C 100000000
```

The [vector-add app](../../apps/evu-vector-add/main.c) adds 150 FP32 values using a full vector and a shorter final vector. [EVU intrinsics, CSR helpers and kernels](../../libs/evu/include) are shared through `LIBS += evu`. The [sync runtime](../../libs/evu/src/evu_sync.c) owns sync1 and drains outstanding EVU work. Matrix helpers use sync0. Synchronize the producer before handing its output to a different engine. Concurrent writers need separate 64-byte cache lines for partial stores.

| Test | Checks |
| --- | --- |
| `vector_add_evu_test`, `rvv_math_evu_test` | Arithmetic, returned VL, masks, tails and flags |
| `csr_context_evu_test`, `virtual_memory_evu_test` | Context state and precise memory faults |
| `matrix_operand_evu_test`, `matrix_operand_trap_evu_test`, `packed_e4m3_evu_test` | Optional capability bits, instruction modes and illegal descriptors |
| `sync_isolation_evu_test`, `matrix_evu_sync_test`, `fp8_matrix_tiles_evu_test` | Sync across translation units and memory handoff between CUTE and EVU |

The five-case matrix operand regression runs the same guest on RTL and NEMU and checks the completion and store counts.

```sh
bash tests/evu/scripts/check_native_arithmetic_emu.sh \
  "$NOOP_HOME/build/emu" "$NEMU_HOME/build/riscv64-nemu-interpreter-so" "$PWD/tests/evu/build/logs"
```

## Optional workload fixtures

The FP8 dispatch smoke uses generated synthetic inputs on the packed profile.

```sh
fixture="$AM_HOME/tests/evu/build/dispatch-fixture"
python3 tests/evu/scripts/generate_fp8_dispatch_smoke.py "$fixture"
make -C tests/evu ARCH=riscv64-xs TOOLCHAIN=LLVM NAME=fp8_dispatch_evu_test CUTE_FIXTURE_DIR="$fixture"
```

Model-specific guests can use their original tensor fixtures through the directory options in the [Makefile](Makefile). Input generators and log checkers live under [scripts](scripts); a basic vector-add build needs only the AM toolchain.
