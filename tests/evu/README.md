# EVU instruction tests

One self-checking guest runs the following groups on an EVU-enabled XSAI.

| Group | Datatype | Operations |
| --- | --- | --- |
| Arithmetic | I8, I16, I32 | add, sub, mul |
| | FP16, FP32 | add, sub, mul, div |
| | BF16 | add, mul |
| | Packed E4M3FN | multiply to FP32 when EVCAP bit 37 is set |
| Reduce | I8, I16, I32 | sum, signed min/max, and/or/xor |
| | FP16, FP32 | sum, min, max |
| Shuffle | 8-, 16-, 32-bit elements | slide up/down, vector-index and immediate gather |
| SFU | FP16, FP32 | exp2, sqrt, rec7, rsqrt7, plus their FP32 element-zero forms |

The arithmetic group also adds 150 FP32 elements using the returned VL and checks
the ten guard elements after the output for writes past the final vector.

From the nexus-am root, set `LLVM_HOME` to the XSAI RISC-V LLVM toolchain,
`NOOP_HOME` to the built XSAI tree, and `EVU_REF` to the matching NEMU shared library.

```sh
export AM_HOME="$PWD"
make -C tests/evu ARCH=riscv64-xs TOOLCHAIN=LLVM
"$NOOP_HOME/build/emu" --diff "$EVU_REF" -i tests/evu/build/evu-ops-riscv64-xs.bin
```

Each group prints PASS or FAIL.
