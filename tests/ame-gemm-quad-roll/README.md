# AME quad-roll GEMM

This bare-metal benchmark computes the logical product of `A[M,K]` and
`B[K,N]` into `C[M,N]`. It targets XSAI `DefaultMatrixConfig` and uses
Zames and Zmasync instructions. Build it with the AME LLVM toolchain.

## Compile-time options

| Make variable | Default | Accepted values |
| --- | --- | --- |
| `GEMM_M`, `GEMM_N` | `256` each | Positive multiples of 128, set independently |
| `GEMM_K` | `256` | Positive multiple of the selected precision's K step |
| `GEMM_PRECISION` | `i8` | One of the modes below |
| `GEMM_RUNS` | `1` | `1` or `2` complete GEMM executions |
| `GEMM_ACCUMULATE` | `0` | `0` initializes each ACC with `mzero`. `1` loads the existing C tile. |
| `GEMM_TRANSPOSE_A` | `0` | `0` or `1` |
| `GEMM_TRANSPOSE_B` | `1` | `0` or `1` |
| `GEMM_TRANSPOSE_C` | `0` | `0` or `1`, applies to both C input and C output |

| `GEMM_PRECISION` | A | B | C |
| --- | --- | --- | --- |
| `i4`, `i8` | Signed | Signed | int32 |
| `i4su`, `i8su` | Signed | Unsigned | int32 |
| `i4us`, `i8us` | Unsigned | Signed | int32 |
| `i4u`, `i8u` | Unsigned | Unsigned | int32 |
| `fp8e4m3`, `fp8e5m2`, `fp16`, `bf16`, `tf32` | Selected format | Same format | fp32 |

The block-scaled modes are `nvfp4` (K16), `mxfp4`, `mxint4`,
`mxfp8e5m2` and `mxfp8e4m3` (K32). Each accumulates into FP32. Scale planes
are row-major [M,K/group] and [N,K/group], independently of the data layouts.
Each tile refill loads its scale plane within the timed interval.

The numeric part of each integer mode is the width of both inputs. The
accumulator uses 32-bit integer wraparound or FP32 round-to-nearest-even,
according to the selected mode.

### Tile sizes

A TR in `DefaultMatrixConfig` has 128 rows of 64 bytes. One ACC holds the
corresponding 128-by-128 tile of 32-bit results. M and N are each positive
multiples of 128. The scheduler groups tiles in M-by-N groups of 2×2,
2×1, 1×2, or 1×1. A full 2×2 group covers 256×256 output elements. For
example, a 256×384 output rolls from a full group into a 2×1 group.

A K segment fills a complete TR row for each input. With `w` storage bits
per element, `mtilek = 64 * 8 / w` in elements. The entire K dimension
consists of `GEMM_K / mtilek` segments. These constraints apply to all
eight combinations of the transpose flags.

| Input format | Storage bits per element | Minimum K and step (elements) | Smallest GEMM |
| --- | ---: | ---: | --- |
| INT4 / UINT4, NVFP4, MXFP4, MXINT4 | 4 | 128 | 128×128×128 |
| INT8 / UINT8, FP8 and MXFP8 | 8 | 64 | 128×128×64 |
| FP16 / BF16 | 16 | 32 | 128×128×32 |
| TF32 | 32 | 16 | 128×128×16 |

For example, INT4 K=384 uses three 128-element segments. The same K
dimension in FP16 uses twelve 32-element segments. Invalid dimensions
fail at compile time.

### Whole-matrix storage layout

Each flag selects the physical row-major layout of a whole matrix. Logical
indices and the product are the same in every layout. Tile addresses and
strides use the dimensions of that full matrix. Let `s = w / 8` be input
bytes per element. For INT4, even and odd columns of each stored row
occupy the low and high nibble of the same byte respectively.

| Flag | Setting | Matrix in memory | Row stride in bytes | Tile instructions |
| --- | ---: | --- | ---: | --- |
| `GEMM_TRANSPOSE_A` | 0 | `A[M][K]` | `K*s` | `mla` |
| `GEMM_TRANSPOSE_A` | 1 | `Aᵀ[K][M]` | `M*s` | `mlat` |
| `GEMM_TRANSPOSE_B` | 0 | `B[K][N]` | `N*s` | `mlbt` |
| `GEMM_TRANSPOSE_B` | 1 | `Bᵀ[N][K]` | `K*s` | `mlb` |
| `GEMM_TRANSPOSE_C` | 0 | `C[M][N]` | `4*N` | `mlc` / `msc` |
| `GEMM_TRANSPOSE_C` | 1 | `Cᵀ[N][M]` | `4*M` | `mlct` / `msct` |

B defaults to N-by-K storage because `mlb` expects B in that layout.
With accumulation enabled, the kernel reads and writes C in place in
the selected C layout. Each operand stride is a multiple of 64 bytes.
Rows along K contain an integer number of K segments. Rows along M or N
contain an integer number of 128 elements, each at least 4 bits wide.
The three matrices occupy
`(M + N) * K * w / 8 + 4 * M * N` bytes. The image, test fixture, stack
and runtime must fit the target RAM. Block-scaled modes also use
`(M + N) * K / group` bytes for scales.

For a direct call, use separate matrix buffers with 64-byte-aligned base
addresses. Call `matrix_configure()` once before
`matrix_quad_roll(a, b, c)`. The call returns the elapsed kernel cycles
and leaves the result in the supplied C buffer. Block-scaled builds take
the two scale planes as additional arguments before `c`.

## Build and run

From the `xsai-env` workspace, load the environment and point `AM_HOME`
to the `nexus-am-ame` checkout containing this test.

```sh
source env.sh
export AM_HOME=/path/to/nexus-am-ame
make -C "$AM_HOME/tests/ame-gemm-quad-roll" ARCH=riscv64-xs TOOLCHAIN=LLVM
```

The Makefile writes objects, ELF, binary and disassembly in
`build/<arch>/m<M>-n<N>-k<K>-<precision>-r<runs>-acc<acc>-t<ABC>/` under the
test directory. `ABC` gives the three transpose flags in A, B, C order.
Run the default payload in NEMU.

```sh
payload="$AM_HOME/tests/ame-gemm-quad-roll/build/riscv64-xs/m256-n256-k256-i8-r1-acc0-t010/ame-gemm-quad-roll-riscv64-xs.bin"
make run-nemu PAYLOAD="$payload"
```

For RTL difftest, use the same payload with a matrix-enabled emulator and
its matching NEMU shared object. When the workspace defaults already point
to that pair, run `make run-emu PAYLOAD="$payload" DIFF=1`.

The command below captures CUTE issue and completion events in an isolated
directory. Set `emu` and `reference` to absolute paths. Use an emulator built
with ChiselDB and DRAMSim3 for this command. The 512 MiB RAM setting is for
the examples here.

```sh
dram_config="$PWD/DRAMsim3/configs/XiangShan.ini"
run_dir="$(mktemp -d)"
mkdir "$run_dir/dram"
(
  cd "$run_dir"
  ulimit -s 65536
  "$emu" -i "$payload" --diff="$reference" --ram-size=512MB -s 0 \
    --dramsim3-ini "$dram_config" --dramsim3-outdir "$run_dir/dram" \
    --dump-db --dump-select-db "CUTELoadEvent CUTEComputeEvent CUTEStoreEvent CUTEReleaseEvent" \
    --db-path "$run_dir/events.db" > run.log 2>&1
)
```

This example exercises unequal M and N, mixed signs, all three
non-default layouts, and two accumulator-load executions.

```sh
make -C "$AM_HOME/tests/ame-gemm-quad-roll" ARCH=riscv64-xs TOOLCHAIN=LLVM \
  GEMM_M=256 GEMM_N=384 GEMM_K=256 GEMM_PRECISION=i4su \
  GEMM_TRANSPOSE_A=1 GEMM_TRANSPOSE_B=0 GEMM_TRANSPOSE_C=1 \
  GEMM_ACCUMULATE=1 GEMM_RUNS=2 run-nemu
```

Here A is stored as `256×256`, B as `256×384`, and C as `384×256`, with
row strides of 128, 192, and 1024 bytes. The image for RTL difftest is in
the `m256-n384-k256-i4su-r2-acc1-t101` payload subdirectory.

## Schedule, timing, and verification

TR0 and TR1 hold neighboring A tiles. TR2 and TR3 hold neighboring B tiles.
ACC0 through ACC3 represent C00, C01, C10, and C11. After the first A0/B0
loads, the kernel starts C00 and queues any remaining operand loads.
Each TR is refilled after its final reader in the K segment. In the
last segment, each store follows its final MMA, and the A0/B0 refills
bring in the first K segment of the next output group if one exists.
One release and acquire per execution covers the stores from all groups.

Each run prints `kernel_cycles` from `rdcycle` around the entire dispatch
through the final acquire. The build uses Python 3 to generate A, B,
the scale planes and initial C directly in the RAM image. On a fresh emulator
launch, the first kernel starts with cold matrix data. The program configures
the matrix unit before timing and first accesses the matrix buffers inside
the kernel. With two runs, the CPU verifies the first result and restores C
before the repeat, which reuses the same A, B and scale addresses.
Each run has its own timing and verification result.

The fixture uses a small row factor for each logical A row and B column,
combined with distinct periodic masks along K. Unsigned operands use active
values with the high bit set to exercise signedness. The expected element is
`initial_C[row,col] + active_K * A_factor[row] * B_factor[col]`, where
`active_K` counts the K positions enabled in both masks. The fixture
computes this count once. In block-scaled modes it counts active positions
per K group and weights each count by its A and B scale. It builds repeating rows of expected 32-bit
words, and compares all `M*N` elements after each run. Verification
therefore takes a single linear pass over the output per run. In
accumulation mode, each logical C element starts at
`(row % 5)*16 + col % 7 + 1`. The floating-point fixture uses exact
integers. The build bounds the intermediate sums by `6*K + 71` for
unscaled modes and `54*K + 71` for block-scaled modes, both within the
exact integer range of FP32.

A passing image prints `verification=PASS` once per configured run and
exits with a good trap. A mismatch reports the logical C index, expected
word, and actual word, then returns a failing status.
