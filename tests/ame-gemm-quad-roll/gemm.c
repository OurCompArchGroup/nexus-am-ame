#include "gemm.h"
#include <stdbool.h>

#if GEMM_TRANSPOSE_A
#define LOAD_A_OP "mlat"
#else
#define LOAD_A_OP "mla"
#endif

#if GEMM_TRANSPOSE_B
#define LOAD_B_OP "mlb"
#else
#define LOAD_B_OP "mlbt"
#endif

#if GEMM_TRANSPOSE_C
#define LOAD_C_OP "mlct"
#define STORE_C_OP "msct"
#else
#define LOAD_C_OP "mlc"
#define STORE_C_OP "msc"
#endif

static inline size_t a_offset(size_t m, size_t k) {
  return GEMM_TRANSPOSE_A ? k * GEMM_A_STRIDE + GEMM_INPUT_BYTES(m)
                          : m * GEMM_A_STRIDE + GEMM_INPUT_BYTES(k);
}

static inline size_t b_offset(size_t k, size_t n) {
  return GEMM_TRANSPOSE_B ? n * GEMM_B_STRIDE + GEMM_INPUT_BYTES(k)
                          : k * GEMM_B_STRIDE + GEMM_INPUT_BYTES(n);
}

static inline uint32_t *c_tile(uint32_t *c, size_t m, size_t n) {
  return GEMM_TRANSPOSE_C ? c + n * GEMM_C_COLS + m
                          : c + m * GEMM_C_COLS + n;
}

#define TILE_TRANSFER(op, reg, address, stride) \
  asm volatile(op " " #reg ", (%0), %1" :: "r"(address), "r"(stride) : "memory")
#if GEMM_SCALE_GROUP
/* mlascale/mlbscale use the data TR number in rd. */
#define TR_INDEX_tr0 "x0"
#define TR_INDEX_tr1 "x1"
#define TR_INDEX_tr2 "x2"
#define TR_INDEX_tr3 "x3"
#define LOAD_SCALE(funct7, reg, address) \
  asm volatile(".insn r 0x2b, 1, " #funct7 ", " TR_INDEX_##reg ", %0, %1" \
               :: "r"(address), "r"((size_t)GEMM_GROUPS) : "memory")
#define LOAD_A(reg, m, k) do { \
  TILE_TRANSFER(LOAD_A_OP, reg, a + a_offset(m, k), GEMM_A_STRIDE); \
  LOAD_SCALE(0x40, reg, scale_a + (m) * GEMM_GROUPS + (k) / GEMM_SCALE_GROUP); \
} while (0)
#define LOAD_B(reg, k, n) do { \
  TILE_TRANSFER(LOAD_B_OP, reg, b + b_offset(k, n), GEMM_B_STRIDE); \
  LOAD_SCALE(0x48, reg, scale_b + (n) * GEMM_GROUPS + (k) / GEMM_SCALE_GROUP); \
} while (0)
#else
#define LOAD_A(reg, m, k) TILE_TRANSFER(LOAD_A_OP, reg, a + a_offset(m, k), GEMM_A_STRIDE)
#define LOAD_B(reg, k, n) TILE_TRANSFER(LOAD_B_OP, reg, b + b_offset(k, n), GEMM_B_STRIDE)
#endif
#define STORE_C(reg, m, n) TILE_TRANSFER(STORE_C_OP, reg, c_tile(c, m, n), GEMM_C_STRIDE)
#if GEMM_ACCUMULATE
#define INIT_C(reg, m, n) TILE_TRANSFER(LOAD_C_OP, reg, c_tile(c, m, n), GEMM_C_STRIDE)
#else
#define INIT_C(reg, m, n) asm volatile("mzero " #reg ::: "memory")
#endif
#define MMA(c, b, a) asm volatile("mmacc " #c ", " #b ", " #a ::: "memory")

/* TR0/1 hold A0/A1, TR2/3 hold B0/B1, and ACC0..3 hold C00/C01/C10/C11.
 * A0/B0 for the first K segment are already queued. The last readers of
 * TR0 and TR2 are C01 and C10 respectively, so their refills can overlap C11.
 */
static inline __attribute__((always_inline))
void issue_group(const uint8_t *a, const uint8_t *b, uint32_t *c,
                 GEMM_SCALE_PARAMETERS
                 size_t m, size_t n, size_t next_m, size_t next_n) {
  const size_t m1 = m + GEMM_TILE_MN;
  const size_t n1 = n + GEMM_TILE_MN;
  const bool second_m = m1 < GEMM_M;
  const bool second_n = n1 < GEMM_N;

  for (size_t k = 0; k < GEMM_K; k += GEMM_TILE_K) {
    const size_t next_k = k + GEMM_TILE_K;
    const bool first = k == 0;
    const bool last = next_k == GEMM_K;
    /* The final segment rolls the first two refills into the next group. */
    const size_t refill_m = last ? next_m : m;
    const size_t refill_n = last ? next_n : n;
    const size_t refill_k = last ? 0 : next_k;
    const bool refill = refill_m < GEMM_M;

    if (first) INIT_C(acc0, m, n);
    MMA(acc0, tr2, tr0);
    if (last) STORE_C(acc0, m, n);

    if (first && second_m) LOAD_A(tr1, m1, k);
    if (first && second_n) LOAD_B(tr3, k, n1);
    if (second_n) {
      if (first) INIT_C(acc1, m, n1);
      MMA(acc1, tr3, tr0);
      if (last) STORE_C(acc1, m, n1);
    }
    if (refill) LOAD_A(tr0, refill_m, refill_k);

    if (second_m) {
      if (first) INIT_C(acc2, m1, n);
      MMA(acc2, tr2, tr1);
      if (last) STORE_C(acc2, m1, n);
    }
    if (refill) LOAD_B(tr2, refill_k, refill_n);

    if (second_m && second_n) {
      if (first) INIT_C(acc3, m1, n1);
      MMA(acc3, tr3, tr1);
      if (last) STORE_C(acc3, m1, n1);
    }
    if (!last && second_m) LOAD_A(tr1, m1, next_k);
    if (!last && second_n) LOAD_B(tr3, next_k, n1);
  }
}

void matrix_configure(void) {
  const unsigned long mstatus = (1ul << 25) | (1ul << 13);
  asm volatile(
    "csrs mstatus, %[status]\n\t"
    "minit\n\t"
    "msettilem %[m]\n\t"
    "msettilen %[n]\n\t"
    "msettilek %[k]\n\t"
    "msetcfg mcfg0, %[a]\n\t"
    "msetcfg mcfg1, %[a]\n\t"
    "msetcfg mcfg2, %[b]\n\t"
    "msetcfg mcfg3, %[b]\n\t"
    "msetcfg mcfg4, %[c]\n\t"
    "msetcfg mcfg5, %[c]\n\t"
    "msetcfg mcfg6, %[c]\n\t"
    "msetcfg mcfg7, %[c]\n\t"
    "csrwi 0x809, 0\n\t" /* mfrm: round to nearest, ties to even. */
    "csrwi 0x80a, 0"     /* msaten: integer wraparound. */
    :: [status] "r"(mstatus), [m] "r"(GEMM_TILE_MN), [n] "r"(GEMM_TILE_MN),
       [k] "r"(GEMM_TILE_K), [a] "r"(GEMM_A_TYPE), [b] "r"(GEMM_B_TYPE),
       [c] "r"(GEMM_C_TYPE)
    : "memory");
}

static inline uint64_t read_cycle(void) {
  uint64_t cycle;
  asm volatile("rdcycle %0" : "=r"(cycle) :: "memory");
  return cycle;
}

uint64_t matrix_quad_roll(const uint8_t *a, const uint8_t *b, GEMM_SCALE_PARAMETERS uint32_t *c) {
  asm volatile("msyncregreset sync0\n\tmfence" ::: "memory");
  uint64_t start = read_cycle();

  LOAD_A(tr0, 0, 0);
  LOAD_B(tr2, 0, 0);
  for (size_t m = 0, n = 0; m < GEMM_M;) {
    size_t next_m = m;
    size_t next_n = n + 2 * GEMM_TILE_MN;
    if (next_n >= GEMM_N) {
      next_m += 2 * GEMM_TILE_MN;
      next_n = 0;
    }
    issue_group(a, b, c, GEMM_SCALE_ARGUMENTS m, n, next_m, next_n);
    m = next_m;
    n = next_n;
  }

  asm volatile("mrelease sync0\n\tmacquire sync0, %0" :: "r"(1ul) : "memory");
  return read_cycle() - start;
}
