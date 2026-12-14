#include "gemm.h"
#include <klib.h>
#include <stdbool.h>

enum {
  A_ROW_PERIOD = 5,
  B_ROW_PERIOD = 7,
  A_K_PERIOD = 11,
  B_K_PERIOD = 13,
};

#define GEMM_OUTPUT_FLOAT (GEMM_C_TYPE == 12)
#define C_ROWS (GEMM_TRANSPOSE_C ? GEMM_N : GEMM_M)
#define C_ROW_PERIOD (GEMM_TRANSPOSE_C ? B_ROW_PERIOD : A_ROW_PERIOD)
#define MAX_C_SEED ((A_ROW_PERIOD - 1) * 16 + B_ROW_PERIOD)

/* Bounds for the fixture's exact-integer FP32 accumulation. */
_Static_assert(!GEMM_OUTPUT_FLOAT || (GEMM_SCALE_GROUP ? 54ull : 6ull) * GEMM_K + MAX_C_SEED <= (1u << 24),
               "GEMM_K exceeds the bit-exact FP32 fixture range");

extern const uint8_t input_a[GEMM_INPUT_BYTES((size_t)GEMM_M * GEMM_K)];
extern const uint8_t input_b[GEMM_INPUT_BYTES((size_t)GEMM_N * GEMM_K)];
extern uint32_t output_c[(size_t)C_ROWS * GEMM_C_COLS];
static uint32_t expected_c[C_ROW_PERIOD][GEMM_C_COLS];
#if GEMM_ACCUMULATE
static uint32_t initial_c[C_ROW_PERIOD][GEMM_C_COLS];
#endif

static int row_factor(size_t row, unsigned period, bool is_unsigned) {
  int index = (int)(row % period);
  const int unsigned_start = GEMM_INPUT_BITS == 4 ? 8 : 128;
  return is_unsigned ? unsigned_start + index : index - (int)(period / 2);
}

static bool k_enabled(size_t k, unsigned period) {
  return k % period >= 3;
}

static int64_t c_seed(size_t row, size_t col) {
  return GEMM_ACCUMULATE
           ? (int64_t)((row % A_ROW_PERIOD) * 16 + col % B_ROW_PERIOD + 1)
           : 0;
}

static uint32_t encode_output(int64_t value) {
#if GEMM_OUTPUT_FLOAT
  union {
    float value;
    uint32_t bits;
  } encoded = {.value = (float)value};
  return encoded.bits;
#else
  return (uint32_t)value;
#endif
}

#if GEMM_SCALE_GROUP
extern const uint8_t scale_a[GEMM_M * GEMM_GROUPS];
extern const uint8_t scale_b[GEMM_N * GEMM_GROUPS];

/* The two scale planes have different group patterns and repeat with the fixture rows. */
static unsigned block_factor(size_t row, size_t group, bool b) {
  size_t phase = row % (b ? B_ROW_PERIOD : A_ROW_PERIOD) + group * (b ? 2 : 1);
  return phase % 3 == 0 ? (GEMM_A_TYPE == 5 ? 3 : 2) : 1;
}

#endif

static void prepare_output_patterns(void) {
#if GEMM_SCALE_GROUP
  unsigned active_per_group[GEMM_GROUPS] = {0};
  for (size_t k = 0; k < GEMM_K; ++k)
    active_per_group[k / GEMM_SCALE_GROUP] += k_enabled(k, A_K_PERIOD) && k_enabled(k, B_K_PERIOD);
#else
  int64_t active = 0;
  for (size_t k = 0; k < GEMM_K; ++k) {
    active += k_enabled(k, A_K_PERIOD) && k_enabled(k, B_K_PERIOD);
  }
#endif
  for (size_t i = 0; i < C_ROW_PERIOD; ++i) {
    for (size_t j = 0; j < GEMM_C_COLS; ++j) {
      size_t row = GEMM_TRANSPOSE_C ? j : i;
      size_t col = GEMM_TRANSPOSE_C ? i : j;
      int64_t seed = c_seed(row, col);
      int a = row_factor(row, A_ROW_PERIOD, GEMM_A_UNSIGNED);
      int b = row_factor(col, B_ROW_PERIOD, GEMM_B_UNSIGNED);
#if GEMM_SCALE_GROUP
      int64_t active = 0;
      for (size_t g = 0; g < GEMM_GROUPS; ++g)
        active += active_per_group[g] * block_factor(row, g, false) * block_factor(col, g, true);
#endif
      expected_c[i][j] = encode_output(seed + active * a * b);
#if GEMM_ACCUMULATE
      initial_c[i][j] = encode_output(seed);
#endif
    }
  }
}

static void initialize_output(void) {
#if GEMM_ACCUMULATE
  for (size_t row = 0; row < C_ROWS; ++row) {
    memcpy(output_c + row * GEMM_C_COLS, initial_c[row % C_ROW_PERIOD], GEMM_C_STRIDE);
  }
#else
  memset(output_c, 0xa5, sizeof(output_c));
#endif
}

static int verify_output(void) {
  for (size_t i = 0; i < C_ROWS; ++i) {
    const uint32_t *expected = expected_c[i % C_ROW_PERIOD];
    const uint32_t *actual = output_c + i * GEMM_C_COLS;
    for (size_t j = 0; j < GEMM_C_COLS; ++j) {
      if (actual[j] != expected[j]) {
        size_t row = GEMM_TRANSPOSE_C ? j : i;
        size_t col = GEMM_TRANSPOSE_C ? i : j;
        printf("mismatch C[%u,%u] expected=0x%08x actual=0x%08x\n",
               (unsigned)row, (unsigned)col, expected[j], actual[j]);
        return 1;
      }
    }
  }
  return 0;
}

int main(const char *args) {
  (void)args;
  matrix_configure();
  printf("GEMM M=%d N=%d K=%d precision=%s C=%s tile=%dx%dx%d runs=%d "
         "accumulate=%d transpose=%d%d%d\n",
         GEMM_M, GEMM_N, GEMM_K, GEMM_PRECISION, GEMM_OUTPUT_FLOAT ? "fp32" : "int32",
         GEMM_TILE_MN, GEMM_TILE_MN, GEMM_TILE_K, GEMM_RUNS, GEMM_ACCUMULATE,
         GEMM_TRANSPOSE_A, GEMM_TRANSPOSE_B, GEMM_TRANSPOSE_C);

  for (int run = 1; run <= GEMM_RUNS; ++run) {
    if (run > 1) initialize_output();
    uint64_t cycles = matrix_quad_roll(input_a, input_b, GEMM_SCALE_ARGUMENTS output_c);
    if (run == 1) prepare_output_patterns();
    int failed = verify_output();
    printf("run %d kernel_cycles=%llu verification=%s\n", run,
           (unsigned long long)cycles, failed ? "FAIL" : "PASS");
    if (failed) return 1;
  }
  return 0;
}
