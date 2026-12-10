#ifndef AME_GEMM_QUAD_ROLL_H
#define AME_GEMM_QUAD_ROLL_H

#include <stddef.h>
#include <stdint.h>

/* DefaultMatrixConfig has 128 rows per TR and 64 bytes per row. */
#define GEMM_TILE_MN 128
#define GEMM_TR_ROW_BYTES 64
#define GEMM_TILE_K (GEMM_TR_ROW_BYTES * 8 / GEMM_INPUT_BITS)

_Static_assert(GEMM_M > 0 && GEMM_M % GEMM_TILE_MN == 0,
               "GEMM_M must be a positive multiple of 128");
_Static_assert(GEMM_N > 0 && GEMM_N % GEMM_TILE_MN == 0,
               "GEMM_N must be a positive multiple of 128");
_Static_assert(GEMM_K > 0 && GEMM_K % GEMM_TILE_K == 0,
               "GEMM_K must be a positive multiple of 512 / input bits "
               "(128 for i4, 64 for i8/fp8, 32 for fp16/bf16, 16 for tf32)");

#define GEMM_INPUT_BYTES(elements) ((size_t)(elements) * GEMM_INPUT_BITS / 8)
#define GEMM_A_STRIDE GEMM_INPUT_BYTES(GEMM_TRANSPOSE_A ? GEMM_M : GEMM_K)
#define GEMM_B_STRIDE GEMM_INPUT_BYTES(GEMM_TRANSPOSE_B ? GEMM_K : GEMM_N)
#define GEMM_C_COLS ((size_t)(GEMM_TRANSPOSE_C ? GEMM_M : GEMM_N))
#define GEMM_C_STRIDE (GEMM_C_COLS * sizeof(uint32_t))

void matrix_configure(void);
uint64_t matrix_quad_roll(const uint8_t *a, const uint8_t *b, uint32_t *c);

#endif
