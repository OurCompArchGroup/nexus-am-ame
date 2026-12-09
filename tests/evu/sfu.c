#include <klib.h>
#include "evu_ops.h"

/* 4 and 9 have exact exp2 and sqrt results. Their distinct significands and
 * exponent parities also exercise different RVV rec7 and rsqrt7 table entries. */
static const uint16_t input16[2] __attribute__((aligned(64))) = {0x4400, 0x4880};
static const uint32_t input32[2] __attribute__((aligned(64))) = {0x40800000, 0x41100000};
static const uint32_t initial32[2] __attribute__((aligned(64))) = {0, 0xdeadbeef};
static uint16_t out16[2] __attribute__((aligned(64)));
static uint32_t out32[2] __attribute__((aligned(64)));

#define CHECK(op, sew, input, out, first, second) do { \
  XV_LOAD(4, input, sew); \
  EVU_OP(op, 6, 0, 4, sew); \
  XV_STORE(6, out, sew); \
  EVU_SYNC(); \
  __asm__ volatile ("fence rw, rw" ::: "memory"); \
  if (out[0] != (first) || out[1] != (second)) { \
    printf("[EVU] SFU op=%x e%u got=%x,%x expected=%x,%x\n", \
           (unsigned)(op), 8u << (sew), (unsigned)out[0], (unsigned)out[1], \
           (unsigned)(first), (unsigned)(second)); \
    return 1; \
  } \
} while (0)

int test_sfu(void) {
  if (xv_setvli(2, 0x08) != 2) return 1;  /* FP16, m1 */
  CHECK(0x0f, 1, input16, out16, 0x4c00, 0x6000);  /* exp2 */
  CHECK(0x60, 1, input16, out16, 0x4000, 0x4200);  /* sqrt */
  CHECK(0x64, 1, input16, out16, 0x33f8, 0x2f18);  /* rec7 */
  CHECK(0x61, 1, input16, out16, 0x37f8, 0x3550);  /* rsqrt7 */

  if (xv_setvli(2, 0x10) != 2) return 1;  /* FP32, m1 */
  CHECK(0x0f, 2, input32, out32, 0x41800000, 0x44000000);  /* exp2 */
  CHECK(0x60, 2, input32, out32, 0x40000000, 0x40400000);  /* sqrt */
  CHECK(0x64, 2, input32, out32, 0x3e7f0000, 0x3de30000);  /* rec7 */
  CHECK(0x61, 2, input32, out32, 0x3eff0000, 0x3eaa0000);  /* rsqrt7 */

  /* E0 writes only lane 0. The destination's lane 1 differs from the source. */
  XV_LOAD(6, initial32, 2);
  CHECK(0x59, 2, input32, out32, 0x41800000, initial32[1]);  /* exp2.e0 */
  CHECK(0x62, 2, input32, out32, 0x40000000, initial32[1]);  /* sqrt.e0 */
  CHECK(0x65, 2, input32, out32, 0x3e7f0000, initial32[1]);  /* rec7.e0 */
  CHECK(0x63, 2, input32, out32, 0x3eff0000, initial32[1]);  /* rsqrt7.e0 */
  return 0;
}
