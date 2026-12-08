#include <klib.h>
#include "evu_ops.h"

#define ALIGNED __attribute__((aligned(64)))
#define CAP_PACKED_E4M3_MUL (UINT64_C(1) << 37)

static union {
  uint8_t b[2];
  uint16_t h[2];
  uint32_t w[2];
} result ALIGNED;

/* Register 4 is vs2 (lhs), register 5 is vs1 (rhs). */
#define LOAD_PAIR(type, vtype, eew, a0, a1, b0, b1) do { \
  static const type lhs[2] ALIGNED = {a0, a1}; \
  static const type rhs[2] ALIGNED = {b0, b1}; \
  if (xv_setvli(2, vtype) != 2) return 1; \
  XV_LOAD(4, lhs, eew); \
  XV_LOAD(5, rhs, eew); \
} while (0)

#define CHECK(name, opcode, sew, eew, dst, want0, want1) do { \
  if ((sew) != (eew) && xv_setvli(2, (sew) << 3) != 2) return 1; \
  EVU_OP(opcode, 6, 5, 4, sew); \
  if ((sew) != (eew) && xv_setvli(2, (eew) << 3) != 2) return 1; \
  XV_STORE(6, result.dst, eew); \
  EVU_SYNC(); \
  __asm__ volatile ("fence rw,rw" ::: "memory"); \
  if (result.dst[0] != (want0) || result.dst[1] != (want1)) { \
    printf("[EVU] %s got %x %x, expected %x %x\n", name, \
           (unsigned)result.dst[0], (unsigned)result.dst[1], \
           (unsigned)(want0), (unsigned)(want1)); \
    return 1; \
  } \
} while (0)

int test_arithmetic(void) {
  LOAD_PAIR(uint8_t, 0x00, 0, 0x7e, 0xff, 2, 3);
  CHECK("i8.add", 0x01, 0, 0, b, 0x80, 0x02);
  CHECK("i8.sub", 0x02, 0, 0, b, 0x7c, 0xfc);
  CHECK("i8.mul", 0x06, 0, 0, b, 0xfc, 0xfd);

  LOAD_PAIR(uint16_t, 0x08, 1, 0x7ffe, 0xffff, 2, 3);
  CHECK("i16.add", 0x01, 1, 1, h, 0x8000, 0x0002);
  CHECK("i16.sub", 0x02, 1, 1, h, 0x7ffc, 0xfffc);
  CHECK("i16.mul", 0x06, 1, 1, h, 0xfffc, 0xfffd);

  LOAD_PAIR(uint32_t, 0x10, 2, 0x7ffffffe, 0xffffffff, 2, 3);
  CHECK("i32.add", 0x01, 2, 2, w, 0x80000000, 2);
  CHECK("i32.sub", 0x02, 2, 2, w, 0x7ffffffc, 0xfffffffc);
  CHECK("i32.mul", 0x06, 2, 2, w, 0xfffffffc, 0xfffffffd);

  /* The two pairs are (3, 2) and (-1.5, 0.5) at both IEEE widths. */
  LOAD_PAIR(uint16_t, 0x08, 1, 0x4200, 0xbe00, 0x4000, 0x3800);
  CHECK("fp16.add", 0x30, 1, 1, h, 0x4500, 0xbc00);
  CHECK("fp16.sub", 0x31, 1, 1, h, 0x3c00, 0xc000);
  CHECK("fp16.mul", 0x32, 1, 1, h, 0x4600, 0xba00);
  CHECK("fp16.div", 0x34, 1, 1, h, 0x3e00, 0xc200);

  LOAD_PAIR(uint32_t, 0x10, 2, 0x40400000, 0xbfc00000, 0x40000000, 0x3f000000);
  CHECK("fp32.add", 0x30, 2, 2, w, 0x40a00000, 0xbf800000);
  CHECK("fp32.sub", 0x31, 2, 2, w, 0x3f800000, 0xc0000000);
  CHECK("fp32.mul", 0x32, 2, 2, w, 0x40c00000, 0xbf400000);
  CHECK("fp32.div", 0x34, 2, 2, w, 0x3fc00000, 0xc0400000);

  /* Packed BF16 operates in e32/m1 with halfword loads and stores.
   * Lane 0 adds 1 + 2^-8, a tie that rounds to 1. */
  LOAD_PAIR(uint16_t, 0x08, 1, 0x3f80, 0xbfc0, 0x3b80, 0x3f00);
  CHECK("bf16.add", 0x7c, 2, 1, h, 0x3f80, 0xbf80);
  CHECK("bf16.mul", 0x7d, 2, 1, h, 0x3b80, 0xbf40);

  if (XV_CSR_READ(XV_EVCAP) & CAP_PACKED_E4M3_MUL) {
    /* E4M3 inputs (2^-9, 0.5) and (-1.5, 3) widen to FP32 products. */
    LOAD_PAIR(uint8_t, 0x00, 0, 0x01, 0xbc, 0x30, 0x44);
    if (xv_setvli(2, 0x10) != 2) return 1;
    CHECK("e4m3.mul.f32", 0x2f, 2, 2, w, 0x3a800000, 0xc0900000);
  } else {
    printf("[EVU] e4m3.mul.f32 SKIP (EVCAP bit 37 clear)\n");
  }
  return 0;
}
