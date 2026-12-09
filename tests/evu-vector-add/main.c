#include <klib.h>
#include <stddef.h>
#include "evu_intrinsics.h"

/* 150 elements exercise both a full e32/m1 vector and a short final vector. */
enum { count = 150 };
static float a[count] __attribute__((aligned(64)));
static float b[count] __attribute__((aligned(64)));
/* Keep the rest of the last cache line observable after the tail store. */
static float out[160] __attribute__((aligned(64)));

int main(void) {
  xv_enable_m(0);
  if (xv_init(512, XV_CAP_RETURNED_VL)) return 1;

  for (size_t i = 0; i < count; i++) {
    a[i] = (float)i;
    b[i] = 1.0f;
  }
  for (size_t i = count; i < sizeof(out) / sizeof(out[0]); i++) out[i] = -1.0f;
  __asm__ volatile ("fence rw,rw" ::: "memory");
  for (size_t i = 0; i < count;) {
    size_t vl = xv_setvli(count - i, 0x10);  /* e32/m1 */
    if (vl == 0 || vl > count - i) return 1;
    XV_LOAD(1, a + i, 2);
    XV_LOAD(2, b + i, 2);
    XV_FADD(3, 1, 2, 2);
    XV_STORE(3, out + i, 2);
    i += vl;
  }
  EVU_SYNC();
  __asm__ volatile ("fence rw,rw" ::: "memory");
  for (size_t i = 0; i < count; i++) {
    if (out[i] != (float)(i + 1)) return 1;
  }
  for (size_t i = count; i < sizeof(out) / sizeof(out[0]); i++)
    if (out[i] != -1.0f) return 1;
  printf("EVU vector add passed (%d FP32 elements)\n", count);
  return 0;
}
