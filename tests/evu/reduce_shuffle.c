#include <klib.h>
#include "evu_ops.h"

#define ALIGNED __attribute__((aligned(64)))
#define KEEP ((lane)0xa5a5a5a5u)

/* Load five lanes, run at VL=3 with tail undisturbed, then expose all five. */
#define LOAD_INPUTS(sew) \
  static const lane initial[5] ALIGNED = {KEEP, KEEP, KEEP, KEEP, KEEP}; \
  static lane result[5] ALIGNED; \
  if (xv_setvli(5, (sew) << 3) != 5) return 1; \
  XV_LOAD(4, src, sew); \
  XV_LOAD(5, arg, sew)

#define CHECK(name, sew, instruction, a, b, c) do { \
  const lane expected[5] = {a, b, c, KEEP, KEEP}; \
  XV_LOAD(6, initial, sew); \
  if (xv_setvli(3, (sew) << 3) != 3) return 1; \
  instruction; \
  if (xv_setvli(5, (sew) << 3) != 5) return 1; \
  XV_STORE(6, result, sew); \
  EVU_SYNC(); \
  __asm__ volatile ("fence rw, rw" ::: "memory"); \
  for (unsigned i = 0; i < 5; i++) { \
    if (result[i] != expected[i]) { \
      printf("[EVU] %s e%u lane %u got %x expected %x\n", name, 8u << (sew), \
             i, (unsigned)result[i], (unsigned)expected[i]); \
      return 1; \
    } \
  } \
} while (0)

#define REDUCE(name, op, sew, expected) \
  CHECK(name, sew, EVU_OP(op, 6, 5, 4, sew), (lane)(expected), KEEP, KEEP)

#define INT_REDUCTIONS(type, sew) do { \
  typedef type lane; \
  static const lane src[5] ALIGNED = {(lane)-6, 14, 10, 127, 100}; \
  static const lane arg[5] ALIGNED = {38}; \
  LOAD_INPUTS(sew); \
  REDUCE("reduce.sum", 0x0c, sew, 56); \
  REDUCE("reduce.max", 0x0d, sew, 38); \
  REDUCE("reduce.min", 0x0e, sew, -6); \
  REDUCE("reduce.and", 0x40, sew, 2); \
  REDUCE("reduce.or",  0x41, sew, -2); \
  REDUCE("reduce.xor", 0x42, sew, -40); \
} while (0)

/* The seed is 2 and the active source lanes are -1, 0.5 and 4. */
#define FP_REDUCTIONS(type, sew, two, neg_one, half, four, sum) do { \
  typedef type lane; \
  static const lane src[5] ALIGNED = {neg_one, half, four, two, four}; \
  static const lane arg[5] ALIGNED = {two}; \
  LOAD_INPUTS(sew); \
  REDUCE("freduce.sum", 0x37, sew, sum); \
  REDUCE("freduce.min", 0x43, sew, neg_one); \
  REDUCE("freduce.max", 0x44, sew, four); \
} while (0)

int test_reduce(void) {
  INT_REDUCTIONS(uint8_t, 0);
  INT_REDUCTIONS(uint16_t, 1);
  INT_REDUCTIONS(uint32_t, 2);
  FP_REDUCTIONS(uint16_t, 1, 0x4000, 0xbc00, 0x3800, 0x4400, 0x4580);
  FP_REDUCTIONS(uint32_t, 2, 0x40000000, 0xbf800000, 0x3f000000, 0x40800000, 0x40b00000);
  return 0;
}

/* Slide reads the offset from a CPU GPR. Gather uses a vector of indices
 * or the five-bit immediate in the rs1 field. Source lanes up to VLMAX
 * are addressable, including the two initialized lanes beyond VL here. */
#define SLIDE(op, sew, offset) \
  __asm__ volatile (".insn r 0x0b, " XV_STR(sew) ", " XV_STR(op) \
                    ", x6, %0, x4" :: "r"((uintptr_t)(offset)) : "memory")

#define SHUFFLES(type, sew) do { \
  typedef type lane; \
  static const lane src[5] ALIGNED = {(lane)0x12345611, (lane)0x23456722, \
    (lane)0x34567833, (lane)0x45678944, (lane)0x56789a55}; \
  static const lane arg[5] ALIGNED = {2, 0, 4}; \
  LOAD_INPUTS(sew); \
  CHECK("slide.up", sew, SLIDE(0x3e, sew, 1), KEEP, src[0], src[1]); \
  CHECK("slide.down", sew, SLIDE(0x3f, sew, 2), src[2], src[3], src[4]); \
  CHECK("gather", sew, EVU_OP(0x47, 6, 5, 4, sew), src[2], src[0], src[4]); \
  CHECK("gather.imm", sew, EVU_OP(0x51, 6, 3, 4, sew), src[3], src[3], src[3]); \
} while (0)

int test_shuffle(void) {
  SHUFFLES(uint8_t, 0);
  SHUFFLES(uint16_t, 1);
  SHUFFLES(uint32_t, 2);
  return 0;
}
