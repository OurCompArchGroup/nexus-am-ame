#ifndef XSAI_EVU_INTRINSICS_H
#define XSAI_EVU_INTRINSICS_H

#include <stdint.h>

#define XV_STR_1(x) #x
#define XV_STR(x) XV_STR_1(x)
#define XV_XREG_1(x) "x" #x
#define XV_XREG(x) XV_XREG_1(x)

/* Private EVU state and capability registers on RV64. */
#define XV_MEVSTATE 0xbc8
#define XV_EVLENB 0xcd0
#define XV_EVCAP 0xcd1
#define XV_CAP_RETURNED_VL (UINT64_C(1) << 27)
#define XV_CSR_READ(addr) ({ uint64_t xv_csr_value_; \
  __asm__ volatile ("csrr %0, " XV_STR(addr) : "=r"(xv_csr_value_) :: "memory"); xv_csr_value_; })
#define XV_CSR_WRITE(addr, value) do { uint64_t xv_csr_value_ = (uint64_t)(value); \
  __asm__ volatile ("csrw " XV_STR(addr) ", %0" :: "r"(xv_csr_value_) : "memory"); } while (0)

/* Call after EVU CSR access is enabled. Check the interface revision, exact
 * register size in bytes and all requested features without changing EVU state. */
static inline int xv_init(uint64_t required_vlenb, uint64_t required_caps) {
  const uint64_t caps = XV_CSR_READ(XV_EVCAP);
  if ((caps & UINT64_C(0xff)) != 2 || (caps & required_caps) != required_caps) return -1;
  return XV_CSR_READ(XV_EVLENB) == required_vlenb ? 0 : -1;
}

/* M-mode only. U/S also require mstateen0.C, and U additionally sstateen0.C.
 * Set Initial only if Off; never relabel an existing Dirty context as clean. */
static inline void xv_enable_m(unsigned access) {
  uint64_t value = XV_CSR_READ(XV_MEVSTATE);
  XV_CSR_WRITE(XV_MEVSTATE, (value & 3 ? value : value | 1) | (access & 12));
}

/* funct3 carries VTYPE[7:5], the I-immediate carries funct7 and VTYPE[4:0]. */
#define xv_setvli(avl, type) ({ \
  _Static_assert(((type) & ~255u) == 0, "xv_setvli requires an 8-bit constant VTYPE"); \
  uint64_t xv_avl_ = (uint64_t)(avl), xv_actual_; \
  __asm__ volatile (".insn i 0x0b, %2, %0, %1, %3" \
                    : "=r"(xv_actual_) : "r"(xv_avl_), "i"(((type) >> 5) & 7), \
                      "i"(-1888 + ((type) & 31)) : "memory"); \
  (uint32_t)xv_actual_; \
})

/* EVU register indices are compile-time constants in the range 0..31. */
#define XV_LOAD(vd, base, sew) do { \
  uintptr_t xv_base_ = (uintptr_t)(base); \
  __asm__ volatile (".insn r 0x0b, " XV_STR(sew) ", 0x10, " XV_XREG(vd) ", %0, x0" \
                    :: "r"(xv_base_) : "memory"); \
} while (0)

#define XV_STORE(vs, base, sew) do { \
  uintptr_t xv_base_ = (uintptr_t)(base); \
  __asm__ volatile (".insn r 0x0b, " XV_STR(sew) ", 0x11, " XV_XREG(vs) ", %0, x0" \
                    :: "r"(xv_base_) : "memory"); \
} while (0)

#define XV_BINARY(funct7, vd, vs1, vs2, sew) \
  __asm__ volatile (".insn r 0x0b, " XV_STR(sew) ", " XV_STR(funct7) ", " \
                    XV_XREG(vd) ", " XV_XREG(vs1) ", " XV_XREG(vs2) ::: "memory")

#define XV_FADD(vd, vs1, vs2, sew) XV_BINARY(0x30, vd, vs1, vs2, sew)

/* Software allocation: GEMM uses sync0; only the EVU runtime owns sync1.
 * Calls on a hart must not interrupt another evu_sync() on that hart. */
#define EVU_SYNC_TOKEN 1
#ifdef __cplusplus
extern "C"
#endif
void evu_sync(void);
#define EVU_SYNC() evu_sync()

#endif
