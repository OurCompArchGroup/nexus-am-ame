.section entry, "ax"
.globl _start
.type _start, @function
_start:
  csrr t0, mhartid
  beqz t0, primary_start
secondary_wait:
  wfi
  j secondary_wait

#define _start primary_start
#include "src/nemu/isa/riscv/boot/start.S"
