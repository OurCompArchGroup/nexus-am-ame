.section entry, "ax"
.globl _start
.type _start, @function
_start:
  // Only hart 0 owns the stack, TLS, arena and UART. Park before AM setup.
  csrr t0, mhartid
  beqz t0, primary_start
secondary_wait:
  wfi
  j secondary_wait

#define _start primary_start
#include "src/nemu/isa/riscv/boot/start.S"
