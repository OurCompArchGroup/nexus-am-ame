#ifndef EVU_OPS_H
#define EVU_OPS_H

#include "evu_intrinsics.h"

/* Most custom0 register instructions encode the opcode in funct7. */
#define EVU_OP(funct7, vd, vs1, vs2, sew) XV_BINARY(funct7, vd, vs1, vs2, sew)

int test_arithmetic(void);
int test_reduce(void);
int test_shuffle(void);
int test_sfu(void);

#endif
