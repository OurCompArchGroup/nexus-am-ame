    .section .rodata.plan, "a"
    .balign 64
    .globl plan_start, plan_end
plan_start:
    .incbin PLAN_FILE
plan_end:
#ifdef FIXTURE_FILE
    .balign 64
    .globl fixture_start, fixture_end
fixture_start:
    .incbin FIXTURE_FILE
fixture_end:
#endif
