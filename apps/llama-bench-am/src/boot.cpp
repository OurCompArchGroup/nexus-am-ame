// Only the app linker knows where the embedded fixture and live stack end.
#include <riscv_vector.h>
#include <xsai/ame/tile.hpp>

extern "C" {
extern unsigned char __zero_begin[], _stack_top[], _heap_start[], _pmem_end[];
int printf_(const char *, ...);
[[noreturn]] void _halt(int);
}

[[gnu::aligned(4), noreturn]] static void trap() {
    uintptr_t cause, pc, value;
    asm volatile("csrr %0, mcause\ncsrr %1, mepc\ncsrr %2, mtval"
                 : "=r"(cause), "=r"(pc), "=r"(value));
    printf_("PP256 FAIL cause=%lu pc=%p value=%p\n", cause,
            reinterpret_cast<void *>(pc), reinterpret_cast<void *>(value));
    _halt(1);
}

static void clear_range(unsigned char *first, unsigned char *last) {
    const auto zero = __riscv_vmv_v_x_u8m8(0, __riscv_vsetvlmax_e8m8());
    for (uintptr_t p = uintptr_t(first); p < uintptr_t(last);) {
        const size_t n = __riscv_vsetvl_e8m8(uintptr_t(last) - p);
        __riscv_vse8_v_u8m8(reinterpret_cast<uint8_t *>(p), zero, n);
        p += n;
    }
}

extern "C" void am_boot() {
    asm volatile("csrw mtvec, %0" :: "r"(trap) : "memory");
    const auto hardware = xsai::ame::Capacity::current();
    printf_("AM_BOOT rows=%lu row_bytes=%lu acc_bytes=%lu preload_mib=%u\n",
            hardware.rows, hardware.row_bytes, hardware.accumulator_element_bytes(), unsigned(AM_PRELOAD_MIB));
    if (!xsai::ame::Q8Tile<AM_TILE>::fits<int8_t>(hardware)) {
        printf_("PP256 FAIL unsupported tile=%u\n", unsigned(AM_TILE));
        _halt(1);
    }
    clear_range(__zero_begin, _stack_top);
    clear_range(_heap_start, _pmem_end);
    asm volatile("fence rw,rw" ::: "memory");
}
