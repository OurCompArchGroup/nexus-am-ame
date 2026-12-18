ENTRY(_start)
MEMORY { ram (rwxa) : ORIGIN = 0x80000000, LENGTH = 2048M }
SECTIONS {
    . = ORIGIN(ram);
    .text : { KEEP(*(entry)) *(.text .text.*) } >ram
    .rodata : { *(.rodata .rodata.* .srodata .srodata.*) } >ram
    .data : { *(.data .data.* .sdata .sdata.* .got .got.*) } >ram
    .init_array : {
        __init_array_start = .;
        KEEP(*(.init_array .init_array.*))
        __init_array_end = .;
    } >ram
    .tdata ALIGN(4096) : {
        __tls_start = .;
        *(.tdata .tdata.*)
    } >ram
    .tbss : { *(.tbss .tbss.*) } >ram
    .bss ALIGN(ADDR(.tbss) + SIZEOF(.tbss), 64) (NOLOAD) : {
        *(.bss .bss.* .sbss .sbss.* COMMON)
    } >ram
    .runtime (NOLOAD) : {
        . = ALIGN(4096);
        _stack_top = .;
        . += 4M;
        _stack_pointer = .;
        _heap_start = .;
        __pool_begin = .;
        . += DEFINED(xsai_firmware) ? 80M : (DEFINED(xsai_heap) ? 1056M : 128M);
        __pool_end = .;
        __scratch = .;
        . += 64M;
        __arena = .;
    } >ram
    _pmem_end = ORIGIN(ram) + (DEFINED(xsai_firmware) ? 1024M : LENGTH(ram));
    ASSERT(!DEFINED(xsai_firmware) || __arena + 820539392 <= _pmem_end, "PP256 exceeds firmware preload")
    /DISCARD/ : { *(.eh_frame .eh_frame.* .comment) }
}
