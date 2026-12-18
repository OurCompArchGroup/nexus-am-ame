// Single-hart AM runtime for GGML, compiled with the RISC-V glibc declarations.
#include <errno.h>
#include <limits.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern int printf_(const char *, ...);
extern int vprintf_(const char *, va_list);
extern int vsnprintf_(char *, size_t, const char *, va_list);
extern void _halt(int) __attribute__((noreturn));
extern unsigned char __pool_begin[], __pool_end[];

// libm accesses the TLS symbol directly; GGML uses the glibc accessor.
_Thread_local int am_errno __asm__("errno");
char __libc_single_threaded = 1;
int *__errno_location(void) { return &am_errno; }

// Blocks include their header. Both the header and the payload are 16-byte
// aligned, so even the smallest alignment gap can stay on the free list.
typedef struct block {
    size_t bytes;
    struct block *next;
} Block;

enum { ALIGN = 16 };
_Static_assert(sizeof(Block) == ALIGN, "LP64 block header");
static Block *available;
static int initialized;

// Insert in address order, merging both neighbors.
static void release(Block *b, size_t bytes) {
    Block **slot = &available, *prev = NULL;
    while (*slot && (uintptr_t)*slot < (uintptr_t)b) {
        prev = *slot;
        slot = &prev->next;
    }
    Block *next = *slot;
    if (next && (uintptr_t)b + bytes == (uintptr_t)next) {
        bytes += next->bytes;
        next = next->next;
    }
    if (prev && (uintptr_t)prev + prev->bytes == (uintptr_t)b) {
        prev->bytes += bytes;
        prev->next = next;
    } else {
        *b = (Block){ bytes, next };
        *slot = b;
    }
}

static size_t block_size(size_t size) {
    return sizeof(Block) + ((size + ALIGN - 1) & ~(size_t)(ALIGN - 1));
}

static void *allocate(size_t alignment, size_t size) {
    if (size > (uintptr_t)__pool_end - (uintptr_t)__pool_begin) return NULL;
    if (!initialized) {
        release((Block *)__pool_begin, (uintptr_t)__pool_end - (uintptr_t)__pool_begin);
        initialized = 1;
    }
    if (alignment < ALIGN) alignment = ALIGN;
    size_t bytes = block_size(size ? size : 1);
    for (Block **slot = &available; *slot; slot = &(*slot)->next) {
        Block *b = *slot;
        size_t pad = -(uintptr_t)(b + 1) & (alignment - 1);
        if (pad > b->bytes || bytes > b->bytes - pad) continue;
        size_t left = b->bytes - pad - bytes;
        Block *next = b->next;
        if (pad) {
            b->bytes = pad;
            slot = &b->next;
            b = (Block *)((uintptr_t)b + pad);
        }
        if (left) {
            Block *tail = (Block *)((uintptr_t)b + bytes);
            *tail = (Block){ left, next };
            next = tail;
        }
        *slot = next;
        b->bytes = bytes;
        return b + 1;
    }
    return NULL;
}

void *malloc(size_t size) { return allocate(ALIGN, size); }

int posix_memalign(void **out, size_t align, size_t size) {
    if (align < sizeof(void *) || (align & (align - 1))) return EINVAL;
    void *p = allocate(align, size);
    if (!p) return ENOMEM;
    *out = p;
    return 0;
}

void *aligned_alloc(size_t align, size_t size) {
    if (!align || (align & (align - 1)) || size % align) return NULL;
    return allocate(align, size);
}

void free(void *ptr) {
    if (!ptr) return;
    Block *b = (Block *)ptr - 1;
    release(b, b->bytes);
}

void *calloc(size_t count, size_t size) {
    size_t bytes;
    if (__builtin_mul_overflow(count, size, &bytes)) return NULL;
    void *p = allocate(ALIGN, bytes);
    return p ? memset(p, 0, bytes) : NULL;
}

void *realloc(void *ptr, size_t size) {
    if (!ptr) return malloc(size);
    if (!size) { free(ptr); return NULL; }
    Block *b = (Block *)ptr - 1;
    if (size > (uintptr_t)__pool_end - (uintptr_t)__pool_begin) return NULL;
    size_t bytes = block_size(size);
    if (bytes > b->bytes) {
        // Grow without temporarily needing space for both copies.
        Block **slot = &available;
        uintptr_t end = (uintptr_t)b + b->bytes;
        while (*slot && (uintptr_t)*slot < end) slot = &(*slot)->next;
        if ((uintptr_t)*slot != end || (*slot)->bytes < bytes - b->bytes) {
            void *p = malloc(size);
            if (!p) return NULL;
            memcpy(p, ptr, b->bytes - sizeof(Block));
            free(ptr);
            return p;
        }
        b->bytes += (*slot)->bytes;
        *slot = (*slot)->next;
    }
    if (b->bytes > bytes) {
        release((Block *)((uintptr_t)b + bytes), b->bytes - bytes);
        b->bytes = bytes;
    }
    return ptr;
}

char *getenv(const char *name) {
    (void)name;
    return NULL;
}

static unsigned digit(unsigned char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'z') return c - 'a' + 10;
    if (c >= 'A' && c <= 'Z') return c - 'A' + 10;
    return 36;
}

long strtol(const char *s, char **end, int base) {
    if (end) *end = (char *)s;
    if (base && (base < 2 || base > 36)) { errno = EINVAL; return 0; }
    while (*s == ' ' || (*s >= '\t' && *s <= '\r')) ++s;
    int neg = *s == '-';
    if (neg || *s == '+') ++s;
    if (*s == '0') {
        int prefix = (s[1] == 'x' || s[1] == 'X') ? 16 :
                     (s[1] == 'b' || s[1] == 'B') ? 2 : 0;
        if (prefix && (!base || base == prefix) && digit(s[2]) < (unsigned)prefix) {
            base = prefix;
            s += 2;
        }
    }
    if (!base) base = *s == '0' ? 8 : 10;
    unsigned long limit = (unsigned long)LONG_MAX + neg, value = 0;
    unsigned long cutoff = limit / base, last = limit % base;
    const char *start = s;
    unsigned d;
    while ((d = digit(*s)) < (unsigned)base) {
        if (value > cutoff || (value == cutoff && d > last)) {
            errno = ERANGE;
            value = limit;
        } else {
            value = value * base + d;
        }
        ++s;
    }
    if (end && s != start) *end = (char *)s;
    if (neg && value == limit) return LONG_MIN;
    return neg ? -(long)value : (long)value;
}
long long strtoll(const char *s, char **end, int base) { return strtol(s, end, base); }
// Static-SX is unset in this benchmark; only integer switch values are exposed.
float strtof(const char *s, char **end) { return (float)strtol(s, end, 10); }
// AM halts directly. Profiling (the only registration site) is disabled.
int atexit(void (*fn)(void)) { (void)fn; return -1; }

// No worker creation or thread exit: keys live until the AM halt.
static void *specific[32];
static pthread_key_t keys;
int pthread_once(pthread_once_t *once, void (*init)(void)) {
    if (*once == PTHREAD_ONCE_INIT) {
        *once = 1;
        init();
    }
    return 0;
}
int pthread_key_create(pthread_key_t *key, void (*destroy)(void *)) {
    (void)destroy;
    if (keys == sizeof(specific) / sizeof(*specific)) return EAGAIN;
    *key = keys++;
    return 0;
}
int pthread_setspecific(pthread_key_t key, const void *value) {
    if (key >= keys) return EINVAL;
    specific[key] = (void *)value;
    return 0;
}
void *pthread_getspecific(pthread_key_t key) { return key < keys ? specific[key] : NULL; }
int pthread_mutex_lock(pthread_mutex_t *m)   { (void)m; return 0; }
int pthread_mutex_unlock(pthread_mutex_t *m) { (void)m; return 0; }

// Only stdout/stderr exist. Both are unbuffered and use klib's UART formatter.
static FILE streams[2];
FILE *stdout = &streams[0], *stderr = &streams[1];
int fflush(FILE *stream) { (void)stream; return 0; }
int vfprintf(FILE *stream, const char *fmt, va_list ap) {
    (void)stream;
    return vprintf_(fmt, ap);
}
int fprintf(FILE *stream, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    int n = vfprintf(stream, fmt, ap);
    va_end(ap);
    return n;
}
int printf(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    int n = vprintf_(fmt, ap);
    va_end(ap);
    return n;
}
int snprintf(char *buf, size_t size, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf_(buf, size, fmt, ap);
    va_end(ap);
    return n;
}
int vsnprintf(char *buf, size_t size, const char *fmt, va_list ap) {
    return vsnprintf_(buf, size, fmt, ap);
}
int fputs(const char *s, FILE *stream) { (void)stream; return printf_("%s", s); }
int fputc(int c, FILE *stream) {
    (void)stream;
    printf_("%c", c);
    return (unsigned char)c;
}
int putchar(int c) { return fputc(c, stdout); }
size_t fwrite(const void *ptr, size_t size, size_t count, FILE *stream) {
    if (!size || count > SIZE_MAX / size) return 0;
    const unsigned char *s = ptr;
    for (size_t i = 0; i < count * size; ++i) fputc(s[i], stream);
    return count;
}

_Noreturn void __wrap_ggml_abort(const char *file, int line, const char *fmt, ...) {
    printf_("ggml_abort %s:%d: ", file, line);
    va_list ap;
    va_start(ap, fmt);
    vprintf_(fmt, ap);
    va_end(ap);
    printf_("\n");
    _halt(1);
}
_Noreturn void __assert_fail(const char *expr, const char *file, unsigned line, const char *fn) {
    printf_("assertion failed %s:%u (%s): %s\n", file, line, fn ? fn : "?", expr);
    _halt(1);
}
_Noreturn void abort(void) {
    printf_("abort\n");
    _halt(1);
}
