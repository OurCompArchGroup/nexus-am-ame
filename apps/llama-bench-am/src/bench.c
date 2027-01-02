#include "plan.h"
#include <string.h>

extern unsigned char __tls_start[], __scratch[], __arena[];
#define arena __arena
extern const unsigned char plan_start[], plan_end[];
extern void (*__init_array_start[])(void), (*__init_array_end[])(void);
extern int printf_(const char *, ...);
extern void _halt(int) __attribute__((noreturn));
extern void am_op(struct ggml_tensor *);
extern void am_boot(void);
extern void kv_report(void);
#include "manifest.h"
extern void am_init(void *base, size_t bytes);
extern void am_schedule(struct ggml_tensor **nodes, unsigned begin, unsigned end);
extern void am_execute(unsigned begin);
extern void am_release(void);
const char __am_mainargs[] = "";

#define CHECK(cond) do { if (!(cond)) { \
    printf_("llama-am check failed line=%d: %s\n", __LINE__, #cond); _halt(1); \
} } while (0)

void *am_scratch(size_t bytes) {
    CHECK(bytes <= (uintptr_t)__arena - (uintptr_t)__scratch);
    return __scratch;
}

enum { LAYERS = 28, MAX_TENSORS = 2048 };
static struct ggml_tensor tensors[MAX_TENSORS], *nodes[MAX_TENSORS];
static const unsigned char *cursor = plan_start;
static struct PlanHeader header;
static struct GraphHeader graph;

static void read_record(void *p, size_t bytes) {
    CHECK(bytes <= (uintptr_t)plan_end - (uintptr_t)cursor);
    memcpy(p, cursor, bytes);
    cursor += bytes;
}

static struct ggml_tensor *ref(int32_t i) {
    CHECK(i >= -1 && i < (int32_t)graph.tensors);
    return i == -1 ? NULL : &tensors[i];
}

static void bind_graph(unsigned tokens) {
    read_record(&graph, sizeof graph);
    CHECK(graph.tokens == tokens && graph.tensors <= MAX_TENSORS);
    CHECK(graph.nodes <= graph.tensors && graph.inputs == 6);
    for (unsigned i = 0; i < graph.tensors; ++i) {
        struct TensorDesc d;
        read_record(&d, sizeof d);
        CHECK(d.offset <= header.arena_bytes && d.bytes <= header.arena_bytes - d.offset);
        CHECK((unsigned)d.op < GGML_OP_COUNT && (unsigned)d.type < GGML_TYPE_COUNT);
        struct ggml_tensor *t = &tensors[i];
        t->buffer = NULL;
        t->op = d.op;
        t->type = d.type;
        t->flags = d.flags;
        t->data = arena + d.offset;
        t->view_src = ref(d.view_src);
        t->view_offs = d.view_offs;
        memcpy(t->ne, d.ne, sizeof d.ne);
        memcpy(t->nb, d.nb, sizeof d.nb);
        memcpy(t->op_params, d.params, sizeof d.params);
        memcpy(t->name, d.name, sizeof d.name);
        CHECK(!t->name[sizeof t->name - 1] && ggml_nbytes(t) == d.bytes);
        for (unsigned j = 0; j < GGML_MAX_SRC; ++j) t->src[j] = ref(d.src[j]);
    }
    for (unsigned i = 0; i < graph.nodes; ++i) {
        uint32_t id;
        read_record(&id, sizeof id);
        CHECK(id < graph.tensors);
        struct ggml_tensor *t = nodes[i] = &tensors[id];
        if (t->view_src)
            CHECK((uintptr_t)t->data == (uintptr_t)t->view_src->data + t->view_offs);
    }
    for (unsigned i = 0; i < graph.inputs; ++i) {
        struct InputDesc d;
        read_record(&d, sizeof d);
        CHECK(d.tensor < graph.tensors);
        struct ggml_tensor *t = &tensors[d.tensor];
        CHECK((t->flags & GGML_TENSOR_FLAG_INPUT) && ggml_nbytes(t) == d.bytes);
        read_record(t->data, d.bytes);
    }
}

static unsigned find(const char *name) {
    for (unsigned i = 0; i < graph.nodes; ++i)
        if (!strcmp(nodes[i]->name, name)) return i;
    printf_("missing %s\n", name);
    _halt(1);
}

static int projection(const struct ggml_tensor *t) {
    return t->op == GGML_OP_MUL_MAT && t->src[0]->type == GGML_TYPE_Q8_0;
}

struct sample { uint64_t cycles, instret; };
static inline struct sample stamp(void) {
    struct sample s;
    __asm__ volatile("fence rw,rw\nrdcycle %0\nrdinstret %1"
                     : "=r"(s.cycles), "=r"(s.instret) :: "memory");
    return s;
}

_Static_assert(AM_WARMUP >= 0 && AM_WARMUP <= 1 && AM_REPS >= 1 && AM_REPS <= 16,
               "WARMUP=0/1, REPS=1..16");
static struct sample measure(unsigned begin) {
    struct sample a = stamp();
    am_execute(begin);
    struct sample b = stamp();
    return (struct sample){b.cycles - a.cycles, b.instret - a.instret};
}

static void report(const char *stage, const char *part, struct sample s) {
    printf_("MEASURE stage=%s part=%s cycles=%lu instret=%lu\n", stage, part, s.cycles, s.instret);
}

static void replay(const char *stage, unsigned tokens) {
    bind_graph(tokens);
    // llama-bench --estimate-layers: stop after l_out-2, start after l_out-1.
    const unsigned start = find("l_out-1") + 1, split = find("ffn_inp-2");
    const unsigned stop = find("l_out-2") + 1, last = find("ffn_inp-27") - 2;
    const unsigned head = find("l_out-27") + 1;
    CHECK(find("embd") == 0 && start == AM_START && split == AM_SPLIT && stop == AM_STOP);
    CHECK(last == AM_LAST && head == AM_HEAD && graph.nodes == AM_NODES);
    CHECK(nodes[AM_FLASH]->op == GGML_OP_FLASH_ATTN_EXT && nodes[AM_FLASH]->src[3] == nodes[AM_MASK]);
    CHECK(nodes[AM_MASK]->op == GGML_OP_CPY && nodes[AM_MASK]->type == GGML_TYPE_F16 &&
          nodes[AM_MASK]->src[0]->type == GGML_TYPE_F32 && nodes[AM_MASK]->ne[0] == 256 && nodes[AM_MASK]->ne[1] == tokens);
    CHECK(nodes[last]->op == GGML_OP_GET_ROWS && nodes[last+1]->op == GGML_OP_GET_ROWS);
    CHECK(nodes[last]->ne[1] == 1 && nodes[stop-1]->ne[1] == tokens);
    CHECK(find("result_output") == head + 2 && nodes[head+2]->ne[0] == 151936);
    CHECK(nodes[head+2]->src[0] == nodes[0]->src[0]);
    CHECK(*(int32_t *)nodes[last]->src[1]->data == (int32_t)tokens - 1);
    static void *kv[2];
    struct ggml_tensor *updates[2];
    unsigned writes = 0, dots = 0, weights = 0;
    for (unsigned i = start; i < stop; ++i) {
        struct ggml_tensor *t = nodes[i];
        if (projection(t)) {
            CHECK(t->ne[1] == tokens);
            ++weights;
        } else if (t->op == GGML_OP_FLASH_ATTN_EXT) {
            CHECK(writes == 2 && dots == 0 && t->src[1]->data == kv[0] && t->src[2]->data == kv[1]);
            CHECK(t->src[1]->ne[1] == 256 && t->ne[1] == 16 && t->ne[2] == tokens);
            dots += 2;
        } else if (t->op == GGML_OP_MUL_MAT) {
            CHECK(t->src[0]->type == GGML_TYPE_F16 && t->ne[2] == 16);
            CHECK(dots < writes && t->src[0]->data == kv[dots]);
            ++dots;
        } else if (t->op == GGML_OP_SET_ROWS) {
            CHECK(writes < 2 && t->type == GGML_TYPE_F16);
            updates[writes] = t;
            if (tokens > 1) kv[writes] = t->data;
            CHECK(kv[writes] == t->data);
            ++writes;
        }
    }
    CHECK(writes == 2 && dots == 2 && weights == 7);
#if AM_DENSE
    printf_("FIXTURE sha256=%s\n", AM_FIXTURE_SHA256);
#endif
#ifdef AM_SCOPE_kernel
    extern void am_kernel(struct ggml_tensor *, unsigned, unsigned);
    CHECK(projection(nodes[AM_QUERY]));
    am_kernel(nodes[AM_QUERY], AM_WARMUP, AM_REPS);
    am_release();
    return;
#endif
#if defined(AM_SCOPE_model) || defined(AM_SCOPE_op) || AM_DENSE
#if defined(AM_SCOPE_model)
    const unsigned begin = 0, end = graph.nodes;
#elif defined(AM_SCOPE_op)
    const unsigned begin = AM_QUERY, end = begin + 1;
    CHECK(projection(nodes[begin]) && nodes[begin]->ne[0] == 2048);
#else
    const unsigned begin = start, end = stop;
    am_op(nodes[AM_MASK]);
#endif
    am_schedule(nodes, begin, end);
    printf_("CONNECTED stage=%s scope=%s tokens=%u nodes=%u tensors=%u begin=%u end=%u\n",
            stage, AM_SCOPE, tokens, graph.nodes, graph.tensors, begin, end);
    for (int sample = -AM_WARMUP; sample < AM_REPS; ++sample) {
        const struct sample measured = measure(begin);
        if (sample >= 0) {
            report(stage, AM_SCOPE, measured);
        }
    }
#if AM_DENSE
    extern void am_compare(const struct ggml_tensor *);
    am_compare(nodes[end - 1]);
#endif
    am_release();
    return;
#endif
    am_schedule(nodes, 0, 1);
    am_schedule(nodes, start, split);
    am_schedule(nodes, split, stop);
    am_schedule(nodes, last, head);
    am_schedule(nodes, head, graph.nodes);
    void *actual_kv[] = {updates[0]->data, updates[1]->data};
    const char *path = "XSAI";
    const char *attention = "flash";
    printf_("GRAPH stage=%s tokens=%u nodes=%u tensors=%u layer=2 K=%p V=%p q8=%s attention=%s\n",
            stage, tokens, graph.nodes, graph.tensors, actual_kv[0], actual_kv[1], path,
            attention);

    const struct sample emb = measure(0);
    // Replay only the layer in W/R loops. The selected row and tied output
    // are once-per-prompt samples, never charged to the 28x layer estimate.
    struct sample attn[AM_REPS], ffn[AM_REPS];
    for (int r = -AM_WARMUP; r < AM_REPS; ++r) {
        const struct sample a = measure(start);
        const struct sample f = measure(split);
        if (r >= 0) {
            attn[r] = a;
            ffn[r] = f;
        }
    }
    report(stage, "embedding", emb);
    // The two final gathers consume synthetic boundary activations. Their
    // own output, FFN, final normalization and tied head are actually run.
    const struct sample tail = measure(last);
    const struct sample out = measure(head);
    am_release();
    report(stage, "last_gather_ffn", tail);
    report(stage, "norm_head", out);
    for (int r = 0; r < AM_REPS; ++r) {
        report(stage, "attn", attn[r]);
        report(stage, "ffn", ffn[r]);
        const uint64_t layer = attn[r].cycles + ffn[r].cycles;
        const uint64_t estimate = emb.cycles + LAYERS * attn[r].cycles +
                                  (LAYERS - 1) * ffn[r].cycles + tail.cycles + out.cycles;
        printf_("ESTIMATE stage=%s sample=%d layer_cycles=%lu layers_x28=%lu corrected_cycles=%lu\n",
                stage, r + 1, layer, LAYERS * layer, estimate);
    }
}

int main(const char *args) {
    (void)args;
    __asm__ volatile("mv tp,%0\ncsrs mstatus,%1\ncsrwi vcsr,0"
                     :: "r"(__tls_start), "r"(0x2006600UL) : "memory");
    am_boot();
    for (void (**p)(void) = __init_array_start; p != __init_array_end; ++p) (*p)();
    read_record(&header, sizeof header);
    CHECK(header.magic == PLAN_MAGIC && header.version == PLAN_VERSION);
    extern unsigned char _pmem_end[];
    CHECK((uintptr_t)arena < (uintptr_t)_pmem_end &&
          header.arena_bytes <= (uintptr_t)_pmem_end - (uintptr_t)arena);
    am_init(arena, header.arena_bytes);
    printf_("REPLAY graph_sha256=%s arena_base=%p\n", AM_GRAPH_SHA256, arena);
    printf_("CONFIG manifest=%s scope=%s fixture=%s workspace=%lu fused_q8=%d kv=%s\n",
            AM_MANIFEST_SHA256, AM_SCOPE, AM_FIXTURE, (unsigned long)AM_WORKSPACE, AM_FUSED_Q8, AM_KV);
    printf_("llama-bench-am Qwen3-0.6B Q8_0 single-hart --fake-like arena=%lu warmup=%d reps=%d\n",
            header.arena_bytes, AM_WARMUP, AM_REPS);
    replay(AM_PP == 128 ? "pp128" : "pp256", AM_PP);
    if (AM_TG) replay("tg1", 1);
    CHECK(cursor == plan_end);
    kv_report();
    printf_("XSAI llama-bench-am PASS\n");
    return 0;
}
