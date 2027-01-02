#include "ggml-backend-impl.h"
#include "ggml-impl.h"
#include "ggml-xsai.h"
#include "ggml-xsai/matmul.hpp"
#include <xsai/memory.h>
#include <xsai/gemm.hpp>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <new>

extern "C" void am_op(ggml_tensor *);
extern "C" int printf_(const char *, ...);
#if AM_DENSE
extern "C" const unsigned char fixture_start[], fixture_end[];
static const unsigned char * fixture = fixture_start;

static void load_fixture(void * destination, size_t bytes) {
    GGML_ASSERT(bytes <= size_t(fixture_end - fixture));
    std::memcpy(destination, fixture, bytes);
    fixture += bytes;
}

static void load_fixture(ggml_tensor * tensor) {
    GGML_ASSERT(ggml_is_contiguous(tensor));
    load_fixture(tensor->data, ggml_nbytes(tensor));
}

extern "C" void am_compare(const ggml_tensor * output) {
    const auto count = ggml_nelements(output);
    GGML_ASSERT(output->type == GGML_TYPE_F32 && ggml_is_contiguous(output) &&
                size_t(fixture_end - fixture) == count * sizeof(float));
    const auto * actual = static_cast<const float *>(output->data);
    double error = 0, norm = 0;
    float maximum = 0;
    unsigned errors = 0;
    for (int64_t index = 0; index < count; ++index) {
        float expected;
        std::memcpy(&expected, fixture + index * sizeof(float), sizeof(float));
        const auto difference = std::abs(actual[index] - expected);
        GGML_ASSERT(std::isfinite(difference));
#ifdef AM_SCOPE_kernel
        errors += difference != 0;
#else
        errors += difference > 0.12f + 0.015f * std::abs(expected);
#endif
        maximum = std::max(maximum, difference);
        error += double(difference) * difference;
        norm += double(expected) * expected;
    }
    GGML_ASSERT(norm > count / 4);
    const auto relative = std::sqrt(error / norm);
    printf_("DIFF weights=%s elements=%ld errors=%u max_abs_micro=%lu relative_l2_ppm=%lu\n",
            AM_WEIGHT_NAME, count, errors, uint64_t(maximum * 1e6), uint64_t(relative * 1e6));
    GGML_ASSERT(!errors && relative <= 0.025);
}
#endif

void * operator new(size_t bytes) {
    if (auto * ptr = std::malloc(bytes)) {
        return ptr;
    }
    std::abort();
}

void * operator new(size_t bytes, const std::nothrow_t &) noexcept {
    return std::malloc(bytes);
}

void operator delete(void * ptr) noexcept { std::free(ptr); }
void operator delete(void * ptr, size_t) noexcept { std::free(ptr); }

void std::__throw_system_error(int) { std::abort(); }
void std::__throw_length_error(const char *) { std::abort(); }
bool std::_Sp_make_shared_tag::_S_eq(const std::type_info &) noexcept { std::abort(); }

namespace {

ggml_backend_t xsai_device;
ggml_backend_buffer_t host;
ggml_tensor * mask_cast;
constexpr unsigned layers = 28;
constexpr unsigned cache_count = 2 * layers;
constexpr unsigned projections = 7 * layers + 1;
constexpr unsigned max_leaves = 1024;
constexpr unsigned hash_size = 4096;
constexpr size_t capacity = (AM_PRELOAD_MIB == 1024 ? 64u : 864u) << 20;
ggml_backend_buffer_t kv_buffers[cache_count];
unsigned routes[4], direct, fused, wide, prefill;
unsigned weight_count, reuses, quantizations, glu_codes;
size_t weight_bytes, cpu_cycles, copy_cycles, copy_bytes, copies, setup_cycles;
size_t allocation_cycles, allocation_failures, gemm_cycles, gemm_calls, scratch_peak;
unsigned fallback[GGML_OP_COUNT], rejected[GGML_OP_COUNT];
ggml_backend_buffer_i device_ops;

uint64_t cycles() {
    uint64_t result;
    asm volatile("rdcycle %0" : "=r"(result) :: "memory");
    return result;
}

void copied(uint64_t start, size_t bytes) {
    copy_cycles += cycles() - start;
    copy_bytes += bytes;
    ++copies;
}

void trace_transfers(ggml_backend_buffer_type_t type) {
    static auto allocate = type->iface.alloc_buffer;
    type->iface.alloc_buffer = [](ggml_backend_buffer_type_t buft, size_t bytes) {
        auto buffer = allocate(buft, bytes);
        if (!buffer) {
            return buffer;
        }
        device_ops = buffer->iface;
        buffer->iface.set_tensor = [](ggml_backend_buffer_t owner, ggml_tensor * tensor,
                                      const void * data, size_t offset, size_t size) {
            const auto start = cycles();
            device_ops.set_tensor(owner, tensor, data, offset, size);
            copied(start, size);
        };
        buffer->iface.get_tensor = [](ggml_backend_buffer_t owner, const ggml_tensor * tensor,
                                      void * data, size_t offset, size_t size) {
            const auto start = cycles();
            device_ops.get_tensor(owner, tensor, data, offset, size);
            copied(start, size);
        };
        buffer->iface.cpy_tensor = [](ggml_backend_buffer_t owner, const ggml_tensor * src, ggml_tensor * dst) {
            const auto start = cycles();
            const bool result = device_ops.cpy_tensor(owner, src, dst);
            if (result) {
                copied(start, ggml_nbytes(src));
            }
            return result;
        };
        return buffer;
    };
}

ggml_backend_t cpu_backend() {
    static ggml_backend_device device{};
    static ggml_backend backend{};
    device.iface.get_type = [](ggml_backend_dev_t) { return GGML_BACKEND_DEVICE_TYPE_CPU; };
    device.iface.get_buffer_type = [](ggml_backend_dev_t) { return ggml_backend_cpu_buffer_type(); };
    device.iface.supports_buft = [](ggml_backend_dev_t, ggml_backend_buffer_type_t type) {
        return ggml_backend_buft_is_host(type);
    };
    device.iface.supports_op = [](ggml_backend_dev_t, const ggml_tensor * node) {
        return node->op != GGML_OP_MUL_MAT && node->op != GGML_OP_FLASH_ATTN_EXT;
    };
    backend.device = &device;
    backend.iface.get_name = [](ggml_backend_t) { return "CPU"; };
    backend.iface.graph_compute = [](ggml_backend_t, ggml_cgraph * graph) {
        for (int index = 0; index < graph->n_nodes; ++index) {
            auto * node = graph->nodes[index];
            if (node->flags & GGML_TENSOR_FLAG_COMPUTE && !ggml_is_empty(node) &&
                node->op != GGML_OP_NONE && node->op != GGML_OP_VIEW && node->op != GGML_OP_PERMUTE &&
                node->op != GGML_OP_RESHAPE && node->op != GGML_OP_TRANSPOSE) {
                GGML_ASSERT(node->op != GGML_OP_MUL_MAT);
                const auto start = cycles();
                am_op(node);
                cpu_cycles += cycles() - start;
                ++fallback[node->op];
            }
        }
        return GGML_STATUS_SUCCESS;
    };
    return &backend;
}

struct Weight {
    void * source;
    ggml_backend_buffer_t buffer;
};

ggml_backend_buffer_t zero_weight(const ggml_tensor * tensor, size_t bytes) {
    static Weight weights[projections]{};
    for (auto & weight : weights) {
        if (!weight.source) {
            weight.source = tensor->data;
            weight.buffer = ggml_backend_alloc_buffer(xsai_device, bytes);
            GGML_ASSERT(weight.buffer);
            ++weight_count;
            weight_bytes += bytes;
            ggml_backend_buffer_set_usage(weight.buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        }
        if (weight.source == tensor->data) {
            GGML_ASSERT(weight.buffer->size == bytes);
            return weight.buffer;
        }
    }
    GGML_ABORT("unexpected projection");
}

struct Window {
    unsigned begin;
    ggml_backend_sched_t scheduler;
    ggml_cgraph graph;
    ggml_tensor inputs[max_leaves];
    ggml_tensor * leaves[max_leaves];
    ggml_tensor * original[max_leaves];
    ggml_tensor * keys[hash_size];
    ggml_bitset_t used[hash_size >> BITSET_SHR];
    int32_t uses[hash_size];
    unsigned projections;

    ggml_tensor * bind(ggml_tensor * source, bool projection = false) {
        if (!source) {
            return nullptr;
        }
        for (int index = 0; index < graph.n_nodes; ++index) {
            if (graph.nodes[index] == source) {
                return source;
            }
        }
        for (int index = 0; index < graph.n_leafs; ++index) {
            if (original[index] == source && (!projection || leaves[index]->buffer != host)) {
                return leaves[index];
            }
        }
        const int slot = graph.n_leafs++;
        GGML_ASSERT(slot < int(max_leaves));
        original[slot] = source;
        auto & leaf = inputs[slot];
        leaf = *source;
        leaf.op = GGML_OP_NONE;
        leaf.view_src = nullptr;
        leaf.view_offs = 0;
        std::memset(leaf.src, 0, sizeof leaf.src);
        if (!leaf.buffer) {
            leaf.buffer = host;
        }
        if (projection) {
            GGML_ASSERT(leaf.type == GGML_TYPE_Q8_0);
            if (AM_WEIGHT_FORMAT) {
                leaf.type = GGML_TYPE_I8;
                leaf.nb[0] = 1;
                for (int axis = 1; axis < 4; ++axis) {
                    leaf.nb[axis] = leaf.nb[axis - 1] * leaf.ne[axis - 1];
                }
            }
            const auto scales = AM_WEIGHT_FORMAT == 0 ? 0 : AM_WEIGHT_FORMAT == GGML_XSAI_Q8_CHANNEL ? leaf.ne[1] : 1;
            leaf.buffer = zero_weight(source, ggml_nbytes(&leaf) + scales * sizeof(float));
            leaf.data = ggml_backend_buffer_get_base(leaf.buffer);
        }
        return leaves[slot] = &leaf;
    }

    void bind_scales(ggml_tensor * product) {
        auto * codes = product->src[0];
        const int slot = graph.n_leafs++;
        GGML_ASSERT(slot < int(max_leaves) && ggml_nbytes(codes) % 64 == 0);
        auto & scales = inputs[slot];
        scales = {};
        scales.type = GGML_TYPE_F32;
        scales.buffer = codes->buffer;
        scales.data = static_cast<char *>(codes->data) + ggml_nbytes(codes);
        scales.ne[0] = AM_WEIGHT_FORMAT == GGML_XSAI_Q8_CHANNEL ? codes->ne[1] : 1;
        scales.nb[0] = sizeof(float);
        for (int axis = 1; axis < 4; ++axis) {
            scales.ne[axis] = 1;
            scales.nb[axis] = scales.ne[0] * sizeof(float);
        }
        std::fill_n(static_cast<float *>(scales.data), scales.ne[0], 1.f);
        original[slot] = leaves[slot] = &scales;
        GGML_ASSERT(ggml_backend_xsai_bind_q8(product, codes, &scales, ggml_xsai_q8_format(AM_WEIGHT_FORMAT)));
        ++uses[ggml_hash_find_or_insert(&graph.visited_hash_set, &scales)];
    }
};

Window windows[5];
unsigned count;
unsigned executed;
}

extern "C" void * __real_xsai_aligned_alloc(size_t alignment, size_t bytes);
extern "C" void * __wrap_xsai_aligned_alloc(size_t alignment, size_t bytes) {
    const auto start = cycles();
    void * ptr = __real_xsai_aligned_alloc(alignment, bytes);
    allocation_cycles += cycles() - start;
    allocation_failures += !ptr;
    return ptr;
}

extern "C" void am_gemm_sample(uint64_t elapsed, size_t scratch) {
    gemm_cycles += elapsed;
    ++gemm_calls;
    scratch_peak = std::max(scratch_peak, scratch);
}

extern "C" void am_init(void * base, size_t bytes) {
    GGML_ASSERT(xsai_pool_init(XSAI_POOL_BAREMETAL, capacity) == 0);
    auto * registry = ggml_backend_xsai_reg();
    GGML_ASSERT(ggml_backend_reg_dev_count(registry) == 1);
    xsai_device = ggml_backend_dev_init(ggml_backend_reg_dev_get(registry, 0), nullptr);
    host = ggml_backend_cpu_buffer_from_ptr(base, bytes);
    GGML_ASSERT(host && xsai_device);
    trace_transfers(ggml_backend_get_default_buffer_type(xsai_device));
}

extern "C" void am_schedule(ggml_tensor ** nodes, unsigned begin, unsigned end) {
    const auto start = cycles();
    GGML_ASSERT(count < 5 && begin < end && end - begin <= max_leaves);
    auto & window = windows[count++];
    window.begin = begin;
    window.projections = 0;
    auto & graph = window.graph;
    graph = {};
    graph.size = max_leaves;
    graph.nodes = nodes + begin;
    graph.n_nodes = end - begin;
    graph.leafs = window.leaves;
    std::memset(window.used, 0, sizeof window.used);
    std::memset(window.uses, 0, sizeof window.uses);
    graph.visited_hash_set = {hash_size, window.used, window.keys};
    graph.use_counts = window.uses;
    ggml_tensor * updates[cache_count]{};
    ggml_tensor * reads[cache_count]{};
    unsigned writes = 0;
    unsigned accesses = 0;
    // Native BF16 attention requires the 128-row PP256 path. Otherwise
    // preserve the exported FP32 query and FP16 KV format.
#if AM_TILE == 128 && AM_KV_XSAI && AM_PP == 256
    for (unsigned index = begin; index < end; ++index) {
        auto * node = nodes[index];
        if (node->op == GGML_OP_SET_ROWS) {
            GGML_ASSERT(node->type == GGML_TYPE_F16 && node->view_src->type == GGML_TYPE_F16);
            node->view_src->type = GGML_TYPE_BF16;
            node->type = GGML_TYPE_BF16;
        }
        if (node->op == GGML_OP_ROPE || (node->view_src && node->view_src->type == GGML_TYPE_BF16)) {
            GGML_ASSERT(!node->view_offs);
            if (node->type == GGML_TYPE_F32) {
                for (auto & stride : node->nb) {
                    GGML_ASSERT(stride % sizeof(float) == 0);
                    stride /= 2;
                }
            } else {
                GGML_ASSERT(node->type == GGML_TYPE_F16 || node->type == GGML_TYPE_BF16);
            }
            node->type = GGML_TYPE_BF16;
        }
    }
#endif
#if AM_DENSE
    load_fixture(nodes[begin]->src[0]);
    for (unsigned index = begin; index < end; ++index) {
        if (nodes[index]->op == GGML_OP_MUL) {
            load_fixture(nodes[index]->src[1]);
        }
    }
#endif
    for (unsigned index = begin; index < end; ++index) {
        auto * node = nodes[index];
        ggml_hash_find_or_insert(&graph.visited_hash_set, node);
        if (node->op == GGML_OP_SET_ROWS) {
            GGML_ASSERT(writes < cache_count && node->view_src == node->src[2]);
            if (AM_KV_XSAI) {
                auto * cache = node->view_src;
                auto & buffer = kv_buffers[writes];
                if (!buffer) {
                    buffer = ggml_backend_alloc_buffer(xsai_device, ggml_nbytes(cache));
                }
                GGML_ASSERT(buffer && buffer->size == ggml_nbytes(cache));
                cache->buffer = buffer;
                cache->data = ggml_backend_buffer_get_base(buffer);
            }
            updates[writes++] = node;
        }
        if (node->op == GGML_OP_FLASH_ATTN_EXT) {
            mask_cast = node->src[3];
            GGML_ASSERT(writes == accesses + 2);
            for (unsigned slot = 0; slot < 2; ++slot) {
                reads[accesses] = node->src[slot + 1];
                GGML_ASSERT(reads[accesses]->view_src == updates[accesses]->view_src);
                ++accesses;
            }
        }
        if (AM_EXPOSE_GLU && node->op == GGML_OP_GLU) {
            node->flags |= GGML_TENSOR_FLAG_OUTPUT;
        }
        if (node->op == GGML_OP_CPY && node->src[1] == node) {
            node->src[1] = nullptr;
        }
        node->data = nullptr;
        node->buffer = nullptr;
        node->view_src = window.bind(node->view_src);
        for (auto & src : node->src) {
            src = window.bind(src, node->op == GGML_OP_MUL_MAT && &src == &node->src[0]);
            if (src) {
                ++window.uses[ggml_hash_find_or_insert(&graph.visited_hash_set, src)];
            }
        }
        if (node->op == GGML_OP_MUL_MAT && node->src[0]->type == GGML_TYPE_I8) {
            window.bind_scales(node);
        }
#if AM_DENSE
        if (node->op == GGML_OP_MUL_MAT) {
            load_fixture(node->src[0]);
            if (node->src[2]) {
                load_fixture(node->src[2]);
            }
        }
#endif
        if (!ggml_backend_supports_op(xsai_device, node)) {
            ++rejected[node->op];
        }
    }
    nodes[end - 1]->flags |= GGML_TENSOR_FLAG_OUTPUT;
    ggml_backend_t devices[] = {xsai_device, cpu_backend()};
    const size_t graph_size = graph.n_nodes + graph.n_leafs <= 128 ? 128 : 2048;
    window.scheduler = ggml_backend_sched_new(devices, nullptr, 2, graph_size, false, true);
    GGML_ASSERT(ggml_backend_sched_alloc_graph(window.scheduler, &graph));
    setup_cycles += cycles() - start;
    GGML_ASSERT(writes == accesses);
    accesses = 0;
    for (unsigned index = begin; index < end; ++index) {
        auto * node = nodes[index];
        if (node->op == GGML_OP_SET_ROWS) {
            const auto backend = ggml_backend_sched_get_tensor_backend(window.scheduler, node);
            GGML_ASSERT(backend == (AM_KV_XSAI ? xsai_device : cpu_backend()));
        }
        if (node->op == GGML_OP_FLASH_ATTN_EXT) {
            GGML_ASSERT(ggml_backend_sched_get_tensor_backend(window.scheduler, node) == xsai_device);
            for (unsigned slot = 0; slot < 2; ++slot) {
                const auto * input = node->src[slot + 1];
                auto * update = updates[accesses];
                GGML_ASSERT(update->data && reads[accesses]->data == update->data);
                GGML_ASSERT(input->data && ggml_nbytes(input) == ggml_nbytes(update));
                GGML_ASSERT((input->data == update->data) == bool(AM_KV_XSAI));
                printf_("KV slot=%u writer=%s reader=XSAI bytes=%lu write=%p read=%p layer=%u\n",
                        slot, ggml_backend_name(ggml_backend_sched_get_tensor_backend(window.scheduler, update)),
                        ggml_nbytes(input), update->data, input->data, begin ? 2 : accesses / 2);
                ++accesses;
            }
        }
        if (node->op == GGML_OP_MUL_MAT) {
            GGML_ASSERT(ggml_backend_sched_get_tensor_backend(window.scheduler, node) == xsai_device);
            if (node->src[1]->op == GGML_OP_GLU && node->ne[1] > 1) {
                const auto * activation = node->src[1];
                const bool overlap = !ggml::xsai_backend::disjoint(node, activation->src[0]) ||
                                     !ggml::xsai_backend::disjoint(node, activation->src[1]);
                printf_("GLU alias=%u exposed=%u\n", unsigned(overlap),
                        unsigned(bool(activation->flags & GGML_TENSOR_FLAG_OUTPUT)));
            }
            ++window.projections;
        }
    }
    printf_("SCHEDULE begin=%u end=%u splits=%d xsai_q8=%u\n", begin, end,
            ggml_backend_sched_get_n_splits(window.scheduler), window.projections);
}

extern "C" void am_execute(unsigned begin) {
    if (!begin && windows[0].graph.n_nodes == 1) {
        GGML_ASSERT(mask_cast && mask_cast->op == GGML_OP_CPY);
        am_op(mask_cast);
    }
    for (auto & window : windows) {
        if (begin == window.begin) {
            GGML_ASSERT(ggml_backend_sched_graph_compute(window.scheduler, &window.graph) == GGML_STATUS_SUCCESS);
            executed += window.projections;
            return;
        }
    }
    GGML_ABORT("missing window");
}

extern "C" void am_activation(int reused, int glu) {
    reuses += reused;
    quantizations += !reused;
    glu_codes += glu;
}

extern "C" void am_gemm_route(int backend, int tile, int depth, int access, int rows, int fusion) {
    GGML_ASSERT(backend > 0 && backend < 4);
    ++routes[backend];
    fused += fusion;
    if (rows > 1) {
        ++prefill;
        GGML_ASSERT(backend == int(xsai::Backend::ame) && depth == 64 && (tile == 64 || tile == 128));
        direct += access == int(xsai::WeightAccess::normal_load);
        wide += tile == 128;
    }
}

#ifdef AM_SCOPE_kernel
extern "C" void am_kernel(ggml_tensor * query, unsigned warmup, unsigned reps) {
    const auto start = cycles();
    const auto rows = query->ne[1], depth = query->src[0]->ne[0], columns = query->ne[0];
    GGML_ASSERT(rows == 256 && depth == 1024 && columns == 2048);
    constexpr bool group = AM_WEIGHT_FORMAT == 0;
    constexpr bool tensor = AM_WEIGHT_FORMAT == GGML_XSAI_Q8_TENSOR;
    const auto groups = group ? depth / xsai::group_size : 1;
    xsai::memory::Pool pool;
    auto input = pool.allocate<float>(rows * depth);
    auto output = pool.allocate<float>(rows * columns);
    auto codes = pool.allocate<int8_t>(depth * columns);
    auto scales = pool.allocate<float>(tensor ? 1 : groups * columns);
    xsai::memory::Allocation<unsigned char> workspace;
    if (AM_WORKSPACE) {
        workspace = pool.allocate<unsigned char>(AM_WORKSPACE);
        GGML_ASSERT(workspace);
    }
    GGML_ASSERT(input && output && codes && scales);
#if AM_DENSE
    load_fixture(input.data(), input.bytes());
    load_fixture(codes.data(), codes.bytes());
    load_fixture(scales.data(), scales.bytes());
#else
    std::fill_n(scales.data(), scales.size(), 1.f);
#endif
    const xsai::TensorView activation(input.data(), {rows, depth});
    const xsai::TensorView result(output.data(), {rows, columns});
    const xsai::QuantizedView weight{
        {codes.data(), {depth, columns}, xsai::Layout::column_major(depth)},
        tensor ? xsai::TensorView(scales.data(), {1}) :
                 xsai::TensorView(scales.data(), {groups, columns}, xsai::Layout::column_major(groups)),
        group ? xsai::Format::q8_groupwise : tensor ? xsai::Format::q8_tensor : xsai::Format::q8_channel};
    xsai::Gemm gemm_operator(activation, weight, result, {}, {workspace.data(), workspace.bytes()});
    GGML_ASSERT(gemm_operator);
    const auto & info = gemm_operator.info();
    setup_cycles = cycles() - start;
    weight_count = 1;
    weight_bytes = codes.bytes() + scales.bytes();
    printf_("KERNEL rows=%ld depth=%ld columns=%ld workspace=%lu scratch=%lu\n",
            rows, depth, columns, workspace.bytes(), info.scratch_bytes);
    for (unsigned index = 0; index < warmup + reps; ++index) {
        uint64_t before, after;
        asm volatile("fence rw,rw\nrdinstret %0" : "=r"(before) :: "memory");
        const auto begin = cycles();
        const auto status = gemm_operator.run(activation, weight, result);
        const auto elapsed = cycles() - begin;
        asm volatile("rdinstret %0" : "=r"(after) :: "memory");
        GGML_ASSERT(status == xsai::Status::success);
        am_gemm_sample(elapsed, info.scratch_bytes);
        am_gemm_route(int(info.backend), info.atom.rows, info.atom.depth, int(info.weight_access), rows, 0);
        ++executed;
        if (index >= warmup) {
            printf_("MEASURE stage=pp256 part=kernel cycles=%lu instret=%lu\n", elapsed, after - before);
        }
    }
#if AM_DENSE
    auto compared = *query;
    compared.data = output.data();
    am_compare(&compared);
#endif
}
#endif

extern "C" void am_release() {
#ifndef AM_SCOPE_kernel
    GGML_ASSERT(count == 5 || count == 1);
#endif
    const auto memory = xsai_pool_stats();
    // Fused projections may share a GEMM. The host checks the exact graph,
    // route and sample counts against the workload and the matched image.
    GGML_ASSERT(executed && gemm_calls && !routes[1] &&
                !allocation_failures && memory.capacity == capacity && memory.peak_bytes <= capacity);
    GGML_ASSERT(direct == prefill && wide == (AM_TILE == 128 ? prefill : 0));
#if defined(AM_SCOPE_layer) && AM_DENSE && AM_KV_XSAI
    GGML_ASSERT(!cpu_cycles && prefill && routes[3] == prefill);
#ifndef GGML_XSAI_FUSED_Q8
    GGML_ASSERT(routes[3] == executed && gemm_calls == executed + fused * (AM_PP / AM_TILE - 1));
#endif
#endif
    while (count) {
        ggml_backend_sched_free(windows[--count].scheduler);
    }
    printf_("DISPATCH xsai_q8=%u peak_bytes=%lu capacity=%lu live=%lu weights=%u weight_bytes=%lu allocations=%lu\n",
            executed, memory.peak_bytes, memory.capacity, memory.live_bytes, weight_count, weight_bytes, memory.allocations);
    printf_("PROFILE setup_cycles=%lu cpu_cycles=%lu copy_cycles=%lu copies=%lu copy_bytes=%lu quantized=%u reused=%u glu_i8=%u\n",
            setup_cycles, cpu_cycles, copy_cycles, copies, copy_bytes, quantizations, reuses, glu_codes);
    printf_("COMPUTE gemm_calls=%lu gemm_cycles=%lu max_scratch=%lu allocation_cycles=%lu failures=%lu\n",
            gemm_calls, gemm_cycles, scratch_peak, allocation_cycles, allocation_failures);
    gemm_calls = gemm_cycles = scratch_peak = allocation_cycles = allocation_failures = 0;
    for (unsigned index = 0; index < GGML_OP_COUNT; ++index) {
        if (rejected[index] || fallback[index]) {
            printf_("PLACEMENT op=%s unsupported=%u cpu_calls=%u\n",
                    ggml_op_name(ggml_op(index)), rejected[index], fallback[index]);
        }
        rejected[index] = fallback[index] = 0;
    }
    setup_cycles = cpu_cycles = copy_cycles = copies = copy_bytes = 0;
    reuses = quantizations = glu_codes = 0;
    printf_("ROUTE weights=%s expose_glu=%u scalar=%u rvv=%u ame=%u prefill=%u direct=%u wide=%u fused=%u\n",
            AM_WEIGHT_NAME, unsigned(AM_EXPOSE_GLU), routes[1], routes[2], routes[3], prefill, direct, wide, fused);
    std::fill_n(routes, 4, 0u);
    prefill = direct = wide = fused = 0;
    executed = 0;
}
