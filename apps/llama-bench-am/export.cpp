// Capture the graph after llama.cpp has both allocated it and set the inputs.
#include "plan.h"
#include "ggml-backend.h"
#include "llama.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using Bytes = std::vector<char>;
struct Graph {
    uint32_t tokens;
    std::vector<TensorDesc> tensors;
    std::vector<uint32_t> nodes;
    std::map<uint32_t, Bytes> inputs;

    // Validate the actual llama_decode inputs, not just allocated capacity.
    // In particular, tg1 must append to the prompt, not decode into an
    // empty cache. Follow edges, since the leaf numbers are not an ABI.
    template<typename T> T input(int id, size_t i) const {
        const Bytes & bytes = inputs.at(id);
        if (i >= bytes.size()/sizeof(T)) throw std::runtime_error("short graph input");
        T value;
        std::memcpy(&value, bytes.data() + i*sizeof(T), sizeof value);
        return value;
    }

    void validate() const {
        auto src = [&](ggml_op op, const char * name) {
            for (auto id : nodes) {
                const auto & d = tensors.at(id);
                if (d.op == op && !std::strcmp(d.name, name)) return d.src[1];
            }
            throw std::runtime_error(std::string("missing graph node: ") + name);
        };
        const int positions = src(GGML_OP_ROPE, "Qcur-2");
        const int k = src(GGML_OP_SET_ROWS, "cache_k_l2 (view)");
        const int v = src(GGML_OP_SET_ROWS, "cache_v_l2 (view)");
        const auto & attention = tensors.at(nodes.at(96));
        const auto & cast = tensors.at(attention.src[3]);
        if (attention.op != GGML_OP_FLASH_ATTN_EXT || cast.op != GGML_OP_CPY || cast.type != GGML_TYPE_F16)
            throw std::runtime_error("unexpected flash mask");
        const int mask = cast.src[0];
        for (unsigned i = 0; i < tokens; ++i) {
            const int pos = tokens == 1 ? 128 : int(i);
            if (input<int32_t>(positions, i) != pos || input<int64_t>(k, i) != pos)
                throw std::runtime_error("wrong positions or K slots");
            if (input<int64_t>(v, i) != pos) throw std::runtime_error("wrong V slots");
            for (int j = 0; j < 256; ++j)
                if (input<float>(mask, i*256 + j) != (j <= pos ? 0.0f : -INFINITY))
                    throw std::runtime_error("unexpected causal mask");
        }
    }
};
struct GraphArchive {
    std::map<void *, uint64_t> bases;
    uint64_t size = 0;
    std::vector<Graph> graphs;

    uint64_t offset(const ggml_tensor * t) {
        if (!t->buffer || !t->data) throw std::runtime_error("unallocated tensor");
        void * base = ggml_backend_buffer_get_base(t->buffer);
        const size_t bytes = ggml_backend_buffer_get_size(t->buffer);
        const uintptr_t rel = uintptr_t(t->data) - uintptr_t(base);
        if (!base || rel > bytes || ggml_nbytes(t) > bytes - rel)
            throw std::runtime_error(std::string("invalid buffer range for ") + t->name);
        auto it = bases.emplace(base, size);
        if (it.second) {
            std::fprintf(stderr, "buffer %zu bytes=%zu usage=%d first=%s\n",
                         bases.size(), bytes, int(ggml_backend_buffer_get_usage(t->buffer)), t->name);
            size += (bytes + 4095) & ~uint64_t(4095);
        }
        return it.first->second + rel;
    }

    void capture(ggml_cgraph * gf, uint32_t tokens) {
        Graph & g = graphs.emplace_back();
        g.tokens = tokens;
        std::vector<ggml_tensor *> all;
        std::map<ggml_tensor *, int32_t> ids;
        auto id = [&](ggml_tensor * t) -> int32_t {
            if (!t) return -1;
            auto it = ids.emplace(t, int32_t(all.size()));
            if (it.second) all.push_back(t);
            return it.first->second;
        };
        std::map<std::string, int> ops;
        for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
            auto * t = ggml_graph_node(gf, i);
            g.nodes.push_back(id(t));
            ++ops[ggml_op_desc(t)];
        }
        // Follow every source and view edge, including leaves that do not
        // occur in ggml_graph_nodes(). IDs are local to one graph.
        for (size_t i = 0; i < all.size(); ++i) {
            const ggml_tensor * t = all[i];
            TensorDesc d{};
            d.offset = offset(t);
            d.bytes = ggml_nbytes(t);
            d.type = t->type;
            d.op = t->op;
            d.flags = t->flags;
            d.view_src = id(t->view_src);
            d.view_offs = t->view_offs;
            for (int j = 0; j < GGML_MAX_SRC; ++j) d.src[j] = id(t->src[j]);
            std::copy_n(t->ne, 4, d.ne);
            std::copy_n(t->nb, 4, d.nb);
            std::memcpy(d.params, t->op_params, sizeof d.params);
            std::snprintf(d.name, sizeof d.name, "%s", t->name);
            g.tensors.push_back(d);
            if (t->flags & GGML_TENSOR_FLAG_INPUT) {
                if (t->op != GGML_OP_NONE || !ggml_is_contiguous(t) || d.bytes > UINT32_MAX ||
                    ggml_backend_buffer_get_usage(t->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS)
                    throw std::runtime_error("unexpected graph input");
                Bytes & data = g.inputs[i];
                data.resize(d.bytes);
                ggml_backend_tensor_get(t, data.data(), 0, data.size());
                std::fprintf(stderr, "input %s %s bytes=%zu\n", t->name, ggml_type_name(t->type), data.size());
            }
        }
        std::fprintf(stderr, "tokens=%u tensors=%zu nodes=%zu inputs=%zu", tokens,
                     g.tensors.size(), g.nodes.size(), g.inputs.size());
        for (const auto & op : ops) std::fprintf(stderr, " %s=%d", op.first.c_str(), op.second);
        std::fprintf(stderr, "\n");
        if (std::getenv("AM_DUMP_GRAPH")) {
            for (auto index : g.nodes) {
                const auto & node = g.tensors.at(index);
                std::fprintf(stderr, "%u %s %s %lldx%lldx%lld src=%d,%d,%d,%d view=%d\n",
                             index, ggml_op_name(ggml_op(node.op)), node.name, (long long)node.ne[0],
                             (long long)node.ne[1], (long long)node.ne[2], node.src[0], node.src[1],
                             node.src[2], node.src[3], node.view_src);
            }
        }
        g.validate();
    }

    void write(const char * path) const {
        std::ofstream out;
        out.exceptions(std::ios::failbit | std::ios::badbit);
        out.open(path, std::ios::binary);
        auto record = [&](const auto & obj) {
            out.write(reinterpret_cast<const char *>(&obj), sizeof obj);
        };
        record(PlanHeader{PLAN_MAGIC, PLAN_VERSION, size});
        for (const auto & g : graphs) {
            record(GraphHeader{g.tokens, uint32_t(g.tensors.size()), uint32_t(g.nodes.size()),
                               uint32_t(g.inputs.size())});
            for (const auto & t : g.tensors) record(t);
            for (uint32_t n : g.nodes) record(n);
            for (const auto & input : g.inputs) {
                record(InputDesc{input.first, uint32_t(input.second.size())});
                out.write(input.second.data(), input.second.size());
            }
        }
        out.close();
    }
};
GraphArchive archive;
uint32_t decoding;
}

extern "C" ggml_status __real_ggml_backend_sched_graph_compute_async(ggml_backend_sched_t, ggml_cgraph *);
extern "C" ggml_status __wrap_ggml_backend_sched_graph_compute_async(ggml_backend_sched_t sched, ggml_cgraph * gf) {
    if (decoding) archive.capture(gf, decoding);
    return __real_ggml_backend_sched_graph_compute_async(sched, gf);
}

// Use native llama-bench batching and CLI. No x86-specific repacking.
int native_llama_bench(int, char **);
extern "C" llama_model *__real_llama_model_load_from_file(const char *, llama_model_params);
extern "C" llama_model *__wrap_llama_model_load_from_file(const char *path, llama_model_params mp) {
    if (!mp.use_synthetic_weights || mp.synthetic_alloc_layer_stop >= 0)
        throw std::runtime_error("capture requires --fake-like and --estimate-layers 0");
    mp.use_extra_bufts = false;
    return __real_llama_model_load_from_file(path, mp);
}
extern "C" int32_t __real_llama_decode(llama_context *, llama_batch);
extern "C" int32_t __wrap_llama_decode(llama_context *ctx, llama_batch batch) {
    decoding = batch.n_tokens;
    int rc = __real_llama_decode(ctx, batch);
    decoding = 0;
    return rc;
}

int main(int argc, char ** argv) try {
    if (argc < 3) throw std::runtime_error("usage: export plan.bin [llama-bench flags]");
    const std::string path = argv[1];
    argv[1] = argv[0];
    const int rc = native_llama_bench(argc - 1, argv + 1);
    if (rc) return rc;
    if (archive.graphs.empty() || archive.graphs.size() > 2 ||
        (archive.graphs.size() == 2 && archive.graphs[1].tokens != 1))
        throw std::runtime_error("expected one prefill graph and optional tg1");
    archive.write(path.c_str());
    std::fprintf(stderr, "arena_bytes=%llu\n", (unsigned long long)archive.size);
    return 0;
} catch (const std::exception & e) {
    std::fprintf(stderr, "export: %s\n", e.what());
    return 1;
}
