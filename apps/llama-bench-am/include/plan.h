#pragma once

#include <stdint.h>
#include "ggml.h"

// Little-endian LP64. No host pointers or tensor values other than graph
// inputs. All offsets are relative to the same backing arena in both graphs.
struct PlanHeader {
    uint32_t magic, version;
    uint64_t arena_bytes;
};
struct GraphHeader {
    uint32_t tokens, tensors, nodes, inputs;
};
struct TensorDesc {
    uint64_t offset, bytes, view_offs;
    int64_t ne[4];
    uint64_t nb[4];
    int32_t type, op, flags, view_src;
    int32_t src[GGML_MAX_SRC], params[GGML_MAX_OP_PARAMS/4];
    char name[GGML_MAX_NAME];
};
struct InputDesc {
    uint32_t tensor, bytes;
};
// PlanHeader followed by prefill and optionally tg1, each containing:
// GraphHeader, TensorDesc[tensors], uint32_t node_indices[nodes], then
// (InputDesc, bytes of input) repeated inputs times. No inter-record padding.
#define PLAN_MAGIC 0x414d5147u
#define PLAN_VERSION 1u
