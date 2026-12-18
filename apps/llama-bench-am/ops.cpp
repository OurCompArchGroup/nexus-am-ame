#ifdef AM_GGML_CPU_C_TU

/*
 * Build this same source as C once. Including the production implementation
 * here keeps its private threadpool layout and MUL_MAT implementation exact,
 * without compiling or linking GGML's managed graph/threadpool runner.
 */
#include "ggml-cpu.c"

static struct ggml_threadpool am_pool;
static bool am_pool_ready;

void am_ggml_cpu_params_init(struct ggml_compute_params * params, void * scratch, size_t bytes) {
    if (!am_pool_ready) {
        atomic_init(&am_pool.n_graph, 1);
        atomic_init(&am_pool.n_barrier, 0);
        atomic_init(&am_pool.n_barrier_passed, 0);
        atomic_init(&am_pool.current_chunk, 0);
        atomic_init(&am_pool.stop, false);
        atomic_init(&am_pool.pause, false);
        atomic_init(&am_pool.abort, 0);
        am_pool.workers = NULL;
        am_pool.n_threads = 1;
        am_pool.prio = 0;
        am_pool.poll = 0;
        am_pool.ec = GGML_STATUS_SUCCESS;
        am_pool_ready = true;
    }
    params->ith = 0;
    params->nth = 1;
    params->wsize = bytes;
    params->wdata = scratch;
    params->threadpool = &am_pool;
}

void am_ggml_compute_forward_mul_mat(
        const struct ggml_compute_params * params,
        struct ggml_tensor * dst) {
    ggml_compute_forward_mul_mat(params, dst);
}

#else

#include <cstddef>

#include "ggml-cpu-impl.h"
#include "ggml-cpu.h"
#include "ggml-impl.h"
#include "binary-ops.h"
#include "ops.h"

extern "C" void * am_scratch(size_t bytes);
extern "C" void am_ggml_cpu_params_init(ggml_compute_params * params, void * scratch, size_t bytes);
extern "C" void am_ggml_compute_forward_mul_mat(const ggml_compute_params * params, ggml_tensor * dst);

extern "C" void am_op(struct ggml_tensor * dst) {
    if (dst == nullptr) {
        ggml_abort(__FILE__, __LINE__, "am_op received null tensor");
    }

    ggml_compute_params params = {};
    constexpr size_t scratch_bytes = 64u * 1024u * 1024u;
    am_ggml_cpu_params_init(&params, am_scratch(scratch_bytes), scratch_bytes);

    switch (dst->op) {
        case GGML_OP_ADD:
            ggml_compute_forward_add(&params, dst);
            return;
        case GGML_OP_MUL:
            ggml_compute_forward_mul(&params, dst);
            return;
        case GGML_OP_RMS_NORM:
            ggml_compute_forward_rms_norm(&params, dst);
            return;
        case GGML_OP_MUL_MAT:
            am_ggml_compute_forward_mul_mat(&params, dst);
            return;
        case GGML_OP_CPY:
            ggml_compute_forward_cpy(&params, dst);
            return;
        case GGML_OP_CONT:
            ggml_compute_forward_cont(&params, dst);
            return;
        case GGML_OP_GET_ROWS:
            ggml_compute_forward_get_rows(&params, dst);
            return;
        case GGML_OP_SET_ROWS:
            ggml_compute_forward_set_rows(&params, dst);
            return;
        case GGML_OP_SOFT_MAX:
            ggml_compute_forward_soft_max(&params, dst);
            return;
        case GGML_OP_ROPE:
            ggml_compute_forward_rope(&params, dst);
            return;
        case GGML_OP_GLU:
            ggml_compute_forward_glu(&params, dst);
            return;
        default:
            ggml_abort(__FILE__, __LINE__, "unsupported llama-bench-am op %d", (int) dst->op);
    }
}

#endif
