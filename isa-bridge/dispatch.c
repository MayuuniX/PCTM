#include "dispatch.h"
#include "scalar_backend.h"
#include "sse_backend.h"
#include "detect.h"
#include <stdio.h>

mx_matvec_fn  g_matvec  = NULL;
mx_matmul_fn  g_matmul  = NULL;
mx_rmsnorm_fn g_rmsnorm = NULL;
mx_softmax_fn g_softmax = NULL;

/* TODO (Phase 2): Wire in cpu_profile + real dispatch.
 * For now: SSE if available, else scalar. */
void mx_isa_init(void) {
    mx_cpu_features f = mx_detect_cpu();
    if (f.has_sse2) {
        g_matvec  = mx_sse_matvec;
        g_matmul  = mx_sse_matmul;
        g_rmsnorm = mx_sse_rmsnorm;
        g_softmax = mx_sse_softmax;
        fprintf(stderr, "[pctm] backend: sse\n");
    } else {
        g_matvec  = mx_scalar_matvec;
        g_matmul  = mx_scalar_matmul;
        g_rmsnorm = mx_scalar_rmsnorm;
        g_softmax = mx_scalar_softmax;
        fprintf(stderr, "[pctm] backend: scalar\n");
    }
}
