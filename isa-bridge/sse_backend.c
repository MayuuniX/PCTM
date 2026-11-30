#include "sse_backend.h"
#include <smmintrin.h>  /* SSE4.1 */
#include <math.h>
#include <string.h>

/* TODO (Phase 3): Replace with real SSE4.2 intrinsics.
 * For now: delegate to scalar so the tree links and runs. */
#include "scalar_backend.h"

void mx_sse_matvec(float *out, const float *W, const float *x, int rows, int cols) {
    /* Placeholder: will use _mm_loadu_ps / _mm_mul_ps / _mm_add_ps */
    mx_scalar_matvec(out, W, x, rows, cols);
}

void mx_sse_matmul(float *out, const float *A, const float *B, int M, int N, int K) {
    mx_scalar_matmul(out, A, B, M, N, K);
}

void mx_sse_rmsnorm(float *out, const float *x, const float *g, int n) {
    mx_scalar_rmsnorm(out, x, g, n);
}

void mx_sse_softmax(float *x, int n) {
    mx_scalar_softmax(x, n);
}
