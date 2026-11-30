#include "avx_backend.h"
#include "scalar_backend.h"

/* TODO (Phase 8): AVX intrinsics. Only safe when detect.c sees has_avx. */
void mx_avx_matvec(float *out, const float *W, const float *x, int rows, int cols) {
    mx_scalar_matvec(out, W, x, rows, cols);
}

void mx_avx_matmul(float *out, const float *A, const float *B, int M, int N, int K) {
    mx_scalar_matmul(out, A, B, M, N, K);
}
