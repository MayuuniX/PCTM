#ifndef MX_AVX_BACKEND_H
#define MX_AVX_BACKEND_H

/* TODO (Phase 8): Only compiled when targeting AVX. */
void mx_avx_matvec(float *out, const float *W, const float *x, int rows, int cols);
void mx_avx_matmul(float *out, const float *A, const float *B, int M, int N, int K);

#endif
