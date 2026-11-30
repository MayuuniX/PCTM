#ifndef MX_SCALAR_BACKEND_H
#define MX_SCALAR_BACKEND_H

void mx_scalar_matvec(float *out, const float *W, const float *x, int rows, int cols);
void mx_scalar_matmul(float *out, const float *A, const float *B, int M, int N, int K);
void mx_scalar_rmsnorm(float *out, const float *x, const float *g, int n);
void mx_scalar_softmax(float *x, int n);

#endif
