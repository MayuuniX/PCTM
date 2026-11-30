#ifndef MX_DISPATCH_H
#define MX_DISPATCH_H

#include <stddef.h>

typedef void (*mx_matvec_fn)(float *out, const float *W, const float *x, int rows, int cols);
typedef void (*mx_matmul_fn)(float *out, const float *A, const float *B, int M, int N, int K);
typedef void (*mx_rmsnorm_fn)(float *out, const float *x, const float *g, int n);
typedef void (*mx_softmax_fn)(float *x, int n);

/* Globals filled by mx_isa_init() */
extern mx_matvec_fn  g_matvec;
extern mx_matmul_fn  g_matmul;
extern mx_rmsnorm_fn g_rmsnorm;
extern mx_softmax_fn g_softmax;

void mx_isa_init(void);

#endif
