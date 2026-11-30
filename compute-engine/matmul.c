#include "matmul.h"
#include "isa-bridge/dispatch.h"
/* TODO (Phase 4): Wrap g_matmul. */
void mx_matmul(float *out, const float *A, const float *B, int M, int N, int K) {
    g_matmul(out, A, B, M, N, K);
}
