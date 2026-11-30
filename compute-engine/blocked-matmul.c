#include "blocked-matmul.h"
#include "matmul.h"
void mx_blocked_matmul(float *out, const float *A, const float *B,
                       int M, int N, int K, int block) {
    (void)block;
    mx_matmul(out, A, B, M, N, K);
}
