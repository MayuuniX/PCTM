#ifndef MX_BLOCKED_MATMUL_H
#define MX_BLOCKED_MATMUL_H
/* TODO (Phase 4): Cache-blocked matmul using profile.cache_block_size. */
void mx_blocked_matmul(float *out, const float *A, const float *B,
                       int M, int N, int K, int block);
#endif
