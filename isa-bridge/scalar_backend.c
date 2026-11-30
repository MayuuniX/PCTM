#include "scalar_backend.h"
#include <math.h>
#include <string.h>

void mx_scalar_matvec(float *out, const float *W, const float *x, int rows, int cols) {
    for (int r = 0; r < rows; r++) {
        float s = 0.0f;
        const float *row = W + (long)r * cols;
        for (int c = 0; c < cols; c++) s += row[c] * x[c];
        out[r] = s;
    }
}

void mx_scalar_matmul(float *out, const float *A, const float *B, int M, int N, int K) {
    /* TODO (Phase 3): Blocked matmul goes here, not scalar. */
    for (int i = 0; i < M; i++)
        for (int j = 0; j < N; j++) {
            float s = 0.0f;
            for (int k = 0; k < K; k++) s += A[i*K+k] * B[k*N+j];
            out[i*N+j] = s;
        }
}

void mx_scalar_rmsnorm(float *out, const float *x, const float *g, int n) {
    float ss = 0.0f;
    for (int i = 0; i < n; i++) ss += x[i] * x[i];
    float r = 1.0f / sqrtf(ss / n + 1e-5f);
    for (int i = 0; i < n; i++) out[i] = x[i] * r * g[i];
}

void mx_scalar_softmax(float *x, int n) {
    float mx = x[0];
    for (int i = 1; i < n; i++) if (x[i] > mx) mx = x[i];
    float sum = 0.0f;
    for (int i = 0; i < n; i++) { x[i] = expf(x[i] - mx); sum += x[i]; }
    for (int i = 0; i < n; i++) x[i] /= sum;
}
