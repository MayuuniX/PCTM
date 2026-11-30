#include "gradient-buffer.h"
#include "aligned-allocator.h"
static float *g_buf = NULL;
static size_t g_cap = 0, g_used = 0;
void mx_grad_init(size_t n) { g_buf = mx_aligned_alloc(n * sizeof(float)); g_cap = n; g_used = 0; }
void mx_grad_shutdown(void) { mx_aligned_free(g_buf); g_buf = NULL; g_cap = g_used = 0; }
float *mx_grad_acquire(size_t n) {
    if (g_used + n > g_cap) return NULL;
    float *p = g_buf + g_used;
    g_used += n;
    return p;
}
void mx_grad_release_all(void) { g_used = 0; }
