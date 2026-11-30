#include "scratch-pool.h"
#include "aligned-allocator.h"
#include <stdio.h>
static float *g_pool = NULL;
static size_t g_pool_size = 0;
static size_t g_used = 0;
void mx_scratch_init(size_t total_bytes) {
    g_pool = mx_aligned_alloc(total_bytes);
    g_pool_size = g_pool ? total_bytes / sizeof(float) : 0;
    g_used = 0;
}
void mx_scratch_shutdown(void) { mx_aligned_free(g_pool); g_pool = NULL; g_pool_size = g_used = 0; }
float *mx_scratch_acquire(size_t floats) {
    if (g_used + floats > g_pool_size) { fprintf(stderr, "[pctm] scratch overflow\n"); return NULL; }
    float *p = g_pool + g_used;
    g_used += floats;
    return p;
}
void mx_scratch_release_all(void) { g_used = 0; }
