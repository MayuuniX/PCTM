#include "profiler.h"
#include <stdio.h>
#if defined(__x86_64__)
static inline uint64_t _rdtsc(void) {
    unsigned lo, hi;
    __asm__ __volatile__("rdtsc" : "=a"(lo), "=d"(hi));
    return ((uint64_t)hi << 32) | lo;
}
#else
static inline uint64_t _rdtsc(void) { return 0; }
#endif
static const char *g_label = NULL;
static uint64_t g_start = 0;
uint64_t mx_rdtsc(void) { return _rdtsc(); }
void mx_profiler_start(const char *label) { g_label = label; g_start = _rdtsc(); }
double mx_profiler_stop(void) {
    uint64_t end = _rdtsc();
    double cycles = (double)(end - g_start);
    if (g_label) fprintf(stderr, "[pctm] %s: %.0f cycles\n", g_label, cycles);
    g_label = NULL;
    return cycles;
}
