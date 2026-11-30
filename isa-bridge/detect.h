#ifndef MX_DETECT_H
#define MX_DETECT_H

#include <stdint.h>

typedef struct {
    int has_sse2;
    int has_sse3;
    int has_ssse3;
    int has_sse4_1;
    int has_sse4_2;
    int has_avx;
    int has_avx2;
    int has_fma;
    int physical_cores;
    int logical_threads;
} mx_cpu_features;

/* Detects CPU features via CPUID. Never use /proc/cpuinfo for
 * execution decisions — use it only for diagnostics. */
mx_cpu_features mx_detect_cpu(void);

#endif
