#include "detect.h"
#include <stdio.h>

/* TODO (Phase 2): Implement CPUID-based feature detection.
 * Must check XGETBV for AVX OS support before claiming has_avx. */
mx_cpu_features mx_detect_cpu(void) {
    mx_cpu_features f = {0};
    f.has_sse2 = 1;             /* always true on x86_64 */
    f.physical_cores = 2;
    f.logical_threads = 4;
    fprintf(stderr, "[pctm] detect stub — assuming Westmere\n");
    return f;
}
