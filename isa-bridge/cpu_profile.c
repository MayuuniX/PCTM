#include "cpu_profile.h"
#include <stdio.h>

/* TODO (Phase 2): Load from profiles JSON or hardcode map. */
mx_cpu_profile mx_profile_select(mx_cpu_features f) {
    mx_cpu_profile p = {"westmere", "sse_backend", 32768, 262144, 4194304, 32};
    fprintf(stderr, "[pctm] profile stub — selected %s (avx=%d)\n", p.name, f.has_avx);
    return p;
}

const char *mx_profile_name(void) { return "westmere"; }
