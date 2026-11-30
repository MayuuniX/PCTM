#ifndef MX_CPU_PROFILE_H
#define MX_CPU_PROFILE_H

#include "detect.h"

typedef struct {
    const char *name;
    const char *preferred_backend;
    int cache_l1_bytes;
    int cache_l2_bytes;
    int cache_l3_bytes;
    int cache_block_size;
} mx_cpu_profile;

mx_cpu_profile mx_profile_select(mx_cpu_features f);
const char *mx_profile_name(void);

#endif
