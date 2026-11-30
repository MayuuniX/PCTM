#ifndef MX_SCRATCH_POOL_H
#define MX_SCRATCH_POOL_H
#include <stddef.h>
/* TODO (Phase 5): Reusable scratch allocator. */
void  mx_scratch_init(size_t total_bytes);
void  mx_scratch_shutdown(void);
float *mx_scratch_acquire(size_t floats);
void  mx_scratch_release_all(void);
#endif
