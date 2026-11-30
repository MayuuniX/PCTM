#ifndef MX_GRAD_BUFFER_H
#include <stddef.h>
#define MX_GRAD_BUFFER_H
/* TODO (Phase 5): Pre-allocated gradient tensors reused per step. */
void  mx_grad_init(size_t total_floats);
void  mx_grad_shutdown(void);
float *mx_grad_acquire(size_t floats);
void  mx_grad_release_all(void);
#endif
