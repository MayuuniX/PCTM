#ifndef MX_ALIGNED_ALLOC_H
#define MX_ALIGNED_ALLOC_H
#include <stddef.h>
void *mx_aligned_alloc(size_t size);   /* 64-byte aligned */
void  mx_aligned_free(void *ptr);
#endif
