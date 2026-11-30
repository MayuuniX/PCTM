#include "aligned-allocator.h"
#include <stdlib.h>
#include <stdio.h>
void *mx_aligned_alloc(size_t size) {
    void *p = NULL;
    if (posix_memalign(&p, 64, size) != 0) {
        fprintf(stderr, "[pctm] aligned_alloc failed: %zu bytes\n", size);
        return NULL;
    }
    return p;
}
void mx_aligned_free(void *ptr) { free(ptr); }
