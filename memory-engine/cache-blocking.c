#include "cache-blocking.h"
int mx_block_size_for(int l1_bytes, int l2_bytes) {
    (void)l2_bytes;
    return l1_bytes / (int)sizeof(float) / 4;  /* heuristic */
}
