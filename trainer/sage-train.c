/* Skeleton entrypoint. Real implementation lives in production copy
 * at ~/.local/share/pc-truth-training/src/sage-train.c and will be
 * ported module-by-module in Phase 4. */
#include <stdio.h>
#include "isa-bridge/execution_wrapper.h"
#include "memory-engine/scratch-pool.h"

int main(void) {
    mx_exec_init();
    mx_scratch_init(64 * 1024 * 1024);  /* 64 MB scratch */
    fprintf(stderr, "[pctm] skeleton main — no training here yet\n");
    mx_scratch_shutdown();
    return 0;
}
