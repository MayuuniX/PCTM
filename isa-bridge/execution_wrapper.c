#include "execution_wrapper.h"
#include "dispatch.h"
#include <stdio.h>

void mx_exec_init(void) {
    mx_isa_init();
    fprintf(stderr, "[pctm] execution wrapper ready\n");
}
