#include "rmsnorm.h"
#include "isa-bridge/dispatch.h"
void mx_rmsnorm(float *out, const float *x, const float *g, int n) {
    g_rmsnorm(out, x, g, n);
}
