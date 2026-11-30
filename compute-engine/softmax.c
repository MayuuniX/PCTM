#include "softmax.h"
#include "isa-bridge/dispatch.h"
void mx_softmax(float *x, int n) { g_softmax(x, n); }
