#ifndef MX_MATVEC_H
#define MX_MATVEC_H
#include "isa-bridge/dispatch.h"
/* Public: matvec through the active dispatch. */
void mx_matvec(float *out, const float *W, const float *x, int rows, int cols);
#endif
