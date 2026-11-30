#include "matvec.h"
void mx_matvec(float *out, const float *W, const float *x, int rows, int cols) {
    g_matvec(out, W, x, rows, cols);
}
