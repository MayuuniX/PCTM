#ifndef MX_PROFILER_H
#define MX_PROFILER_H
#include <stdint.h>
uint64_t mx_rdtsc(void);
void     mx_profiler_start(const char *label);
double   mx_profiler_stop(void);  /* returns ms */
#endif
