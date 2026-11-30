#include "throughput.h"
#include <stdio.h>
void mx_throughput_record(long step, double seconds) { (void)step; (void)seconds; }
void mx_throughput_report(void) { fprintf(stderr, "[pctm] throughput (stub)\n"); }
