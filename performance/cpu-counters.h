#ifndef MX_CPU_COUNTERS_H
#define MX_CPU_COUNTERS_H
/* TODO (Phase 7): perf_event_open wrapper. */
int mx_cpu_counters_open(void);
void mx_cpu_counters_close(void);
#endif
