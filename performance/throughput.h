#ifndef MX_THROUGHPUT_H
#define MX_THROUGHPUT_H
/* TODO (Phase 7): steps/min, tokens/s, flops/s. */
void mx_throughput_record(long step, double seconds);
void mx_throughput_report(void);
#endif
