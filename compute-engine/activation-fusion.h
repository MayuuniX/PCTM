#ifndef MX_ACT_FUSION_H
#define MX_ACT_FUSION_H
/* TODO (Phase 4): Fused SiLU(gate) * up in one pass. */
void mx_silu_mul(float *out, const float *gate, const float *up, int n);
#endif
