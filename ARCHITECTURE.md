# PCTM Architecture

See the full blueprint document: `PCTM-BLUEPRINT.md` (in `~/mayuunix/docs/`).

## Current phase

**Phase 2: ISA Bridge skeleton** — target completed.

- `detect.c` — CPUID stub, returns Westmere assumptions
- `cpu_profile.c` — profile stub, returns westmere
- `dispatch.c` — SSE if has_sse2, else scalar (stub logic)
- `scalar_backend.c` — full implementation
- `sse_backend.c` — delegates to scalar (Phase 3 will replace)

## Next phases (per blueprint)

| Phase | Target | Files |
|---|---|---|
| 3 | SSE4.2 intrinsics | `sse_backend.c` |
| 4 | Blocked matmul, fused ops | `blocked-matmul.c`, `activation-fusion.c` |
| 5 | Memory engine | `scratch-pool.c`, `gradient-buffer.c` |
| 6 | Optimizer fusion | `optimizer-fusion.c` |
| 7 | Performance counters | `cpu-counters.c` |
| 8 | AVX backend | `avx_backend.c` |
| 9 | AVX translation (optional) | not yet scaffolded |

## Design principles (enforced)

1. Native execution first.
2. No mandatory AVX.
3. Numerical stability over speed.
4. Separate math from hardware.
5. Memory efficiency.
6. Local-first operation.
