# PCTM — MayuuniX CPU-Adaptive Training Engine

**Status:** Skeleton (Phase 2 in progress)
**Reference hardware:** Dell Inspiron One 2310 / Intel Core i3-380M (Westmere)
**Reference ISA:** SSE4.2 (no AVX, no AVX2, no FMA)

## What this tree is

This is the target architecture for the next stage of NAMEK — an ISA-aware,
multi-backend training engine. It replaces the monolithic `sage-train.c` with
a modular tree where:

- `isa-bridge/` detects the CPU and dispatches math to the right backend.
- `compute-engine/` holds the math kernels.
- `memory-engine/` reduces allocation and cache overhead.
- `performance/` measures what is actually happening.
- `trainer/` orchestrates.

**Every .c file currently compiles and links.** Most are stubs that delegate
to `scalar_backend.c`. That is intentional — the tree grows module-by-module.

## Build

    make

Produces:
    libpctm.a       static library
    sage-train      skeleton binary

## Run

    ./sage-train

Prints:
    [pctm] backend: sse
    [pctm] execution wrapper ready
    [pctm] skeleton main — no training here yet

## Reference

See `ARCHITECTURE.md` for the full blueprint.
See `~/mayuunix/docs/NAMEK-PIPELINE.md` for the existing trainer.

## License

MayuuniX Free Development Licence v1.0 (MXFDL-1.0).
