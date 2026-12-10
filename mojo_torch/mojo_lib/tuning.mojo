# Kernel tuning parameters. `mojo_torch.autotune` rewrites this file in a
# generated project with the fastest variant measured on the target machine.
comptime MM_MR = 6  # rows of A per GEMM micro-tile (6x2 -> 15/16 AVX2 YMM regs, zero spills)
comptime MM_NV = 2  # SIMD vectors of B/C columns per GEMM micro-tile
comptime MV_NV = 8  # SIMD vectors per tile for single-row (mat-vec) GEMMs
