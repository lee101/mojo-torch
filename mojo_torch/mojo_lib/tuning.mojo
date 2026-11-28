# Kernel tuning parameters. `mojo_torch.autotune` rewrites this file in a
# generated project with the fastest variant measured on the target machine.
comptime MM_MR = 4  # rows of A per GEMM micro-tile
comptime MM_NV = 2  # SIMD vectors of B/C columns per GEMM micro-tile
comptime MV_NV = 8  # SIMD vectors per tile for single-row (mat-vec) GEMMs
