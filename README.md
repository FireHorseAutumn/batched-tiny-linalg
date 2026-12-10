# batched-tiny-linalg

Calibration, tracking, and robotics solvers often need to factor thousands of tiny matrices. A general-purpose library can spend more time preparing calls than doing arithmetic at those sizes.

This repository provides batched Cholesky factorization and solve for symmetric positive-definite matrices up to `n=32`. Cholesky turns such a matrix into a triangular factor, which then solves linear systems without forming an explicit inverse. The CUDA implementation keeps each matrix in registers and uses either one thread or one warp per matrix. A fused kernel handles factorization and solve together.

## The 60-case sweep

The best CUDA variant won **58 of 60 configurations** against cuSOLVER's batched `potrf` plus `potrs`, spanning FP32 and FP64, `n=2..32`, and batches from 64 to 65,536. The largest measured win was **160.10x**; the smallest was **1.04x**.

Selected CUDA-event medians from an RTX 5060 Laptop with CUDA 13.2:

| Precision | n | Batch | Custom CUDA | cuSOLVER | Custom / cuSOLVER time |
|---|--:|--:|--:|--:|--:|
| FP32 | 2 | 65,536 | 0.014 ms | 2.32 ms | 0.0062x |
| FP32 | 32 | 1,024 | 0.098 ms | 0.179 ms | 0.55x |
| FP64 | 32 | 64 | 0.145 ms | 0.126 ms | 1.15x |
| FP64 | 32 | 65,536 | 60.9 ms | 90.2 ms | 0.68x |

The two losses are both FP64, `n=32`, at batches 64 and 1,024. At the largest batch the custom kernel wins again. The full tables, including the second loss at batch 1,024, are preserved in [docs/RUNGS.md](docs/RUNGS.md) and [`data/cholesky_sweep.json`](data/cholesky_sweep.json).

Single-thread Eigen still wins the trivial CPU-friendly cases such as `n<=3`, batch 64. The warp-per-matrix variant also loses badly to thread-per-matrix for some large FP64 batches. Both variants remain available because their win zones differ.

## Correctness

Tests compare against Eigen and check the residual of the computed solve rather than requiring bitwise equality between different factorization orders. The benchmark reports every tested library win alongside the custom-kernel wins.

For small batches, the main advantage is call structure: one kernel launch instead of a factor call, a solve call, workspace handling, and pointer-array indirection. At larger sizes arithmetic and register pressure matter more, which is why the win zone closes.

## Build and use

Requires CMake, a CUDA toolchain, and Eigen3.

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
./build/bench_cholesky
```

The benchmark writes `bench_cholesky_results.json`. Device kernels live in `include/btl/`; host wrappers are in `src/`. The single-file `include/btl/cholesky.cuh` can also be reused on its own.

[docs/RUNGS.md](docs/RUNGS.md) contains the complete 60-row record, timing conventions, machine metadata, and analysis of the losing cases.
