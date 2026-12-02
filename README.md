# CUDA Matrix Multiplication using NVIDIA CUTLASS

**GPU microarchitecture · CUDA C++ · Tensor Cores · Transformer prefill**

A configurable GEMM experimentation suite that connects software kernel design to GPU execution resources and AI inference workloads. Compare scalar CUDA, shared-memory tiling and CUTLASS hierarchical GEMM, then investigate the tradeoffs with measured latency and profiler counters.

![GPU architecture](docs/gpu.svg)

## Matrix multiplication

For A of shape M×K and B of shape K×N, each C[i,j] is the dot product of row i of A and column j of B. The workload requires 2MNK floating-point operations. Naive CUDA assigns one output to a thread; tiled CUDA stages reusable operands in shared memory, synchronizes threads, and accumulates results in registers.

| Mode | Input / output | Configuration |
|---|---|---|
| naive | FP32 / FP32 | 16×16 threads |
| tile8 / tile16 / tile32 | FP32 / FP32 | Shared-memory square tiles |
| simt | FP32 / FP32 | CUTLASS SIMT |
| tensor64 | FP16 / FP32 | 64×64×32 CTA tile |
| tensor128 | FP16 / FP32 | 128×128×32 CTA tile |

![CUTLASS tiling](docs/tiling.svg)

## Warps and streaming multiprocessors

A warp comprises 32 CUDA threads. SMs schedule resident warps and use registers and shared memory to maintain in-flight work. Increasing tile size improves reuse but can reduce block residency. Coalesced memory accesses and sufficient eligible warps help hide latency. Tensor Core MMA operations are cooperative warp operations, not independent scalar dot products.

Read [warps](docs/warps.md), [SM resources](docs/sm.md), [memory hierarchy](docs/memory.md), [Tensor Cores](docs/tensor_cores.md) and [CUTLASS](docs/cutlass.md).

## Systolic arrays

![Systolic array](docs/systolic.svg)

A conceptual output-stationary array propagates A east and B south. Each processing element accumulates products locally. Staggered injection aligns operands in time, illustrating data reuse and fill/drain overhead. The Python model is a teaching model, not a physical schematic of NVIDIA Tensor Cores.

```sh
python3 models/systolic.py
python3 -m unittest discover -s tests
```

## Why this matters for AI inference

![Prefill projections](docs/prefill.svg)

During prefill, M represents prompt tokens across the batch, K is input width and N is projection width. For an illustrative 4096-wide transformer, a fused QKV projection may have N=12288. Prefill processes many tokens concurrently, increasing weight reuse and potentially making GEMM compute-bound. Decode often has small M and lower arithmetic intensity. This suite benchmarks projection GEMMs, not full attention or end-to-end inference.

## Build and run

Requires CUDA Toolkit, CMake, compatible NVIDIA hardware and CUTLASS. The default target is SM80.

```sh
git clone https://github.com/Skanda-Mandya-Kumar/CUDA_MatMul_Cutlass.git
cd CUDA_MatMul_Cutlass
git clone --branch v3.5.1 https://github.com/NVIDIA/cutlass.git
cmake -S . -B build -DCUTLASS_DIR="$PWD/cutlass" -DCMAKE_CUDA_ARCHITECTURES=80
cmake --build build -j
bash tests/smoke.sh
./build/gemm tensor64 512 4096 4096 20
```

## Performance experiments

```sh
python3 scripts/sweep.py benchmarks/prefill.csv > results/prefill.csv
python3 scripts/sweep.py benchmarks/decode.csv > results/decode.csv
python3 scripts/rank.py < results/prefill.csv
bash scripts/profile.sh tensor64 512 4096 4096
```

The runner reports mean CUDA-event latency, TFLOPS, maximum sampled numerical error and ideal arithmetic intensity. Timing excludes host-device transfers and packing. Compare FP32 kernels separately from FP16 Tensor Core configurations. Nsight Compute can expose occupancy, eligible warps, memory traffic and Tensor Core activity.

## Source map

- [CUDA baseline](include/naive.cuh) and [shared-memory tiling](include/tiled.cuh)
- [CUTLASS configurations](include/cutlass_gemm.cuh) and [benchmark runner](src/main.cu)
- [Systolic model](models/systolic.py)
- [Prefill shapes](benchmarks/prefill.csv) and [decode shapes](benchmarks/decode.csv)
- [Tuning methodology](docs/tuning.md), [roofline](docs/roofline.md) and [verification](docs/verification.md)

## Status

Source code and experimental infrastructure are provided. CUDA compilation, GPU correctness, profiling and performance improvements have not yet been verified on hardware. No fabricated TFLOPS or speedup results are included. See [limitations](docs/limitations.md) and [primary references](docs/references.md).
