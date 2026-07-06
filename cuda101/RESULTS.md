# Dual-GPU CUDA Smoke Test — Results

## Environment

- Date run: 2026-07-06
- OS: Ubuntu 24.04.4 LTS (noble)
- GPUs: 2x NVIDIA GeForce RTX 3060, 12288 MiB each, compute capability 8.6, bus IDs `0000:01:00.0` / `0000:04:00.0`
- Driver version: 580.159.03
- CUDA Toolkit: 13.0 (`nvcc` release 13.0, V13.0.88, built Aug 20 2025)
- CMake: 4.0.4 (installed from Kitware's GitHub release binary, `/opt/cmake-4.0.4`)
- Host compiler: gcc/g++ 13.3.0 (Ubuntu 13.3.0-6ubuntu2~24.04.1) — used directly, no override needed since CUDA 13.x supports gcc 6-15

## Build Steps

```bash
cd /home/nahmed/Documents/CUDA
mkdir -p build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
cmake --build . -j"$(nproc)"
```

CMake configure output (relevant lines):
```
-- The CXX compiler identification is GNU 13.3.0
-- The CUDA compiler identification is NVIDIA 13.0.88 with host compiler GNU 13.3.0
-- Found CUDAToolkit: /usr/local/cuda/targets/x86_64-linux/include;... (found version "13.0.88")
-- Configuring done (1.5s)
-- Generating done (0.0s)
```

Build output:
```
[ 33%] Building CUDA object CMakeFiles/hello_dual_gpu.dir/src/hello_dual_gpu.cu.o
[ 66%] Linking CUDA device code CMakeFiles/hello_dual_gpu.dir/cmake_device_link.o
[100%] Linking CUDA executable hello_dual_gpu
[100%] Built target hello_dual_gpu
```

No compiler errors or warnings.

## Program Output

```
Detected 2 CUDA device(s).

=== Device 0: NVIDIA GeForce RTX 3060 ===
  Compute capability: 8.6
  Total global memory: 11.63 GB
  SM count: 28
  PCI bus id: 0000:01:00.0

-- Hello kernel on GPU 0 --
  [GPU 0] Hello from block 1, thread 0 (global idx 4)
  [GPU 0] Hello from block 1, thread 1 (global idx 5)
  [GPU 0] Hello from block 1, thread 2 (global idx 6)
  [GPU 0] Hello from block 1, thread 3 (global idx 7)
  [GPU 0] Hello from block 0, thread 0 (global idx 0)
  [GPU 0] Hello from block 0, thread 1 (global idx 1)
  [GPU 0] Hello from block 0, thread 2 (global idx 2)
  [GPU 0] Hello from block 0, thread 3 (global idx 3)
-- Vector add on GPU 0: N=16777216, time=0.625 ms, bandwidth=299.91 GB/s, result=PASS --

=== Device 1: NVIDIA GeForce RTX 3060 ===
  Compute capability: 8.6
  Total global memory: 11.63 GB
  SM count: 28
  PCI bus id: 0000:04:00.0

-- Hello kernel on GPU 1 --
  [GPU 1] Hello from block 0, thread 0 (global idx 0)
  [GPU 1] Hello from block 0, thread 1 (global idx 1)
  [GPU 1] Hello from block 0, thread 2 (global idx 2)
  [GPU 1] Hello from block 0, thread 3 (global idx 3)
  [GPU 1] Hello from block 1, thread 0 (global idx 4)
  [GPU 1] Hello from block 1, thread 1 (global idx 5)
  [GPU 1] Hello from block 1, thread 2 (global idx 6)
  [GPU 1] Hello from block 1, thread 3 (global idx 7)
-- Vector add on GPU 1: N=16777216, time=0.614 ms, bandwidth=305.18 GB/s, result=PASS --

=========== SUMMARY ===========
GPU 0 (NVIDIA GeForce RTX 3060, cc 8.6): PASS  [299.91 GB/s]
GPU 1 (NVIDIA GeForce RTX 3060, cc 8.6): PASS  [305.18 GB/s]
================================
OVERALL RESULT: PASS
```

Process exit code: `0`

## Summary Table

| GPU | Name | Compute Cap | Hello Kernel | Vector Add Verify | Bandwidth (GB/s) | Result |
|---|---|---|---|---|---|---|
| 0 | NVIDIA GeForce RTX 3060 | 8.6 | PASS | PASS | 299.91 | PASS |
| 1 | NVIDIA GeForce RTX 3060 | 8.6 | PASS | PASS | 305.18 | PASS |

## Conclusion

**Overall result: PASS.** Both GPUs were detected, correctly enumerated with matching properties (12GB, compute capability 8.6, 28 SMs), executed the hello-world print kernel, and independently ran a ~16.7M-element vector-add kernel with results verified against CPU-computed expected values (zero mismatches on either GPU). Achieved bandwidth (~300 GB/s) is consistent with expected RTX 3060 memory bandwidth under a simple 3-array-touch kernel. No anomalies observed.
