# Hello Dual GPU

A minimal CUDA C++ / CMake smoke test that exercises both GPUs on this machine.
For each detected device (0 and 1) it runs a tiny "hello from the GPU" print kernel,
then a real vector-add kernel over ~16.7M floats, verifies the result against a
CPU-computed expectation, and reports memory bandwidth.

## Build & run

```bash
mkdir -p build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
cmake --build . -j"$(nproc)"
./hello_dual_gpu
```

- For full environment setup on a fresh machine (CMake, CUDA Toolkit, env vars, project template), see [CUDA_101.md](./CUDA_101.md).
- For the last captured run's output, see [RESULTS.md](./RESULTS.md).
