# CUDA 101: Dual-GPU Ubuntu 24.04 Setup Guide

A portable, standalone reference for reproducing this CUDA development environment on
another identical (or similar) Ubuntu machine, and for structuring future CUDA C++/CMake
projects. Written so it can be followed by hand or handed directly to a fresh Claude
Code session on the target machine.

## 0. Target Hardware / Assumptions

- Ubuntu 24.04 LTS (noble), x86_64
- NVIDIA GPU(s) with an up-to-date driver already installed (check with `nvidia-smi` —
  the "CUDA Version" shown in its header is the *maximum* CUDA Toolkit your driver
  supports, not what's installed)
- This guide was built against: 2x RTX 3060 (compute capability 8.6), driver 580.159.03

If the GPU differs, look up its compute capability (e.g. via `nvidia-smi --query-gpu=compute_cap --format=csv`)
and adjust `CMAKE_CUDA_ARCHITECTURES` in step 5 accordingly.

## 1. Install CMake 4.0.4 (from Kitware's GitHub release, not apt)

Ubuntu's apt repo only offers CMake 3.28. To get an exact pinned version, install the
prebuilt binary tarball directly from Kitware:

```bash
cd /tmp
wget https://github.com/Kitware/CMake/releases/download/v4.0.4/cmake-4.0.4-linux-x86_64.tar.gz
sudo mkdir -p /opt/cmake-4.0.4
sudo tar -xzf cmake-4.0.4-linux-x86_64.tar.gz -C /opt/cmake-4.0.4 --strip-components=1
sudo ln -sf /opt/cmake-4.0.4/bin/cmake /usr/local/bin/cmake
sudo ln -sf /opt/cmake-4.0.4/bin/ctest /usr/local/bin/ctest
sudo ln -sf /opt/cmake-4.0.4/bin/cpack /usr/local/bin/cpack
cmake --version   # should print: cmake version 4.0.4
```

To install a different CMake version later, swap `v4.0.4` / `cmake-4.0.4-linux-x86_64.tar.gz`
in the URL and change `/opt/cmake-4.0.4` to match — Kitware's release asset naming is
consistent across versions.

## 2. Install CUDA Toolkit via NVIDIA's official apt repo

This gets the current toolkit (matching what the driver supports) rather than Ubuntu's
older packaged version, and avoids host-compiler version mismatches (see step 3).

```bash
cd /tmp
wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb
sudo dpkg -i cuda-keyring_1.1-1_all.deb
sudo apt-get update
```

**Before installing**, do a dry run and check nothing proposes touching your NVIDIA
*driver* (only the toolkit/libraries should be new):

```bash
apt-get install --dry-run cuda-toolkit-13-0
```

Look for `cuda-drivers` or driver-package upgrades in the output — if present, stop and
verify your driver situation before proceeding (an existing, newer driver should be left
alone). If the dry run only shows `cuda-*-13-0`, `lib*-13-0`, and Nsight/JRE packages
being newly installed, it's safe:

```bash
sudo apt-get -y install cuda-toolkit-13-0
```

This installs to `/usr/local/cuda-13.0` with a `/usr/local/cuda` symlink pointing at it.
For a different CUDA release, swap `13-0` for the desired `<major>-<minor>` (e.g. `12-6`),
and adjust the `ubuntu2404` segment in the keyring URL if targeting a different Ubuntu
release (e.g. `ubuntu2204`).

## 3. Environment variables

Append to `~/.bashrc`:

```bash
export PATH=/usr/local/cuda/bin${PATH:+:${PATH}}
export LD_LIBRARY_PATH=/usr/local/cuda/lib64${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}
```

Then `source ~/.bashrc` (or open a new terminal).

## 4. Verify installation

```bash
nvidia-smi                                  # confirms driver + GPUs visible
nvcc --version                              # confirms toolkit version + install
cmake --version                             # confirms CMake 4.0.4
gcc --version                               # confirms host compiler version
```

**Host compiler compatibility note:** CUDA 13.x officially supports gcc 6.x through
15.x as the host compiler, so Ubuntu 24.04's stock gcc-13.3.0 works directly — no
`CMAKE_CUDA_HOST_COMPILER` override or secondary compiler package needed. (Older CUDA
releases, e.g. 12.0, only support up to gcc-12 — check the release notes for whichever
CUDA version you're installing if it's not 13.x.)

## 5. Minimal CMakeLists.txt template for new CUDA projects

```cmake
cmake_minimum_required(VERSION 3.18)          # 3.18+ needed for first-class CUDA language support
project(MyProject LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 86)            # match your GPU's compute capability (86 = RTX 3060/Ampere)
endif()

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(CUDAToolkit REQUIRED)            # modern target-based approach; do NOT use legacy find_package(CUDA)/FindCUDA

add_executable(my_app src/main.cu)
target_include_directories(my_app PRIVATE include)
target_link_libraries(my_app PRIVATE CUDA::cudart)   # add CUDA::cublas, CUDA::cufft, etc. as needed
```

## 6. Minimal error-checking header template

```cpp
// include/cuda_check.cuh
#pragma once
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

#define CUDA_CHECK(call)                                                     \
    do {                                                                     \
        cudaError_t err__ = (call);                                         \
        if (err__ != cudaSuccess) {                                         \
            std::fprintf(stderr, "[CUDA ERROR] %s:%d: %s (%s) in '%s'\n",   \
                         __FILE__, __LINE__,                                \
                         cudaGetErrorName(err__), cudaGetErrorString(err__), \
                         #call);                                            \
            std::exit(EXIT_FAILURE);                                       \
        }                                                                    \
    } while (0)

#define CUDA_CHECK_LAST() CUDA_CHECK(cudaGetLastError())
```

Wrap every CUDA runtime API call in `CUDA_CHECK(...)`. After every kernel launch, call
`CUDA_CHECK_LAST()` followed by a synchronize (`cudaDeviceSynchronize()` or
`cudaEventSynchronize(...)`) — kernel launch errors aren't returned directly by the
launch itself, only surfaced via `cudaGetLastError()` afterward.

## 7. Recommended project layout

```
MyProject/
├── CMakeLists.txt
├── README.md
├── .gitignore          # build/, *.o, run_output.txt
├── include/
│   └── cuda_check.cuh
└── src/
    └── main.cu
```

Keep builds out-of-source (a `build/` directory, git-ignored) so `git status` never
shows build artifacts.

## 8. Build & run

```bash
mkdir -p build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
cmake --build . -j"$(nproc)"
./my_app
```

## 9. Adding new .cu files to an existing project

Prefer explicit source listing over globbing:

```cmake
add_executable(my_app src/main.cu src/kernels.cu)
```

or for a growing list:

```cmake
target_sources(my_app PRIVATE src/kernels.cu src/utils.cu)
```

Avoid `file(GLOB ...)` for source lists — CMake caches the glob result at configure
time, so a newly added `.cu` file won't be picked up until you manually re-run `cmake ..`
(easy to forget and a common source of "why isn't my new file building" confusion). For
a second executable, just add another `add_executable(...)` target.

## 10. Troubleshooting

- **"no kernel image is available for execution on the device"** — `CMAKE_CUDA_ARCHITECTURES`
  doesn't match the GPU's actual compute capability. Check with
  `nvidia-smi --query-gpu=compute_cap --format=csv` and update the CMake variable.
- **Host compiler too new/old for nvcc** (a `#error -- unsupported GNU version` from
  nvcc) — check the CUDA release's supported gcc/clang range in NVIDIA's install guide;
  either install a compatible gcc version alongside (e.g. `g++-12`) and set
  `-DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-12`, or use a newer CUDA Toolkit that
  supports your installed gcc.
- **`nvcc`/`cmake` not found after install** — PATH not updated in the current shell;
  run `source ~/.bashrc` or open a new terminal. Confirm with `which nvcc` / `which cmake`.
- **`cmake --version` still shows an old version** — check `which cmake` resolves to
  `/usr/local/bin/cmake` and that `/usr/local/bin` appears before any other `cmake`
  location in `$PATH`.
- **apt proposing to change/reinstall the NVIDIA driver** — use the toolkit-only
  metapackage (`cuda-toolkit-<major>-<minor>`), not the full `cuda` metapackage (which
  pulls in `cuda-drivers`). Always `apt-get install --dry-run` first if unsure.
- **Multi-GPU: `cudaSetDevice` fails or a GPU is missing** — check `nvidia-smi` lists
  all expected devices, confirm your user is in the right groups (`video`/`render`),
  and check GPU persistence mode / power state.

## 11. Where to go next

- **Peer-to-peer (P2P) transfers**: `cudaDeviceEnablePeerAccess` for direct GPU-to-GPU
  memory copies without staging through host memory.
- **NCCL**: NVIDIA's collective communications library for multi-GPU reductions/broadcasts,
  the standard building block for multi-GPU training/inference.
- **CUDA streams**: overlap compute and data transfer, run independent work concurrently
  on the same or different GPUs.
- **Nsight Systems / Nsight Compute**: profiling tools included with the toolkit
  (`nsys`, `ncu`) for timeline and kernel-level performance analysis.
