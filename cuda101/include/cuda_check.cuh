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

// Use after kernel launches, since launch errors aren't returned directly.
#define CUDA_CHECK_LAST() CUDA_CHECK(cudaGetLastError())
