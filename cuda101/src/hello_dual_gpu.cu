#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <cuda_runtime.h>
#include "cuda_check.cuh"

// ---- Kernel 1: per-thread greeting, proves kernel launch + printf work on this device ----
__global__ void helloKernel(int deviceId) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    printf("  [GPU %d] Hello from block %d, thread %d (global idx %d)\n",
           deviceId, blockIdx.x, threadIdx.x, idx);
}

// ---- Kernel 2: vector add, proves real compute + memory transfer correctness ----
__global__ void vectorAddKernel(const float* a, const float* b, float* c, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) c[idx] = a[idx] + b[idx];
}

struct DeviceTestResult {
    int device_id;
    char name[256];
    int major, minor;
    bool hello_ok;
    bool vector_add_ok;
    double kernel_ms;
    double bandwidth_gb_s;
};

void printDeviceProperties(int device_id, cudaDeviceProp& prop) {
    std::printf("=== Device %d: %s ===\n", device_id, prop.name);
    std::printf("  Compute capability: %d.%d\n", prop.major, prop.minor);
    std::printf("  Total global memory: %.2f GB\n",
                 prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0));
    std::printf("  SM count: %d\n", prop.multiProcessorCount);
    std::printf("  PCI bus id: %04x:%02x:%02x.0\n", prop.pciDomainID, prop.pciBusID, prop.pciDeviceID);
}

DeviceTestResult runTestOnDevice(int device_id) {
    DeviceTestResult r{};
    r.device_id = device_id;
    CUDA_CHECK(cudaSetDevice(device_id));

    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device_id));
    std::snprintf(r.name, sizeof(r.name), "%s", prop.name);
    r.major = prop.major;
    r.minor = prop.minor;
    printDeviceProperties(device_id, prop);

    // --- Hello kernel: small, just prove launch works ---
    std::printf("\n-- Hello kernel on GPU %d --\n", device_id);
    helloKernel<<<2, 4>>>(device_id);
    CUDA_CHECK_LAST();
    CUDA_CHECK(cudaDeviceSynchronize());
    r.hello_ok = true;  // reaching here means no launch/sync error

    // --- Vector add kernel: real compute + verify + timing/bandwidth ---
    const int N = 1 << 24;  // ~16.7M floats, 64MB per array
    const size_t bytes = static_cast<size_t>(N) * sizeof(float);

    std::vector<float> h_a(N), h_b(N), h_c(N), h_expected(N);
    for (int i = 0; i < N; ++i) {
        h_a[i] = static_cast<float>(i % 100) * 0.5f;
        h_b[i] = static_cast<float>((N - i) % 100) * 0.25f;
        h_expected[i] = h_a[i] + h_b[i];
    }

    float *d_a, *d_b, *d_c;
    CUDA_CHECK(cudaMalloc(&d_a, bytes));
    CUDA_CHECK(cudaMalloc(&d_b, bytes));
    CUDA_CHECK(cudaMalloc(&d_c, bytes));

    CUDA_CHECK(cudaMemcpy(d_a, h_a.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b.data(), bytes, cudaMemcpyHostToDevice));

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    const int threads = 256;
    const int blocks = (N + threads - 1) / threads;

    CUDA_CHECK(cudaEventRecord(start));
    vectorAddKernel<<<blocks, threads>>>(d_a, d_b, d_c, N);
    CUDA_CHECK_LAST();
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    r.kernel_ms = ms;
    // 3 * N floats moved (read a, read b, write c)
    double gb = (3.0 * bytes) / (1024.0 * 1024.0 * 1024.0);
    r.bandwidth_gb_s = gb / (ms / 1000.0);

    CUDA_CHECK(cudaMemcpy(h_c.data(), d_c, bytes, cudaMemcpyDeviceToHost));

    bool ok = true;
    int mismatches = 0;
    for (int i = 0; i < N; ++i) {
        if (std::fabs(h_c[i] - h_expected[i]) > 1e-4f) {
            ok = false;
            ++mismatches;
            if (mismatches <= 3) {
                std::printf("  MISMATCH at %d: got %f expected %f\n", i, h_c[i], h_expected[i]);
            }
        }
    }
    r.vector_add_ok = ok;

    std::printf("-- Vector add on GPU %d: N=%d, time=%.3f ms, bandwidth=%.2f GB/s, result=%s --\n",
                device_id, N, r.kernel_ms, r.bandwidth_gb_s, ok ? "PASS" : "FAIL");

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaFree(d_a));
    CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_c));

    return r;
}

int main() {
    int device_count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&device_count));
    std::printf("Detected %d CUDA device(s).\n\n", device_count);

    if (device_count < 2) {
        std::fprintf(stderr, "ERROR: This test requires 2 GPUs, found %d.\n", device_count);
        return EXIT_FAILURE;
    }

    std::vector<DeviceTestResult> results;
    for (int dev = 0; dev < 2; ++dev) {
        results.push_back(runTestOnDevice(dev));
        std::printf("\n");
    }

    std::printf("=========== SUMMARY ===========\n");
    bool overall_ok = true;
    for (auto& r : results) {
        bool pass = r.hello_ok && r.vector_add_ok;
        overall_ok &= pass;
        std::printf("GPU %d (%s, cc %d.%d): %s  [%.2f GB/s]\n",
                    r.device_id, r.name, r.major, r.minor,
                    pass ? "PASS" : "FAIL", r.bandwidth_gb_s);
    }
    std::printf("================================\n");
    std::printf("OVERALL RESULT: %s\n", overall_ok ? "PASS" : "FAIL");

    return overall_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
