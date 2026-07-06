cmake_minimum_required(VERSION 3.18)
project(HelloDualGPU LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 86)   # RTX 3060 = compute capability 8.6
endif()

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(CUDAToolkit REQUIRED)   # modern target-based approach (not legacy FindCUDA)

add_executable(hello_dual_gpu src/hello_dual_gpu.cu)
target_include_directories(hello_dual_gpu PRIVATE include)
target_link_libraries(hello_dual_gpu PRIVATE CUDA::cudart)
set_target_properties(hello_dual_gpu PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_RESOLVE_DEVICE_SYMBOLS ON
)
