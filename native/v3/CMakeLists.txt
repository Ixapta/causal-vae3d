cmake_minimum_required(VERSION 3.22)

set(_ixapta_default_arches FALSE)
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES OR CMAKE_CUDA_ARCHITECTURES STREQUAL "")
  set(CMAKE_CUDA_ARCHITECTURES 86 89 90)
  set(_ixapta_default_arches TRUE)
endif()
project(ixapta_vae3d_v3 LANGUAGES CXX CUDA)

# The compiler version is unknown before project(). nvcc has sm_120 from CUDA 12.8 on.
if(_ixapta_default_arches AND CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL "12.8")
  list(APPEND CMAKE_CUDA_ARCHITECTURES 120)
endif()

set(IXAPTA_VAE3D_OPT_LEVEL 3 CACHE STRING "Optimization level of host and device code, 0 to 3")
if(NOT IXAPTA_VAE3D_OPT_LEVEL MATCHES "^[0-3]$")
  message(FATAL_ERROR "IXAPTA_VAE3D_OPT_LEVEL must be an integer from 0 to 3, not '${IXAPTA_VAE3D_OPT_LEVEL}'")
endif()
set(CMAKE_CUDA_FLAGS_RELEASE "-DNDEBUG")  # leaves the level to the option above

add_library(ixapta_vae3d_v3 SHARED ixapta_vae3d_v3_ops.cu)
# CMake 3.22 has no C++20 flag for nvcc, so CUDA_STANDARD cannot set it.
target_compile_options(ixapta_vae3d_v3 PRIVATE
  --std=c++20 -O${IXAPTA_VAE3D_OPT_LEVEL} --ptxas-options=--opt-level=${IXAPTA_VAE3D_OPT_LEVEL})
