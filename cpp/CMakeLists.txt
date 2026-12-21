# SPDX-License-Identifier: Apache-2.0
# Standalone Backend-Agnostic C++20 Library for TierVQ-MoE
# Plugs directly into ummInfer (or any C++/Zig/Rust/Python inference runtime).
#
# Build examples:
#   CPU reference (macOS / Linux / CI):
#     cmake -S cpp -B cpp/build -DTIERVQ_BACKEND=CPU && cmake --build cpp/build && ctest --test-dir cpp/build
#   NVIDIA CUDA (SM80 / SM90 / H20 / H100):
#     cmake -S cpp -B cpp/build -DTIERVQ_BACKEND=CUDA -DCMAKE_CUDA_ARCHITECTURES=90a && cmake --build cpp/build
#   AMD ROCm / HIP (Ryzen AI Max+ 395 RDNA 3.5 gfx1151 / MI300X gfx942):
#     cmake -S cpp -B cpp/build -DTIERVQ_BACKEND=HIP -DAMDGPU_TARGETS=gfx1151 && cmake --build cpp/build

cmake_minimum_required(VERSION 3.22)
project(tiervq_backend VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

set(TIERVQ_BACKEND "CPU" CACHE STRING "Compute backend: CPU, CUDA, or HIP")
set_property(CACHE TIERVQ_BACKEND PROPERTY STRINGS CPU CUDA HIP)

set(TIERVQ_COMMON_SRCS
  src/lru_page_table.cpp
)

if(TIERVQ_BACKEND STREQUAL "CUDA")
  enable_language(CUDA)
  find_package(CUDAToolkit REQUIRED)
  add_library(tiervq_backend SHARED
    ${TIERVQ_COMMON_SRCS}
    src/cuda_backend.cu
    src/cpu_backend.cpp
  )
  target_compile_definitions(tiervq_backend PUBLIC TIERVQ_ENABLE_CUDA=1)
  set_target_properties(tiervq_backend PROPERTIES
    CUDA_STANDARD 17
    CUDA_STANDARD_REQUIRED ON
  )
  target_compile_options(tiervq_backend PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 --expt-relaxed-constexpr>
  )
  target_link_libraries(tiervq_backend PUBLIC CUDA::cudart)

elseif(TIERVQ_BACKEND STREQUAL "HIP")
  enable_language(HIP)
  find_package(hip REQUIRED)
  add_library(tiervq_backend SHARED
    ${TIERVQ_COMMON_SRCS}
    src/hip_rdna35_backend.hip
    src/cpu_backend.cpp
  )
  target_compile_definitions(tiervq_backend PUBLIC TIERVQ_ENABLE_HIP=1)
  target_link_libraries(tiervq_backend PUBLIC hip::device)

else()
  add_library(tiervq_backend STATIC
    ${TIERVQ_COMMON_SRCS}
    src/cpu_backend.cpp
  )
endif()

target_include_directories(tiervq_backend PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/include
  ${CMAKE_CURRENT_SOURCE_DIR}/src
)

enable_testing()
if(TIERVQ_BACKEND STREQUAL "CPU")
  add_executable(test_tiervq_backend tests/test_tiervq_backend.cpp)
  target_link_libraries(test_tiervq_backend PRIVATE tiervq_backend)
  add_test(NAME tiervq_backend_unit_tests COMMAND test_tiervq_backend)
endif()
