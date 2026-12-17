cmake_minimum_required(VERSION 3.24)
project(model1_kernels LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

option(MODEL1_ENABLE_CUDA "Build CUDA / CUTLASS / CuTe kernels (Blackwell / Hopper)" OFF)
option(MODEL1_ENABLE_TT_METAL "Build Tenstorrent TT-Metalium kernels (Blackhole / Wormhole)" OFF)

if(MODEL1_ENABLE_CUDA)
    enable_language(CUDA)
    message(STATUS "model1_kernels: CUDA/CUTLASS backend enabled (add targets in cuda/CMakeLists.txt)")
endif()

if(MODEL1_ENABLE_TT_METAL)
    message(STATUS "model1_kernels: Tenstorrent TT-Metalium backend enabled (add targets in tt_metal/CMakeLists.txt)")
endif()
