# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.20)
project(microbench_app CXX CUDA)

find_package(holoscan 0.6 REQUIRED CONFIG
             PATHS "/opt/nvidia/holoscan" "/workspace/holoscan-sdk/install")

find_package(CUDAToolkit REQUIRED)

add_executable(microbench_app
    main.cpp
    kernels.cu
)

set_target_properties(microbench_app PROPERTIES
    CUDA_STANDARD 17
    CUDA_STANDARD_REQUIRED ON
)

target_link_libraries(microbench_app
    PRIVATE
    holoscan::core
    CUDA::cudart
)

# Copy default config alongside the binary so the app finds it without an
# explicit CLI argument (matches multiai's pattern of copying yaml into build/).
add_custom_target(microbench_app_yaml
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${CMAKE_CURRENT_SOURCE_DIR}/../configs/default.yaml"
            "${CMAKE_CURRENT_BINARY_DIR}/default.yaml"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/../configs/default.yaml"
    BYPRODUCTS "${CMAKE_CURRENT_BINARY_DIR}/default.yaml"
)
add_dependencies(microbench_app microbench_app_yaml)
