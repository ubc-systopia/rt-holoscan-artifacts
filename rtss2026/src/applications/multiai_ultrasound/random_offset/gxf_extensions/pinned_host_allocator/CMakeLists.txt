# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
cmake_minimum_required(VERSION 3.20)
project(gxf_pinned_host_allocator)

find_package(CUDAToolkit REQUIRED)
find_package(holoscan REQUIRED CONFIG)

add_library(gxf_pinned_host_allocator_lib SHARED
  pinned_host_allocator.cpp
  pinned_host_allocator.hpp
)
set_target_properties(gxf_pinned_host_allocator_lib PROPERTIES
  CXX_STANDARD 17
  BUILD_RPATH "$ORIGIN"
)
target_link_libraries(gxf_pinned_host_allocator_lib
  PUBLIC
    CUDA::cudart
    GXF::std
    holoscan::core
)

add_library(gxf_pinned_host_allocator SHARED
  pinned_host_allocator_extension.cpp
)
set_target_properties(gxf_pinned_host_allocator PROPERTIES
  BUILD_RPATH "$ORIGIN"
)
target_link_libraries(gxf_pinned_host_allocator
  PUBLIC gxf_pinned_host_allocator_lib
)
