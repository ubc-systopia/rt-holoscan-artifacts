# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
cmake_minimum_required(VERSION 3.20)
project(gxf_pinned_host_allocator)

find_package(holoscan REQUIRED CONFIG
             PATHS "/opt/nvidia/holoscan" "/workspace/holoscan-sdk/install")

# Library with allocator implementation
add_library(gxf_pinned_host_allocator_lib SHARED
  pinned_host_allocator.cpp
  pinned_host_allocator.hpp
)
set(GC_REVIEW_PINNED_ALLOCATOR_OUTPUT_DIR
    "${CMAKE_BINARY_DIR}/gxf_extensions/pinned_host_allocator")
set_target_properties(gxf_pinned_host_allocator_lib PROPERTIES
  CXX_STANDARD 17
  OUTPUT_NAME gc_review_memory_pinned_host_allocator_impl
  LIBRARY_OUTPUT_DIRECTORY "${GC_REVIEW_PINNED_ALLOCATOR_OUTPUT_DIR}"
  BUILD_RPATH "$ORIGIN"
  INSTALL_RPATH "$ORIGIN"
  BUILD_RPATH_USE_ORIGIN TRUE
)
target_link_libraries(gxf_pinned_host_allocator_lib
  PUBLIC
    CUDA::cudart
    GXF::std
    holoscan::core
)

# GXF extension (factory registration)
add_library(gxf_pinned_host_allocator SHARED
  pinned_host_allocator_extension.cpp
)
set_target_properties(gxf_pinned_host_allocator PROPERTIES
  CXX_STANDARD 17
  OUTPUT_NAME gc_review_memory_pinned_host_allocator
  LIBRARY_OUTPUT_DIRECTORY "${GC_REVIEW_PINNED_ALLOCATOR_OUTPUT_DIR}"
  BUILD_RPATH "$ORIGIN"
  INSTALL_RPATH "$ORIGIN"
  BUILD_RPATH_USE_ORIGIN TRUE
)
target_link_libraries(gxf_pinned_host_allocator
  PUBLIC gxf_pinned_host_allocator_lib
)

install(TARGETS gxf_pinned_host_allocator_lib
                gxf_pinned_host_allocator
        DESTINATION lib/gxf_extensions)
