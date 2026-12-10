# SPDX-FileCopyrightText: Copyright (c) 2022-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

cmake_minimum_required(VERSION 3.20)
project(multiai_ultrasound CXX)

find_package(CUDAToolkit REQUIRED)
find_package(holoscan 0.6 REQUIRED CONFIG)

if(NOT HOLOSCAN_SDK_SOURCE_DIR)
  message(FATAL_ERROR
    "Set HOLOSCAN_SDK_SOURCE_DIR to the checkout matching the patched replayer library")
endif()

add_executable(multiai_ultrasound
    main.cpp
)

add_dependencies(multiai_ultrasound gxf_pinned_host_allocator)

# The runtime VideoStreamReplayer .so is rebuilt from the SDK checkout with
# CudaStreamHandler added to the operator class.  Its matching checkout header
# must precede the stock installed header or the C++ object layout is ABI-
# incompatible and VideoStreamReplayerOp::initialize() segfaults.
# Also use only the experiment-owned PinnedHostAllocator wrapper.
target_include_directories(multiai_ultrasound BEFORE PRIVATE
    ${HOLOSCAN_SDK_SOURCE_DIR}/include
    ${CMAKE_SOURCE_DIR}/gxf_extensions
)

target_link_libraries(multiai_ultrasound
    PRIVATE
    holoscan::core
    holoscan::ops::video_stream_recorder
    holoscan::ops::video_stream_replayer
    holoscan::ops::format_converter
    holoscan::ops::holoviz
    holoscan::ops::inference
    holoscan::ops::inference_processor
    visualizer_icardio
)

if(TARGET holoscan::aja)
  target_link_libraries(multiai_ultrasound PRIVATE holoscan::aja)
endif()

# Download the associated dataset if needed
if(HOLOHUB_DOWNLOAD_DATASETS)
  add_dependencies(multiai_ultrasound multiai_ultrasound_data)
endif()

# Generate a build-local default config without embedding the package's mount path.
set(PINNED_ALLOCATOR_FACTORY
    "${CMAKE_BINARY_DIR}/gxf_extensions/pinned_host_allocator/libgxf_pinned_host_allocator.so")
configure_file(multiai_ultrasound.yaml multiai_ultrasound.yaml @ONLY)
