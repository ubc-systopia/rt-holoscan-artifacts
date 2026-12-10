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

find_package(holoscan 0.6 REQUIRED CONFIG
             PATHS "/opt/nvidia/holoscan" "/workspace/holoscan-sdk/install")

add_executable(multiai_ultrasound
    main.cpp
)

add_dependencies(multiai_ultrasound gxf_pinned_host_allocator)

# PinnedHostAllocator: include path for Holoscan wrapper header
target_include_directories(multiai_ultrasound PRIVATE
    BEFORE
    /workspace/holoscan-sdk/include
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

add_custom_target(mgpu_multiai_ultrasound_yaml
    COMMAND ${CMAKE_COMMAND} -E copy_if_different "${CMAKE_CURRENT_SOURCE_DIR}/mgpu_multiai_ultrasound.yaml" ${CMAKE_CURRENT_BINARY_DIR}
    DEPENDS "mgpu_multiai_ultrasound.yaml"
    BYPRODUCTS "mgpu_multiai_ultrasound.yaml"
)
add_dependencies(multiai_ultrasound mgpu_multiai_ultrasound_yaml)
