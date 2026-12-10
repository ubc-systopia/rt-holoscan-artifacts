# SPDX-FileCopyrightText: Copyright (c) 2022-2023 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
project(multiai_ultrasound_apps LANGUAGES NONE)

set(HOLOHUB_ROOT "" CACHE PATH "Holohub source root")
set(HOLOHUB_DATA_DIR "" CACHE PATH "Holohub data directory")
set(HOLOSCAN_SDK_SOURCE_DIR "" CACHE PATH
    "Holoscan SDK checkout matching the patched VideoStreamReplayer library")

option(HOLOHUB_DOWNLOAD_DATASETS "Download datasets" OFF)

# Download the multiai_ultrasound sample data
if(HOLOHUB_DOWNLOAD_DATASETS)
  if(NOT HOLOHUB_ROOT)
    message(FATAL_ERROR "Set HOLOHUB_ROOT when HOLOHUB_DOWNLOAD_DATASETS=ON")
  endif()
  list(APPEND CMAKE_MODULE_PATH "${HOLOHUB_ROOT}/cmake" "${HOLOHUB_ROOT}/cmake/modules")
  if(NOT HOLOHUB_DATA_DIR)
    set(HOLOHUB_DATA_DIR "${HOLOHUB_ROOT}/data")
  endif()
  include(holoscan_download_data)
  holoscan_download_data(multiai_ultrasound
    URL nvidia/clara-holoscan/holoscan_multi_ai_ultrasound_sample_data:20230222
    DOWNLOAD_NAME holoscan_multi_ai_ultrasound_sample_data_20230222.zip
    DOWNLOAD_DIR ${HOLOHUB_DATA_DIR}
    GENERATE_GXF_ENTITIES
    GXF_ENTITIES_HEIGHT 320
    GXF_ENTITIES_WIDTH 320
    GXF_ENTITIES_CHANNELS 3
    GXF_ENTITIES_FRAMERATE 30
    ALL
  )
endif()

add_subdirectory(gxf_extensions/pinned_host_allocator)
add_subdirectory(operators)
add_subdirectory(cpp)
