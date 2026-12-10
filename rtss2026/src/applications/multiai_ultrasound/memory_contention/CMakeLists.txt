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
project(memory_contention_multiai LANGUAGES CXX CUDA)

find_package(CUDAToolkit REQUIRED)

# Default to download datasets
option(HOLOHUB_DOWNLOAD_DATASETS "Download datasets" ON)

# The artifact container provides the dataset separately. Keeping data outside
# the build makes this snapshot independent of Holohub's download helpers.
set(HOLOHUB_DOWNLOAD_DATASETS OFF CACHE BOOL "Dataset is supplied at run time" FORCE)
set(HOLOHUB_BUILD_PYTHON OFF CACHE BOOL "Build only the measured C++ app" FORCE)

add_subdirectory(gxf_extensions/pinned_host_allocator)
add_subdirectory(operators)
add_subdirectory(cpp)
