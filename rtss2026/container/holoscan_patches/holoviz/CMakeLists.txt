cmake_minimum_required(VERSION 3.24)

if(NOT DEFINED SDK_SOURCE OR NOT IS_DIRECTORY "${SDK_SOURCE}")
  message(FATAL_ERROR "SDK_SOURCE must point to the Holoscan SDK source tree")
endif()
if(NOT DEFINED SDK_INSTALL OR NOT IS_DIRECTORY "${SDK_INSTALL}")
  message(FATAL_ERROR "SDK_INSTALL must point to the installed Holoscan SDK")
endif()

project(rtss_holoviz LANGUAGES CXX CUDA)

set(HOLOSCAN_BUILD_VERSION 3.6.0)
set(HOLOSCAN_PACKAGE_NAME holoscan)
set(HOLOSCAN_TOP "${SDK_SOURCE}")

list(APPEND CMAKE_MODULE_PATH "${SDK_SOURCE}/cmake/modules")
include(BuildSecurityFlags)

find_package(CUDAToolkit 12 REQUIRED)
find_package(Vulkan REQUIRED)
find_package(X11 REQUIRED)
find_package(glfw3 CONFIG REQUIRED)
find_package(holoscan 3.6 CONFIG REQUIRED)
find_package(GXF 5.1 CONFIG REQUIRED COMPONENTS multimedia)

set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib")
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib")
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

# This subdirectory defines holoscan::viz and its vendored ImGui/nvpro_core
# dependencies without configuring the rest of the SDK.
add_subdirectory("${SDK_SOURCE}/modules/holoviz" holoviz)

add_library(op_holoviz SHARED
  "${SDK_SOURCE}/src/operators/holoviz/buffer_info.cpp"
  "${SDK_SOURCE}/src/operators/holoviz/holoviz.cpp")
set_target_properties(op_holoviz PROPERTIES
  OUTPUT_NAME holoscan_op_holoviz
  SOVERSION 3
  VERSION 3.6.0)
target_include_directories(op_holoviz PRIVATE
  "${SDK_SOURCE}/src/operators/holoviz")
target_link_libraries(op_holoviz
  PUBLIC holoscan::core rtss_holoviz::viz
  PRIVATE CUDA::cudart GXF::multimedia holoscan_security_flags)
