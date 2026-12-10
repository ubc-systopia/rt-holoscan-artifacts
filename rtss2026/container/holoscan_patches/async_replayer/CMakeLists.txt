cmake_minimum_required(VERSION 3.20)
project(gc_review_async_replayer LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(HOLOSCAN_SDK_SOURCE_DIR "" CACHE PATH "Holoscan SDK 3.6.0 source checkout")
set(HOLOSCAN_INSTALL_DIR "/opt/nvidia/holoscan" CACHE PATH "Holoscan SDK install prefix")

if(NOT IS_DIRECTORY "${HOLOSCAN_SDK_SOURCE_DIR}/include")
  message(FATAL_ERROR "Set HOLOSCAN_SDK_SOURCE_DIR to the Holoscan SDK 3.6.0 checkout")
endif()

find_package(holoscan 3.6 REQUIRED CONFIG
             PATHS "${HOLOSCAN_INSTALL_DIR}/lib/cmake/holoscan")
find_package(CUDAToolkit REQUIRED)

add_library(holoscan_op_video_stream_replayer SHARED
    video_stream_replayer.cpp
)
target_include_directories(holoscan_op_video_stream_replayer BEFORE PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
    "${HOLOSCAN_SDK_SOURCE_DIR}/include"
    "${HOLOSCAN_SDK_SOURCE_DIR}/src/operators/video_stream_replayer"
)
target_link_libraries(holoscan_op_video_stream_replayer
    PUBLIC holoscan::core
    PRIVATE CUDA::cudart
)
set_target_properties(holoscan_op_video_stream_replayer PROPERTIES
    OUTPUT_NAME holoscan_op_video_stream_replayer
    SOVERSION 3
    VERSION 3.6.0
)
