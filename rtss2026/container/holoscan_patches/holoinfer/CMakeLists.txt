cmake_minimum_required(VERSION 3.20)
project(gc_review_holoinfer LANGUAGES CXX CUDA)

include(FetchContent)

set(HOLOSCAN_SDK_SOURCE_DIR "" CACHE PATH "Holoscan SDK 3.6.0 source checkout")
set(HOLOSCAN_INSTALL_DIR "/opt/nvidia/holoscan" CACHE PATH "Holoscan SDK install prefix")
set(GC_REVIEW_CUDA_ARCHITECTURES "70-real;80-real;89-real;70-virtual" CACHE STRING
    "CUDA architectures for HoloInfer")

if(NOT IS_DIRECTORY "${HOLOSCAN_SDK_SOURCE_DIR}/modules/holoinfer/src")
  message(FATAL_ERROR "Set HOLOSCAN_SDK_SOURCE_DIR to the Holoscan SDK 3.6.0 checkout")
endif()

find_package(CUDAToolkit REQUIRED)
find_library(NVINFER_LIB nvinfer REQUIRED)
find_library(NVONNXPARSER_LIB nvonnxparser REQUIRED)
find_library(NVINFER_PLUGIN_LIB nvinfer_plugin REQUIRED)
find_library(HOLOSCAN_LOGGER holoscan_logger REQUIRED
             PATHS "${HOLOSCAN_INSTALL_DIR}/lib")

set(HOLOINFER_SOURCE_DIR "${HOLOSCAN_SDK_SOURCE_DIR}/modules/holoinfer/src")

# HoloScan SDK 3.6.0 uses fmt 10.1.1. FetchContent may use a pre-populated
# cache; otherwise the build requires network access to this release archive.
FetchContent_Declare(fmt
    URL https://github.com/fmtlib/fmt/archive/refs/tags/10.1.1.tar.gz
)
FetchContent_MakeAvailable(fmt)

add_library(holoscan_infer SHARED
    infer_manager.cpp
    "${HOLOINFER_SOURCE_DIR}/manager/process_manager.cpp"
    "${HOLOINFER_SOURCE_DIR}/params/infer_param.cpp"
    "${HOLOINFER_SOURCE_DIR}/process/data_processor.cpp"
    "${HOLOINFER_SOURCE_DIR}/process/data_processor.cu"
    "${HOLOINFER_SOURCE_DIR}/process/transforms/generate_boxes.cpp"
    "${HOLOINFER_SOURCE_DIR}/utils/infer_buffer.cpp"
    "${HOLOINFER_SOURCE_DIR}/utils/infer_utils.cpp"
    "${HOLOINFER_SOURCE_DIR}/utils/work_queue.cpp"
    "${HOLOINFER_SOURCE_DIR}/infer/trt/core.cpp"
    "${HOLOINFER_SOURCE_DIR}/infer/trt/utils.cpp"
    "${fmt_SOURCE_DIR}/src/format.cc"
    "${fmt_SOURCE_DIR}/src/os.cc"
)
target_include_directories(holoscan_infer PRIVATE
    "${HOLOINFER_SOURCE_DIR}/include"
    "${HOLOINFER_SOURCE_DIR}/manager"
    "${HOLOINFER_SOURCE_DIR}"
    "${HOLOSCAN_SDK_SOURCE_DIR}/include"
    "${HOLOSCAN_INSTALL_DIR}/include"
    "${HOLOSCAN_INSTALL_DIR}/include/3rdparty"
    "${fmt_SOURCE_DIR}/include"
)
target_compile_definitions(holoscan_infer PRIVATE
    HOLOSCAN_BUILD_HOLOINFER_ONNX=0
    HOLOSCAN_BUILD_HOLOINFER_TORCH=0
)
target_link_libraries(holoscan_infer PRIVATE
    CUDA::cudart
    "${NVINFER_LIB}"
    "${NVONNXPARSER_LIB}"
    "${NVINFER_PLUGIN_LIB}"
    "${HOLOSCAN_LOGGER}"
    dl
)
set_target_properties(holoscan_infer PROPERTIES
    VERSION 3.6.0
    SOVERSION 3
    CXX_STANDARD 17
    CUDA_STANDARD 17
    CUDA_ARCHITECTURES "${GC_REVIEW_CUDA_ARCHITECTURES}"
)
