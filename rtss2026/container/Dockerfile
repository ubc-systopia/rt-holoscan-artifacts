ARG ARM64_BASE_IMAGE=ghcr.io/shubhaankar-sharma/rtss2026-holoscan@sha256:1ff65d2d930aa00ceaa2c4bc2bf9e09793a48dab3ddb3abcddaafd4de7cf2400
ARG AMD64_BASE_IMAGE=nvcr.io/nvidia/clara-holoscan/holoscan@sha256:b3d3c034f6b440ece89504f5028a673a3f76a049379878cc9981edf754cfc697
ARG BASE_STAGE=arm64_base

# Assemble the build inputs away from the deeply layered Holoscan base.  The
# final stage can then import them in one layer instead of adding a layer for
# every source subtree.
FROM scratch AS build_inputs
COPY run.sh \
     container/capture.inc \
     container/build_applications.sh \
     container/prepare_base.sh \
     /bundle/
COPY container/holoscan_patches \
     /bundle/holoscan_patches/
COPY src/applications \
     /bundle/applications/
COPY src/experiments \
     /bundle/experiments/
COPY \
     src/experiments/figure_8/requirements.lock \
     src/experiments/figure_8/cuda_host_contention.cu \
     src/experiments/figure_8/run_figure_8.py \
     src/experiments/gpu_layout.py \
     src/analysis/extraction/compact_sqlite.py \
     src/analysis/extraction/compact_captured_profile.py \
     src/analysis/extraction/gpu/memory_contention_sm_sweep/matrix.py \
     /bundle/

# The existing artifact image remains the native Arm64 base.  Its SDK source
# tree and Multi-AI dataset are architecture-independent, so the amd64 stage
# imports only that portable payload while taking all executable libraries
# from NVIDIA's official x86_64 Holoscan 3.6 image.
FROM ${ARM64_BASE_IMAGE} AS arm64_base
FROM --platform=linux/arm64 ${ARM64_BASE_IMAGE} AS portable_payload
FROM --platform=linux/amd64 ${AMD64_BASE_IMAGE} AS amd64_base
COPY --from=portable_payload /workspace/holoscan-sdk /workspace/holoscan-sdk
COPY --from=portable_payload /opt/rtss2026/data /opt/rtss2026/data

FROM ${BASE_STAGE}

SHELL ["/bin/bash", "-o", "pipefail", "-c"]

LABEL org.opencontainers.image.title="RTSS 2026 unified Holoscan capture"

ARG DEBIAN_FRONTEND=noninteractive
ARG CUDA_ARCHITECTURES=70-real;80-real;89-real;70-virtual
ARG IMAGE_REVISION=unknown
LABEL org.opencontainers.image.revision="${IMAGE_REVISION}"
ENV MPLCONFIGDIR=/tmp/matplotlib \
    PYTHONDONTWRITEBYTECODE=1 \
    RTSS_CUDA_COMPAT=/usr/local/cuda-12.8/compat \
    RTSS_CUDA_BENCHMARK=/opt/rtss2026/figure_8/cuda_host_contention \
    RTSS_RESULTS=/results/figure_8

COPY --from=build_inputs /bundle/ /tmp/rtss2026-build/
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
      ca-certificates cmake cuda-compat-12-8 g++ gcc ninja-build \
      glslang-tools libgrpc++-dev libprotobuf-dev libvulkan-dev libwayland-dev \
      libglfw3-dev \
      libx11-dev libx11-xcb-dev \
      libxcursor-dev libxext-dev libxinerama-dev libxi-dev libxkbcommon-dev \
      libxrandr-dev libhwloc-dev libucx-dev libv4l-dev pkg-config \
      libprotoc-dev protobuf-compiler protobuf-compiler-grpc \
    && rm -rf /var/lib/apt/lists/* \
    && bash /tmp/rtss2026-build/prepare_base.sh \
    && install -d /opt/rtss2026/compaction /opt/rtss2026/container \
      /opt/rtss2026/figure_8 \
      /opt/rtss2026/source/gpu/memory_contention_sm_sweep \
    && install -m 0555 /tmp/rtss2026-build/run.sh /opt/rtss2026/run.sh \
    && install -m 0444 /tmp/rtss2026-build/capture.inc /opt/rtss2026/container/capture.inc \
    && install -m 0444 /tmp/rtss2026-build/requirements.lock \
      /opt/rtss2026/figure_8/requirements.lock \
    && install -m 0444 /tmp/rtss2026-build/cuda_host_contention.cu \
      /opt/rtss2026/figure_8/cuda_host_contention.cu \
    && install -m 0555 /tmp/rtss2026-build/run_figure_8.py \
      /opt/rtss2026/figure_8/run_figure_8.py \
    && install -m 0555 /tmp/rtss2026-build/gpu_layout.py \
      /opt/rtss2026/gpu_layout.py \
    && install -m 0444 /tmp/rtss2026-build/compact_sqlite.py \
      /opt/rtss2026/compaction/compact_sqlite.py \
    && install -m 0555 /tmp/rtss2026-build/compact_captured_profile.py \
      /opt/rtss2026/compaction/compact_captured_profile.py \
    && install -m 0555 /tmp/rtss2026-build/matrix.py \
      /opt/rtss2026/source/gpu/memory_contention_sm_sweep/matrix.py \
    && RUNTIME_PATCH_BUILD_ROOT=/tmp/rtss2026-build/runtime_patch_build \
      GC_REVIEW_CUDA_ARCHITECTURES="$CUDA_ARCHITECTURES" \
      bash /tmp/rtss2026-build/holoscan_patches/build.sh \
    && RTSS_CUDA_ARCHITECTURES="$CUDA_ARCHITECTURES" \
      bash /tmp/rtss2026-build/build_applications.sh \
    && python3 -m pip install --no-cache-dir \
      --target /opt/rtss2026/figure_8/python \
      --requirement /opt/rtss2026/figure_8/requirements.lock \
    && nvcc -O3 -std=c++11 \
      -gencode arch=compute_70,code=sm_70 \
      -gencode arch=compute_80,code=sm_80 \
      -gencode arch=compute_89,code=sm_89 \
      -gencode arch=compute_70,code=compute_70 \
      /opt/rtss2026/figure_8/cuda_host_contention.cu \
      -o /opt/rtss2026/figure_8/cuda_host_contention \
      -lpthread -L/usr/local/cuda/lib64/stubs -lcuda \
    && chmod 0555 /opt/rtss2026/figure_8/cuda_host_contention \
    && rm -rf /tmp/rtss2026-build

CMD ["/opt/rtss2026/run.sh", "--container-capture", "/results"]
