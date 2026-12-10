#!/usr/bin/env bash
set -Eeuo pipefail

readonly source_root=/opt/rtss2026/source
readonly build_root=/opt/rtss2026/build
readonly package_root=/tmp/rtss2026-build
readonly cuda_architectures="${RTSS_CUDA_ARCHITECTURES:-70-real;80-real;89-real;70-virtual}"

[[ -d "$package_root/applications/gc_benchmark" && \
   -d "$package_root/applications/multiai_ultrasound/paper_app" && \
   -d "$package_root/applications/multiai_ultrasound/memory_contention" && \
   -d "$package_root/applications/multiai_ultrasound/random_offset" ]] || {
  echo "the build context does not contain the expected application sources" >&2
  exit 1
}
[[ "$build_root" == /opt/rtss2026/build ]] || {
  echo "refusing to replace unexpected build root: $build_root" >&2
  exit 1
}
rm -rf -- "$build_root"

cmake -S "$package_root/applications/gc_benchmark" \
  -B "$build_root/gc_benchmark" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES="$cuda_architectures"
cmake --build "$build_root/gc_benchmark" --target microbench_app -j"$(nproc)"

build_multiai() {
  local family=$1
  local source=$2
  shift 2
  cmake -S "$source" -B "$build_root/$family" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CUDA_ARCHITECTURES="$cuda_architectures" \
    -DHOLOHUB_DOWNLOAD_DATASETS=OFF \
    -DHOLOHUB_BUILD_PYTHON=OFF \
    "$@"
  cmake --build "$build_root/$family" --target multiai_ultrasound -j"$(nproc)"
}

build_multiai isolated_sm_sweep \
  "$package_root/applications/multiai_ultrasound/paper_app"
build_multiai memory_contention_sm_sweep \
  "$package_root/applications/multiai_ultrasound/memory_contention"
build_multiai random_offset_cpu \
  "$package_root/applications/multiai_ultrasound/random_offset" \
  -DHOLOSCAN_SDK_SOURCE_DIR=/workspace/holoscan-sdk
build_multiai final_partition_validation \
  "$package_root/applications/multiai_ultrasound/paper_app" \
  -DHOLOSCAN_SDK_SOURCE_DIR=/workspace/holoscan-sdk

refresh_configs() {
  local family=$1
  local destination=$2
  local source="$package_root/experiments/$family/configs"
  [[ -d "$source" && "$destination" == /opt/rtss2026/source/*/configs ]] || {
    echo "invalid configuration refresh: $family -> $destination" >&2
    exit 1
  }
  rm -rf -- "$destination"
  mkdir -p "$destination"
  cp -a "$source/." "$destination/"
}

refresh_configs gc_benchmark "$source_root/gc_benchmark/configs"
refresh_configs isolated_sm_sweep "$source_root/gpu/isolated_sm_sweep/configs"
refresh_configs memory_contention_sm_sweep \
  "$source_root/gpu/memory_contention_sm_sweep/configs"
refresh_configs random_offset_cpu \
  "$source_root/cpu_and_validation/random_offset_cpu/configs"
refresh_configs final_partition_validation \
  "$source_root/cpu_and_validation/final_partition_validation/configs"

echo "rebuilt all experiment applications for CUDA architectures: $cuda_architectures"
