#!/usr/bin/env bash
set -Eeuo pipefail

usage() {
  cat <<'EOF'
usage: build.sh

Build and install the Holoscan 3.6.0 runtime modifications required by the
Multi-AI capture packages. Run this script inside the capture container.
EOF
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  usage
  exit 0
fi
if [[ $# -ne 0 ]]; then
  usage >&2
  exit 2
fi

PATCH_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SDK_SOURCE="${HOLOSCAN_SDK_SOURCE_DIR:-/workspace/holoscan-sdk}"
SDK_INSTALL="${HOLOSCAN_INSTALL_DIR:-/opt/nvidia/holoscan}"
BUILD_ROOT="${RUNTIME_PATCH_BUILD_ROOT:-${TMPDIR:-/tmp}/gc-review-runtime-patches}"
CUDA_ARCHITECTURES="${GC_REVIEW_CUDA_ARCHITECTURES:-70-real;80-real;89-real;70-virtual}"
REPLAYER_BUILD="$BUILD_ROOT/async_replayer"
HOLOINFER_BUILD="$BUILD_ROOT/holoinfer"
HOLOVIZ_BUILD="$BUILD_ROOT/holoviz"
INTERPOSER_BUILD="$BUILD_ROOT/libcudamemcpy_interposer.so"
REPLAYER_DEST="$SDK_INSTALL/lib/libholoscan_op_video_stream_replayer.so.3.6.0"
HOLOINFER_DEST="$SDK_INSTALL/lib/libholoscan_infer.so.3.6.0"
HOLOVIZ_DEST="$SDK_INSTALL/lib/libholoscan_viz.so.3.6.0"
HOLOVIZ_OPERATOR_DEST="$SDK_INSTALL/lib/libholoscan_op_holoviz.so.3.6.0"
INTERPOSER_DEST="$SDK_INSTALL/lib/libcudamemcpy_interposer.so"
REPLAYER_HEADER_DEST="$SDK_SOURCE/include/holoscan/operators/video_stream_replayer/video_stream_replayer.hpp"

[[ "$SDK_SOURCE" = /* && "$SDK_INSTALL" = /* && "$BUILD_ROOT" = /* ]] || {
  echo "SDK and build paths must be absolute" >&2
  exit 2
}
[[ -d "$SDK_SOURCE/modules/holoinfer/src" ]] || {
  echo "Holoscan SDK source checkout not found: $SDK_SOURCE" >&2
  exit 1
}
[[ -d "$SDK_SOURCE/modules/holoviz/src" && \
   -d "$SDK_SOURCE/src/operators/holoviz" ]] || {
  echo "Holoviz SDK source checkout not found: $SDK_SOURCE" >&2
  exit 1
}
[[ -d "$SDK_INSTALL/lib/cmake/holoscan" ]] || {
  echo "Holoscan SDK install prefix not found: $SDK_INSTALL" >&2
  exit 1
}

(cd "$PATCH_ROOT" && sha256sum -c sources.sha256)
mkdir -p "$REPLAYER_BUILD" "$HOLOINFER_BUILD" "$HOLOVIZ_BUILD" "$SDK_INSTALL/lib"

# The reference memory-contention captures use two Holoviz changes: an
# opt-in fence for the selected application stream and completion propagation
# for geometry work that Holoviz may move to an internal stream.  The portable
# SDK payload already contains these changes on some base images; apply the
# package-local patches only when a base image does not.
if ! grep -q 'app_stream_sync:holoviz' "$SDK_SOURCE/src/operators/holoviz/holoviz.cpp"; then
  patch -d "$SDK_SOURCE" -p1 < "$PATCH_ROOT/holoviz_stream_sync.patch"
fi
if ! grep -q 'sync_with_selected_stream(primitive.cuda_stream_, stream)' \
    "$SDK_SOURCE/modules/holoviz/src/layers/geometry_layer.cpp"; then
  patch -d "$SDK_SOURCE" -p1 < "$PATCH_ROOT/holoviz_geometry_stream_sync.patch"
fi
if ! grep -q 'rtss_holoviz::viz::imgui' \
    "$SDK_SOURCE/modules/holoviz/thirdparty/imgui/CMakeLists.txt"; then
  patch -d "$SDK_SOURCE" -p1 < "$PATCH_ROOT/holoviz_target_namespace.patch"
fi

cmake -S "$PATCH_ROOT/holoviz" -B "$HOLOVIZ_BUILD" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_FLAGS="-isystem /usr/local/cuda/include" \
  -DCMAKE_INSTALL_PREFIX="$SDK_INSTALL" \
  -DCMAKE_CUDA_ARCHITECTURES=all-major \
  -DSDK_SOURCE="$SDK_SOURCE" \
  -DSDK_INSTALL="$SDK_INSTALL" \
  -DGXF_DIR="$PATCH_ROOT" \
  -DHOLOSCAN_INSTALL_DIR="$SDK_INSTALL"
cmake --build "$HOLOVIZ_BUILD" --target holoviz op_holoviz -j"$(nproc)"
install -m 0755 "$HOLOVIZ_BUILD/lib/libholoscan_viz.so.3.6.0" "$HOLOVIZ_DEST"
install -m 0755 "$HOLOVIZ_BUILD/lib/libholoscan_op_holoviz.so.3.6.0" \
  "$HOLOVIZ_OPERATOR_DEST"
ln -sfn "$(basename "$HOLOVIZ_DEST")" "$SDK_INSTALL/lib/libholoscan_viz.so.3"
ln -sfn "$(basename "$HOLOVIZ_DEST")" "$SDK_INSTALL/lib/libholoscan_viz.so"
ln -sfn "$(basename "$HOLOVIZ_OPERATOR_DEST")" \
  "$SDK_INSTALL/lib/libholoscan_op_holoviz.so.3"
ln -sfn "$(basename "$HOLOVIZ_OPERATOR_DEST")" \
  "$SDK_INSTALL/lib/libholoscan_op_holoviz.so"

cmake -S "$PATCH_ROOT/async_replayer" -B "$REPLAYER_BUILD" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCHITECTURES" \
  -DHOLOSCAN_SDK_SOURCE_DIR="$SDK_SOURCE" \
  -DHOLOSCAN_INSTALL_DIR="$SDK_INSTALL"
cmake --build "$REPLAYER_BUILD" --target holoscan_op_video_stream_replayer \
  -j"$(nproc)"
install -m 0755 \
  "$REPLAYER_BUILD/libholoscan_op_video_stream_replayer.so.3.6.0" \
  "$REPLAYER_DEST"
install -m 0644 \
  "$PATCH_ROOT/async_replayer/include/holoscan/operators/video_stream_replayer/video_stream_replayer.hpp" \
  "$REPLAYER_HEADER_DEST"

gcc -shared -fPIC -o "$INTERPOSER_BUILD" \
  "$PATCH_ROOT/cudamemcpy_interposer.c" -ldl
install -m 0755 "$INTERPOSER_BUILD" "$INTERPOSER_DEST"

cmake -S "$PATCH_ROOT/holoinfer" -B "$HOLOINFER_BUILD" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DGC_REVIEW_CUDA_ARCHITECTURES="$CUDA_ARCHITECTURES" \
  -DHOLOSCAN_SDK_SOURCE_DIR="$SDK_SOURCE" \
  -DHOLOSCAN_INSTALL_DIR="$SDK_INSTALL"
cmake --build "$HOLOINFER_BUILD" --target holoscan_infer -j"$(nproc)"
install -m 0755 "$HOLOINFER_BUILD/libholoscan_infer.so.3.6.0" \
  "$HOLOINFER_DEST"

sha256sum "$REPLAYER_DEST" "$REPLAYER_HEADER_DEST" \
  "$INTERPOSER_DEST" "$HOLOINFER_DEST" "$HOLOVIZ_DEST" "$HOLOVIZ_OPERATOR_DEST"
