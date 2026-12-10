#!/usr/bin/env bash
set -Eeuo pipefail

readonly sdk_source=/workspace/holoscan-sdk
readonly data_dir=/opt/rtss2026/data/multiai_ultrasound
readonly tool_dir=/opt/rtss2026/tools

[[ -d "$sdk_source/modules/holoinfer/src" ]] || {
  echo "Holoscan SDK source payload is missing: $sdk_source" >&2
  exit 1
}
[[ -d "$data_dir" ]] || {
  echo "Multi-AI Ultrasound data payload is missing: $data_dir" >&2
  exit 1
}
for required_file in \
  icardio_input1.gxf_entities \
  icardio_input1.gxf_index \
  plax_chamber.onnx \
  aortic_stenosis.onnx \
  bmode_perspective.onnx; do
  [[ -s "$data_dir/$required_file" ]] || {
    echo "Multi-AI Ultrasound payload is missing: $required_file" >&2
    exit 1
  }
done

# TensorRT engines are machine-specific.  The portable payload must contain
# models, not an engine cache produced for the Arm64/Ada measurement host.
find "$data_dir" -type f \( \
  -name '*.engine' -o -name '*.engine.*' -o \
  -name '*.plan' -o -name '*.plan.*' \
\) -delete
# Holoscan 3.6 generates each machine-specific engine beside its ONNX model.
# Captures run as the invoking host user, so allow that user to create engine
# files without allowing replacement of the image-owned model payload.
chmod 1777 "$data_dir"

nsys_path="$(command -v nsys || true)"
if [[ -z "$nsys_path" ]]; then
  nsys_path="$(find /usr/local/cuda /opt/nvidia \
    -type f -name nsys -executable -print -quit 2>/dev/null || true)"
fi
[[ -n "$nsys_path" && -x "$nsys_path" ]] || {
  echo "Nsight Systems CLI was not found in the Holoscan base image" >&2
  exit 1
}

install -d "$tool_dir"
ln -sfn "$nsys_path" "$tool_dir/nsys"
