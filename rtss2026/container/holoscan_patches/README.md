# Holoscan runtime sources for Multi-AI capture

The Multi-AI remeasurement packages require three Holoscan 3.6.0 runtime
modifications. This directory contains the exact package-local sources and
their build recipes:

- `async_replayer/` builds the VideoStreamReplayer operator that transfers
  frames on its own CUDA stream and installs its ABI-matching header.
- `cudamemcpy_interposer.c` builds the `LD_PRELOAD` library that removes
  legacy-stream copies from the replay path.
- `holoinfer/` builds the thread-safe HoloInfer manager used by the
  EventBasedScheduler experiments.

Run the build inside the same container that will capture the profiles. Mount
this directory at an absolute container path:

```bash
export RTSS_PATCHES_IN_CONTAINER=/workspace/rtss-patches
docker exec \
  -e HOLOSCAN_SDK_SOURCE_DIR=/workspace/holoscan-sdk \
  -e HOLOSCAN_INSTALL_DIR=/opt/nvidia/holoscan \
  holohub-gc \
  bash "$RTSS_PATCHES_IN_CONTAINER/build.sh"
```

The script verifies `sources.sha256`, builds into
`${RUNTIME_PATCH_BUILD_ROOT:-/tmp/gc-review-runtime-patches}`, and installs
the two Holoscan libraries, the replayer header, and the interposer under the
selected SDK paths. By default, the CUDA portions contain native Volta, Ampere,
and Ada code plus compute-7.0 PTX
(`70-real;80-real;89-real;70-virtual`). Set
`GC_REVIEW_CUDA_ARCHITECTURES` when preparing a different capture image.

The build still needs the Holoscan SDK 3.6.0 source checkout and installation,
CUDA 12.x, TensorRT 10.x development libraries, CMake, Ninja, GCC, and fmt
10.1.1. CMake downloads fmt unless its FetchContent cache is already
populated. The application dataset, Nsight Systems, GPU access, display setup,
and privileged clock controls remain capture-time prerequisites.
