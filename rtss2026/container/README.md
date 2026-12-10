# Unified Hardware Experiment Image

This directory contains the implementation of the single image used for all
hardware experiments. It does not provide a separate user-facing launcher.
Use the top-level `run.sh`; its complete workflow reference is in the
[main README](../README.md).

## Image contents

`Dockerfile` extends the Holoscan 3.6 base selected for the host architecture
with:

- the Figure 8 CUDA host-contention benchmark;
- the CUDA 12.8 compatibility library;
- Figure 8's isolated Python plotting dependencies; and
- the top-level runner and internal capture implementation.

The Figure 8 benchmark, patched inference runtime, and all experiment
applications contain native Volta (`sm_70`), Ampere (`sm_80`), and Ada
(`sm_89`) code plus compute-7.0 PTX for forward compatibility across compute
capabilities 7.x and 8.x. The CMake architecture list is exposed as the Docker
`CUDA_ARCHITECTURES` build argument. Arm64 uses the pinned artifact base;
x86_64 uses NVIDIA's Holoscan 3.6 dGPU image and imports the
architecture-independent SDK source and model data from the artifact payload.
All executable libraries are built in, or come from, the native base for the
selected architecture. The Holoscan applications, configurations, Nsight
Systems tooling, model data, and application dependencies are included in the
resulting image.
`holoscan_patches/` contains the modified runtime sources and build recipe used
to rebuild those libraries for the selected architecture.

When the default `rtss2026-holoscan:local` image is absent, top-level `run.sh`
builds this Dockerfile using `rtss2026` as its build context. A custom image
selected with `--image` is pulled instead.

## Internal execution

`capture.inc` is sourced by the private `--container-capture` mode of the
top-level runner. It is deliberately not executable and is not a second entry
point.

The host runner passes the selected workflow through
`RTSS_CAPTURE_EXPERIMENTS` and the Figure 8 sample count through
`RTSS_FIGURE_8_SAMPLES`. The container requires an empty, writable `/results`
mount. It detects the GPU and writes the resolved SM sweep and partition plan to
`capture-layout.json`, writes platform metadata and `run.log`, maintains
`IN_PROGRESS` while active, and leaves either `COMPLETE` or `FAILED` when it
exits.
