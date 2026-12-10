# RTSS 2026 Artifact

## Overview

This artifact reproduces the experimental inputs, figures, and response-time
results for our paper on GPU-aware response-time analysis under CUDA Green
Contexts.

Result-level reproduction downloads compact Nsight Systems SQLite profiles
and regenerates the analysis outputs without a GPU. The full experiment-level
workflow reruns the measurements in a container on compatible NVIDIA hardware
and analyzes the newly captured profiles.

The repository code, data image, and unified experiment image provide
all required inputs.

## Platform and Requirements

### Saved-data reproduction

To reproduce results from saved data, use a Linux host with:

- Python 3.10-3.12
- Network access to GHCR and the Python package index during setup
- Enough free space for the 1.4 GB archive, its 4.44 GiB extracted dataset,
  and generated results

Our repository includes the analysis code, Python dependency list, paper-figure references, and the pinned address of the public data image. The setup steps below install the declared Python packages into a virtual environment. `run.sh` pulls the data image and extracts its compact dataset automatically.

An NVIDIA GPU is not required for saved-data reproduction.

### Full hardware reproduction

Rerunning the hardware experiments requires a host with:

- Arm64 Linux (the reference and more extensively tested platform) or x86_64 Linux, with an NVIDIA compute-capability 7.x or 8.x GPU
- Working GPU access from Docker, as demonstrated by the container check below

Confirm the installed GPU model and compute capability with:

```bash
nvidia-smi --query-gpu=name,compute_cap \
  --format=csv,noheader
```

The runner selects the matching Holoscan base for the host architecture and
detects the GPU before capture. On the 142-SM RTX 6000 Ada used in the paper, the runner uses the exact paper sweeps and partitions. On another supported GPU, it scales the sweep endpoints and Green Context allocations to the available SMs. Results from an adapted layout are not expected to reproduce the paper's absolute timings.

GPU clock control is needed for timing measurements exactly comparable to the paper. It requires non-interactive `sudo` access for the relevant
`nvidia-smi` commands; `jetson_clocks` is also used when present. Use
`--skip-clock-lock` for a functional run without those permissions.
If the host reports unavailable maximum clocks or rejects a clock-lock command,
the runner stops with this recommendation instead of starting a capture with
uncontrolled clocks. Timings from a skipped-lock run are not paper-comparable.

### Paper measurement platform

The paper measurements were collected on an NVIDIA IGX Orin system with:

- Ubuntu 22.04
- 12-core Arm Cortex-A78AE CPU
- 64 GB RAM
- NVIDIA RTX 6000 Ada GPU with 142 SMs
- CUDA 12.8
- NVIDIA Holoscan SDK 3.6.0
- Nsight Systems 2025.1


## Step-by-Step Reproduction

Run these commands from a Linux shell.

### Step 1: Clone the repository

Clone the artifact repository and change into this directory:

```bash
git clone https://github.com/ubc-systopia/rt-holoscan-artifacts.git
cd rt-holoscan-artifacts/rtss2026
```

### Step 2: Set up Docker

The artifact has been tested with Docker Engine on Ubuntu 22.04. Install
Docker using the official
[Docker Engine instructions](https://docs.docker.com/engine/install/ubuntu/),
then confirm that the current user can run it without `sudo`:

```bash
docker version
docker run --rm hello-world
```

If Docker requires `sudo`, follow Docker's
[Linux post-installation instructions](https://docs.docker.com/engine/install/linux-postinstall/).
Membership in the `docker` group grants root-level privileges.

For hardware reproduction, Docker must also be able to access the host GPU.
This requires the NVIDIA driver and the
[NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)
to be installed on the host; they are not supplied by the artifact. After
configuring the toolkit for Docker, run this check:

```bash
docker run --rm --runtime nvidia --gpus all \
  --env NVIDIA_DRIVER_CAPABILITIES=all \
  nvidia/cuda:12.8.0-base-ubuntu22.04 nvidia-smi
```

This command uses a public NVIDIA CUDA image only to test container access to
the GPU. The setup is working if the command exits successfully and prints an
`nvidia-smi` status table listing the host GPU.

### Step 3: Generate the results

#### From the saved data

```bash
./run.sh
```

This workflow:

1. Downloads, authenticates, and extracts the compact dataset from the public
   data image when it is not already present.
2. Validates the dataset manifest and extracts the analysis CSVs from SQLite.
3. Regenerates Figure 7, the three GC figures, and Tables VI and
   VII.
4. When a completed local capture is available, generates a separate
   `results/local` result set using those measurements, including
   Figure 8.
5. Writes the saved-data products under `results/saved` and local-data products
   under `results/local`.

The figure comparison receipts report whether regenerated PNGs match the paper
images byte-for-byte. Differences in rendering do not stop the workflow; missing
or invalid figures and invalid analysis inputs still do. The GC benchmark receipt
also records the renderer Python, NumPy, Matplotlib, and Pillow versions.

The saved dataset does not include Figure 8 measurements. Its panels therefore
appear only under `results/local/figures`, after they are generated from locally
captured measurement CSVs.

#### Generating new profiles

On a machine satisfying the full hardware requirements, run:

```bash
./run.sh --run_experiments
```

The first hardware run downloads the container bases unless they are already
cached. Arm64 requires approximately 10.3 GB of compressed image layers. On
x86_64, the build also needs NVIDIA's native x86 Holoscan base and therefore
downloads approximately 19.1 GB in total.

The command then builds the experiment image, locks the GPU clocks, captures all six experiment workflows under `results/local/raw`, and generates the figures
and tables under `results/local`. Captures are compacted after validation unless
`--keep-full-profiles` is used. If a previous capture exists, it is preserved
in a timestamped `results/local/raw.previous-*` directory.

A measured run of the core profiling workflows on the paper system took
approximately **28 hours**. The principal capture times were:

| Capture workflow | Measured runtime |
| --- | ---: |
| `gc_benchmark` | 51 min |
| `isolated_sm_sweep` | 3 h 26 min |
| `memory_contention_sm_sweep` | 21 h 52 min |
| `random_offset_cpu` | 18 min |
| RTA-selected GC portion of `final_partition_validation` | 9 min |
| `figure_8` (default 20 samples) | 1 h |

Runtime depends on the host, GPU, storage, and profiler overhead.

The full reproduction uses 20 samples for Figure 8, which takes approximately
one hour on the target system. The paper used 100 samples, which takes
approximately five hours. To repeat Figure 8 with the paper's sample count,
run `./run.sh --reproduce figure_8 100`.

### Step 4: Inspect the results

Saved-data and local-data results have parallel directory structures:

```text
results/
├── saved/                       # Canonical saved-data reproduction
│   ├── csv/
│   ├── figures/                   # figure_2.png, figure_3.png, figure_4.png, figure_7.png
│   ├── tables/
│   │   ├── table_6/              # table_6.csv, table_6.json, and table_6.tex
│   │   └── table_7/              # table_7.csv, table_7.json, and table_7.tex
│   └── derived-inputs/          # Extracted inputs, validation data, and provenance receipts
└── local/                       # Present when local experiments were run
    ├── raw/                     # Location for captured measurements
    ├── csv/
    ├── figures/                 # The saved figures plus figure_8a.png and figure_8b.png
    ├── tables/
    │   ├── table_6/
    │   └── table_7/
    └── derived-inputs/          # Extracted inputs, validation data, and provenance receipts
```

The paper number is the filename: for example, the saved-data Figure 3 is
`results/saved/figures/figure_3.png`, while a locally reproduced Figure 3 is
`results/local/figures/figure_3.png`. Figure 8 uses `figure_8a.png` and
`figure_8b.png` for its two panels.

When only some experiments were rerun, `local` uses saved data for the missing
dependencies. The separate trees keep that result distinct from the one-to-one
saved-data reproduction.

The analysis reproduces these principal response-time bounds:

- Independent CPU times with isolated GPU profiles: **22.158 ms**
- Concurrent CPU times with isolated GPU profiles: **29.694 ms**
- Concurrent CPU times with the 2025 GPU-oblivious analysis: **38.795 ms**
- Concurrent CPU times with memory-contention GPU profiles: **642.193 ms**

## `run.sh` Options

`run.sh` is the experiment and analysis entry point:

```text
./run.sh
./run.sh --run_experiments [OPTIONS]
./run.sh --reproduce WORKFLOW [WORKFLOW_ARGUMENT] [OPTIONS]
```

- With no mode, it runs the complete saved-data analysis and, when a completed
  local capture is available, writes a separate captured-data analysis.
- `--run_experiments` runs every containerized experiment and analyzes the
  newly captured profiles.
- `--reproduce` captures one named experiment, then regenerates the saved and
  local analysis outputs using that capture where its dependencies are present.

Use `./run.sh --help` for the built-in summary. The available options are:

| Option | Purpose |
| --- | --- |
| `--output DIR` | Uses a custom results directory. |
| `--python COMMAND` | Uses an existing Python environment instead of the automatically managed `.venv`. Setting `$PYTHON` has the same effect. |
| `--skip-clock-lock` | Runs without clock locking. This is suitable for functional testing, but not paper-comparable timings. |
| `--keep-full-profiles` | Retains full `.nsys-rep` and unfiltered SQLite profiles, which can require approximately 100 GB. Without this option, each completed profile is compacted immediately and its full report is removed. |
| `-h`, `--help` | Prints the command summary. |

When a workflow accepts an argument, place it immediately after the workflow
name and before other options.

### Workflows and paper outputs

The following table maps the end-to-end workflows to the paper.

| Command | Role | Paper coverage |
| --- | --- | --- |
| `./run.sh` | Generates the canonical saved-data results, then generates a separate result set when a completed local capture is available. | Figures 2, 3, 4, and 7 and Tables VI and VII from saved data; local-data counterparts and Figure 8 when local measurements are present. |
| `./run.sh --run_experiments` | Produces all measurements, then analyzes those measurements. | Generates Figures 2, 3, 4, 7, and 8 and Tables VI and VII without using the saved artifact dataset. |

The `--reproduce` workflows are individually accessible hardware experiments.
Each command finishes by running the analysis; this mapping shows how its new
capture contributes to the local result:

| Workflow | Paper relationship |
| --- | --- |
| `gc_benchmark` | Produces profiles used for Figure 2 (per-operator kernel latency), Figure 3 (p99 kernel-latency decomposition), and Figure 4 (E2E latency distribution). |
| `isolated_sm_sweep` | Produces the isolated-GPU measurements used by the isolated-GPU rows of Table VII. |
| `memory_contention_sm_sweep` | Produces the contended-GPU measurements used by Figure 7 and Table VII. Table VI uses the derived worst-case GPU profiles. |
| `random_offset_cpu` | Produces both the random-offset CPU measurements and their matched Greedy reference. These provide the CPU inputs used by Tables VI and VII. |
| `final_partition_validation` | Produces Table VII's measured no-GC row (i) and GC row (ii). |
| `figure_8 [SAMPLES]` | Directly generates the two panels of Figure 8 from host-contention measurements. The default is 20 samples; use `figure_8 100` for the paper's sample count. |

Invoke any row as `./run.sh --reproduce WORKFLOW`, with the optional sample
count immediately after `figure_8`. The command regenerates the canonical
saved-data result under `results/saved`, then writes the analysis using the new
measurement under `results/local`. The local result uses saved data for
dependencies that were not rerun. The isolated and memory-contention sweeps
form one analysis pair; rerunning only one retains that capture but uses the
saved pair until its companion has also been captured. Figure 8 is generated
directly from its local measurement CSVs.

With `--output DIR`, the capture is written at `DIR` and the two analyzed result
sets are written under `DIR/saved` and `DIR/local`.

Examples:

```bash
./run.sh --output results/custom
./run.sh --reproduce gc_benchmark --output results/gc_benchmark
./run.sh --reproduce figure_8 100 --output results/figure-8
```

## Repository Guide

```text
src/
├── applications/               # Holoscan and GC benchmark applications
├── experiments/                # Experiment notes and colocated configurations
│   └── figure_8/                # Standalone CUDA benchmark and plotting code
└── analysis/
    ├── extraction/              # Nsight SQLite-to-CSV processing
    ├── figure_7/                # SM-sweep plotting
    └── response_time/           # Partition and response-time analysis
container/                       # Unified image and internal capture runtime
inputs/paper_figures/            # Four immutable paper-figure references
paper.pdf                        # Paper used for figure and table numbering
```
