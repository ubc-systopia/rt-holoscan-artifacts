#!/usr/bin/env bash
set -Eeuo pipefail

script_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# The unified image calls the same entry point in a private container mode.
if [[ "${1:-}" == "--container-capture" ]]; then
  shift
  # shellcheck source=container/capture.inc
  source "$script_root/container/capture.inc"
  exit 0
fi

usage() {
  cat <<'EOF'
Usage: ./run.sh [OPTIONS]

With no options, regenerate the canonical saved-data outputs and also analyze
any completed local capture as a separate result set.

Modes:
  --run_experiments         Run every containerized experiment, then analyze
                            the newly captured profiles.
  --reproduce WORKFLOW ...  Run one named workflow. Positional
                            values after WORKFLOW configure that workflow.

Analysis configuration:
  --output DIR              Output directory (default: results).
  --python COMMAND          Use an existing Python environment instead of the
                            automatically managed .venv.

Hardware experiment configuration:
  --resume                  Resume an interrupted hardware capture in place.
  --skip-clock-lock         Functional run without locking platform clocks.
  --keep-full-profiles      Retain full .nsys-rep and unfiltered SQLite profiles.
                            By default, profiles are compacted after capture.

Examples:
  ./run.sh
  ./run.sh --run_experiments
  ./run.sh --reproduce figure_8 100
  ./run.sh --reproduce gc_benchmark

Workflows:
  gc_benchmark, isolated_sm_sweep, memory_contention_sm_sweep,
  random_offset_cpu, final_partition_validation, figure_8 [SAMPLES]
EOF
}

die() {
  echo "error: $*" >&2
  exit 2
}

status() {
  printf '[%s] %s\n' "$(date -u +%FT%TZ)" "$*"
}

prepare_python_environment() {
  local system_python=python3
  local venv_dir="$script_root/.venv"
  local venv_python="$venv_dir/bin/python"
  local requirements="$script_root/requirements.txt"
  local stamp="$venv_dir/.requirements.sha256"
  local requirements_hash installed_hash=""

  command -v "$system_python" >/dev/null 2>&1 || \
    die "Python 3 is not installed or is not on PATH"
  "$system_python" -c \
    'import sys; raise SystemExit(0 if (3, 10) <= sys.version_info < (3, 13) else 1)' || \
    die "Python 3.10, 3.11, or 3.12 is required"

  if [[ ! -x "$venv_python" ]] || \
     ! "$venv_python" -m pip --version >/dev/null 2>&1; then
    status "Creating the local Python environment at $venv_dir."
    if ! "$system_python" -m venv --clear "$venv_dir"; then
      cat >&2 <<'EOF'

Python could not create a virtual environment. On Debian or Ubuntu, install
the separately packaged venv support and then rerun ./run.sh:

  sudo apt-get update
  sudo apt-get install -y python3-venv
EOF
      exit 2
    fi
  else
    status "Using the local Python environment at $venv_dir."
  fi
  "$venv_python" -m pip --version >/dev/null 2>&1 || \
    die "the local Python environment was created without pip"

  requirements_hash="$(sha256sum "$requirements" | cut -d' ' -f1)"
  [[ -f "$stamp" ]] && installed_hash="$(tr -d '[:space:]' < "$stamp")"
  if [[ "$installed_hash" != "$requirements_hash" ]] || \
     ! "$venv_python" -m pip check >/dev/null 2>&1; then
    status "Installing the declared Python packages."
    "$venv_python" -m pip install --disable-pip-version-check -r "$requirements"
    "$venv_python" -m pip check
    printf '%s\n' "$requirements_hash" >"$stamp.tmp"
    mv -- "$stamp.tmp" "$stamp"
  else
    status "Python packages are already up to date."
  fi

  python_command="$venv_python"
}

require_docker() {
  command -v docker >/dev/null 2>&1 || \
    die "Docker is not installed or is not on PATH; see the Docker setup in README.md"
  docker info >/dev/null 2>&1 || \
    die "Docker is unavailable; start the daemon and confirm that 'docker version' works without sudo"
}

capture_image_revision() (
  set -Eeuo pipefail
  cd "$script_root"
  find \
    .dockerignore \
    run.sh \
    container \
    src/applications \
    src/experiments \
    src/analysis/extraction/compact_sqlite.py \
    src/analysis/extraction/compact_captured_profile.py \
    src/analysis/extraction/gpu/memory_contention_sm_sweep/matrix.py \
    -type f \
    ! -path '*/__pycache__/*' \
    ! -name '*.pyc' \
    ! -name '.DS_Store' \
    -print0 \
    | sort -z \
    | xargs -0 sha256sum \
    | sha256sum \
    | cut -d' ' -f1
)

fetch_saved_data() (
  set -Eeuo pipefail

  local image archive data_root container
  image="${RTSS_DATA_IMAGE:-$(tr -d '[:space:]' < "$script_root/data_image.txt")}"
  archive="$script_root/rtss2026-compact-data-v1.tar.zst"
  data_root="$script_root/data"
  container="rtss2026-data-$$"

  cleanup_data_container() {
    docker rm -f "$container" >/dev/null 2>&1 || true
  }
  trap cleanup_data_container EXIT

  require_docker
  status "Pulling the compact dataset image from GHCR."
  docker pull --platform linux/arm64 "$image"
  status "Copying the compact dataset archive from the image."
  docker create --platform linux/arm64 --name "$container" "$image" /bin/true >/dev/null
  docker cp "$container:/rtss2026-compact-data-v1.tar.zst" "$archive"

  status "Verifying the compact dataset archive."
  (cd "$script_root" && sha256sum -c DATA_ARCHIVE.sha256)
  status "Extracting the compact dataset (4.44 GiB). This one-time step may take several minutes."
  "$python_command" \
    "$script_root/src/analysis/extraction/extract_zstd_tar.py" \
    "$archive" "$data_root"
  status "Compact dataset ready at $data_root/rtss2026-compact-v1."
)

prepare_saved_data() {
  local saved_root="$1"
  if [[ ! -f "$saved_root/compact_manifest.json" ]]; then
    if [[ "$saved_root" == "$script_root/data/rtss2026-compact-v1" ]]; then
      status "Saved dataset not found locally; retrieving it now."
      fetch_saved_data
    else
      die "compact manifest not found under $saved_root"
    fi
  else
    status "Using the existing compact dataset at $saved_root."
  fi
  status "Validating the compact dataset manifest."
  "$python_command" \
    "$script_root/src/analysis/extraction/validate_compact_manifest.py" \
    "$script_root/DATA_MANIFEST.json" \
    "$saved_root/compact_manifest.json" || \
    die "raw data does not match DATA_MANIFEST.json"
}

require_value() {
  [[ $# -ge 2 && -n "${2:-}" ]] || die "$1 requires a value"
}

mode=analysis
workflow=""
workflow_args=()
raw_root=""
raw_root_explicit=0
output=""
output_explicit=0
python_command="${PYTHON:-python3}"
python_explicit=0
[[ -z "${PYTHON:-}" ]] || python_explicit=1
figure_8_samples=20
image=""
skip_clock_lock=0
keep_full_profiles=0
resume_capture=0
fresh_capture_analysis="${RTSS_INTERNAL_CAPTURED_ANALYSIS:-0}"
mixed_capture_analysis="${RTSS_INTERNAL_MIXED_ANALYSIS:-0}"
captured_analysis_families="${RTSS_CAPTURED_FAMILIES:-}"
suppress_local_overlay="${RTSS_INTERNAL_SAVED_ONLY:-0}"
last_capture_output=""
last_capture_analysis_output=""
full_experiment_capture_root=""
analysis_capture_root="${RTSS_LOCAL_CAPTURE_ROOT:-}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --run_experiments)
      [[ "$mode" == "analysis" && -z "$workflow" ]] || die "select only one mode"
      mode=experiments
      shift
      ;;
    --resume)
      resume_capture=1
      shift
      ;;
    --reproduce)
      require_value "$@"
      [[ "$mode" == "analysis" && -z "$workflow" ]] || die "select only one mode"
      mode=workflow
      workflow="$2"
      shift 2
      while [[ $# -gt 0 && "$1" != --* ]]; do
        workflow_args+=("$1")
        shift
      done
      ;;
    --raw-root)
      require_value "$@"
      raw_root="$2"
      raw_root_explicit=1
      shift 2
      ;;
    --output)
      require_value "$@"
      output="$2"
      output_explicit=1
      shift 2
      ;;
    --python)
      require_value "$@"
      python_command="$2"
      python_explicit=1
      shift 2
      ;;
    --image)
      require_value "$@"
      image="$2"
      shift 2
      ;;
    --skip-clock-lock)
      skip_clock_lock=1
      shift
      ;;
    --keep-full-profiles)
      keep_full_profiles=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *) die "unknown option: $1" ;;
  esac
done

if [[ "$resume_capture" == "1" && "$mode" == "analysis" ]]; then
  die "--resume applies only to hardware experiment workflows"
fi

if [[ "$python_explicit" == "0" ]]; then
  prepare_python_environment
else
  status "Using the requested Python interpreter: $python_command"
  "$python_command" -c \
    'import sys; raise SystemExit(0 if (3, 10) <= sys.version_info < (3, 13) else 1)' || \
    die "the requested interpreter must be Python 3.10, 3.11, or 3.12"
fi

is_capture_workflow() {
  case "$1" in
    gc_benchmark|isolated_sm_sweep|memory_contention_sm_sweep|random_offset_cpu|final_partition_validation|figure_8) return 0 ;;
    *) return 1 ;;
  esac
}

run_reproduction() {
  local requested_experiments="$1"
  [[ -z "$raw_root" ]] || die "--raw-root applies only to analysis"

  # Reject known host incompatibilities before downloading or building the
  # experiment image. Device-layout validation still runs in the container.
  [[ "$(uname -s)" == "Linux" ]] || die "hardware capture requires a Linux host"
  require_docker
  local docker_arch runtimes gpu_info gpu_name gpu_cc max_gr max_mem
  docker_arch="$(docker info --format '{{.Architecture}}')"
  case "$docker_arch" in
    aarch64) docker_arch=arm64 ;;
    x86_64) docker_arch=amd64 ;;
    arm64|amd64) ;;
    *) die "hardware reproduction is not supported on Docker architecture: $docker_arch" ;;
  esac
  runtimes="$(docker info --format '{{json .Runtimes}}')"
  [[ "$runtimes" == *'"nvidia":'* ]] || \
    die "Docker's nvidia runtime is not configured; install/configure the NVIDIA Container Toolkit as described in README.md"
  command -v nvidia-smi >/dev/null 2>&1 || \
    die "nvidia-smi is unavailable; hardware capture requires a working NVIDIA driver"
  gpu_info="$(nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader)" || \
    die "cannot query the NVIDIA GPU; check the host driver with nvidia-smi"
  [[ -n "$gpu_info" && "$gpu_info" != *$'\n'* ]] || \
    die "hardware capture requires exactly one visible GPU; this runner does not support selecting among multiple GPUs"
  IFS=, read -r gpu_name gpu_cc <<< "$gpu_info"
  [[ "$gpu_name" =~ [^[:space:]] ]] || die "GPU query returned an empty device name"
  [[ "$gpu_cc" =~ ^[[:space:]]*[78]\.[0-9]+[[:space:]]*$ ]] || \
    die "unsupported GPU '$gpu_name' (compute capability '$gpu_cc'); packaged captures support 7.x/8.x only. --skip-clock-lock does not bypass this requirement; saved-data analysis needs no GPU."
  gpu_cc="${gpu_cc//[[:space:]]/}"
  status "Hardware preflight: $gpu_name, compute $gpu_cc, Docker $docker_arch."
  if [[ "$skip_clock_lock" != "1" ]]; then
    max_gr="$(nvidia-smi --query-gpu=clocks.max.gr --format=csv,noheader,nounits)" || \
      die "cannot query GPU clocks; use --skip-clock-lock for functional testing only"
    max_mem="$(nvidia-smi --query-gpu=clocks.max.mem --format=csv,noheader,nounits)" || \
      die "cannot query memory clocks; use --skip-clock-lock for functional testing only"
    [[ "$max_gr" =~ ^[[:space:]]*[0-9]+[[:space:]]*$ && "$max_gr" =~ [1-9] && \
       "$max_mem" =~ ^[[:space:]]*[0-9]+[[:space:]]*$ && "$max_mem" =~ [1-9] ]] || \
      die "GPU clock locking is unavailable (graphics='$max_gr', memory='$max_mem'). Use --skip-clock-lock for functional testing only; paper-comparable runs require supported clock controls."
    sudo -n nvidia-smi --query-gpu=name --format=csv,noheader >/dev/null || \
      die "clock locking requires non-interactive sudo access to nvidia-smi; configure it or use --skip-clock-lock for functional testing only"
  fi

  local capture_output engine_cache
  if [[ "$output_explicit" == "1" ]]; then
    capture_output="$output"
  else
    capture_output="$script_root/results/local/raw"
  fi
  local capture_image="${image:-$(tr -d '[:space:]' < "$script_root/container/image.txt")}"
  [[ -n "$capture_output" && "$capture_output" != "/" ]] || \
    die "unsafe reproduction output directory: $capture_output"
  mkdir -p "$capture_output"
  capture_output="$(cd "$capture_output" && pwd -P)"
  if [[ "$output_explicit" == "1" ]]; then
    engine_cache="${capture_output}.engine-cache"
  else
    engine_cache="$script_root/results/local/engine-cache"
  fi
  mkdir -p "$engine_cache"
  engine_cache="$(cd "$engine_cache" && pwd -P)"
  [[ "$engine_cache" != "$capture_output" && "$engine_cache" != "$capture_output/"* ]] || \
    die "unsafe TensorRT engine cache directory: $engine_cache"
  if [[ "$resume_capture" == "1" ]]; then
    [[ -d "$capture_output" ]] || die "cannot resume missing capture output: $capture_output"
    [[ -f "$capture_output/capture-layout.json" ]] || \
      die "cannot resume capture without capture-layout.json: $capture_output"
    status "Resuming the existing capture in place: $capture_output (stale IN_PROGRESS is allowed)"
  fi
  last_capture_output="$capture_output"
  if [[ "$output_explicit" == "1" ]]; then
    last_capture_analysis_output="$capture_output/local"
  else
    last_capture_analysis_output="$script_root/results/local"
  fi
  status "Preparing hardware capture for: $requested_experiments"
  status "Capture output: $capture_output"
  if [[ "$requested_experiments" != "figure_8" && \
        "$requested_experiments" != "gc_benchmark" ]]; then
    status "TensorRT engine cache: $engine_cache"
  fi
  if [[ "$keep_full_profiles" == "1" ]]; then
    status "Retaining full Nsight reports and unfiltered SQLite profiles."
  else
    status "Compacting each SQLite profile and removing its full Nsight report."
  fi

  local image_arch image_revision current_revision base_stage rebuild_local=0
  base_stage="${docker_arch}_base"
  if [[ "$capture_image" == "rtss2026-holoscan:local" ]]; then
    image_revision="$(capture_image_revision)"
    if docker image inspect "$capture_image" >/dev/null 2>&1; then
      current_revision="$(docker image inspect \
        --format '{{index .Config.Labels "org.opencontainers.image.revision"}}' \
        "$capture_image")"
      [[ "$current_revision" == "$image_revision" ]] || rebuild_local=1
      image_arch="$(docker image inspect --format '{{.Architecture}}' "$capture_image")"
      case "$image_arch" in
        aarch64) image_arch=arm64 ;;
        x86_64) image_arch=amd64 ;;
      esac
      [[ "$image_arch" == "$docker_arch" ]] || rebuild_local=1
    fi
  fi
  if ! docker image inspect "$capture_image" >/dev/null 2>&1 || \
     [[ "$rebuild_local" == "1" ]]; then
    if [[ "$capture_image" == "rtss2026-holoscan:local" ]]; then
      [[ "$rebuild_local" == "0" ]] || \
        status "Experiment image inputs changed; rebuilding the unified image."
      status "Building the unified $docker_arch experiment image: $capture_image"
      status "A first build can take a while because it compiles the applications and runtime patches."
      DOCKER_BUILDKIT=1 docker build --file "$script_root/container/Dockerfile" \
        --build-arg "BASE_STAGE=$base_stage" \
        --build-arg "IMAGE_REVISION=$image_revision" \
        --tag "$capture_image" "$script_root"
    else
      status "Pulling the unified experiment image: $capture_image"
      docker pull "$capture_image"
    fi
  else
    status "Using the existing experiment image: $capture_image"
  fi
  image_arch="$(docker image inspect --format '{{.Architecture}}' "$capture_image")"
  case "$image_arch" in
    aarch64) image_arch=arm64 ;;
    x86_64) image_arch=amd64 ;;
  esac
  [[ "$image_arch" == "$docker_arch" ]] || die \
    "experiment image architecture is $image_arch, but Docker host architecture is $docker_arch"

  # shellcheck source=container/clock_lock.inc
  source "$script_root/container/clock_lock.inc"
  capture_pid=""
  stop_capture_and_exit() {
    local exit_code="$1"
    trap '' INT TERM
    if [[ -n "$capture_pid" ]]; then
      # Docker forwards TERM to the container. Wait for it to stop before the
      # EXIT trap restores clocks.
      kill -TERM "$capture_pid" 2>/dev/null || true
      wait "$capture_pid" || true
      capture_pid=""
    fi
    exit "$exit_code"
  }
  trap restore_clocks EXIT
  trap 'stop_capture_and_exit 130' INT
  trap 'stop_capture_and_exit 143' TERM
  lock_gpu_clocks

  if [[ "$resume_capture" != "1" ]] && \
     find "$capture_output" -mindepth 1 -maxdepth 1 -print -quit | grep -q .; then
    [[ -f "$capture_output/COMPLETE" || -f "$capture_output/FAILED" || \
       -f "$capture_output/IN_PROGRESS" ]] || \
      die "capture output contains files not created by this artifact: $capture_output"
    local capture_backup capture_stamp backup_suffix=0
    capture_stamp="$(date -u +%Y%m%dT%H%M%SZ)"
    capture_backup="${capture_output}.previous-${capture_stamp}"
    while [[ -e "$capture_backup" ]]; do
      backup_suffix=$((backup_suffix + 1))
      capture_backup="${capture_output}.previous-${capture_stamp}-${backup_suffix}"
    done
    mv -- "$capture_output" "$capture_backup"
    mkdir -- "$capture_output"
    status "Preserved the previous capture at $capture_backup."
  fi

  status "Starting the experiment container. Per-profile progress follows."
  if [[ "$requested_experiments" != "figure_8" && \
        "$requested_experiments" != "gc_benchmark" ]]; then
    status "Before profiling, the container checks the cached TensorRT engines with an unprofiled one-frame launch."
    status "A new GPU may need to build three engines; this can take a while, and completed engines are retained across runs."
  fi
  local -a cuda_jit_options=()
  [[ -z "${CUDA_FORCE_PTX_JIT:-}" ]] || \
    cuda_jit_options+=(--env CUDA_FORCE_PTX_JIT)
  [[ -z "${CUDA_DISABLE_PTX_JIT:-}" ]] || \
    cuda_jit_options+=(--env CUDA_DISABLE_PTX_JIT)
  docker run --rm \
    --runtime nvidia \
    --gpus all \
    --cap-add SYS_PTRACE \
    --ipc host \
    --ulimit memlock=-1 \
    --ulimit stack=67108864 \
    --user "$(id -u):$(id -g)" \
    --env NVIDIA_DRIVER_CAPABILITIES=all \
    --env RTSS_CAPTURE_EXPERIMENTS="$requested_experiments" \
    --env RTSS_FIGURE_8_SAMPLES="$figure_8_samples" \
    --env RTSS_KEEP_FULL_PROFILES="$keep_full_profiles" \
    --env RTSS_RESUME_CAPTURE="$resume_capture" \
    --env RTSS_ENGINE_CACHE=/engine-cache \
    "${cuda_jit_options[@]}" \
    --volume "$capture_output:/results" \
    --volume "$engine_cache:/engine-cache" \
    "$capture_image" /opt/rtss2026/run.sh --container-capture /results &
  capture_pid=$!
  wait "$capture_pid"
  capture_pid=""
  status "Experiment capture completed. Results are in $capture_output."
  restore_clocks
  trap - EXIT INT TERM
}

run_capture_overlay() {
  local captured_workflow="$1"
  local overlay_root saved_output overlay_output
  overlay_output="$last_capture_analysis_output"
  overlay_root="$(dirname "$overlay_output")"
  saved_output="$overlay_root/saved"
  mkdir -p "$overlay_root"

  if ! "$python_command" "$script_root/src/analysis/overlay_capture.py" \
      check --saved "$saved_output"; then
    status "Saved-data results are not available yet; generating them once."
    RTSS_INTERNAL_SAVED_ONLY=1 \
      "$script_root/run.sh" \
        --output "$overlay_root" \
        --python "$python_command"
  else
    status "Reusing the completed saved-data results at $saved_output."
  fi

  status "Overlaying captured $captured_workflow results onto the saved baseline."
  "$python_command" "$script_root/src/analysis/overlay_capture.py" apply \
    --repo "$script_root" \
    --capture "$last_capture_output" \
    --saved "$saved_output" \
    --output "$overlay_output" \
    --workflow "$captured_workflow"
  status "Captured-data analysis completed. Results are in $overlay_output."
}

analysis_steps=()

if [[ "$mode" == "experiments" ]]; then
  [[ ${#workflow_args[@]} -eq 0 ]] || die "--run_experiments takes no workflow values"
  run_reproduction all
  fresh_capture_analysis=1
  raw_root="$last_capture_output"
  full_experiment_capture_root="$last_capture_output"
  analysis_capture_root="$last_capture_output"
  output="$last_capture_analysis_output"
  mode=analysis
fi

if [[ "$mode" == "workflow" ]] && is_capture_workflow "$workflow"; then
  if [[ "$workflow" == "figure_8" ]]; then
    [[ ${#workflow_args[@]} -le 1 ]] || die "usage: --reproduce figure_8 [SAMPLES]"
    if [[ ${#workflow_args[@]} -eq 1 ]]; then
      figure_8_samples="${workflow_args[0]}"
    fi
    [[ "$figure_8_samples" =~ ^[1-9][0-9]*$ ]] || \
      die "Figure 8 samples must be a positive integer"
  else
    [[ ${#workflow_args[@]} -eq 0 ]] || \
      die "$workflow does not accept positional values"
  fi
  run_reproduction "$workflow"
  run_capture_overlay "$workflow"
  exit 0
fi

if [[ "$fresh_capture_analysis" == "0" ]]; then
  [[ -z "$image" ]] || die "--image applies only to hardware experiment workflows"
  [[ "$skip_clock_lock" == "0" ]] || \
    die "--skip-clock-lock applies only to hardware experiment workflows"
  [[ "$keep_full_profiles" == "0" ]] || \
    die "--keep-full-profiles applies only to hardware experiment workflows"
fi
if [[ "$mode" == "workflow" && -n "$raw_root" ]]; then
  die "--raw-root applies only to the complete analysis"
fi

[[ "$mode" == "analysis" ]] || die "unknown reproduction workflow: $workflow"
analysis_steps=(all)

selected_steps=" ${analysis_steps[*]} "
want_step() {
  [[ "$selected_steps" == *" all "* || "$selected_steps" == *" $1 "* ]]
}

saved_raw_root="$script_root/data/rtss2026-compact-v1"
raw_root="${raw_root:-$saved_raw_root}"
analysis_result_root=""
if [[ "$fresh_capture_analysis" == "0" ]]; then
  analysis_result_root="${output:-$script_root/results}"
  output="$analysis_result_root/saved"
else
  output="${output:-$script_root/results/local}"
fi
[[ -n "$output" && "$output" != "/" ]] || die "unsafe output directory: $output"
generated="$output/csv"
derived="$output/derived-inputs"
status "Starting analysis workflow: ${analysis_steps[*]}"
status "Analysis output: $output"
mkdir -p "$output"

if want_step extract; then
  if [[ "$fresh_capture_analysis" == "1" ]]; then
    [[ -f "$raw_root/COMPLETE" && ! -e "$raw_root/FAILED" ]] || \
      die "fresh capture is not marked complete: $raw_root"
    status "Using the newly captured profiles at $raw_root."
  else
    prepare_saved_data "$raw_root"
  fi

  analysis_work="$(mktemp -d "${TMPDIR:-/tmp}/rtss2026-analysis.XXXXXX")"
  staged_derived="$analysis_work/derived-inputs"
  cleanup_analysis_work() { rm -rf -- "$analysis_work"; }
  trap cleanup_analysis_work EXIT INT TERM

  status "Extracting analysis inputs and GC benchmark figures from SQLite."
  status "Independent extraction phases run in parallel; the GPU sweep is usually the slowest."
  extraction_options=()
  if [[ "$fresh_capture_analysis" != "0" ]]; then
    if [[ "$mixed_capture_analysis" == "1" ]]; then
      extraction_options+=(--mixed)
      for family in $captured_analysis_families; do
        extraction_options+=(--captured-family "$family")
      done
    else
      extraction_options+=(--captured)
    fi
  fi
  "$python_command" "$script_root/src/analysis/extraction/regenerate_from_raw.py" \
    --raw-root "$raw_root" \
    --output "$staged_derived" \
    ${extraction_options[@]+"${extraction_options[@]}"}

  rm -rf -- "$derived"
  mv "$staged_derived" "$derived"
  mkdir -p "$generated"
  cp "$derived/inputs/"*.csv "$generated/"
  cp "$derived/validation/final_validation.csv" "$generated/"
  status "SQLite extraction completed."
  cleanup_analysis_work
  trap - EXIT INT TERM
fi

mkdir -p "$output/figures" "$output/tables"

if want_step figure_7; then
  [[ -f "$generated/memory_contention_per_op.csv" ]] || \
    die "Figure 7 inputs are absent; run the complete analysis first with ./run.sh"
  status "Generating Figure 7."
  "$python_command" "$script_root/src/analysis/figure_7/plot_sm_sweep.py" \
    "$generated/memory_contention_per_op.csv" \
    --metric kernel_time_max_ms \
    --out "$output/figures/figure_7.png"
fi

if want_step tables; then
  for required in \
    submitted_isolated_sweep_per_op_9ops.csv \
    memory_contention_per_op.csv \
    multiai_overhead_per_op.csv \
    final_validation.csv; do
    [[ -f "$generated/$required" ]] || \
      die "table inputs are absent; run the complete analysis first with ./run.sh"
  done
  status "Generating Table VII."
  "$python_command" "$script_root/src/analysis/response_time/table_vii.py" \
    --isolated-sweep "$generated/submitted_isolated_sweep_per_op_9ops.csv" \
    --memory-sweep "$generated/memory_contention_per_op.csv" \
    --overhead "$generated/multiai_overhead_per_op.csv" \
    --graph "$script_root/src/analysis/application.dot" \
    --validation "$generated/final_validation.csv" \
    --output "$output/tables/table_7"
fi

if want_step tables; then
  table_7_dir="$output/tables/table_7"
  [[ -f "$table_7_dir/memory_contention_lockstep_max_gpu_profiles.csv" ]] || \
    die "Table VII did not produce the inputs required by Table VI"
  [[ -f "$table_7_dir/lockstep_cpu_execution_profiles.csv" ]] || \
    die "Table VII did not produce the inputs required by Table VI"
  [[ -f "$table_7_dir/platform.json" ]] || \
    die "Table VII did not produce GPU platform metadata"
  status "Generating Table VI."
  "$python_command" "$script_root/src/analysis/response_time/table_vi.py" \
    --gpu-profile "$table_7_dir/memory_contention_lockstep_max_gpu_profiles.csv" \
    --cpu-profile "$table_7_dir/lockstep_cpu_execution_profiles.csv" \
    --platform "$table_7_dir/platform.json" \
    --graph "$script_root/src/analysis/application.dot" \
    --output "$output/tables/table_6"
fi

if want_step gc_benchmark; then
  compgen -G "$derived/figures/figure_[234].png" >/dev/null || \
    die "extraction did not produce the GC benchmark figures"
  status "Collecting the GC benchmark figures."
  cp "$derived/figures/"figure_[234].png "$output/figures/"
fi

if want_step figure_8; then
  figure_8_measurements=""
  if [[ "$fresh_capture_analysis" == "1" ]]; then
    if compgen -G "$output/figure_8/raw/baseline/*.csv" >/dev/null && \
       compgen -G "$output/figure_8/raw/green/*.csv" >/dev/null; then
      figure_8_measurements="$output/figure_8"
    elif [[ -n "$analysis_capture_root" ]] && \
         compgen -G "$analysis_capture_root/figure_8/raw/baseline/*.csv" >/dev/null && \
         compgen -G "$analysis_capture_root/figure_8/raw/green/*.csv" >/dev/null; then
      figure_8_measurements="$analysis_capture_root/figure_8"
    fi
  fi

  if [[ -n "$figure_8_measurements" ]]; then
    status "Generating Figure 8 from captured measurements."
    "$python_command" "$script_root/src/experiments/figure_8/run_figure_8.py" \
      plot --output "$figure_8_measurements"
    cp "$figure_8_measurements/"*.png "$output/figures/"
  else
    status "Figure 8 measurements are absent; skipping Figure 8 generation."
    rm -f -- \
      "$output/figures/figure_8a.png" \
      "$output/figures/figure_8b.png"
  fi
fi

if want_step all; then
  status "Validating generated figures against the artifact contract."
  mkdir -p "$output/paper-reference"
  rm -f -- \
    "$output/paper-reference/figure_8a.png" \
    "$output/paper-reference/figure_8b.png"
  cp \
    "$script_root/inputs/paper_figures/figure_2.png" \
    "$script_root/inputs/paper_figures/figure_3.png" \
    "$script_root/inputs/paper_figures/figure_4.png" \
    "$script_root/inputs/paper_figures/figure_7.png" \
    "$output/paper-reference/"
  if [[ -f "$derived/verification.json" ]]; then
    cp "$derived/verification.json" "$output/csv-comparison.json"
  fi
  figure_verify_options=(--allow-missing-measurements)
  [[ "$fresh_capture_analysis" == "0" ]] || \
    figure_verify_options+=(--allow-reference-differences)
  "$python_command" "$script_root/src/analysis/verify_figures.py" \
    --figures "$output/figures" \
    --receipt "$output/figure-comparison.json" \
    "${figure_verify_options[@]}"
fi

if [[ "$fresh_capture_analysis" == "1" ]]; then
  touch "$output/ANALYSIS_COMPLETE"
  [[ -z "$full_experiment_capture_root" ]] || \
    touch "$full_experiment_capture_root/ANALYSIS_COMPLETE"
fi

if [[ "$fresh_capture_analysis" == "0" && "$raw_root_explicit" == "0" && \
      "$suppress_local_overlay" == "0" ]]; then
  if [[ "$output_explicit" == "1" ]]; then
    local_capture_root="$analysis_result_root"
  else
    local_capture_root="$script_root/results/local/raw"
  fi

  local_capture_families=""
  if [[ -f "$local_capture_root/COMPLETE" && ! -e "$local_capture_root/FAILED" ]]; then
    for family in \
      gc_benchmark \
      isolated_sm_sweep \
      memory_contention_sm_sweep \
      random_offset_cpu; do
      if [[ -d "$local_capture_root/$family" ]]; then
        local_capture_families+="${local_capture_families:+ }$family"
      fi
    done
    if [[ -d "$local_capture_root/submitted_final_partition" && \
          -d "$local_capture_root/revised_final_partition" ]]; then
      local_capture_families+="${local_capture_families:+ }final_partition_validation"
    fi
    [[ ! -d "$local_capture_root/figure_8" ]] || \
      local_capture_families+="${local_capture_families:+ }figure_8"
  fi

  if [[ -n "$local_capture_families" ]]; then
    status "Completed local capture found: $local_capture_families."
    status "Generating a separate captured-data result set."
    local_analysis_work="$(mktemp -d "${TMPDIR:-/tmp}/rtss2026-local-analysis.XXXXXX")"
    cleanup_local_analysis() { rm -rf -- "$local_analysis_work"; }
    trap cleanup_local_analysis EXIT INT TERM
    hybrid_raw_root="$local_analysis_work/hybrid-raw"
    mkdir -p "$hybrid_raw_root"
    captured_hybrid_families=()
    local_gpu_pair=0
    if [[ -d "$local_capture_root/isolated_sm_sweep" && \
          -d "$local_capture_root/memory_contention_sm_sweep" ]]; then
      local_gpu_pair=1
    elif [[ -d "$local_capture_root/isolated_sm_sweep" || \
            -d "$local_capture_root/memory_contention_sm_sweep" ]]; then
      status "A local GPU sweep requires its paired isolated/contention sweep for analysis; using the saved pair."
    fi
    for family in \
      gc_benchmark \
      isolated_sm_sweep \
      memory_contention_sm_sweep \
      random_offset_cpu \
      submitted_final_partition \
      revised_final_partition; do
      family_source="$saved_raw_root/$family"
      if [[ "$family" == "gc_benchmark" && ! -d "$family_source" ]]; then
        # compact-data-v1 retains the workflow's former directory name.
        family_source="$saved_raw_root/controlled_gc"
      fi
      if [[ "$family" == "isolated_sm_sweep" || \
            "$family" == "memory_contention_sm_sweep" ]]; then
        if [[ "$local_gpu_pair" == "1" ]]; then
          family_source="$local_capture_root/$family"
          captured_hybrid_families+=("$family")
        fi
      elif [[ -d "$local_capture_root/$family" ]]; then
        family_source="$local_capture_root/$family"
        captured_hybrid_families+=("$family")
      fi
      [[ -d "$family_source" ]] || die "experiment data is absent: $family_source"
      ln -s "$family_source" "$hybrid_raw_root/$family"
    done
    if [[ "$local_gpu_pair" == "1" ]]; then
      [[ -f "$local_capture_root/capture-layout.json" ]] || \
        die "local GPU sweeps have no capture-layout.json; rerun those captures with the current artifact"
      cp "$local_capture_root/capture-layout.json" "$hybrid_raw_root/capture-layout.json"
    else
      "$python_command" "$script_root/src/experiments/gpu_layout.py" create \
        --name "NVIDIA RTX 6000 Ada" \
        --compute-capability 8.9 \
        --sm-count 142 \
        --output "$hybrid_raw_root/capture-layout.json"
    fi
    touch "$hybrid_raw_root/COMPLETE"
    captured_analysis_output="$analysis_result_root/local"
    RTSS_INTERNAL_CAPTURED_ANALYSIS=1 \
    RTSS_INTERNAL_MIXED_ANALYSIS=1 \
    RTSS_CAPTURED_FAMILIES="${captured_hybrid_families[*]}" \
    RTSS_LOCAL_CAPTURE_ROOT="$local_capture_root" \
      "$script_root/run.sh" \
        --raw-root "$hybrid_raw_root" \
        --output "$captured_analysis_output" \
        --python "$python_command"
    cleanup_local_analysis
    trap - EXIT INT TERM
  else
    status "No completed local capture found; saved-data outputs are complete."
  fi
fi
if [[ -n "$analysis_result_root" ]]; then
  status "Analysis completed. Results are in $analysis_result_root."
else
  status "Analysis completed. Results are in $output."
fi
