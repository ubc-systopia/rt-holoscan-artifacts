# Internal container implementation sourced by the top-level run.sh.
set -Eeuo pipefail

usage() {
  echo "internal usage: run.sh --container-capture OUTPUT_DIR"
}

if [[ $# -ne 1 || "$1" == "-h" || "$1" == "--help" ]]; then
  usage
  [[ $# -eq 1 ]] && exit 0
  exit 2
fi

readonly root=/opt/rtss2026
readonly source_root="$root/source"
readonly build_root="$root/build"
readonly data_dir="$root/data/multiai_ultrasound"
readonly output="$1"
readonly nsys="$root/tools/nsys"
readonly engine_cache="${RTSS_ENGINE_CACHE:-}"
readonly interposer=/opt/nvidia/holoscan/lib/libcudamemcpy_interposer.so
readonly profile_compactor=/opt/rtss2026/compaction/compact_captured_profile.py
readonly gpu_layout_tool=/opt/rtss2026/gpu_layout.py
readonly gpu_probe=/opt/rtss2026/figure_8/cuda_host_contention
readonly timeout_s="${RTSS_PROFILE_TIMEOUT_S:-10800}"
readonly engine_warmup_timeout_s="${RTSS_ENGINE_WARMUP_TIMEOUT_S:-3600}"
readonly resume_capture="${RTSS_RESUME_CAPTURE:-0}"
default_cpuset="$(python3 - <<'PY'
import os

cpus = sorted(os.sched_getaffinity(0))
if not cpus:
    raise SystemExit("container has no available CPUs")
selected = cpus[4:12] if len(cpus) >= 12 else cpus[:8]
print(",".join(str(cpu) for cpu in selected))
PY
)"
readonly cpuset="${RTSS_CPUSET:-$default_cpuset}"
readonly keep_full_profiles="${RTSS_KEEP_FULL_PROFILES:-0}"

[[ "$output" = /* ]] || { echo "OUTPUT_DIR must be absolute" >&2; exit 2; }
[[ -d "$output" && -w "$output" ]] || { echo "OUTPUT_DIR must be writable" >&2; exit 1; }
taskset -c "$cpuset" true >/dev/null 2>&1 || {
  echo "selected CPU affinity is unavailable: $cpuset" >&2
  exit 1
}
[[ -x "$nsys" && -d "$data_dir" && -x "$gpu_layout_tool" && -x "$gpu_probe" ]] || {
  echo "image payload is incomplete" >&2
  exit 1
}
[[ "$keep_full_profiles" == "0" || "$keep_full_profiles" == "1" ]] || {
  echo "RTSS_KEEP_FULL_PROFILES must be 0 or 1" >&2
  exit 2
}
[[ "$resume_capture" == "0" || "$resume_capture" == "1" ]] || {
  echo "RTSS_RESUME_CAPTURE must be 0 or 1" >&2
  exit 2
}
[[ "$keep_full_profiles" == "1" || -x "$profile_compactor" ]] || {
  echo "image compaction payload is incomplete" >&2
  exit 1
}
if [[ -n "$engine_cache" ]]; then
  [[ "$engine_cache" = /* && -d "$engine_cache" && -w "$engine_cache" ]] || {
    echo "RTSS_ENGINE_CACHE must name a writable absolute directory" >&2
    exit 1
  }
fi
if [[ "$resume_capture" == "1" ]]; then
  [[ -f "$output/capture-layout.json" ]] || {
    echo "resume output has no capture-layout.json: $output" >&2
    exit 1
  }
  # A previous process may have been terminated after writing one of these
  # markers.  Resume reconstructs the marker from the actual capture state.
  rm -f "$output/COMPLETE" "$output/FAILED"
elif find "$output" -mindepth 1 -maxdepth 1 -print -quit | grep -q .; then
  echo "refusing nonempty output directory: $output" >&2
  exit 1
fi

export HOME="${TMPDIR:-/tmp}/rtss2026-home-$(id -u)"
export XDG_CACHE_HOME="$HOME/.cache"
mkdir -p "$HOME" "$XDG_CACHE_HOME"

readonly log_file="$output/run.log"
touch "$output/IN_PROGRESS" "$log_file"

log() {
  printf '[%s] %s\n' "$(date -u +%FT%TZ)" "$*" | tee -a "$log_file"
}

cache_completed_engines() {
  [[ -n "$engine_cache" && -s "$log_file" ]] || return 0
  local generated source name destination temporary
  while IFS= read -r generated; do
    source="${generated%$'\r'}"
    [[ "$source" == "$data_dir/"* && -f "$source" && -s "$source" && ! -L "$source" ]] || \
      continue
    name="${source##*/}"
    destination="$engine_cache/$name"
    [[ -e "$destination" ]] && continue
    temporary="$engine_cache/.${name}.tmp.${BASHPID:-$$}"
    cp -- "$source" "$temporary"
    chmod 0644 "$temporary"
    mv -- "$temporary" "$destination"
    log "Retained completed TensorRT engine for reuse: $name"
  done < <(sed -n 's/^.*Engine file generated, saved as: //p' "$log_file" | sort -u)
}

restore_cached_engines() {
  [[ -n "$engine_cache" ]] || return 0
  local cached name restored=0
  shopt -s nullglob
  for cached in "$engine_cache"/*.engine "$engine_cache"/*.engine.* \
                "$engine_cache"/*.plan "$engine_cache"/*.plan.*; do
    [[ -f "$cached" && -s "$cached" && ! -L "$cached" ]] || continue
    name="${cached##*/}"
    [[ -e "$data_dir/$name" || -L "$data_dir/$name" ]] || {
      ln -s -- "$cached" "$data_dir/$name"
      restored=$((restored + 1))
    }
  done
  shopt -u nullglob
  if (( restored > 0 )); then
    log "Made $restored cached TensorRT engine(s) available to this container."
  else
    log "No cached TensorRT engines were available; the warm-up will build those required for this GPU."
  fi
}

capture_complete=0

finish() {
  local status=$?
  trap - EXIT
  cache_completed_engines || true
  rm -f "$output/IN_PROGRESS" "$output/FAILED"
  if (( capture_complete == 0 && status == 0 )); then
    status=1
  fi
  if (( status == 0 && capture_complete == 1 )); then
    touch "$output/COMPLETE"
  else
    {
      printf 'exit_status=%s\n' "$status"
      (( capture_complete == 1 )) || printf 'capture_complete=0\n'
    } >"$output/FAILED"
  fi
  exit "$status"
}
trap finish EXIT

active_pid=""
active_description="current capture step"
interrupt_capture() {
  local status=$1
  local pid="$active_pid"
  trap - EXIT INT TERM
  rm -f "$output/IN_PROGRESS" "$output/COMPLETE"
  printf 'exit_status=%s\n' "$status" >"$output/FAILED"
  if [[ -n "$pid" ]]; then
    kill -TERM "$pid" 2>/dev/null || true
  fi
  cache_completed_engines || true
  exit "$status"
}
trap 'interrupt_capture 130' INT
trap 'interrupt_capture 143' TERM
trap 'interrupt_capture 129' HUP

wait_active() {
  local status=0 heartbeat_pid
  (
    local elapsed=0 second
    while true; do
      for second in $(seq 1 60); do
        sleep 1
        kill -0 "$active_pid" 2>/dev/null || exit 0
      done
      elapsed=$((elapsed + 60))
      cache_completed_engines || true
      log "Still working on $active_description ($((elapsed / 60)) minute(s) elapsed)."
    done
  ) &
  heartbeat_pid=$!
  wait "$active_pid" || status=$?
  kill "$heartbeat_pid" 2>/dev/null || true
  wait "$heartbeat_pid" 2>/dev/null || true
  active_pid=""
  return "$status"
}

compact_profile() {
  local family=$1 target=$2
  [[ "$keep_full_profiles" == "0" ]] || return 0
  local directory receipt
  directory="$(dirname "$target")"
  receipt="$directory/profile_receipts/$(basename "$target").json"
  mkdir -p "$(dirname "$receipt")"
  active_description="compacting the $family profile"
  log "Compacting the completed $family profile and removing its large Nsight report."
  python3 "$profile_compactor" \
    "$family" "$target.sqlite" "$target.nsys-rep" "$receipt" \
    >>"$log_file" 2>&1 &
  active_pid=$!
  wait_active
  [[ -s "$target.sqlite" && ! -e "$target.nsys-rep" && -s "$receipt" ]]
}

profile_is_complete() {
  local family=$1 stem=$2
  local target="$output/$family/profile_$stem"
  [[ -s "$target.sqlite" ]] || return 1
  if [[ "$keep_full_profiles" == "1" ]]; then
    [[ -s "$target.nsys-rep" ]]
  else
    [[ -s "$output/$family/profile_receipts/$(basename "$target").json" ]]
  fi
}

prepare_profile() {
  local family=$1 stem=$2
  local target="$output/$family/profile_$stem"
  if [[ "$resume_capture" == "1" ]] && profile_is_complete "$family" "$stem"; then
    log "Skipping completed $family profile: $stem."
    return 1
  fi
  if [[ "$resume_capture" == "1" ]]; then
    # Nsight refuses to overwrite a report left by an interrupted capture.
    # An artifact without its receipt is not a valid completed profile.
    rm -f "$target.sqlite" "$target.nsys-rep" \
      "$output/$family/profile_receipts/profile_$stem.json"
  fi
  return 0
}

unset GC_SWEEP_GROUPS GC_DEVICE_SMS GC_HAMMER_ARRAY_MIB GC_HAMMER_STATS_PATH
unset GC_NSYS_CAPTURE_RANGE GC_NSYS_CAPTURE_END_MARKER_PATH
unset HOLOSCAN_SCHEDULER HOLOSCAN_SEED HOLOSCAN_RANDOM_OFFSET_ENABLE
unset HOLOSCAN_RANDOM_OFFSET_SEED HOLOSCAN_RANDOM_OFFSET_MIN_US
unset HOLOSCAN_RANDOM_OFFSET_MAX_US HOLOSCAN_CONTENTION_BARRIER
unset HOLOSCAN_SYNC_SOFTEN_MS HOLOSCAN_SYNC_DEVICE_AT_OP_END
unset HOLOSCAN_SYNC_APP_CONTEXT_AT_OP_END HOLOSCAN_SYNC_HOLOVIZ_STREAM_AT_OP_END

write_config() {
  local source=$1 destination=$2 frames=$3 allocator=$4
  sed \
    -e "s/__REPLACE_FRAMES__/$frames/g" \
    -e "s#__REPLACE_PINNED_ALLOCATOR_FACTORY__#$allocator#g" \
    -e "s/^  count: [0-9][0-9]*$/  count: $frames/" \
    -e "s#^  - .*libgxf_pinned_host_allocator[^ ]*[.]so\$#  - $allocator#" \
    -e 's/^  headless: false$/  headless: true/' \
    "$source" >"$destination"
  ! grep -q '__REPLACE_' "$destination"
}

needs_inference_engines() {
  local experiment
  for experiment in $requested_capture_experiments; do
    case "$experiment" in
      isolated_sm_sweep|memory_contention_sm_sweep|random_offset_cpu|final_partition_validation)
        return 0
        ;;
    esac
  done
  return 1
}

warmup_inference_engines() {
  needs_inference_engines || return 0
  local executable="$build_root/random_offset_cpu/cpp/multiai_ultrasound"
  local allocator="$build_root/random_offset_cpu/gxf_extensions/pinned_host_allocator/libgxf_pinned_host_allocator.so"
  local warmup_dir="$HOME/engine-warmup"
  local config="$warmup_dir/warmup.yaml"
  mkdir -p "$warmup_dir"
  write_config \
    "$source_root/cpu_and_validation/random_offset_cpu/configs/random_offset_event_nGC.yaml" \
    "$config" 1 "$allocator"
  restore_cached_engines
  active_description="the unprofiled TensorRT engine warm-up"
  log "Checking TensorRT engines with an unprofiled one-frame application launch."
  log "Missing engines are built sequentially; on a new GPU this step can take a while."
  timeout --signal=TERM --kill-after=30s "${engine_warmup_timeout_s}s" \
    env HOLOSCAN_SCHEDULER=greedy HOLOSCAN_SEED=0 \
    taskset -c "$cpuset" \
    "$executable" "$config" --data "$data_dir" \
    >>"$log_file" 2>&1 &
  active_pid=$!
  wait_active
  cache_completed_engines
  grep -q 'plax_inference: TensorRT/HoloInfer startup complete' "$log_file"
  grep -q 'aortic_inference: TensorRT/HoloInfer startup complete' "$log_file"
  grep -q 'bmode_inference: TensorRT/HoloInfer startup complete' "$log_file"
  log "TensorRT engine warm-up completed; profiling will reuse the verified engines."
}

render_layout_config() {
  local source=$1 destination=$2 allocation=$3
  python3 "$gpu_layout_tool" render \
    --layout "$capture_layout" \
    --allocation "$allocation" \
    --input "$source" \
    --output "$destination"
}

profile() {
  local family=$1 stem=$2 trace=$3 executable=$4 config=$5
  shift 5
  local directory="$output/$family"
  local target="$directory/profile_$stem"
  mkdir -p "$directory"
  prepare_profile "$family" "$stem" || return 0
  active_description="$family profile $stem"
  log "Capturing $family profile: $stem. This profile may take several minutes."
  timeout --signal=TERM --kill-after=30s "${timeout_s}s" \
    env "$@" \
    "$nsys" profile \
      --trace="$trace" \
      --cuda-event-trace=false \
      --sample=none \
      --export=sqlite \
      --cuda-memory-usage=false \
      --force-overwrite=false \
      -o "$target" \
      "$executable" "$config" --data "$data_dir" \
      >>"$log_file" 2>&1 &
  active_pid=$!
  wait_active
  [[ -s "$target.sqlite" && -s "$target.nsys-rep" ]]
  compact_profile "$family" "$target"
}

profile_pinned() {
  local family=$1 stem=$2 executable=$3 config=$4
  shift 4
  local directory="$output/$family"
  local target="$directory/profile_$stem"
  mkdir -p "$directory"
  prepare_profile "$family" "$stem" || return 0
  active_description="$family profile $stem"
  log "Capturing $family profile: $stem. This profile may take several minutes."
  timeout --signal=TERM --kill-after=30s "${timeout_s}s" \
    env "$@" \
    taskset -c "$cpuset" \
    "$nsys" profile \
      --trace=cuda,nvtx \
      --cuda-event-trace=false \
      --sample=none \
      --export=sqlite \
      --cuda-memory-usage=false \
      --force-overwrite=false \
      -o "$target" \
      "$executable" "$config" --data "$data_dir" \
      >>"$log_file" 2>&1 &
  active_pid=$!
  wait_active
  [[ -s "$target.sqlite" && -s "$target.nsys-rep" ]]
  compact_profile "$family" "$target"
}

capture_gc_benchmark() {
  local family=gc_benchmark
  local executable="$build_root/gc_benchmark/cpp/microbench_app"
  local config config_path seed stem target
  mkdir -p "$output/$family/configs_resolved"
  for config in b1_event_nGC b1_event_pGC_equal b1_event_pGC_proportional; do
    config_path="$source_root/gc_benchmark/configs/$config.yaml"
    if [[ "$config" == "b1_event_pGC_equal" ]]; then
      config_path="$output/$family/configs_resolved/$config.yaml"
      render_layout_config \
        "$source_root/gc_benchmark/configs/$config.yaml" "$config_path" \
        allocations.gc_benchmark.equal
    elif [[ "$config" == "b1_event_pGC_proportional" ]]; then
      config_path="$output/$family/configs_resolved/$config.yaml"
      render_layout_config \
        "$source_root/gc_benchmark/configs/$config.yaml" "$config_path" \
        allocations.gc_benchmark.proportional
    fi
    for seed in 0 1 2; do
      stem="${config}_seed${seed}"
      target="$output/$family/profile_$stem"
      if [[ "$resume_capture" == "1" ]]; then
        prepare_profile "$family" "$stem" || continue
      fi
      active_description="$family profile $stem"
      log "Capturing $family profile: $stem. This profile may take several minutes."
      timeout --signal=TERM --kill-after=30s "${timeout_s}s" \
        env HOLOSCAN_SCHEDULER=event_based HOLOSCAN_SEED="$seed" \
        "$nsys" profile \
          --trace=cuda,nvtx,cudnn,cublas --cuda-event-trace=false --sample=none \
          --export=sqlite \
          --cuda-memory-usage=false --force-overwrite=false -o "$target" \
          "$executable" "$config_path" \
          >>"$log_file" 2>&1 &
      active_pid=$!
      wait_active
      [[ -s "$target.sqlite" && -s "$target.nsys-rep" ]]
      compact_profile "$family" "$target"
    done
  done
}

frames_for_sms() {
  local sms=$1
  if (( sms <= 8 )); then echo 500
  elif (( sms <= 32 )); then echo 1500
  elif (( sms <= 72 )); then echo 3000
  else echo 5000
  fi
}

capture_isolated_sweep() {
  local family=isolated_sm_sweep
  local executable="$build_root/isolated_sm_sweep/cpp/multiai_ultrasound"
  local allocator="$build_root/isolated_sm_sweep/gxf_extensions/pinned_host_allocator/libgxf_pinned_host_allocator.so"
  local template="$source_root/gpu/isolated_sm_sweep/configs/sweep_template_isolated.yaml"
  local sms seed frames config
  mkdir -p "$output/$family/configs_resolved"
  for sms in $isolated_primary_sms; do
    frames=$(frames_for_sms "$sms")
    config="$output/$family/configs_resolved/sweep_sm${sms}_seed1.yaml"
    write_config "$template" "$config" "$frames" "$allocator"
    profile_pinned "$family" "sweep_sm${sms}_seed1" "$executable" "$config" \
      LD_PRELOAD="$interposer" GC_SWEEP_GROUPS="$((sms / gpu_group_size))" \
      HOLOSCAN_SYNC_DEVICE_AT_OP_END=1
  done
  for sms in $isolated_repeated_sms; do
    frames=$(frames_for_sms "$sms")
    for seed in 2 3 4; do
      config="$output/$family/configs_resolved/sweep_sm${sms}_seed${seed}.yaml"
      write_config "$template" "$config" "$frames" "$allocator"
      profile_pinned "$family" "sweep_sm${sms}_seed${seed}" "$executable" "$config" \
        LD_PRELOAD="$interposer" GC_SWEEP_GROUPS="$((sms / gpu_group_size))" \
        HOLOSCAN_SYNC_DEVICE_AT_OP_END=1
    done
  done
}

capture_memory_sweep() {
  local family=memory_contention_sm_sweep
  local executable="$build_root/memory_contention_sm_sweep/cpp/multiai_ultrasound"
  local allocator="$build_root/memory_contention_sm_sweep/gxf_extensions/pinned_host_allocator/libgc_review_memory_pinned_host_allocator.so"
  local template="$source_root/gpu/memory_contention_sm_sweep/configs/sweep_template_isolated.yaml"
  local matrix_tool="$source_root/gpu/memory_contention_sm_sweep/matrix.py"
  local directory="$output/$family"
  local matrix="$directory/run_matrix.csv"
  local sms frames stem config target stats marker rc report_digest
  local -a matrix_validation_options
  mkdir -p "$directory/configs_resolved" "$directory/hammer_stats" \
    "$directory/profile_checks" "$directory/teardown_markers"
  printf '%s\n' \
    '{"accepted":true,"selected_array_mib":256}' \
    >"$directory/calibration_selection.json"
  if [[ -f "$matrix" ]]; then
    [[ "$resume_capture" == "1" ]] || \
      die "memory-contention matrix already exists: $matrix"
    log "Resuming the memory-contention matrix at $matrix."
  else
    python3 "$matrix_tool" init --path "$matrix" --mode full \
      --total-sms "$gpu_total_sms" --group-size "$gpu_group_size"
  fi
  printf '%s\n' '{"mode":"full","status":"running"}' >"$directory/run.json"
  for sms in $memory_target_sms; do
    frames=$(frames_for_sms "$sms")
    stem="memory_sweep_sm${sms}_seed1"
    config="$directory/configs_resolved/$stem.yaml"
    target="$directory/profile_$stem"
    stats="$directory/hammer_stats/$stem.json"
    marker="$directory/teardown_markers/$stem.capture_end"
    write_config "$template" "$config" "$frames" "$allocator"
    row_status="$(python3 "$matrix_tool" status --path "$matrix" --label "$stem")"
    if [[ "$row_status" == "complete" ]]; then
      profile_is_complete "$family" "$stem" || \
        die "matrix marks $stem complete but its profile artifacts are incomplete"
      log "Skipping completed $family profile: $stem."
      continue
    fi
    if [[ "$row_status" == "running" || "$row_status" == "failed" ]]; then
      [[ "$resume_capture" == "1" ]] || \
        die "matrix row $stem is already $row_status"
      python3 "$matrix_tool" reset-for-resume --path "$matrix" --label "$stem"
    fi
    if [[ "$resume_capture" == "1" ]] && profile_is_complete "$family" "$stem"; then
      [[ -s "$stats" ]] || die "completed $stem profile is missing hammer statistics"
      python3 "$matrix_tool" update --path "$matrix" --label "$stem" --status running
      python3 "$matrix_tool" outputs --path "$matrix" --label "$stem" \
        --sqlite "profile_$stem.sqlite" --nsys-rep "profile_$stem.nsys-rep" \
        --hammer-stats "hammer_stats/$stem.json"
      python3 "$matrix_tool" update --path "$matrix" --label "$stem" \
        --status complete --measured-json "$stats"
      log "Recorded previously completed $family profile: $stem."
      continue
    fi
    prepare_profile "$family" "$stem"
    python3 "$matrix_tool" update --path "$matrix" --label "$stem" --status running
    active_description="$family profile $stem"
    log "Capturing $family profile: $stem. This profile may take several minutes."
    set +e
    timeout --signal=TERM --kill-after=30s "${timeout_s}s" \
      env \
        LD_PRELOAD="$interposer" \
        GC_SWEEP_GROUPS="$((sms / gpu_group_size))" \
        GC_DEVICE_SMS="$gpu_total_sms" \
        GC_HAMMER_ARRAY_MIB=256 \
        GC_HAMMER_WARMUP_BATCHES=16 \
        GC_HAMMER_LAUNCHES_PER_BATCH=8 \
        GC_HAMMER_STATS_PATH="$stats" \
        GC_NSYS_CAPTURE_RANGE=1 \
        GC_NSYS_CAPTURE_END_MARKER_PATH="$marker" \
        GC_NPP_DEVICE_ID=0 \
        GC_NPP_MULTIPROCESSOR_COUNT="$gpu_total_sms" \
        GC_NPP_MAX_THREADS_PER_MULTIPROCESSOR="$gpu_max_threads_per_sm" \
        GC_NPP_MAX_THREADS_PER_BLOCK="$gpu_max_threads_per_block" \
        GC_NPP_SHARED_MEM_PER_BLOCK="$gpu_shared_mem_per_block" \
        GC_NPP_COMPUTE_CAPABILITY_MAJOR="$gpu_cc_major" \
        GC_NPP_COMPUTE_CAPABILITY_MINOR="$gpu_cc_minor" \
        HOLOSCAN_SCHEDULER=greedy \
        HOLOSCAN_SYNC_APP_CONTEXT_AT_OP_END=1 \
        HOLOSCAN_SYNC_HOLOVIZ_STREAM_AT_OP_END=1 \
      taskset -c "$cpuset" \
      "$nsys" profile \
        --trace=cuda,nvtx --sample=none --cuda-event-trace=false \
        --capture-range=cudaProfilerApi --capture-range-end=stop-shutdown --kill=sigterm \
        --export=sqlite --cuda-memory-usage=false --force-overwrite=false \
        -o "$target" "$executable" "$config" --data "$data_dir" \
        >>"$log_file" 2>&1 &
    active_pid=$!
    wait_active
    rc=$?
    set -e
    if (( rc != 0 && rc != 1 )); then
      return "$rc"
    fi
    [[ -s "$target.sqlite" && -s "$target.nsys-rep" && -s "$stats" ]]
    report_digest="$(sha256sum "$target.nsys-rep")"
    report_digest="${report_digest%% *}"
    compact_profile "$family" "$target"
    (
      cd "$directory"
      printf '%s  %s\n' "$report_digest" "profile_$stem.nsys-rep"
      sha256sum "profile_$stem.sqlite" "hammer_stats/$stem.json"
    ) >"$directory/profile_checks/$stem.sha256"
    python3 "$matrix_tool" outputs --path "$matrix" --label "$stem" \
      --sqlite "profile_$stem.sqlite" --nsys-rep "profile_$stem.nsys-rep" \
      --hammer-stats "hammer_stats/$stem.json"
    python3 "$matrix_tool" update --path "$matrix" --label "$stem" \
      --status complete --measured-json "$stats"
  done
  matrix_validation_options=()
  [[ "$keep_full_profiles" == "1" ]] || matrix_validation_options+=(--sqlite-only)
  python3 "$matrix_tool" validate --path "$matrix" --mode full \
    "${matrix_validation_options[@]}"
  printf '%s\n' '{"mode":"full","status":"complete"}' >"$directory/run.json"
}

capture_random_offset() {
  local family=random_offset_cpu
  local executable="$build_root/random_offset_cpu/cpp/multiai_ultrasound"
  local allocator="$build_root/random_offset_cpu/gxf_extensions/pinned_host_allocator/libgxf_pinned_host_allocator.so"
  local directory="$output/$family"
  local random_label=random_offset_event_nGC_seed0
  local reference_label=reference_greedy_nGC_seed0
  local random_config="$directory/configs_resolved/$random_label.yaml"
  local reference_config="$directory/configs_resolved/$reference_label.yaml"
  mkdir -p "$output/$family/configs_resolved"
  write_config "$source_root/cpu_and_validation/random_offset_cpu/configs/random_offset_event_nGC.yaml" \
    "$random_config" 15000 "$allocator"
  write_config "$source_root/cpu_and_validation/random_offset_cpu/configs/random_offset_event_nGC.yaml" \
    "$reference_config" 13000 "$allocator"
  cat >"$directory/configs_resolved/$random_label.env" <<EOF
profile_label=$random_label
frames=15000
seed=0
scheduler=event_based
soften_ms=0
offset_min_us=0
offset_max_us=5200
random_offset_enabled=1
EOF
  cat >"$directory/configs_resolved/$reference_label.env" <<EOF
profile_label=$reference_label
frames=13000
seed=0
scheduler=greedy
soften_ms=0
offset_min_us=0
offset_max_us=5200
random_offset_enabled=0
EOF
  profile "$family" "$random_label" cuda,nvtx,cudnn,cublas \
    "$executable" "$random_config" LD_PRELOAD="$interposer" \
    HOLOSCAN_SCHEDULER=event_based HOLOSCAN_SEED=0 \
    HOLOSCAN_RANDOM_OFFSET_SEED=0 HOLOSCAN_RANDOM_OFFSET_MIN_US=0 \
    HOLOSCAN_RANDOM_OFFSET_MAX_US=5200 HOLOSCAN_RANDOM_OFFSET_ENABLE=1 \
    HOLOSCAN_SYNC_SOFTEN_MS=0
  profile "$family" "$reference_label" cuda,nvtx,cudnn,cublas \
    "$executable" "$reference_config" LD_PRELOAD="$interposer" \
    HOLOSCAN_SCHEDULER=greedy HOLOSCAN_SEED=0 \
    HOLOSCAN_SYNC_SOFTEN_MS=0
}

capture_final_partition_validation() {
  # Preserve the two legacy raw-directory names until the published compact
  # dataset is resealed, while exposing one purpose-based capture workflow.
  local no_gc_family=submitted_final_partition
  local gc_family=revised_final_partition
  local executable="$build_root/final_partition_validation/cpp/multiai_ultrasound"
  local allocator="$build_root/final_partition_validation/gxf_extensions/pinned_host_allocator/libgxf_pinned_host_allocator.so"
  local seed config layout_config
  mkdir -p "$output/$no_gc_family/configs_resolved" "$output/$gc_family/configs_resolved"

  for seed in 1 2 3; do
    config="$output/$no_gc_family/configs_resolved/paper_event_nGC_seed${seed}_frames5000.yaml"
    write_config \
      "$source_root/cpu_and_validation/final_partition_validation/configs/paper_event_nGC.yaml" \
      "$config" 5000 "$allocator"
    profile "$no_gc_family" "paper_event_nGC_seed${seed}" cuda,nvtx,cudnn,cublas \
      "$executable" "$config" LD_PRELOAD="$interposer" \
      HOLOSCAN_SCHEDULER=event_based HOLOSCAN_SEED="$seed"
  done

  layout_config="$output/$gc_family/configs_resolved/paper_event_pGC_memory_contention_layout.yaml"
  render_layout_config \
    "$source_root/cpu_and_validation/final_partition_validation/configs/paper_event_pGC_memory_contention.yaml" \
    "$layout_config" allocations.final_partition_validation.rta_selected
  for seed in 1 2 3; do
    config="$output/$gc_family/configs_resolved/paper_event_pGC_memory_contention_seed${seed}_frames5000.yaml"
    write_config "$layout_config" \
      "$config" 5000 "$allocator"
    profile "$gc_family" "paper_event_pGC_memory_contention_seed${seed}" cuda,nvtx,cudnn,cublas \
      "$executable" "$config" LD_PRELOAD="$interposer" \
      HOLOSCAN_SCHEDULER=event_based HOLOSCAN_SEED="$seed"
  done
}

capture_figure_8() {
  local directory="$output/figure_8"
  local samples="${RTSS_FIGURE_8_SAMPLES:-20}"
  active_description="the Figure 8 measurements"
  log "Running Figure 8 with ${samples} sample(s) per configuration. Even a smoke run can take several minutes."
  python3 "$root/figure_8/run_figure_8.py" run \
    --output "$directory" --samples "$samples" >>"$log_file" 2>&1 &
  active_pid=$!
  wait_active
  [[ -s "$directory/figure_8a.png" ]]
  [[ -s "$directory/figure_8b.png" ]]
}

run_capture_experiment() {
  case "$1" in
    gc_benchmark) capture_gc_benchmark ;;
    isolated_sm_sweep) capture_isolated_sweep ;;
    memory_contention_sm_sweep) capture_memory_sweep ;;
    random_offset_cpu) capture_random_offset ;;
    final_partition_validation) capture_final_partition_validation ;;
    figure_8) capture_figure_8 ;;
    *) echo "unknown capture experiment: $1" >&2; exit 2 ;;
  esac
}

readonly all_capture_experiments="gc_benchmark isolated_sm_sweep memory_contention_sm_sweep random_offset_cpu final_partition_validation figure_8"
requested_capture_experiments="${RTSS_CAPTURE_EXPERIMENTS:-all}"
if [[ "$requested_capture_experiments" == "all" ]]; then
  requested_capture_experiments="$all_capture_experiments"
else
  requested_capture_experiments="${requested_capture_experiments//,/ }"
fi

log "starting RTSS 2026 capture: $requested_capture_experiments"
log "CPU affinity for pinned experiments: $cpuset"
capture_layout="$output/capture-layout.json"
IFS=$'\t' read -r gpu_name gpu_compute_capability gpu_total_sms \
  gpu_max_threads_per_sm gpu_max_threads_per_block gpu_shared_mem_per_block \
  < <("$gpu_probe" --device-info)
[[ -n "$gpu_name" && "$gpu_compute_capability" =~ ^[0-9]+[.][0-9]+$ && \
   "$gpu_total_sms" =~ ^[1-9][0-9]*$ ]] || {
  echo "could not query CUDA device properties" >&2
  exit 1
}
gpu_cc_major="${gpu_compute_capability%%.*}"
gpu_cc_minor="${gpu_compute_capability#*.}"
if [[ "$resume_capture" == "1" ]]; then
  existing_compute_capability="$(python3 "$gpu_layout_tool" get \
    --layout "$capture_layout" --path gpu.compute_capability)"
  existing_sm_count="$(python3 "$gpu_layout_tool" get \
    --layout "$capture_layout" --path gpu.sm_count)"
  [[ "$existing_compute_capability" == "$gpu_compute_capability" && \
     "$existing_sm_count" == "$gpu_total_sms" ]] || {
    echo "resume GPU does not match the existing capture layout" >&2
    echo "existing: compute=$existing_compute_capability sm_count=$existing_sm_count" >&2
    echo "current:  compute=$gpu_compute_capability sm_count=$gpu_total_sms" >&2
    exit 1
  }
  log "Reusing the existing capture layout for $gpu_name ($gpu_total_sms SMs)."
else
  python3 "$gpu_layout_tool" create \
    --name "$gpu_name" \
    --compute-capability "$gpu_compute_capability" \
    --sm-count "$gpu_total_sms" \
    --output "$capture_layout"
fi
gpu_group_size="$(python3 "$gpu_layout_tool" get \
  --layout "$capture_layout" --path green_context.group_size)"
isolated_primary_sms="$(python3 "$gpu_layout_tool" get \
  --layout "$capture_layout" --path sweeps.isolated_sm_sweep.primary_sms)"
isolated_repeated_sms="$(python3 "$gpu_layout_tool" get \
  --layout "$capture_layout" --path sweeps.isolated_sm_sweep.repeated_sms)"
memory_target_sms="$(python3 "$gpu_layout_tool" get \
  --layout "$capture_layout" --path sweeps.memory_contention_sm_sweep.target_sms)"
capture_mode="$(python3 "$gpu_layout_tool" get \
  --layout "$capture_layout" --path mode)"
log "GPU: $gpu_name (compute $gpu_compute_capability, $gpu_total_sms SMs; $capture_mode)"
if [[ "$keep_full_profiles" == "1" ]]; then
  printf '%s\n' \
    '{"schema":1,"mode":"full","nsys_reports_retained":true}' \
    >"$output/profile-storage.json"
else
  printf '%s\n' \
    '{"schema":1,"mode":"compact","nsys_reports_retained":false}' \
    >"$output/profile-storage.json"
fi
nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader >"$output/gpu.csv"
"$nsys" --version >"$output/nsys-version.txt" 2>&1
warmup_inference_engines
for capture_experiment in $requested_capture_experiments; do
  run_capture_experiment "$capture_experiment"
done
log "capture complete"
capture_complete=1
