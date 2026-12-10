#!/usr/bin/env bash
# Sourced by the host capture runner after the experiment image is ready.

clock_state=""
clock_lock_attempted=0
gpu_clock_changed=0
memory_clock_changed=0

clock_lock_failure() {
  die "GPU clock locking cannot be completed: $1. Rerun with --skip-clock-lock for a functional capture; timings will not be paper-comparable."
}

restore_clocks() {
  local exit_status=$?
  [[ "$skip_clock_lock" == "1" || "$clock_lock_attempted" == "0" ]] && \
    return "$exit_status"
  status "Restoring GPU clock settings."
  if [[ "$gpu_clock_changed" == "1" ]]; then
    sudo -n nvidia-smi -rgc >/dev/null 2>&1 || \
      status "WARNING: failed to reset GPU clock locks; run sudo nvidia-smi -rgc."
  fi
  if [[ "$memory_clock_changed" == "1" ]]; then
    sudo -n nvidia-smi -rmc >/dev/null 2>&1 || \
      status "WARNING: failed to reset memory clock locks; run sudo nvidia-smi -rmc."
  fi
  if [[ -n "$clock_state" && -s "$clock_state/jetson" ]]; then
    if sudo -n jetson_clocks --restore "$clock_state/jetson" >/dev/null 2>&1; then
      rm -f -- "$clock_state/jetson"
      rmdir -- "$clock_state"
    else
      status "WARNING: failed to restore Jetson clock settings; run sudo jetson_clocks --restore $clock_state/jetson."
    fi
  elif [[ -n "$clock_state" && -d "$clock_state" ]]; then
    rmdir -- "$clock_state" 2>/dev/null || true
  fi
  return "$exit_status"
}

lock_gpu_clocks() {
  if [[ "$skip_clock_lock" == "1" ]]; then
    status "Skipping GPU clock locking; timings will not be paper-comparable."
    return
  fi

  status "Locking GPU clocks for comparable timing measurements."
  local max_gr max_mem clock_values lock_error
  if ! clock_values="$(nvidia-smi --query-gpu=clocks.max.gr,clocks.max.mem \
      --format=csv,noheader,nounits 2>&1)"; then
    clock_lock_failure "nvidia-smi could not report maximum clocks: $clock_values"
  fi
  IFS=, read -r max_gr max_mem <<< "${clock_values%%$'\n'*}"
  max_gr="${max_gr//[[:space:]]/}"
  max_mem="${max_mem//[[:space:]]/}"
  if [[ ! "$max_gr" =~ ^[0-9]+$ || ! "$max_mem" =~ ^[0-9]+$ ]]; then
    clock_lock_failure "the first GPU reported graphics clock '${max_gr:-<empty>}' and memory clock '${max_mem:-<empty>}' instead of numeric values"
  fi

  clock_lock_attempted=1
  gpu_clock_changed=1
  if ! lock_error="$(sudo -n nvidia-smi --lock-gpu-clocks="$max_gr,$max_gr" 2>&1)"; then
    clock_lock_failure "graphics clock lock failed: $lock_error"
  fi
  memory_clock_changed=1
  if ! lock_error="$(sudo -n nvidia-smi --lock-memory-clocks="$max_mem,$max_mem" 2>&1)"; then
    clock_lock_failure "memory clock lock failed: $lock_error"
  fi
  if command -v jetson_clocks >/dev/null 2>&1; then
    clock_state="$(mktemp -d "${TMPDIR:-/tmp}/rtss-clocks.XXXXXX")"
    if ! lock_error="$(sudo -n jetson_clocks --store "$clock_state/jetson" 2>&1)"; then
      clock_lock_failure "jetson_clocks could not save clock settings: $lock_error"
    fi
    if ! lock_error="$(sudo -n jetson_clocks 2>&1)"; then
      clock_lock_failure "jetson_clocks failed: $lock_error"
    fi
  fi
}
