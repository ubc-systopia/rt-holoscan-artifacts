/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include <getopt.h>
#include <fcntl.h>
#include <unistd.h>

#include <atomic>
#include <cstring>
#include <cstdlib>
#include <iostream>
#include <mutex>
#include <thread>

#include <holoscan/holoscan.hpp>
#include <holoscan/operators/format_converter/format_converter.hpp>
#include <holoscan/operators/holoviz/holoviz.hpp>
#include <holoscan/operators/inference/inference.hpp>
#include <holoscan/operators/inference_processor/inference_processor.hpp>
#include <holoscan/operators/video_stream_recorder/video_stream_recorder.hpp>
#include <holoscan/operators/video_stream_replayer/video_stream_replayer.hpp>

#include <holoscan/version_config.hpp>

#ifdef AJA_SOURCE
#include <aja_source.hpp>
#endif

#include <visualizer_icardio.hpp>

#include <holoscan/core/schedulers/gxf/event_based_scheduler.hpp>
#include <holoscan/core/schedulers/gxf/multithread_scheduler.hpp>
#include <holoscan/core/conditions/gxf/asynchronous.hpp>
#include <cuda_runtime.h>
#include <cuda_profiler_api.h>
#include <holoscan/core/resources/gxf/cuda_green_context.hpp>
#include <holoscan/core/resources/gxf/cuda_green_context_pool.hpp>
#include <holoscan/core/resources/gxf/cuda_stream_pool.hpp>

#include "pinned_host_allocator/holoscan_pinned_host_allocator.hpp"
#include "memory_hammer.hpp"

#define HOLOSCAN_VERSION \
  (HOLOSCAN_VERSION_MAJOR * 10000 + HOLOSCAN_VERSION_MINOR * 100 + HOLOSCAN_VERSION_PATCH)

static std::atomic<bool> g_first_holoviz_compute_complete{false};
static std::shared_ptr<holoscan::AsynchronousCondition> g_source_initialization_gate;
static std::atomic<bool> g_nsys_capture_active{false};

namespace {

bool write_marker_file(const std::string& path, const char* contents, bool exclusive) {
  const int flags = O_WRONLY | O_CREAT | O_CLOEXEC | (exclusive ? O_EXCL : O_TRUNC);
  const int fd = ::open(path.c_str(), flags, 0644);
  if (fd < 0) return false;
  const size_t size = std::strlen(contents);
  size_t written = 0;
  while (written < size) {
    const ssize_t count = ::write(fd, contents + written, size - written);
    if (count <= 0) {
      ::close(fd);
      return false;
    }
    written += static_cast<size_t>(count);
  }
  const bool ok = (::fsync(fd) == 0 && ::close(fd) == 0);
  return ok;
}

bool nsys_capture_requested() {
  const char* raw = std::getenv("GC_NSYS_CAPTURE_RANGE");
  return raw && std::strcmp(raw, "1") == 0;
}

void start_nsys_capture_if_requested() {
  if (!nsys_capture_requested()) return;
  const cudaError_t result = cudaProfilerStart();
  if (result != cudaSuccess) {
    throw std::runtime_error(std::string("cudaProfilerStart failed: ") +
                             cudaGetErrorString(result));
  }
  g_nsys_capture_active.store(true, std::memory_order_release);
}

void stop_nsys_capture_if_requested() {
  if (!g_nsys_capture_active.exchange(false, std::memory_order_acq_rel)) return;
  const char* marker_raw = std::getenv("GC_NSYS_CAPTURE_END_MARKER_PATH");
  if (!marker_raw || !*marker_raw) {
    throw std::runtime_error(
        "GC_NSYS_CAPTURE_END_MARKER_PATH is required when capture range is enabled");
  }
  if (!write_marker_file(marker_raw, "capture_end_requested\n", true)) {
    throw std::runtime_error("cannot durably write Nsight capture-end marker");
  }
  const cudaError_t result = cudaProfilerStop();
  if (result != cudaSuccess) {
    throw std::runtime_error(std::string("cudaProfilerStop failed: ") +
                             cudaGetErrorString(result));
  }
}

}  // namespace

// Pure CPU busy-wait sink — no CUDA calls, zero BGL (HOLOSCAN_CPU_DELAY_MS)
class CpuDelayOp : public holoscan::Operator {
 public:
  HOLOSCAN_OPERATOR_FORWARD_ARGS(CpuDelayOp)
  CpuDelayOp() = default;
  void setup(holoscan::OperatorSpec& spec) override {
    spec.input<holoscan::gxf::Entity>("in");
  }
  void compute(holoscan::InputContext& op_input, holoscan::OutputContext&,
               holoscan::ExecutionContext&) override {
    op_input.receive<holoscan::gxf::Entity>("in");
    static const int delay_ms = []{
      const char* e = std::getenv("HOLOSCAN_CPU_DELAY_MS"); return e ? std::stoi(e) : 0;
    }();
    if (delay_ms > 0) {
      const auto end = std::chrono::steady_clock::now() + std::chrono::milliseconds(delay_ms);
      while (std::chrono::steady_clock::now() < end) {}
    }
  }
};

// Receives a tensor and immediately discards it — preproc-only benchmarking
class NullSinkOp : public holoscan::Operator {
 public:
  HOLOSCAN_OPERATOR_FORWARD_ARGS(NullSinkOp)
  NullSinkOp() = default;
  void setup(holoscan::OperatorSpec& spec) override {
    spec.input<holoscan::gxf::Entity>("in");
  }
  void compute(holoscan::InputContext& op_input, holoscan::OutputContext&,
               holoscan::ExecutionContext&) override {
    op_input.receive<holoscan::gxf::Entity>("in");
  }
};

// MemoryHammer is a plain CUDA worker with no ports or DAG edges. The
// replayer supplies lifecycle only. Activation is deferred from start() to
// the first compute(): by then every graph operator has completed start(),
// while no frame can be emitted before hammer warmup completes.
class HammerVideoStreamReplayerOp : public holoscan::ops::VideoStreamReplayerOp {
 public:
  HOLOSCAN_OPERATOR_FORWARD_ARGS_SUPER(
      HammerVideoStreamReplayerOp, holoscan::ops::VideoStreamReplayerOp)
  HammerVideoStreamReplayerOp() = default;

  void configure_hammer(std::shared_ptr<holoscan::CudaGreenContextPool> green_context_pool,
                        std::shared_ptr<holoscan::AsynchronousCondition> initialization_gate,
                        uint32_t partition_index, uint32_t target_sms,
                        uint32_t partition_sms, uint32_t default_sms) {
    hammer_green_context_pool_ = std::move(green_context_pool);
    initialization_gate_ = std::move(initialization_gate);
    hammer_partition_index_ = partition_index;
    target_partition_sms_ = target_sms;
    hammer_partition_sms_ = partition_sms;
    default_partition_sms_ = default_sms;
  }

  void start() override {
    holoscan::ops::VideoStreamReplayerOp::start();
    g_first_holoviz_compute_complete.store(false, std::memory_order_release);
    hammer_started_ = false;
    first_frame_emitted_ = false;
  }

  void compute(holoscan::InputContext& op_input, holoscan::OutputContext& op_output,
               holoscan::ExecutionContext& context) override {
    // Emit one full initialization frame without contention. If Greedy calls
    // the source again before that frame reaches Holoviz, yield without
    // consuming the replayer or emitting another frame; blocking here would
    // deadlock the single scheduler thread.
    if (!first_frame_emitted_) {
      holoscan::ops::VideoStreamReplayerOp::compute(op_input, op_output, context);
      first_frame_emitted_ = true;
      if (!initialization_gate_) {
        throw std::runtime_error("source initialization scheduling gate is unavailable");
      }
      initialization_gate_->event_state(holoscan::AsynchronousEventState::EVENT_WAITING);
      return;
    }
    if (!g_first_holoviz_compute_complete.load(std::memory_order_acquire)) {
      throw std::runtime_error("source resumed before first Holoviz compute completed");
    }

    if (!hammer_started_) {
      nvtxRangePushA("memory_hammer:activate_after_initialization_frame");
      try {
        hammer_.start(hammer_green_context_pool_, hammer_partition_index_,
                      target_partition_sms_, hammer_partition_sms_, default_partition_sms_);
        hammer_started_ = true;
        nvtxRangePop();
      } catch (...) {
        nvtxRangePop();
        throw;
      }
    }
    holoscan::ops::VideoStreamReplayerOp::compute(op_input, op_output, context);
  }

  void stop() override {
    if (hammer_started_) {
      hammer_.stop();
      hammer_started_ = false;
    }
    holoscan::ops::VideoStreamReplayerOp::stop();
    stop_nsys_capture_if_requested();
  }

 private:
  std::shared_ptr<holoscan::CudaGreenContextPool> hammer_green_context_pool_;
  std::shared_ptr<holoscan::AsynchronousCondition> initialization_gate_;
  uint32_t hammer_partition_index_ = 0;
  uint32_t target_partition_sms_ = 0;
  uint32_t hammer_partition_sms_ = 0;
  uint32_t default_partition_sms_ = 0;
  bool hammer_started_ = false;
  bool first_frame_emitted_ = false;
  gc_review::MemoryHammer hammer_;
};

// === Contention Barrier: synchronized compute for BGL measurement ===
//
// HOLOSCAN_CONTENTION_BARRIER=1 activates an 8-way barrier on the pipeline's GPU operators:
//   3 preproc (FormatConverter) + 3 inference + postprocessor + holoviz.
//
// Replayer and visualizer are EXCLUDED — they run freely on the 1 spare worker thread.
// EventBasedScheduler maxes out at 8 worker threads (CUDA context fails beyond 8).
// With 8 ops in the barrier, 7 spin-wait while the 8th triggers release →
// all 8 start their next tick simultaneously → maximum BGL contention.
//
// No queue capacity bumps needed: the replayer→holoviz DoubleBuffer (cap=1) naturally
// serializes the pipeline to one frame at a time. Within each frame, data dependencies
// force the 8 barrier ops to arrive sequentially (preproc → inference → postproc →
// holoviz), each finishing compute() and spinning before the next stage starts.
// The 8th arrival (holoviz) triggers release. Replayer and visualizer run on the
// 1 free thread between stages.

struct ComputeBarrier {
  static constexpr int TARGET = 8;       // 3 preproc + 3 inference + postproc + holoviz
  static constexpr int WARMUP_TICKS = 60; // per-operator warmup before barrier activates

  std::atomic<int> arrived{0};
  std::atomic<int> generation{0};
  std::atomic<int> ready_count{0};
  std::atomic<bool> all_ready{false};

  // Called at the top of each barrier operator's compute().
  // my_ticks / my_ready are per-operator atomics stored in the operator instance.
  void sync(std::atomic<int>& my_ticks, std::atomic<bool>& my_ready) {
    int tick = my_ticks.fetch_add(1, std::memory_order_relaxed);

    // Registration: each operator must individually complete warmup
    if (!my_ready.load(std::memory_order_relaxed) && tick >= WARMUP_TICKS) {
      my_ready.store(true, std::memory_order_relaxed);
      if (ready_count.fetch_add(1, std::memory_order_acq_rel) + 1 == TARGET) {
        all_ready.store(true, std::memory_order_release);
        std::cout << "[BARRIER] All " << TARGET << " operators ready after warmup" << std::endl;
      }
    }

    // No barrier until all operators have individually warmed up
    if (!all_ready.load(std::memory_order_acquire)) return;

    // Spin-yield barrier: wait until all TARGET operators arrive
    int gen = generation.load(std::memory_order_acquire);
    int n = arrived.fetch_add(1, std::memory_order_acq_rel) + 1;

    if (n == TARGET) {
      // Last to arrive: reset and advance generation
      arrived.store(0, std::memory_order_relaxed);
      generation.fetch_add(1, std::memory_order_release);
    } else {
      // Wait for the last arrival with a short timeout. When replayer hits its
      // count and stops emitting, downstream ops keep getting scheduled but the
      // replayer-side participant never arrives → without a timeout, every
      // remaining tick would hang here. 3 s is much longer than any real per-
      // tick contention slowdown.
      //
      // On timeout we DISARM the barrier (all_ready=false) so subsequent ticks
      // pass through immediately. Without this, every remaining frame after
      // replayer shutdown would also wait the full timeout — turning a 200-frame
      // smoke into a many-minute drain.
      auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
      while (generation.load(std::memory_order_acquire) == gen) {
        if (std::chrono::steady_clock::now() > deadline) {
          arrived.fetch_sub(1, std::memory_order_relaxed);
          all_ready.store(false, std::memory_order_release);
          return;
        }
        std::this_thread::yield();
      }
    }
  }
};

static ComputeBarrier g_compute_barrier;
// HOLOSCAN_CONTENTION_BARRIER=1 → barrier sync before compute (requires event scheduler!)
static const bool g_contention_barrier = (std::getenv("HOLOSCAN_CONTENTION_BARRIER") != nullptr);
// HOLOSCAN_SYNC_SOFTEN_MS=N → busy-spin N ms at start of each barrier op's compute()
// (only active when contention barrier is on). Default 0 = no soften.
static const int g_sync_soften_ms = []() {
  const char* env = std::getenv("HOLOSCAN_SYNC_SOFTEN_MS");
  return env ? std::atoi(env) : 0;
}();

// Busy-spin for HOLOSCAN_SYNC_SOFTEN_MS milliseconds (CPU hot, no sleep).
static inline void soften_spin() {
  if (g_sync_soften_ms <= 0) return;
  auto deadline = std::chrono::steady_clock::now() +
                  std::chrono::milliseconds(g_sync_soften_ms);
  while (std::chrono::steady_clock::now() < deadline) {
    // busy spin
  }
}

// The historical sweep's cudaDeviceSynchronize() hook is invalid while a
// second Green Context continuously queues hammer work: a device-wide drain
// can wait on the aggressor and destroy liveness and overlap. Drain only the
// CUDA context belonging to the operator that just ran. All target operators
// share GC partition 1; Holoviz remains on the primary context for Vulkan
// interop. With Greedy dispatch, this is equivalent to an application-stream
// drain because no later target operator has submitted work yet.
static const bool g_sync_app_context_at_op_end = []() {
  const char* env = std::getenv("HOLOSCAN_SYNC_APP_CONTEXT_AT_OP_END");
  return env && std::atoi(env) != 0;
}();

static std::shared_ptr<holoscan::CudaGreenContextPool> g_sync_gc_pool;

static void check_driver_sync(CUresult result, const char* operation) {
  if (result == CUDA_SUCCESS) return;
  const char* name = nullptr;
  const char* message = nullptr;
  cuGetErrorName(result, &name);
  cuGetErrorString(result, &message);
  throw std::runtime_error(std::string(operation) + ": " +
                           (name ? name : "unknown") + " (" +
                           (message ? message : "no description") + ")");
}

static CUcontext target_context() {
  if (!g_sync_gc_pool || !g_sync_gc_pool->get()) {
    throw std::runtime_error("target Green Context pool is unavailable for synchronization");
  }
  auto context = g_sync_gc_pool->get()->getCudaContext(1);
  if (!context) throw std::runtime_error("cannot obtain target CUDA context");
  return context.value();
}

static inline void maybe_sync_app_context() {
  if (!g_sync_app_context_at_op_end) return;
  const CUcontext context = target_context();
  nvtxRangePushA("app_context_sync:target");
  bool pushed = false;
  try {
    check_driver_sync(cuCtxPushCurrent(context), "cuCtxPushCurrent(sync)");
    pushed = true;
    check_driver_sync(cuCtxSynchronize(), "cuCtxSynchronize(app-only)");
    CUcontext popped = nullptr;
    check_driver_sync(cuCtxPopCurrent(&popped), "cuCtxPopCurrent(sync)");
    pushed = false;
    if (popped != context) throw std::runtime_error("synchronized CUDA context stack mismatch");
    nvtxRangePop();
  } catch (...) {
    if (pushed) {
      CUcontext ignored = nullptr;
      cuCtxPopCurrent(&ignored);
    }
    nvtxRangePop();
    throw;
  }
}

class BarrierFormatConverterOp : public holoscan::ops::FormatConverterOp {
 public:
  HOLOSCAN_OPERATOR_FORWARD_ARGS_SUPER(BarrierFormatConverterOp, holoscan::ops::FormatConverterOp)
  BarrierFormatConverterOp() = default;
  void compute(holoscan::InputContext& op_input, holoscan::OutputContext& op_output,
               holoscan::ExecutionContext& ctx) override {
    if (g_contention_barrier) soften_spin();
    FormatConverterOp::compute(op_input, op_output, ctx);
    if (g_contention_barrier) g_compute_barrier.sync(tick_count_, ready_);
    maybe_sync_app_context();
  }
 private:
  std::atomic<int> tick_count_{0};
  std::atomic<bool> ready_{false};
};

class BarrierInferenceOp : public holoscan::ops::InferenceOp {
 public:
  HOLOSCAN_OPERATOR_FORWARD_ARGS_SUPER(BarrierInferenceOp, holoscan::ops::InferenceOp)
  BarrierInferenceOp() = default;
  void start() override {
    static std::mutex startup_mutex;

    HOLOSCAN_LOG_INFO(
        "{}: waiting for serialized TensorRT/HoloInfer startup", name());

    std::lock_guard<std::mutex> lock(startup_mutex);

    HOLOSCAN_LOG_INFO("{}: starting TensorRT/HoloInfer startup", name());
    InferenceOp::start();
    HOLOSCAN_LOG_INFO("{}: TensorRT/HoloInfer startup complete", name());
  }
  void compute(holoscan::InputContext& op_input, holoscan::OutputContext& op_output,
               holoscan::ExecutionContext& ctx) override {
    if (g_contention_barrier) soften_spin();
    InferenceOp::compute(op_input, op_output, ctx);
    if (g_contention_barrier) g_compute_barrier.sync(tick_count_, ready_);
    maybe_sync_app_context();
  }
 private:
  std::atomic<int> tick_count_{0};
  std::atomic<bool> ready_{false};
};

class BarrierPostprocessorOp : public holoscan::ops::InferenceProcessorOp {
 public:
  HOLOSCAN_OPERATOR_FORWARD_ARGS_SUPER(BarrierPostprocessorOp, holoscan::ops::InferenceProcessorOp)
  BarrierPostprocessorOp() = default;
  void compute(holoscan::InputContext& op_input, holoscan::OutputContext& op_output,
               holoscan::ExecutionContext& ctx) override {
    if (g_contention_barrier) soften_spin();
    InferenceProcessorOp::compute(op_input, op_output, ctx);
    if (g_contention_barrier) g_compute_barrier.sync(tick_count_, ready_);
    maybe_sync_app_context();
  }
 private:
  std::atomic<int> tick_count_{0};
  std::atomic<bool> ready_{false};
};

class BarrierHolovizOp : public holoscan::ops::HolovizOp {
 public:
  HOLOSCAN_OPERATOR_FORWARD_ARGS_SUPER(BarrierHolovizOp, holoscan::ops::HolovizOp)
  BarrierHolovizOp() = default;
  void compute(holoscan::InputContext& op_input, holoscan::OutputContext& op_output,
               holoscan::ExecutionContext& ctx) override {
    if (g_contention_barrier) soften_spin();
    HolovizOp::compute(op_input, op_output, ctx);
    g_first_holoviz_compute_complete.store(true, std::memory_order_release);
    if (g_source_initialization_gate &&
        g_source_initialization_gate->event_state() ==
            holoscan::AsynchronousEventState::EVENT_WAITING) {
      g_source_initialization_gate->event_state(
          holoscan::AsynchronousEventState::EVENT_DONE);
    }
    if (g_contention_barrier) g_compute_barrier.sync(tick_count_, ready_);
  }
 private:
  std::atomic<int> tick_count_{0};
  std::atomic<bool> ready_{false};
};

class App : public holoscan::Application {
 public:
  void set_source(const std::string& source) {
    if (source == "aja") { is_aja_source_ = true; }
  }

  enum class Record { NONE, INPUT, VISUALIZER };

  void set_record(const std::string& record) {
    if (record == "input") {
      record_type_ = Record::INPUT;
    } else if (record == "visualizer") {
      record_type_ = Record::VISUALIZER;
    }
  }

  void set_datapath(const std::string& path) { datapath = path; }

  void compose() override {
    using namespace holoscan;

    // === Scheduler detection for pool sizing ===
    const char* sched_env = std::getenv("HOLOSCAN_SCHEDULER");
    bool use_event_scheduler = sched_env && std::string(sched_env) == "event_based";
    if (g_sync_app_context_at_op_end &&
        (!sched_env || std::string(sched_env) != "greedy")) {
      throw std::runtime_error(
          "application-context synchronization requires explicit HOLOSCAN_SCHEDULER=greedy");
    }
    int pool_multiplier = use_event_scheduler ? 4 : 2;

    // === Stream pool max_size (v3 uses 1 for single-stream serialization) ===
    // Default 0 = unlimited (SDK default). Set HOLOSCAN_STREAM_MAX_SZ=1 for v3.
    const char* max_sz_env = std::getenv("HOLOSCAN_STREAM_MAX_SZ");
    uint32_t stream_max_sz = max_sz_env ? std::stoul(max_sz_env) : 0;

    // === Green Context configuration ===
    bool gc_off = true;
    try { gc_off = from_config("gc_disabled").as<bool>(); } catch (...) {}

    std::shared_ptr<CudaGreenContextPool> gc_pool;
    std::unordered_map<std::string, std::shared_ptr<CudaGreenContext>> green_contexts;
    uint32_t target_partition_sms = 0;
    uint32_t hammer_partition_sms = 0;

    // Sweep mode: GC_SWEEP_GROUPS=N creates one shared partition of N*group_size SMs
    const char* sweep_env = std::getenv("GC_SWEEP_GROUPS");

    if (sweep_env) {
      // Add a complementary partition to the sweep. Both
      // target and hammer partitions come from this single resource split.
      // The packaged compute-capability 7.x/8.x layouts use two-SM groups.
      constexpr unsigned int group_size = 2;
      unsigned int sweep_groups = std::stoi(sweep_env);
      unsigned int sweep_sms = sweep_groups * group_size;
      const char* total_sms_env = std::getenv("GC_DEVICE_SMS");
      // The runner always supplies the detected count; 142 preserves the paper
      // configuration for direct, developer-only invocation.
      const unsigned int total_sms = total_sms_env ? std::stoul(total_sms_env) : 142U;
      constexpr unsigned int primary_reserve_sms = 2;
      const unsigned int gc_budget_sms = total_sms - primary_reserve_sms;
      if (sweep_sms >= gc_budget_sms) {
        throw std::runtime_error(
            "memory-contention sweep requires a complementary hammer partition");
      }
      target_partition_sms = sweep_sms;
      hammer_partition_sms = gc_budget_sms - sweep_sms;
      if (hammer_partition_sms < group_size || hammer_partition_sms % group_size != 0) {
        throw std::runtime_error("invalid complementary hammer partition size");
      }
      gc_off = false;

      gc_pool = make_resource<CudaGreenContextPool>(
          "gc_pool",
          Arg("dev_id", 0),
          Arg("flags", 0U),
          Arg("num_partitions", 2U),
          // Holoscan 3.6's known-working multi-partition convention selects
          // the final partition as default with index -1. Put the hammer first
          // so it can never become the NPP/runtime default.
          Arg("sms_per_partition", std::vector<uint32_t>{
              hammer_partition_sms, sweep_sms}),
          Arg("default_context_index", -1),
          Arg("min_sm_size", 2U));

      g_sync_gc_pool = gc_pool;

      auto shared_gc = make_resource<CudaGreenContext>("shared_gc", gc_pool, 1);

      // NPP FormatConverter cannot initialize when its stream pool is
      // explicitly attached to a nontrivial multi-partition GC pool. Leave
      // preprocessing on the pool's target-default execution context and
      // validate its actual context from Nsight before accepting a profile.
      for (const auto& name : {"plax_cham_pre", "aortic_ste_pre",
                                "b_mode_pers_pre", "plax_inference", "aortic_inference",
                                "bmode_inference", "multiai_postprocessor",
                                "visualizer_icardio", "holoviz"}) {
        green_contexts[name] = shared_gc;
      }

      std::cout << "[GC-SWEEP] target=" << sweep_sms
                << " SMs hammer=" << hammer_partition_sms
                << " SMs primary-reserve=" << primary_reserve_sms
                << " SMs target-default=" << sweep_sms
                << " SMs" << std::endl;

    } else if (!gc_off) {
      unsigned int group_size = from_config("policy.group_size").as<int>();
      ArgList arg_list = from_config("policy.operator_groups");

      std::vector<uint32_t> sms_per_partition;
      std::vector<std::string> op_names;

      for (auto& arg : arg_list) {
        YAML::Node node = std::any_cast<YAML::Node>(arg.value());
        int val = std::stoi(node.as<std::string>());
        sms_per_partition.push_back(val * group_size);
        op_names.push_back(arg.name());
        std::cout << "[GC] " << arg.name() << " = " << (val * group_size) << " SMs" << std::endl;
      }

      gc_pool = make_resource<CudaGreenContextPool>(
          "gc_pool",
          Arg("dev_id", 0),
          Arg("flags", 0U),
          Arg("num_partitions", static_cast<uint32_t>(sms_per_partition.size())),
          Arg("sms_per_partition", sms_per_partition),
          Arg("default_context_index", -1),
          Arg("min_sm_size", 2U));

      for (size_t i = 0; i < op_names.size(); ++i) {
        green_contexts[op_names[i]] = make_resource<CudaGreenContext>(
            op_names[i] + "_gc", gc_pool, static_cast<int32_t>(i));
      }

      std::cout << "[GC] Created " << sms_per_partition.size() << " partitions" << std::endl;
    } else {
      std::cout << "[GC] Disabled — using default CUDA context" << std::endl;
    }

    std::cout << "[CONFIG] scheduler=" << (use_event_scheduler ? "event" : "greedy")
              << " stream_max_sz=" << stream_max_sz
              << " gc=" << (gc_off ? "nGC" : "pGC")
              << " pool_multiplier=" << pool_multiplier
              << " contention_barrier=" << (g_contention_barrier ? "ON" : "off")
              << std::endl;

    // === Helper: create CudaStreamPool (GC-bound if enabled for this operator) ===
    // max_sz: 0 = unlimited (SDK default). Override with HOLOSCAN_STREAM_MAX_SZ for v3.
    auto make_stream_pool = [&](const std::string& op_name,
                                uint32_t reserved = 1)
        -> std::shared_ptr<CudaStreamPool> {
      if (!gc_off && green_contexts.count(op_name)) {
        return make_resource<CudaStreamPool>(
            op_name + "_sp", 0, 0, 0, reserved, stream_max_sz, green_contexts[op_name]);
      }
      return make_resource<CudaStreamPool>(
          op_name + "_sp", 0, 0, 0, reserved, stream_max_sz);
    };

    // === Source operator ===
    std::shared_ptr<Operator> source;
    std::shared_ptr<Operator> recorder;
    std::shared_ptr<Operator> recorder_format_converter;

    if (is_aja_source_) {
      throw std::runtime_error("memory-contention sweep supports the preserved replayer source only");
    } else {
      if (!gc_pool || hammer_partition_sms == 0) {
        throw std::runtime_error("memory-contention experiment requires GC_SWEEP_GROUPS");
      }
      auto initialization_gate = make_condition<AsynchronousCondition>(
          "replayer_initialization_gate");
      g_source_initialization_gate = initialization_gate;
      auto hammer_source = make_operator<HammerVideoStreamReplayerOp>(
          "replayer", initialization_gate, from_config("replayer"), Arg("directory", datapath),
          Arg("allocator", make_resource<PinnedHostAllocator>("replayer_pinned_allocator")),
          // Async H2D uses a non-GC stream pool in the CUDA primary context.
          // Only measured operators use target GC.
          Arg("cuda_stream_pool") = make_stream_pool("replayer"));
      hammer_source->configure_hammer(gc_pool, initialization_gate, 0U, target_partition_sms,
                                      hammer_partition_sms, 2U);
      source = hammer_source;
    }

    // === Preprocessors (per-operator stream pools) ===
    auto in_dtype = is_aja_source_ ? std::string("rgba8888") : std::string("rgb888");
    auto in_components = is_aja_source_ ? 4 : 3;
    auto fmt_pool_blocks = (in_components == 4) ? 4 : 3;

    auto plax_cham_pre =
        make_operator<BarrierFormatConverterOp>("plax_cham_pre",
                                              from_config("plax_cham_pre"),
                                              Arg("in_dtype") = in_dtype,
                                              Arg("pool") = make_resource<BlockMemoryPool>(
                                                  "plax_cham_pre_pool",
                                                  (int32_t)nvidia::gxf::MemoryStorageType::kDevice,
                                                  320 * 320 * sizeof(float) * in_components,
                                                  fmt_pool_blocks * pool_multiplier),
                                              Arg("cuda_stream_pool") = make_stream_pool("plax_cham_pre"));

    auto aortic_ste_pre =
        make_operator<BarrierFormatConverterOp>("aortic_ste_pre",
                                              from_config("aortic_ste_pre"),
                                              Arg("in_dtype") = in_dtype,
                                              Arg("pool") = make_resource<BlockMemoryPool>(
                                                  "aortic_ste_pre_pool",
                                                  (int32_t)nvidia::gxf::MemoryStorageType::kDevice,
                                                  300 * 300 * sizeof(float) * in_components,
                                                  fmt_pool_blocks * pool_multiplier),
                                              Arg("cuda_stream_pool") = make_stream_pool("aortic_ste_pre"));

    auto b_mode_pers_pre =
        make_operator<BarrierFormatConverterOp>("b_mode_pers_pre",
                                              from_config("b_mode_pers_pre"),
                                              Arg("in_dtype") = in_dtype,
                                              Arg("pool") = make_resource<BlockMemoryPool>(
                                                  "b_mode_pers_pre_pool",
                                                  (int32_t)nvidia::gxf::MemoryStorageType::kDevice,
                                                  320 * 240 * sizeof(float) * in_components,
                                                  fmt_pool_blocks * pool_multiplier),
                                              Arg("cuda_stream_pool") = make_stream_pool("b_mode_pers_pre"));

    // === 3 separate InferenceOps — one model each ===
    const auto plax_output_size = 320 * 320 * sizeof(float) * 6;
    const auto aortic_output_size = sizeof(float) * 2;
    const auto bmode_output_size = sizeof(float) * 1;
    // Use plax output size (largest) as block size for all — negligible waste
    auto infer_block_size = plax_output_size;

    ops::InferenceOp::DataMap plax_model_map;
    plax_model_map.insert("plax_chamber", datapath + "/plax_chamber.onnx");

    ops::InferenceOp::DataMap aortic_model_map;
    aortic_model_map.insert("aortic_stenosis", datapath + "/aortic_stenosis.onnx");

    ops::InferenceOp::DataMap bmode_model_map;
    bmode_model_map.insert("bmode_perspective", datapath + "/bmode_perspective.onnx");

    auto plax_inference =
        make_operator<BarrierInferenceOp>("plax_inference",
                                        from_config("plax_inference"),
                                        Arg("model_path_map", plax_model_map),
                                        Arg("allocator") = make_resource<BlockMemoryPool>(
                                            "plax_inference_alloc",
                                            (int32_t)nvidia::gxf::MemoryStorageType::kDevice,
                                            infer_block_size,
                                            2 * pool_multiplier),
                                        Arg("cuda_stream_pool") = make_stream_pool("plax_inference"));

    auto aortic_inference =
        make_operator<BarrierInferenceOp>("aortic_inference",
                                        from_config("aortic_inference"),
                                        Arg("model_path_map", aortic_model_map),
                                        Arg("allocator") = make_resource<BlockMemoryPool>(
                                            "aortic_inference_alloc",
                                            (int32_t)nvidia::gxf::MemoryStorageType::kDevice,
                                            infer_block_size,
                                            2 * pool_multiplier),
                                        Arg("cuda_stream_pool") = make_stream_pool("aortic_inference"));

    auto bmode_inference =
        make_operator<BarrierInferenceOp>("bmode_inference",
                                        from_config("bmode_inference"),
                                        Arg("model_path_map", bmode_model_map),
                                        Arg("allocator") = make_resource<BlockMemoryPool>(
                                            "bmode_inference_alloc",
                                            (int32_t)nvidia::gxf::MemoryStorageType::kDevice,
                                            infer_block_size,
                                            2 * pool_multiplier),
                                        Arg("cuda_stream_pool") = make_stream_pool("bmode_inference"));

    // === Postprocessor ===
    const bool supports_cuda_processing =
#if HOLOSCAN_VERSION >= 20600
        true;
#else
        false;
#endif
    auto multiai_postprocessor = make_operator<BarrierPostprocessorOp>(
        "multiai_postprocessor",
        from_config("multiai_postprocessor"),
        Arg("input_on_cuda", supports_cuda_processing),
        Arg("output_on_cuda", supports_cuda_processing),
        Arg("allocator") =
            make_resource<BlockMemoryPool>("multiai_postprocessor_alloc",
                                           (int32_t)nvidia::gxf::MemoryStorageType::kDevice,
                                           2 * sizeof(float) * 6,
                                           1 * pool_multiplier),
        Arg("cuda_stream_pool") = make_stream_pool("multiai_postprocessor"));

    // === Visualization ===
    auto visualizer_icardio = make_operator<ops::VisualizerICardioOp>(
        "visualizer_icardio",
        from_config("visualizer_icardio"),
        Arg("data_dir") = datapath,
        Arg("allocator") =
            make_resource<BlockMemoryPool>("visualizer_icardio_alloc",
                                           (int32_t)nvidia::gxf::MemoryStorageType::kDevice,
                                           320 * 320 * 4 * sizeof(uint8_t),
                                           8 * pool_multiplier),
        Arg("cuda_stream_pool") = make_stream_pool("visualizer_icardio"));

    auto holoviz = make_operator<BarrierHolovizOp>(
        "holoviz",
        from_config("holoviz"),
        Arg("enable_render_buffer_output") = (record_type_ == Record::VISUALIZER),
        Arg("allocator") =
            make_resource<BlockMemoryPool>("holoviz_alloc",
                                           (int32_t)nvidia::gxf::MemoryStorageType::kDevice,
                                           320 * 320 * 4 * sizeof(uint8_t),
                                           8 * pool_multiplier),
        Arg("cuda_stream_pool") = make_stream_pool("holoviz"));

    // === Recording operators (unchanged) ===
    if (record_type_ != Record::NONE) {
      if (((record_type_ == Record::INPUT) && is_aja_source_) ||
          (record_type_ == Record::VISUALIZER)) {
        recorder_format_converter = make_operator<ops::FormatConverterOp>(
            "recorder_format_converter",
            from_config("recorder_format_converter"),
            Arg("pool") =
                make_resource<BlockMemoryPool>("pool",
                                               (int32_t)nvidia::gxf::MemoryStorageType::kDevice,
                                               320 * 320 * 4 * sizeof(uint8_t),
                                               8));
      }
      recorder = make_operator<ops::VideoStreamRecorderOp>("recorder", from_config("recorder"));
    }

    // === Flow definition ===
    const std::string source_port_name = is_aja_source_ ? "video_buffer_output" : "";

    static const bool preproc_only = (std::getenv("HOLOSCAN_PREPROC_ONLY") != nullptr);
    static const bool cpu_delay    = (std::getenv("HOLOSCAN_CPU_DELAY_MS")  != nullptr);

    if (preproc_only && cpu_delay) {
      // HOLOSCAN_CPU_DELAY_MS: pure CPU busy-wait — skip FormatConverter entirely (zero CUDA/BGL)
      auto plax_sink   = make_operator<CpuDelayOp>("plax_sink");
      auto aortic_sink = make_operator<CpuDelayOp>("aortic_sink");
      auto bmode_sink  = make_operator<CpuDelayOp>("bmode_sink");
      add_flow(source, plax_sink,   {{source_port_name, "in"}});
      add_flow(source, aortic_sink, {{source_port_name, "in"}});
      add_flow(source, bmode_sink,  {{source_port_name, "in"}});
    } else {
      // Source → preprocessors (FormatConverter)
      add_flow(source, plax_cham_pre,   {{source_port_name, ""}});
      add_flow(source, aortic_ste_pre,  {{source_port_name, ""}});
      add_flow(source, b_mode_pers_pre, {{source_port_name, ""}});
    }

    if (preproc_only && !cpu_delay) {
      // HOLOSCAN_PREPROC_ONLY: FormatConverter → NullSink, skip inference+viz
      auto plax_sink   = make_operator<NullSinkOp>("plax_sink");
      auto aortic_sink = make_operator<NullSinkOp>("aortic_sink");
      auto bmode_sink  = make_operator<NullSinkOp>("bmode_sink");
      add_flow(plax_cham_pre,   plax_sink,   {{"", "in"}});
      add_flow(aortic_ste_pre,  aortic_sink, {{"", "in"}});
      add_flow(b_mode_pers_pre, bmode_sink,  {{"", "in"}});
    } else if (!preproc_only) {
      // Full pipeline: replayer → holoviz (direct), preproc → inference → post → viz → holoviz
      // With EventBasedScheduler + DoubleBuffer, pipeline fills ~2 frames deep:
      // preprocs on frame N+1 overlap with inference on frame N → 6-way GPU concurrency.
      // HOLOSCAN_CONTENTION_BARRIER=1 forces all 6 to synchronize before compute().
      add_flow(source, holoviz, {{source_port_name, "receivers"}});

      add_flow(plax_cham_pre,   plax_inference,  {{"", "receivers"}});
      add_flow(aortic_ste_pre,  aortic_inference, {{"", "receivers"}});
      add_flow(b_mode_pers_pre, bmode_inference,  {{"", "receivers"}});

      add_flow(plax_inference,   multiai_postprocessor, {{"transmitter", "receivers"}});
      add_flow(aortic_inference, multiai_postprocessor, {{"transmitter", "receivers"}});
      add_flow(bmode_inference,  multiai_postprocessor, {{"transmitter", "receivers"}});

      add_flow(multiai_postprocessor, visualizer_icardio, {{"transmitter", "receivers"}});
      add_flow(visualizer_icardio, holoviz, {{"keypoints", "receivers"}});
      add_flow(visualizer_icardio, holoviz, {{"keyarea_1", "receivers"}});
      add_flow(visualizer_icardio, holoviz, {{"keyarea_2", "receivers"}});
      add_flow(visualizer_icardio, holoviz, {{"keyarea_3", "receivers"}});
      add_flow(visualizer_icardio, holoviz, {{"keyarea_4", "receivers"}});
      add_flow(visualizer_icardio, holoviz, {{"keyarea_5", "receivers"}});
      add_flow(visualizer_icardio, holoviz, {{"lines", "receivers"}});
      add_flow(visualizer_icardio, holoviz, {{"logo",  "receivers"}});

      if (g_contention_barrier) {
        std::cout << "[CONTENTION] Barrier target=" << ComputeBarrier::TARGET
                  << " (3 preproc + 3 inference + postproc + holoviz)"
                  << " warmup=" << ComputeBarrier::WARMUP_TICKS << " ticks/op" << std::endl;
      }
    }

    // Recording flows
    if (record_type_ == Record::INPUT) {
      if (is_aja_source_) {
        add_flow(source, recorder_format_converter, {{source_port_name, "source_video"}});
        add_flow(recorder_format_converter, recorder);
      } else {
        add_flow(source, recorder);
      }
    } else if (record_type_ == Record::VISUALIZER) {
      add_flow(holoviz, recorder_format_converter, {{"render_buffer_output", "source_video"}});
      add_flow(recorder_format_converter, recorder);
    }
  }

 private:
  bool is_aja_source_ = false;
  Record record_type_ = Record::NONE;
  std::string datapath = "data/multiai_ultrasound";
};

/** Helper function to parse the command line arguments */
bool parse_arguments(int argc, char** argv, std::string& config_name, std::string& data_path) {
  static struct option long_options[] = {{"data", required_argument, 0, 'd'}, {0, 0, 0, 0}};

  while (int c = getopt_long(argc, argv, "d", long_options, NULL)) {
    if (c == -1 || c == '?') break;

    switch (c) {
      case 'd':
        data_path = optarg;
        break;
      default:
        std::cout << "Unknown arguments returned: " << c << std::endl;
        return false;
    }
  }

  if (optind < argc) { config_name = argv[optind++]; }
  return true;
}

int main(int argc, char** argv) {
  auto app = holoscan::make_application<App>();

  // Parse the arguments
  std::string data_path = "";
  std::string config_name = "";
  if (!parse_arguments(argc, argv, config_name, data_path)) { return 1; }

  if (config_name != "") {
    app->config(config_name);
  } else {
    auto config_path = std::filesystem::canonical(argv[0]).parent_path();
    config_path += "/multiai_ultrasound.yaml";
    app->config(config_path);
  }

  auto source = app->from_config("source").as<std::string>();
  app->set_source(source);

  auto record_type = app->from_config("record_type").as<std::string>();
  app->set_record(record_type);

  if (data_path != "") app->set_datapath(data_path);

  // Scheduler selection via HOLOSCAN_SCHEDULER env var
  const char* sched_env = std::getenv("HOLOSCAN_SCHEDULER");
  const std::string sched = sched_env ? sched_env : "greedy";
  if (sched == "event_based") {
    auto scheduler = app->make_scheduler<holoscan::EventBasedScheduler>(
        "event-based-scheduler", app->from_config("scheduler"));
    app->scheduler(scheduler);
    std::cout << "[INFO] Using EventBasedScheduler" << std::endl;
  } else if (sched == "multi_thread") {
    auto scheduler = app->make_scheduler<holoscan::MultiThreadScheduler>(
        "multi-thread-scheduler", app->from_config("scheduler"));
    app->scheduler(scheduler);
    std::cout << "[INFO] Using MultiThreadScheduler" << std::endl;
  }

  start_nsys_capture_if_requested();
  app->run();

  return 0;
}
