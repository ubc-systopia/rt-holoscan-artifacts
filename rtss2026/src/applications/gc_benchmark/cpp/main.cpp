/*
 * SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * microbench_app — synthetic fan-in DAG for Green Context (GC) microbenchmarks.
 *
 * Topology:
 *
 *         Mid1
 *        /
 *   Source -- Mid2 -- Sink   (Sink has 3 input ports: in_0/in_1/in_2)
 *        \
 *         Mid3
 *
 * The 3 Mid operators do NOT depend on each other — they wait only on Source's event.
 * Under EventBasedScheduler the 3 Mids dispatch concurrently → max BGL contention.
 * Sink fan-in: waits on all three Mid events before launching its kernel.
 *
 * Op-to-op sync uses cudaEvent_t carried in a SyncEventData payload between operators.
 *
 * Env vars (mirroring multiai_ultrasound):
 *   HOLOSCAN_SCHEDULER         "event_based" → use EventBasedScheduler (5 worker threads).
 *                              Default: GreedyScheduler.
 *   HOLOSCAN_CONTENTION_BARRIER=1   barrier-sync the 3 Mid ops every tick after warmup.
 *   HOLOSCAN_SYNC_SOFTEN_MS=N  busy-spin N ms at top of each barrier op's compute().
 *   GC_SWEEP_GROUPS=N          create one shared GC partition of N*group_size SMs across all ops
 *                              (symmetric with multiai; unused in B1 smoke).
 *   HOLOSCAN_STREAM_MAX_SZ=N   override CudaStreamPool max_size (default 0 = unlimited).
 *
 * Clean exit: Source emits replayer_count frames (no VideoStreamReplayer used) by attaching
 * a CountCondition to it. Holoscan stops when no operators can produce — pipeline drains
 * naturally. No shutdown timeout.
 */

#include <getopt.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <memory>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include <cuda_runtime.h>
#include <nvtx3/nvToolsExt.h>

#include <holoscan/holoscan.hpp>
#include <holoscan/core/resources/gxf/cuda_green_context.hpp>
#include <holoscan/core/resources/gxf/cuda_green_context_pool.hpp>
#include <holoscan/core/resources/gxf/cuda_stream_pool.hpp>
#include <holoscan/core/schedulers/gxf/event_based_scheduler.hpp>
#include <holoscan/core/schedulers/gxf/multithread_scheduler.hpp>

#include "kernels.h"

// =============================================================================
// SyncEventData — payload that ferries an inter-op CUDA event across the graph.
// =============================================================================
//
// Each producer records `completion_event` on its own stream after the kernel
// launch. The receiver does cudaStreamWaitEvent(my_stream, completion_event, 0)
// before launching its kernel, then records its own event for downstream use.
//
// `producer_stream` is informational — receivers do NOT touch it (cross-stream
// sync is event-based). Kept in the payload to ease debugging.

struct SyncEventData {
  cudaEvent_t completion_event{nullptr};
  cudaStream_t producer_stream{nullptr};
  std::string source_operator;

  SyncEventData() = default;
  SyncEventData(cudaEvent_t e, cudaStream_t s, std::string src)
      : completion_event(e), producer_stream(s), source_operator(std::move(src)) {}
};

// =============================================================================
// Contention Barrier (mirrors multiai_ultrasound/cpp/main.cpp lines 102-211)
// =============================================================================
//
// HOLOSCAN_CONTENTION_BARRIER=1 activates a 3-way barrier across the 3 Mid ops.
// Each Mid op increments a per-op tick counter; after WARMUP_TICKS, the op
// registers as "ready". Once all 3 are ready, every subsequent compute() blocks
// at the barrier until all 3 arrive, then releases. Result: the 3 Mid ops
// launch their CUDA kernels in lockstep → maximum CUDA-driver BGL contention.
//
// Source and Sink are NOT barrier-wrapped (Sink is the fan-in waiter; Source
// runs at the head of the pipeline). Within one frame the 3 Mid ops are
// already data-independent, so the barrier only adds CPU-side lockstep.
struct ComputeBarrier {
  static constexpr int TARGET = 3;          // 3 Mid ops
  static constexpr int WARMUP_TICKS = 60;   // per-op warmup before barrier engages

  std::atomic<int> arrived{0};
  std::atomic<int> generation{0};
  std::atomic<int> ready_count{0};
  std::atomic<bool> all_ready{false};

  void sync(std::atomic<int>& my_ticks, std::atomic<bool>& my_ready) {
    int tick = my_ticks.fetch_add(1, std::memory_order_relaxed);

    // Per-op warmup registration
    if (!my_ready.load(std::memory_order_relaxed) && tick >= WARMUP_TICKS) {
      my_ready.store(true, std::memory_order_relaxed);
      if (ready_count.fetch_add(1, std::memory_order_acq_rel) + 1 == TARGET) {
        all_ready.store(true, std::memory_order_release);
        std::cout << "[BARRIER] All " << TARGET
                  << " Mid operators ready after warmup" << std::endl;
      }
    }
    if (!all_ready.load(std::memory_order_acquire)) return;

    int gen = generation.load(std::memory_order_acquire);
    int n = arrived.fetch_add(1, std::memory_order_acq_rel) + 1;
    if (n == TARGET) {
      arrived.store(0, std::memory_order_relaxed);
      generation.fetch_add(1, std::memory_order_release);
    } else {
      // Wait unbounded for the last arrival. App exits cleanly via
      // replayer_count → no emergency timeout needed.
      while (generation.load(std::memory_order_acquire) == gen) {
        std::this_thread::yield();
      }
    }
  }
};

static ComputeBarrier g_compute_barrier;
static const bool g_contention_barrier =
    (std::getenv("HOLOSCAN_CONTENTION_BARRIER") != nullptr);

// HOLOSCAN_SYNC_SOFTEN_MS=N → busy-spin N ms at top of each barrier op's compute().
// Only used when the contention barrier is active. Default 0 = no soften.
static const int g_sync_soften_ms = []() {
  const char* env = std::getenv("HOLOSCAN_SYNC_SOFTEN_MS");
  return env ? std::atoi(env) : 0;
}();

static inline void soften_spin() {
  if (g_sync_soften_ms <= 0) return;
  auto deadline = std::chrono::steady_clock::now() +
                  std::chrono::milliseconds(g_sync_soften_ms);
  while (std::chrono::steady_clock::now() < deadline) { /* busy */ }
}

// HOLOSCAN_MID_CPU_SPIN_MS=N => busy-spin N ms inside every MidOp::compute()
// BEFORE the kernel launch. Models CPU-bound preprocessing (NPP, decode, etc.)
// that runs serially under Greedy and in parallel across worker threads under
// the EventBasedScheduler. Default 0 = no spin.
static const int g_mid_cpu_spin_ms = []() {
  const char* env = std::getenv("HOLOSCAN_MID_CPU_SPIN_MS");
  return env ? std::atoi(env) : 0;
}();

// Mid3-specific spin: takes precedence over g_mid_cpu_spin_ms when set, and
// only affects Mid3 (op_id == kMid3). Used by 2d experiment to put CPU load
// on the critical path operator and break proportional partition's assumption.
static const int g_mid3_cpu_spin_ms = []() {
  const char* env = std::getenv("HOLOSCAN_MID3_CPU_SPIN_MS");
  return env ? std::atoi(env) : 0;
}();

static inline void mid_cpu_spin(MicroOpId op_id) {
  int spin = 0;
  if (g_mid3_cpu_spin_ms > 0 && op_id == MicroOpId::kMid3) {
    spin = g_mid3_cpu_spin_ms;
  } else if (g_mid_cpu_spin_ms > 0) {
    spin = g_mid_cpu_spin_ms;
  }
  if (spin <= 0) return;
  auto deadline = std::chrono::steady_clock::now() +
                  std::chrono::milliseconds(spin);
  while (std::chrono::steady_clock::now() < deadline) { /* busy */ }
}

// =============================================================================
// SourceOp — emits SyncEventData × 3 every tick. Launches a small kernel on
// its own stream so downstream Mids have something to cudaStreamWaitEvent on.
// =============================================================================
class SourceOp : public holoscan::Operator {
 public:
  HOLOSCAN_OPERATOR_FORWARD_ARGS(SourceOp)
  SourceOp() = default;

  void setup(holoscan::OperatorSpec& spec) override {
    spec.output<SyncEventData>("out0");
    spec.output<SyncEventData>("out1");
    spec.output<SyncEventData>("out2");
    spec.param(cuda_stream_pool_, "cuda_stream_pool", "CUDA Stream Pool",
               "Holoscan CudaStreamPool resource");
    spec.param(matrix_size_, "matrix_size", "Matrix Size", "NxN", 4096);
    spec.param(num_iterations_, "num_iterations", "Num Iterations", "iters per kernel", 100);
  }

  void start() override {
    N_ = matrix_size_.get();
    iters_ = num_iterations_.get();
    size_t bytes = static_cast<size_t>(N_) * N_ * sizeof(float);
    if (cudaMalloc(&dA_, bytes) != cudaSuccess) throw std::runtime_error("SourceOp cudaMalloc A");
    if (cudaMalloc(&dC_, sizeof(float)) != cudaSuccess) throw std::runtime_error("SourceOp cudaMalloc C");
    // Initialize A with zeros — content doesn't matter for the benchmark.
    cudaMemset(dA_, 0, bytes);
    // Pre-create a pool of cudaEvents — one per in-flight frame slot.
    // With QUEUE depth 1 and 3 fan-out ports, 4 events is generous.
    events_.resize(kEventPoolSize);
    for (auto& e : events_) {
      cudaEventCreateWithFlags(&e, cudaEventDisableTiming);
    }
  }

  void compute(holoscan::InputContext&, holoscan::OutputContext& op_output,
               holoscan::ExecutionContext& ctx) override {
    auto maybe_stream = ctx.allocate_cuda_stream(name());
    if (!maybe_stream) throw std::runtime_error("SourceOp: allocate_cuda_stream failed");
    cudaStream_t s = maybe_stream.value();

    nvtxRangePushA("Source::launch");
    launch_matrix_add(MicroOpId::kSource, N_, iters_, dA_, /*B*/nullptr, dC_,
                      static_cast<uint32_t>(tick_), s);
    nvtxRangePop();

    cudaEvent_t e = events_[tick_ % kEventPoolSize];
    cudaEventRecord(e, s);
    ++tick_;

    // Same event/stream is emitted on all 3 outputs — receivers each issue
    // cudaStreamWaitEvent on their own stream, which is safe to do from multiple
    // consumers (an event records once; many waiters are allowed).
    op_output.emit(SyncEventData(e, s, "Source"), "out0");
    op_output.emit(SyncEventData(e, s, "Source"), "out1");
    op_output.emit(SyncEventData(e, s, "Source"), "out2");
  }

  void stop() override {
    for (auto& e : events_) if (e) cudaEventDestroy(e);
    events_.clear();
    if (dA_) cudaFree(dA_);
    if (dC_) cudaFree(dC_);
    dA_ = nullptr; dC_ = nullptr;
  }

 private:
  static constexpr int kEventPoolSize = 4;
  holoscan::Parameter<std::shared_ptr<holoscan::CudaStreamPool>> cuda_stream_pool_;
  holoscan::Parameter<int> matrix_size_;
  holoscan::Parameter<int> num_iterations_;
  int N_{0};
  int iters_{0};
  float* dA_{nullptr};
  float* dC_{nullptr};
  std::vector<cudaEvent_t> events_;
  int tick_{0};
};

// =============================================================================
// MidOp — one input, one output. Waits on upstream event, launches its kernel,
// records its own event, emits SyncEventData downstream. Op_id picks the
// kernel symbol (Mid1/Mid2/Mid3) so nsys names them distinctly.
// =============================================================================
class MidOp : public holoscan::Operator {
 public:
  HOLOSCAN_OPERATOR_FORWARD_ARGS(MidOp)
  MidOp() = default;

  void setup(holoscan::OperatorSpec& spec) override {
    spec.input<SyncEventData>("in");
    spec.output<SyncEventData>("out");
    spec.param(cuda_stream_pool_, "cuda_stream_pool", "CUDA Stream Pool",
               "Holoscan CudaStreamPool resource");
    spec.param(matrix_size_, "matrix_size", "Matrix Size", "NxN", 12288);
    spec.param(num_iterations_, "num_iterations", "Num Iterations", "iters per kernel", 1500);
    spec.param(op_id_int_, "op_id", "Op Id", "2=Mid1, 3=Mid2, 4=Mid3", 2);
  }

  void start() override {
    N_ = matrix_size_.get();
    iters_ = num_iterations_.get();
    op_id_ = static_cast<MicroOpId>(op_id_int_.get());
    size_t bytes = static_cast<size_t>(N_) * N_ * sizeof(float);
    if (cudaMalloc(&dA_, bytes) != cudaSuccess) throw std::runtime_error("MidOp cudaMalloc A");
    if (cudaMalloc(&dC_, sizeof(float)) != cudaSuccess) throw std::runtime_error("MidOp cudaMalloc C");
    cudaMemset(dA_, 0, bytes);
    events_.resize(kEventPoolSize);
    for (auto& e : events_) cudaEventCreateWithFlags(&e, cudaEventDisableTiming);
  }

  // Virtual so BarrierMidOp can override and run the barrier protocol around it.
  virtual void compute(holoscan::InputContext& op_input, holoscan::OutputContext& op_output,
                       holoscan::ExecutionContext& ctx) override {
    auto recv = op_input.receive<SyncEventData>("in");
    if (!recv) throw std::runtime_error(name() + ": no SyncEventData on 'in'");
    SyncEventData in = recv.value();

    auto maybe_stream = ctx.allocate_cuda_stream(name());
    if (!maybe_stream) throw std::runtime_error(name() + ": allocate_cuda_stream failed");
    cudaStream_t s = maybe_stream.value();

    if (in.completion_event) {
      cudaStreamWaitEvent(s, in.completion_event, 0);
    }

    // CPU-bound preproc model: spin BEFORE kernel launch.
    // g_mid3_cpu_spin_ms (only Mid3) takes precedence over g_mid_cpu_spin_ms (all Mids).
    mid_cpu_spin(op_id_);

    // NVTX `<op>::launch` brackets the launch call so we can measure the
    // CPU-side launch start. Combined with the CUPTI kernel start_ts, this
    // gives us the queueing-delay metric used in paper §3.3.
    const char* launch_label = (op_id_ == MicroOpId::kMid1) ? "Mid1::launch"
                              : (op_id_ == MicroOpId::kMid2) ? "Mid2::launch"
                              : "Mid3::launch";
    nvtxRangePushA(launch_label);
    launch_matrix_add(op_id_, N_, iters_, dA_, /*B*/nullptr, dC_,
                      static_cast<uint32_t>(tick_), s);
    nvtxRangePop();

    cudaEvent_t e = events_[tick_ % kEventPoolSize];
    cudaEventRecord(e, s);
    ++tick_;

    op_output.emit(SyncEventData(e, s, name()), "out");
  }

  void stop() override {
    for (auto& e : events_) if (e) cudaEventDestroy(e);
    events_.clear();
    if (dA_) cudaFree(dA_);
    if (dC_) cudaFree(dC_);
    dA_ = nullptr; dC_ = nullptr;
  }

 protected:
  static constexpr int kEventPoolSize = 4;
  holoscan::Parameter<std::shared_ptr<holoscan::CudaStreamPool>> cuda_stream_pool_;
  holoscan::Parameter<int> matrix_size_;
  holoscan::Parameter<int> num_iterations_;
  holoscan::Parameter<int> op_id_int_;
  int N_{0};
  int iters_{0};
  MicroOpId op_id_{MicroOpId::kMid1};
  float* dA_{nullptr};
  float* dC_{nullptr};
  std::vector<cudaEvent_t> events_;
  int tick_{0};
};

// BarrierMidOp: identical to MidOp, but wraps compute() in the barrier protocol.
// Active only when HOLOSCAN_CONTENTION_BARRIER=1.
//
// The barrier fires at compute() EXIT (after kernel launch + event record + emit).
// This matches multiai_ultrasound's pattern (sync after FormatConverterOp::compute,
// after InferenceOp::compute, etc.) — the operator finishes its work, then waits
// at the barrier so the next tick begins lockstep across all 3 Mids.
class BarrierMidOp : public MidOp {
 public:
  HOLOSCAN_OPERATOR_FORWARD_ARGS_SUPER(BarrierMidOp, MidOp)
  BarrierMidOp() = default;

  void compute(holoscan::InputContext& op_input, holoscan::OutputContext& op_output,
               holoscan::ExecutionContext& ctx) override {
    if (g_contention_barrier) soften_spin();
    MidOp::compute(op_input, op_output, ctx);
    if (g_contention_barrier) g_compute_barrier.sync(barrier_tick_, ready_);
  }

 private:
  std::atomic<int> barrier_tick_{0};
  std::atomic<bool> ready_{false};
};

// =============================================================================
// SinkOp — fan-in with 3 input ports (in_0/in_1/in_2). Waits on all 3 events on
// its stream, launches its kernel, and synchronizes once at the end so the
// frame is fully complete before returning from compute().
// =============================================================================
class SinkOp : public holoscan::Operator {
 public:
  HOLOSCAN_OPERATOR_FORWARD_ARGS(SinkOp)
  SinkOp() = default;

  void setup(holoscan::OperatorSpec& spec) override {
    spec.input<SyncEventData>("in_0");
    spec.input<SyncEventData>("in_1");
    spec.input<SyncEventData>("in_2");
    spec.param(cuda_stream_pool_, "cuda_stream_pool", "CUDA Stream Pool",
               "Holoscan CudaStreamPool resource");
    spec.param(matrix_size_, "matrix_size", "Matrix Size", "NxN", 4096);
    spec.param(num_iterations_, "num_iterations", "Num Iterations", "iters per kernel", 100);
  }

  void start() override {
    N_ = matrix_size_.get();
    iters_ = num_iterations_.get();
    size_t bytes = static_cast<size_t>(N_) * N_ * sizeof(float);
    if (cudaMalloc(&dA_, bytes) != cudaSuccess) throw std::runtime_error("SinkOp cudaMalloc A");
    if (cudaMalloc(&dC_, sizeof(float)) != cudaSuccess) throw std::runtime_error("SinkOp cudaMalloc C");
    cudaMemset(dA_, 0, bytes);
  }

  void compute(holoscan::InputContext& op_input, holoscan::OutputContext&,
               holoscan::ExecutionContext& ctx) override {
    auto r0 = op_input.receive<SyncEventData>("in_0");
    auto r1 = op_input.receive<SyncEventData>("in_1");
    auto r2 = op_input.receive<SyncEventData>("in_2");
    if (!r0 || !r1 || !r2) throw std::runtime_error("SinkOp: missing input");

    auto maybe_stream = ctx.allocate_cuda_stream(name());
    if (!maybe_stream) throw std::runtime_error("SinkOp: allocate_cuda_stream failed");
    cudaStream_t s = maybe_stream.value();

    // Fan-in: wait on all 3 Mid events on our stream before launching.
    // (Bind references first so we're not chaining .value() through an
    // initializer_list of dangling temporaries.)
    const SyncEventData& d0 = r0.value();
    const SyncEventData& d1 = r1.value();
    const SyncEventData& d2 = r2.value();
    if (d0.completion_event) cudaStreamWaitEvent(s, d0.completion_event, 0);
    if (d1.completion_event) cudaStreamWaitEvent(s, d1.completion_event, 0);
    if (d2.completion_event) cudaStreamWaitEvent(s, d2.completion_event, 0);

    nvtxRangePushA("Sink::launch");
    launch_matrix_add(MicroOpId::kSink, N_, iters_, dA_, /*B*/nullptr, dC_,
                      static_cast<uint32_t>(tick_), s);
    nvtxRangePop();

    // Frame complete: synchronize so the tick boundary corresponds to GPU completion.
    cudaStreamSynchronize(s);
    ++tick_;
  }

  void stop() override {
    if (dA_) cudaFree(dA_);
    if (dC_) cudaFree(dC_);
    dA_ = nullptr; dC_ = nullptr;
  }

 private:
  holoscan::Parameter<std::shared_ptr<holoscan::CudaStreamPool>> cuda_stream_pool_;
  holoscan::Parameter<int> matrix_size_;
  holoscan::Parameter<int> num_iterations_;
  int N_{0};
  int iters_{0};
  float* dA_{nullptr};
  float* dC_{nullptr};
  int tick_{0};
};

// =============================================================================
// App
// =============================================================================
class App : public holoscan::Application {
 public:
  void compose() override {
    using namespace holoscan;

    // ---- Scheduler / pool sizing ----
    const char* sched_env = std::getenv("HOLOSCAN_SCHEDULER");
    bool use_event_scheduler = sched_env && std::string(sched_env) == "event_based";
    int pool_multiplier = use_event_scheduler ? 4 : 2;
    (void)pool_multiplier;  // currently unused — kept for symmetry with multiai

    const char* max_sz_env = std::getenv("HOLOSCAN_STREAM_MAX_SZ");
    uint32_t stream_max_sz = max_sz_env ? std::stoul(max_sz_env) : 0;

    // ---- Frame count for clean exit ----
    int replayer_count = 100;
    try { replayer_count = from_config("replayer_count").as<int>(); } catch (...) {}

    // ---- Green Context ----
    bool gc_off = true;
    try { gc_off = from_config("gc_disabled").as<bool>(); } catch (...) {}

    std::shared_ptr<CudaGreenContextPool> gc_pool;
    std::unordered_map<std::string, std::shared_ptr<CudaGreenContext>> green_contexts;

    // Sweep mode: GC_SWEEP_GROUPS=N → one shared partition of N*group_size SMs.
    // Mirrors multiai's behavior so the same sweep script works against this app
    // (unused in B1 smoke test, but the entry point is here).
    const char* sweep_env = std::getenv("GC_SWEEP_GROUPS");
    if (sweep_env) {
      // The packaged compute-capability 7.x/8.x layouts use two-SM groups.
      constexpr unsigned int group_size = 2;
      unsigned int sweep_groups = std::stoi(sweep_env);
      unsigned int sweep_sms = sweep_groups * group_size;
      gc_off = false;

      gc_pool = make_resource<CudaGreenContextPool>(
          "gc_pool",
          Arg("dev_id", 0),
          Arg("flags", 0U),
          Arg("num_partitions", 1U),
          Arg("sms_per_partition", std::vector<uint32_t>{sweep_sms}),
          Arg("default_context_index", -1),
          Arg("min_sm_size", 2U));
      auto shared_gc = make_resource<CudaGreenContext>("shared_gc", gc_pool, 0);

      for (const auto& n : {"Source", "Mid1", "Mid2", "Mid3", "Sink"}) {
        green_contexts[n] = shared_gc;
      }
      std::cout << "[GC-SWEEP] " << sweep_sms << " SMs shared across all 5 operators" << std::endl;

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
              << " replayer_count=" << replayer_count
              << " contention_barrier=" << (g_contention_barrier ? "ON" : "off")
              << " soften_ms=" << g_sync_soften_ms
              << std::endl;

    // ---- Per-op CudaStreamPool helper (GC-bound if enabled for that op) ----
    auto make_stream_pool = [&](const std::string& op_name) -> std::shared_ptr<CudaStreamPool> {
      if (!gc_off && green_contexts.count(op_name)) {
        return make_resource<CudaStreamPool>(
            op_name + "_sp", 0, 0, 0, 1, stream_max_sz, green_contexts[op_name]);
      }
      return make_resource<CudaStreamPool>(op_name + "_sp", 0, 0, 0, 1, stream_max_sz);
    };

    // ---- Operators ----
    auto source = make_operator<SourceOp>(
        "Source",
        Arg("matrix_size", 4096),
        Arg("num_iterations", 100),
        Arg("cuda_stream_pool") = make_stream_pool("Source"),
        make_condition<CountCondition>(replayer_count));

    auto mid1 = make_operator<BarrierMidOp>(
        "Mid1",
        Arg("matrix_size", 12288),
        Arg("num_iterations", 1500),
        Arg("op_id", static_cast<int>(MicroOpId::kMid1)),
        Arg("cuda_stream_pool") = make_stream_pool("Mid1"));
    auto mid2 = make_operator<BarrierMidOp>(
        "Mid2",
        Arg("matrix_size", 10240),
        Arg("num_iterations", 1500),
        Arg("op_id", static_cast<int>(MicroOpId::kMid2)),
        Arg("cuda_stream_pool") = make_stream_pool("Mid2"));
    auto mid3 = make_operator<BarrierMidOp>(
        "Mid3",
        Arg("matrix_size", 8192),
        Arg("num_iterations", 1500),
        Arg("op_id", static_cast<int>(MicroOpId::kMid3)),
        Arg("cuda_stream_pool") = make_stream_pool("Mid3"));

    auto sink = make_operator<SinkOp>(
        "Sink",
        Arg("matrix_size", 4096),
        Arg("num_iterations", 100),
        Arg("cuda_stream_pool") = make_stream_pool("Sink"));

    // ---- Flows ----
    add_flow(source, mid1, {{"out0", "in"}});
    add_flow(source, mid2, {{"out1", "in"}});
    add_flow(source, mid3, {{"out2", "in"}});

    add_flow(mid1, sink, {{"out", "in_0"}});
    add_flow(mid2, sink, {{"out", "in_1"}});
    add_flow(mid3, sink, {{"out", "in_2"}});

    if (g_contention_barrier) {
      std::cout << "[CONTENTION] Barrier target=" << ComputeBarrier::TARGET
                << " (3 Mid ops) warmup=" << ComputeBarrier::WARMUP_TICKS
                << " ticks/op" << std::endl;
    }
  }
};

bool parse_arguments(int argc, char** argv, std::string& config_name) {
  static struct option long_options[] = {{0, 0, 0, 0}};
  while (int c = getopt_long(argc, argv, "", long_options, NULL)) {
    if (c == -1 || c == '?') break;
  }
  if (optind < argc) { config_name = argv[optind++]; }
  return true;
}

int main(int argc, char** argv) {
  auto app = holoscan::make_application<App>();

  std::string config_name;
  if (!parse_arguments(argc, argv, config_name)) return 1;

  if (!config_name.empty()) {
    app->config(config_name);
  } else {
    auto config_path = std::filesystem::canonical(argv[0]).parent_path();
    config_path += "/default.yaml";
    app->config(config_path.string());
  }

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
  } else {
    std::cout << "[INFO] Using GreedyScheduler (default)" << std::endl;
  }

  app->run();
  return 0;
}
