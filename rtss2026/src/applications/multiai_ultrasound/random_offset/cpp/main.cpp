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
#include <sched.h>

#include <atomic>
#include <array>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string_view>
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
#include <cuda_runtime.h>
#include <nvtx3/nvToolsExt.h>
#include <holoscan/core/resources/gxf/cuda_green_context.hpp>
#include <holoscan/core/resources/gxf/cuda_green_context_pool.hpp>
#include <holoscan/core/resources/gxf/cuda_stream_pool.hpp>

#include "pinned_host_allocator/holoscan_pinned_host_allocator.hpp"

#define HOLOSCAN_VERSION \
  (HOLOSCAN_VERSION_MAJOR * 10000 + HOLOSCAN_VERSION_MINOR * 100 + HOLOSCAN_VERSION_PATCH)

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

// === Seeded per-invocation launch offsets ===
//
// After warmup, all eight measured operators meet at a barrier after compute().
// Publishing output before waiting lets downstream operators run and reach the
// same barrier. Its release anchors the random delay before each operator's next
// compute().

static constexpr int kMeasuredOperatorCount = 8;
static constexpr int kWarmupTicks = 60;
static const bool g_random_offset_enabled =
    std::getenv("HOLOSCAN_RANDOM_OFFSET_ENABLE") != nullptr;

// HOLOSCAN_SYNC_SOFTEN_MS=N adds the historical CPU-contention busy spin before
// each measured compute. Default 0 disables it.
static const int g_sync_soften_ms = []() {
  const char* env = std::getenv("HOLOSCAN_SYNC_SOFTEN_MS");
  return env ? std::atoi(env) : 0;
}();

static const uint64_t g_random_seed = []() {
  const char* env = std::getenv("HOLOSCAN_RANDOM_OFFSET_SEED");
  return env ? std::strtoull(env, nullptr, 10) : 0ULL;
}();

static const uint64_t g_random_offset_max_us = []() {
  const char* env = std::getenv("HOLOSCAN_RANDOM_OFFSET_MAX_US");
  return env ? std::strtoull(env, nullptr, 10) : 0ULL;
}();

static const bool g_random_offset_configured =
    std::getenv("HOLOSCAN_RANDOM_OFFSET_MAX_US") != nullptr;

static const uint64_t g_random_offset_min_us = []() {
  const char* env = std::getenv("HOLOSCAN_RANDOM_OFFSET_MIN_US");
  return env ? std::strtoull(env, nullptr, 10) : 0ULL;
}();

static constexpr std::array<std::string_view, kMeasuredOperatorCount> kMeasuredOps = {
    "plax_cham_pre", "aortic_ste_pre", "b_mode_pers_pre", "plax_inference",
    "aortic_inference", "bmode_inference", "multiai_postprocessor", "holoviz"};

class PostComputeBarrier {
 public:
  void register_ready() {
    std::lock_guard<std::mutex> lock(mutex_);
    ++ready_;
    if (ready_ == kMeasuredOperatorCount) {
      active_ = true;
      std::cout << "[BARRIER] All " << kMeasuredOperatorCount
                << " operators ready after warmup" << std::endl;
    }
  }

  std::optional<uint64_t> arrive(std::string_view op_name) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!active_) return std::nullopt;

    const uint64_t round = generation_;
    std::ostringstream arrival_label;
    arrival_label << "random_offset.barrier_arrive op=" << op_name << " round=" << round;
    nvtxMarkA(arrival_label.str().c_str());

    ++arrived_;
    if (arrived_ == kMeasuredOperatorCount) {
      std::ostringstream release_label;
      release_label << "random_offset.barrier_release round=" << round;
      nvtxMarkA(release_label.str().c_str());
      arrived_ = 0;
      ++generation_;
      condition_.notify_all();
    }
    return round;
  }

  bool wait(uint64_t round, std::string_view op_name) {
    std::unique_lock<std::mutex> lock(mutex_);
    if (generation_ > round) return true;
    if (!active_) return false;

    std::ostringstream wait_label;
    wait_label << "random_offset.barrier_wait op=" << op_name << " round=" << round;
    nvtxRangePushA(wait_label.str().c_str());
    if (!condition_.wait_for(lock, std::chrono::seconds(3), [&]() {
          return generation_ > round || !active_;
        })) {
      active_ = false;
      arrived_ = 0;
      ++generation_;
      condition_.notify_all();
      nvtxRangePop();
      return false;
    }

    const bool released = active_;
    nvtxRangePop();
    return released;
  }

 private:
  std::mutex mutex_;
  std::condition_variable condition_;
  int arrived_{0};
  int ready_{0};
  uint64_t generation_{0};
  bool active_{false};
};

static PostComputeBarrier g_post_compute_barrier;

static int operator_id(std::string_view name) {
  for (size_t i = 0; i < kMeasuredOps.size(); ++i) {
    if (kMeasuredOps[i] == name) return static_cast<int>(i);
  }
  throw std::runtime_error("random-offset wrapper has unknown operator name: " +
                           std::string(name));
}

// SplitMix64 is used as a counter-based PRNG. The mapping depends only on
// (run seed, release round, operator id), never on thread arrival order.
static uint64_t splitmix64(uint64_t x) {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

static uint64_t offset_us_for(uint64_t round, int op_id) {
  if (!g_random_offset_configured) {
    throw std::runtime_error("HOLOSCAN_RANDOM_OFFSET_MAX_US is required");
  }
  const uint64_t counter = g_random_seed ^ (round * 0xd2b74407b1ce6e93ULL) ^
                           (static_cast<uint64_t>(op_id) * 0xca5a826395121157ULL);
  if (g_random_offset_max_us < g_random_offset_min_us) {
    throw std::runtime_error("random offset maximum is smaller than minimum");
  }
  const uint64_t span = g_random_offset_max_us - g_random_offset_min_us + 1;
  return g_random_offset_min_us + (span == 0 ? splitmix64(counter)
                                             : splitmix64(counter) % span);
}

static void wait_offset_us(uint64_t delay_us) {
  const auto deadline = std::chrono::steady_clock::now() +
                        std::chrono::microseconds(delay_us);
  std::this_thread::sleep_until(deadline);
}

struct RandomOffsetState {
  int completed_ticks{0};
  bool ready{false};
  std::optional<uint64_t> pending_round;
  std::optional<uint64_t> round;
};

static void begin_random_offset(RandomOffsetState& state, std::string_view op_name) {
  if (!g_random_offset_enabled || !state.pending_round) {
    state.round.reset();
    return;
  }
  state.round = state.pending_round;
  state.pending_round.reset();
  if (!g_post_compute_barrier.wait(*state.round, op_name)) {
    state.round.reset();
    return;
  }
  const int id = operator_id(op_name);
  const uint64_t round = *state.round;
  const uint64_t offset_us = offset_us_for(round, id);
  const int invocation_cpu = sched_getcpu();
  std::ostringstream invocation_label;
  invocation_label << "random_offset.invocation_entry op=" << op_name << " op_id=" << id
                   << " round=" << round << " requested_offset_us=" << offset_us
                   << " seed=" << g_random_seed << " cpu=" << invocation_cpu;
  nvtxMarkA(invocation_label.str().c_str());
  std::ostringstream wait_label;
  wait_label << "random_offset.offset_wait op=" << op_name << " op_id=" << id
             << " round=" << round << " requested_offset_us=" << offset_us;
  nvtxRangePushA(wait_label.str().c_str());
  wait_offset_us(offset_us);
  nvtxRangePop();
  const int compute_cpu = sched_getcpu();
  std::ostringstream entry_label;
  entry_label << "random_offset.compute_entry op=" << op_name << " op_id=" << id
              << " round=" << round << " requested_offset_us=" << offset_us
              << " cpu=" << compute_cpu;
  nvtxMarkA(entry_label.str().c_str());
}

static void end_random_offset(RandomOffsetState& state, std::string_view op_name) {
  ++state.completed_ticks;
  if (!g_random_offset_enabled) return;
  // Register one completion before the warmup ends. The following completion
  // records this operator's first barrier arrival, so random offsets still
  // begin only after kWarmupTicks unmodified computes.
  if (!state.ready && state.completed_ticks >= kWarmupTicks - 1) {
    state.ready = true;
    g_post_compute_barrier.register_ready();
    return;
  }
  if (!state.ready) return;
  state.pending_round = g_post_compute_barrier.arrive(op_name);
}

static std::string measured_compute_label(const RandomOffsetState& state,
                                          std::string_view op_name) {
  std::ostringstream label;
  label << "random_offset.compute op=" << op_name;
  if (state.round) {
    const int id = operator_id(op_name);
    label << " op_id=" << id << " round=" << *state.round
          << " requested_offset_us=" << offset_us_for(*state.round, id)
          << " cpu=" << sched_getcpu();
  } else {
    label << " warmup=1";
  }
  return label.str();
}

// Busy-spin for HOLOSCAN_SYNC_SOFTEN_MS milliseconds (CPU hot, no sleep).
static inline void soften_spin() {
  if (g_sync_soften_ms <= 0) return;
  auto deadline = std::chrono::steady_clock::now() +
                  std::chrono::milliseconds(g_sync_soften_ms);
  while (std::chrono::steady_clock::now() < deadline) {
    // busy spin
  }
}

// HOLOSCAN_SYNC_DEVICE_AT_OP_END=1 → call cudaDeviceSynchronize at the end of
// each barrier wrapper's compute(). For SWEEP MODE measurement only: Greedy
// serializes CPU dispatch but async streams keep GPU work concurrent across
// ops, polluting per-op kernel-time measurements. Forcing a device drain
// between ops gives clean isolated per-op timing at the cost of CPU stall
// per frame. Not for production use.
static const bool g_sync_device_at_op_end = []() {
  const char* env = std::getenv("HOLOSCAN_SYNC_DEVICE_AT_OP_END");
  return env && std::atoi(env) != 0;
}();

static inline void maybe_sync_device() {
  if (g_sync_device_at_op_end) cudaDeviceSynchronize();
}

class BarrierFormatConverterOp : public holoscan::ops::FormatConverterOp {
 public:
  HOLOSCAN_OPERATOR_FORWARD_ARGS_SUPER(BarrierFormatConverterOp, holoscan::ops::FormatConverterOp)
  BarrierFormatConverterOp() = default;
  void compute(holoscan::InputContext& op_input, holoscan::OutputContext& op_output,
               holoscan::ExecutionContext& ctx) override {
    const auto op_name = name();
    begin_random_offset(state_, op_name);
    const auto label = measured_compute_label(state_, op_name);
    nvtxRangePushA(label.c_str());
    if (g_random_offset_enabled) soften_spin();
    FormatConverterOp::compute(op_input, op_output, ctx);
    nvtxRangePop();
    end_random_offset(state_, op_name);
    maybe_sync_device();
  }
 private:
  RandomOffsetState state_;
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
    const auto op_name = name();
    begin_random_offset(state_, op_name);
    const auto label = measured_compute_label(state_, op_name);
    nvtxRangePushA(label.c_str());
    if (g_random_offset_enabled) soften_spin();
    InferenceOp::compute(op_input, op_output, ctx);
    nvtxRangePop();
    end_random_offset(state_, op_name);
    maybe_sync_device();
  }
 private:
  RandomOffsetState state_;
};

class BarrierPostprocessorOp : public holoscan::ops::InferenceProcessorOp {
 public:
  HOLOSCAN_OPERATOR_FORWARD_ARGS_SUPER(BarrierPostprocessorOp, holoscan::ops::InferenceProcessorOp)
  BarrierPostprocessorOp() = default;
  void compute(holoscan::InputContext& op_input, holoscan::OutputContext& op_output,
               holoscan::ExecutionContext& ctx) override {
    const auto op_name = name();
    begin_random_offset(state_, op_name);
    const auto label = measured_compute_label(state_, op_name);
    nvtxRangePushA(label.c_str());
    if (g_random_offset_enabled) soften_spin();
    InferenceProcessorOp::compute(op_input, op_output, ctx);
    nvtxRangePop();
    end_random_offset(state_, op_name);
    maybe_sync_device();
  }
 private:
  RandomOffsetState state_;
};

class BarrierHolovizOp : public holoscan::ops::HolovizOp {
 public:
  HOLOSCAN_OPERATOR_FORWARD_ARGS_SUPER(BarrierHolovizOp, holoscan::ops::HolovizOp)
  BarrierHolovizOp() = default;
  void compute(holoscan::InputContext& op_input, holoscan::OutputContext& op_output,
               holoscan::ExecutionContext& ctx) override {
    const auto op_name = name();
    begin_random_offset(state_, op_name);
    const auto label = measured_compute_label(state_, op_name);
    nvtxRangePushA(label.c_str());
    if (g_random_offset_enabled) soften_spin();
    HolovizOp::compute(op_input, op_output, ctx);
    nvtxRangePop();
    end_random_offset(state_, op_name);
    maybe_sync_device();
  }
 private:
  RandomOffsetState state_;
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

    // Sweep mode: GC_SWEEP_GROUPS=N creates one shared partition of N*group_size SMs
    const char* sweep_env = std::getenv("GC_SWEEP_GROUPS");

    if (sweep_env) {
      // The packaged compute-capability 7.x/8.x layouts use two-SM groups.
      // Sweep mode works with an nGC config which has no policy section.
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

      for (const auto& name : {"plax_cham_pre", "aortic_ste_pre", "b_mode_pers_pre",
                                "plax_inference", "aortic_inference", "bmode_inference",
                                "multiai_postprocessor", "visualizer_icardio", "holoviz"}) {
        green_contexts[name] = shared_gc;
      }

      std::cout << "[GC-SWEEP] " << sweep_sms << " SMs shared across all operators" << std::endl;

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
              << " random_offsets=" << (g_random_offset_enabled ? "ON" : "off")
              << " random_offset_seed=" << g_random_seed
              << " random_offset_min_us=" << g_random_offset_min_us
              << " random_offset_max_us=" << g_random_offset_max_us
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
#ifdef AJA_SOURCE
      source = make_operator<ops::AJASourceOp>("aja", from_config("aja"));
#else
      throw std::runtime_error("This experiment snapshot was built without AJA support");
#endif
    } else {
#if HOLOSCAN_VERSION >= 20600
      // Use PinnedHostAllocator so the GXF serializer's cudaMemcpy goes to pinned host memory
      // (CUDA UVA treats it as H2H copy — no implicit sync on default stream).
      // The replayer's cuda_stream_pool enables async H2D copy on its own non-default stream.
      source = make_operator<ops::VideoStreamReplayerOp>(
          "replayer", from_config("replayer"), Arg("directory", datapath),
          Arg("allocator", make_resource<PinnedHostAllocator>("replayer_pinned_allocator")),
          Arg("cuda_stream_pool") = make_stream_pool("replayer"));
#else
      source = make_operator<ops::VideoStreamReplayerOp>(
          "replayer", from_config("replayer"), Arg("directory", datapath));
#endif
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
      // Seeded offsets perturb the CUDA launch phase of each operator invocation.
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

      if (g_random_offset_enabled) {
        std::cout << "[RANDOM_OFFSET] per-invocation offsets for "
                  << kMeasuredOperatorCount << " operators; warmup="
                  << kWarmupTicks << " ticks/op" << std::endl;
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

  app->run();

  return 0;
}
