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

#include <atomic>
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
#include <cuda_runtime.h>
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
    if (g_contention_barrier) soften_spin();
    FormatConverterOp::compute(op_input, op_output, ctx);
    if (g_contention_barrier) g_compute_barrier.sync(tick_count_, ready_);
    maybe_sync_device();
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
    maybe_sync_device();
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
    maybe_sync_device();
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
    if (g_contention_barrier) g_compute_barrier.sync(tick_count_, ready_);
    maybe_sync_device();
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
#ifdef AJA_SOURCE
      source = make_operator<ops::AJASourceOp>("aja", from_config("aja"));
#else
      throw std::runtime_error("This experiment snapshot was built without AJA support");
#endif
    } else {
      source = make_operator<ops::VideoStreamReplayerOp>(
          "replayer", from_config("replayer"), Arg("directory", datapath));
#if HOLOSCAN_VERSION >= 20600
      // Use PinnedHostAllocator so the GXF serializer's cudaMemcpy goes to pinned host memory
      // (CUDA UVA treats it as H2H copy — no implicit sync on default stream).
      // The replayer's cuda_stream_pool enables async H2D copy on its own non-default stream.
      source->add_arg(Arg("allocator",
                          make_resource<PinnedHostAllocator>("replayer_pinned_allocator")));
      source->add_arg(Arg("cuda_stream_pool", make_stream_pool("replayer")));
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

  app->run();

  return 0;
}
