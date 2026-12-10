#pragma once

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <thread>

#include <holoscan/core/resources/gxf/cuda_green_context_pool.hpp>

namespace gc_review {

struct MemoryHammerStats {
  std::string hammer_protocol = "persistent_triad_v1";
  uint32_t active_kernel_launches = 0;
  uint64_t iterations = 0;
  uint64_t bytes_per_iteration = 0;
  uint64_t bytes_processed = 0;
  uint64_t logical_bytes_moved = 0;
  double active_seconds = 0.0;
  double bandwidth_gbps = 0.0;
  uint32_t resident_blocks_per_sm = 0;
  uint32_t grid_x = 0;
  uint32_t block_x = 0;
  uint32_t device_sms = 0;
  uint32_t target_sms = 0;
  uint32_t hammer_sms = 0;
  uint32_t default_sms = 0;
  size_t array_bytes = 0;
  int64_t active_start_unix_ns = 0;
  int64_t active_end_unix_ns = 0;
  bool completed = false;
  std::string failure;
};

// Runs a plain CUDA streaming kernel on a stream created from a dedicated
// Green Context. This service has no Holoscan ports and is not part of the DAG.
class MemoryHammer {
 public:
  MemoryHammer() = default;
  ~MemoryHammer();

  MemoryHammer(const MemoryHammer&) = delete;
  MemoryHammer& operator=(const MemoryHammer&) = delete;

  void start(const std::shared_ptr<holoscan::CudaGreenContextPool>& green_context_pool,
             uint32_t hammer_partition_index,
             uint32_t expected_target_sms,
             uint32_t expected_hammer_sms,
             uint32_t expected_default_sms);
  void stop();
  const MemoryHammerStats& stats() const { return stats_; }

 private:
  [[noreturn]] void fatal_exit(const std::string& failure);
  void worker_main(CUgreenCtx green_context, CUcontext cuda_context,
                   uint32_t partition_sms,
                   size_t array_bytes, unsigned int warmup_batches,
                   unsigned int launches_per_batch);
  void write_stats() const;

  std::thread worker_;
  std::atomic<bool> stop_requested_{false};
  std::atomic<uint32_t*> mapped_stop_flag_{nullptr};
  mutable std::mutex mutex_;
  std::condition_variable ready_cv_;
  std::condition_variable stop_cv_;
  std::condition_variable worker_done_cv_;
  bool ready_ = false;
  bool worker_done_ = true;
  std::string failure_;
  mutable bool stats_written_ = false;
  MemoryHammerStats stats_;
};

}  // namespace gc_review
