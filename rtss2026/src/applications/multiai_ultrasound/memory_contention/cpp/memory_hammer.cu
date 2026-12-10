#include "memory_hammer.hpp"

#include <cuda/atomic>
#include <cuda.h>
#include <cuda_runtime.h>
#include <nvtx3/nvToolsExt.h>

#include <chrono>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <thread>

namespace gc_review {
namespace {

constexpr size_t kDefaultArrayMiB = 256;
constexpr unsigned int kDefaultWarmupBatches = 16;
constexpr unsigned int kDefaultLaunchesPerBatch = 8;
constexpr unsigned int kThreadsPerBlock = 256;
// Each poll is separated by at most this many coalesced grid-stride chunks.
// At the largest partition this is less than one array pass; at small
// partitions it is only a few MiB of memory traffic.
constexpr unsigned int kStopPollRounds = 32;

struct alignas(64) HammerControl {
  uint32_t stop;
  uint8_t stop_padding[60];
  alignas(64) uint32_t ready;
  uint8_t ready_padding[60];
  alignas(64) uint32_t stopped;
  uint8_t stopped_padding[60];
};

struct HammerDeviceCounters {
  unsigned long long processed_vectors;
  uint32_t blocks_started;
  uint32_t blocks_stopped;
};

static_assert(sizeof(HammerControl) == 192, "mapped hammer control layout changed");

// The mapped control words are accessed by both CPU and GPU. Use the same
// CUDA system-scope atomic contract on both sides; mixing GCC host atomics with
// CUDA atomics does not establish a single cross-system synchronization model.
__host__ __device__ inline uint32_t system_atomic_load_acquire(uint32_t* value) {
  cuda::atomic_ref<uint32_t, cuda::thread_scope_system> ref(*value);
  return ref.load(cuda::memory_order_acquire);
}

__host__ __device__ inline void system_atomic_store_release(uint32_t* value,
                                                            uint32_t desired) {
  cuda::atomic_ref<uint32_t, cuda::thread_scope_system> ref(*value);
  ref.store(desired, cuda::memory_order_release);
}

void check_cuda(cudaError_t result, const char* operation) {
  if (result != cudaSuccess) {
    throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(result));
  }
}

void check_driver(CUresult result, const char* operation) {
  if (result != CUDA_SUCCESS) {
    const char* name = nullptr;
    const char* message = nullptr;
    cuGetErrorName(result, &name);
    cuGetErrorString(result, &message);
    throw std::runtime_error(std::string(operation) + ": " +
                             (name ? name : "unknown") + " (" +
                             (message ? message : "no description") + ")");
  }
}

unsigned int env_uint(const char* name, unsigned int fallback) {
  const char* value = std::getenv(name);
  if (!value || !*value) return fallback;
  const unsigned long parsed = std::stoul(value);
  if (parsed == 0) throw std::runtime_error(std::string(name) + " must be positive");
  return static_cast<unsigned int>(parsed);
}

__device__ __forceinline__ uint32_t mix_index(uint32_t value) {
  value ^= value >> 16;
  value *= 0x7feb352dU;
  value ^= value >> 15;
  value *= 0x846ca68bU;
  value ^= value >> 16;
  return value;
}

__device__ __forceinline__ float hash_float(uint32_t index, uint32_t salt) {
  // Deterministic finite values in [1, 2), with index-dependent mantissas.
  return __uint_as_float(0x3f800000U | (mix_index(index ^ salt) >> 9));
}

__global__ void memory_hammer_initialize(float4* a, float4* b, float4* c,
                                         size_t elements) {
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < elements; i += stride) {
    const uint32_t index = static_cast<uint32_t>(i);
    a[i] = make_float4(hash_float(index * 4U + 0U, 0x243f6a88U),
                       hash_float(index * 4U + 1U, 0x85a308d3U),
                       hash_float(index * 4U + 2U, 0x13198a2eU),
                       hash_float(index * 4U + 3U, 0x03707344U));
    b[i] = make_float4(hash_float(index * 4U + 0U, 0xa4093822U),
                       hash_float(index * 4U + 1U, 0x299f31d0U),
                       hash_float(index * 4U + 2U, 0x082efa98U),
                       hash_float(index * 4U + 3U, 0xec4e6c89U));
    c[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  }
}

// A STREAM-like triad. Each element causes two global reads and one global
// write. float4 accesses keep requests naturally aligned and coalesced.
__global__ void memory_hammer_triad(const float4* __restrict__ a,
                                    const float4* __restrict__ b,
                                    float4* __restrict__ c,
                                    size_t elements, float scalar) {
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < elements; i += stride) {
    const float4 av = a[i];
    const float4 bv = b[i];
    c[i] = make_float4(av.x + scalar * bv.x,
                       av.y + scalar * bv.y,
                       av.z + scalar * bv.z,
                       av.w + scalar * bv.w);
  }
}

// One launch remains resident for the complete measured interval. The grid is
// occupancy-sized by the host so every block can be resident concurrently;
// this matters because persistent blocks do not retire and make room for
// unscheduled blocks. Each resident block repeatedly walks its disjoint part
// of all three arrays. A system-scope atomic load observes the mapped host stop
// flag without requiring the host worker to enter CUDA while measurement is
// active.
__global__ void memory_hammer_triad_persistent(
    const float4* __restrict__ a, const float4* __restrict__ b,
    float4* __restrict__ c, size_t elements, float scalar,
    uint32_t* mapped_stop, uint32_t* mapped_ready, uint32_t* mapped_stopped,
    HammerDeviceCounters* counters) {
  __shared__ uint32_t block_stop;
  __shared__ unsigned long long block_counts[kThreadsPerBlock];

  const size_t grid_stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  const size_t block_start = static_cast<size_t>(blockIdx.x) * blockDim.x;
  unsigned long long local_vectors = 0;
  unsigned long long pass = 0;
  bool should_stop = false;
  bool start_published = false;

  while (!should_stop) {
    // Vary every full pass without adding memory traffic. This state and the
    // scalar stay in registers; logical accounting remains exactly two reads
    // plus one write for each processed float4.
    const float pass_scalar =
        scalar + static_cast<float>(pass & 1023ULL) * 0x1.0p-20f;
    unsigned int round = 0;
    for (size_t base = block_start; base < elements;
         base += grid_stride, ++round) {
      if ((round % kStopPollRounds) == 0) {
        if (threadIdx.x == 0) {
          block_stop = system_atomic_load_acquire(mapped_stop);
        }
        __syncthreads();
        if (block_stop != 0) {
          should_stop = true;
          break;
        }
      }

      const size_t i = base + threadIdx.x;
      if (i < elements) {
        const float4 av = a[i];
        const float4 bv = b[i];
        c[i] = make_float4(av.x + pass_scalar * bv.x,
                           av.y + pass_scalar * bv.y,
                           av.z + pass_scalar * bv.z,
                           av.w + pass_scalar * bv.w);
        ++local_vectors;
      }

      // Publish ready only after every resident block has completed real
      // triad traffic. The system fence places those global accesses before
      // the mapped system-scope startup counter.
      if (!start_published) {
        __syncthreads();
        if (threadIdx.x == 0) {
          __threadfence_system();
          const uint32_t prior = atomicAdd(&counters->blocks_started, 1U);
          if (prior + 1 == gridDim.x) {
            system_atomic_store_release(mapped_ready, 1U);
          }
        }
        __syncthreads();
        start_published = true;
      }
    }
    ++pass;
  }

  // One global atomic per resident block, only as the kernel exits. This
  // counter gives an exact logical byte count without any active-phase API.
  block_counts[threadIdx.x] = local_vectors;
  __syncthreads();
  for (unsigned int offset = blockDim.x / 2; offset != 0; offset /= 2) {
    if (threadIdx.x < offset) {
      block_counts[threadIdx.x] += block_counts[threadIdx.x + offset];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    atomicAdd(&counters->processed_vectors, block_counts[0]);
    const uint32_t prior = atomicAdd(&counters->blocks_stopped, 1U);
    __threadfence_system();
    if (prior + 1 == gridDim.x) {
      system_atomic_store_release(mapped_stopped, 1U);
    }
  }
}

}  // namespace

MemoryHammer::~MemoryHammer() {
  try {
    stop();
  } catch (...) {
  }
}

void MemoryHammer::start(
    const std::shared_ptr<holoscan::CudaGreenContextPool>& green_context_pool,
    uint32_t hammer_partition_index,
    uint32_t expected_target_sms,
    uint32_t expected_hammer_sms,
    uint32_t expected_default_sms) {
  if (!green_context_pool || !green_context_pool->get()) {
    throw std::runtime_error("Green Context pool is not initialized");
  }
  if (expected_hammer_sms == 0) {
    throw std::runtime_error("hammer partition must contain at least one SM");
  }

  const size_t array_bytes =
      static_cast<size_t>(env_uint("GC_HAMMER_ARRAY_MIB", kDefaultArrayMiB)) * 1024 * 1024;
  const unsigned int warmup_batches =
      env_uint("GC_HAMMER_WARMUP_BATCHES", kDefaultWarmupBatches);
  const unsigned int launches_per_batch =
      env_uint("GC_HAMMER_LAUNCHES_PER_BATCH", kDefaultLaunchesPerBatch);

  stop_requested_.store(false, std::memory_order_release);
  mapped_stop_flag_.store(nullptr, std::memory_order_release);
  {
    std::lock_guard<std::mutex> lock(mutex_);
    ready_ = false;
    worker_done_ = false;
    failure_.clear();
    stats_ = {};
    stats_written_ = false;
  }

  auto target_sms = green_context_pool->get()->getPartitionSms(1);
  auto hammer_sms = green_context_pool->get()->getPartitionSms(hammer_partition_index);
  auto device_sms = green_context_pool->get()->getDeviceTotalSms(0);
  if (!target_sms || !hammer_sms || !device_sms) {
    throw std::runtime_error("cannot query measured Green Context SM counts");
  }
  if (target_sms.value() != expected_target_sms ||
      hammer_sms.value() != expected_hammer_sms ||
      device_sms.value() != expected_target_sms + expected_hammer_sms + expected_default_sms) {
    throw std::runtime_error(
        "measured Green Context SM counts do not match requested target/hammer/default split");
  }
  {
    std::lock_guard<std::mutex> lock(mutex_);
    stats_.device_sms = device_sms.value();
    stats_.target_sms = target_sms.value();
    stats_.hammer_sms = hammer_sms.value();
    stats_.default_sms = device_sms.value() - target_sms.value() - hammer_sms.value();
  }

  auto green_expected = green_context_pool->get()->getGreenContext(hammer_partition_index);
  if (!green_expected) throw std::runtime_error("cannot obtain hammer CUgreenCtx from pool");
  auto context_expected = green_context_pool->get()->getCudaContext(hammer_partition_index);
  if (!context_expected) throw std::runtime_error("cannot obtain hammer CUcontext from pool");

  worker_ = std::thread(&MemoryHammer::worker_main, this, green_expected.value(),
                        context_expected.value(), hammer_sms.value(), array_bytes, warmup_batches,
                        launches_per_batch);

  std::unique_lock<std::mutex> lock(mutex_);
  const auto timeout = std::chrono::seconds(env_uint("GC_HAMMER_READY_TIMEOUT_S", 120));
  if (!ready_cv_.wait_for(lock, timeout, [this] { return ready_ || !failure_.empty(); })) {
    lock.unlock();
    stop();
    throw std::runtime_error("memory hammer did not become ready before timeout");
  }
  if (!failure_.empty()) {
    const std::string failure = failure_;
    lock.unlock();
    stop();
    throw std::runtime_error("memory hammer startup failed: " + failure);
  }
}

[[noreturn]] void MemoryHammer::fatal_exit(const std::string& failure) {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    failure_ = failure;
    stats_.failure = failure;
    stats_.completed = false;
  }
  std::cerr << "[MEMORY-HAMMER] fatal: " << failure << std::endl;
  write_stats();
  // One process represents one profile. Exiting nonzero is safer than either
  // detaching a CUDA-owning thread or entering another potentially unbounded
  // driver call after a bounded shutdown deadline has expired.
  std::_Exit(EXIT_FAILURE);
}

void MemoryHammer::stop() {
  stop_requested_.store(true, std::memory_order_release);
  if (uint32_t* stop = mapped_stop_flag_.load(std::memory_order_acquire)) {
    system_atomic_store_release(stop, 1);
  }
  stop_cv_.notify_all();
  if (worker_.joinable()) {
    const auto timeout = std::chrono::seconds(env_uint("GC_HAMMER_STOP_TIMEOUT_S", 30));
    std::unique_lock<std::mutex> lock(mutex_);
    if (!worker_done_cv_.wait_for(lock, timeout, [this] { return worker_done_; })) {
      lock.unlock();
      fatal_exit("memory hammer worker did not complete before bounded stop timeout");
    }
    lock.unlock();
    worker_.join();
  }
  write_stats();
  std::lock_guard<std::mutex> lock(mutex_);
  if (!failure_.empty()) {
    throw std::runtime_error("memory hammer worker failed: " + failure_);
  }
  if (!stats_.completed) {
    throw std::runtime_error("memory hammer stopped without a complete active interval");
  }
}

void MemoryHammer::worker_main(CUgreenCtx green_context, CUcontext cuda_context,
                               uint32_t partition_sms, size_t array_bytes,
                               unsigned int warmup_batches,
                               unsigned int launches_per_batch) {
  CUstream driver_stream = nullptr;
  float4* a = nullptr;
  float4* b = nullptr;
  float4* c = nullptr;
  cudaEvent_t first_event = nullptr;
  cudaEvent_t last_event = nullptr;
  HammerControl* host_control = nullptr;
  HammerControl* device_control = nullptr;
  HammerDeviceCounters* device_counters = nullptr;
  bool context_pushed = false;
  bool active_range = false;
  bool persistent_kernel_running = false;
  bool active_work_succeeded = false;

  try {
    check_driver(cuCtxPushCurrent(cuda_context), "cuCtxPushCurrent");
    context_pushed = true;
    check_driver(cuGreenCtxStreamCreate(&driver_stream, green_context,
                                        CU_STREAM_NON_BLOCKING, 0),
                 "cuGreenCtxStreamCreate");
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(driver_stream);

    array_bytes -= array_bytes % sizeof(float4);
    const size_t elements = array_bytes / sizeof(float4);
    check_cuda(cudaMalloc(&a, array_bytes), "cudaMalloc(a)");
    check_cuda(cudaMalloc(&b, array_bytes), "cudaMalloc(b)");
    check_cuda(cudaMalloc(&c, array_bytes), "cudaMalloc(c)");

    check_cuda(cudaHostAlloc(reinterpret_cast<void**>(&host_control), sizeof(HammerControl),
                             cudaHostAllocMapped | cudaHostAllocPortable),
               "cudaHostAlloc(hammer control)");
    check_cuda(cudaHostGetDevicePointer(reinterpret_cast<void**>(&device_control), host_control, 0),
               "cudaHostGetDevicePointer(hammer control)");
    system_atomic_store_release(&host_control->stop, 0);
    system_atomic_store_release(&host_control->ready, 0);
    system_atomic_store_release(&host_control->stopped, 0);
    mapped_stop_flag_.store(&host_control->stop, std::memory_order_release);
    check_cuda(cudaMalloc(&device_counters, sizeof(*device_counters)),
               "cudaMalloc(hammer counters)");
    check_cuda(cudaMemsetAsync(device_counters, 0, sizeof(*device_counters), stream),
               "cudaMemsetAsync(hammer counters)");

    const unsigned int blocks = partition_sms * 16;
    memory_hammer_initialize<<<blocks, kThreadsPerBlock, 0, stream>>>(a, b, c, elements);
    check_cuda(cudaPeekAtLastError(), "memory_hammer_initialize launch");
    auto launch_batch = [&] {
      for (unsigned int i = 0; i < launches_per_batch; ++i) {
        memory_hammer_triad<<<blocks, kThreadsPerBlock, 0, stream>>>(
            a, b, c, elements, 1.0001f);
      }
      check_cuda(cudaPeekAtLastError(), "memory_hammer_triad launch");
    };

    nvtxRangePushA("memory_hammer:warmup");
    for (unsigned int batch = 0; batch < warmup_batches; ++batch) launch_batch();
    check_cuda(cudaStreamSynchronize(stream), "hammer warmup synchronize");
    nvtxRangePop();

    check_cuda(cudaEventCreate(&first_event), "cudaEventCreate(first)");
    check_cuda(cudaEventCreate(&last_event), "cudaEventCreate(last)");

    int resident_blocks_per_sm = 0;
    check_cuda(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                   &resident_blocks_per_sm, memory_hammer_triad_persistent,
                   kThreadsPerBlock, 0),
               "cudaOccupancyMaxActiveBlocksPerMultiprocessor(persistent triad)");
    if (resident_blocks_per_sm <= 0) {
      throw std::runtime_error("persistent hammer has zero resident blocks per SM");
    }
    const uint64_t persistent_blocks_64 =
        static_cast<uint64_t>(partition_sms) * resident_blocks_per_sm;
    if (persistent_blocks_64 > std::numeric_limits<unsigned int>::max()) {
      throw std::runtime_error("persistent hammer grid exceeds CUDA grid limit");
    }
    const unsigned int persistent_blocks =
        static_cast<unsigned int>(persistent_blocks_64);
    if (elements < static_cast<size_t>(persistent_blocks) * kThreadsPerBlock) {
      throw std::runtime_error(
          "hammer array is too small for every persistent block to perform triad traffic");
    }

    // The first timing event is deliberately the final CUDA operation before
    // the one active-phase kernel launch.
    check_cuda(cudaEventRecord(first_event, stream), "cudaEventRecord(first)");
    memory_hammer_triad_persistent<<<persistent_blocks, kThreadsPerBlock, 0, stream>>>(
        a, b, c, elements, 1.0001f, &device_control->stop,
        &device_control->ready, &device_control->stopped, device_counters);
    check_cuda(cudaPeekAtLastError(), "memory_hammer_triad_persistent launch");
    persistent_kernel_running = true;

    // Poll mapped memory, not CUDA. The target application cannot start until
    // the persistent kernel has executed and published ready.
    const auto ready_deadline = std::chrono::steady_clock::now() +
        std::chrono::seconds(env_uint("GC_HAMMER_READY_TIMEOUT_S", 120));
    while (system_atomic_load_acquire(&host_control->ready) == 0) {
      if (stop_requested_.load(std::memory_order_acquire)) {
        system_atomic_store_release(&host_control->stop, 1);
        throw std::runtime_error("memory hammer stopped before persistent kernel became ready");
      }
      if (std::chrono::steady_clock::now() >= ready_deadline) {
        system_atomic_store_release(&host_control->stop, 1);
        throw std::runtime_error("persistent memory hammer did not become ready before timeout");
      }
      std::this_thread::yield();
    }

    nvtxRangePushA("memory_hammer:active");
    active_range = true;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      stats_.array_bytes = array_bytes;
      stats_.bytes_per_iteration = 3ULL * array_bytes;
      stats_.active_kernel_launches = 1;
      stats_.resident_blocks_per_sm = static_cast<uint32_t>(resident_blocks_per_sm);
      stats_.grid_x = persistent_blocks;
      stats_.block_x = kThreadsPerBlock;
      stats_.active_start_unix_ns =
          std::chrono::duration_cast<std::chrono::nanoseconds>(
              std::chrono::system_clock::now().time_since_epoch()).count();
      ready_ = true;
    }
    ready_cv_.notify_all();

    // No CUDA API is called from the active worker interval. stop() only sets
    // the host atomic and wakes this condition variable.
    {
      std::unique_lock<std::mutex> lock(mutex_);
      stop_cv_.wait(lock, [this] {
        return stop_requested_.load(std::memory_order_acquire);
      });
    }
    system_atomic_store_release(&host_control->stop, 1);

    // Wait for an explicit device acknowledgment without entering CUDA. Each
    // block checks stop at most once per kStopPollRounds grid-stride chunks.
    const auto stop_deadline = std::chrono::steady_clock::now() +
        std::chrono::seconds(env_uint("GC_HAMMER_STOP_TIMEOUT_S", 30));
    while (system_atomic_load_acquire(&host_control->stopped) == 0) {
      if (std::chrono::steady_clock::now() >= stop_deadline) {
        fatal_exit("persistent memory hammer did not acknowledge stop before timeout");
      }
      std::this_thread::yield();
    }

    check_cuda(cudaEventRecord(last_event, stream), "cudaEventRecord(last)");
    check_cuda(cudaEventSynchronize(last_event), "cudaEventSynchronize(last)");
    persistent_kernel_running = false;
    nvtxRangePop();
    active_range = false;

    float elapsed_ms = 0.0f;
    unsigned long long processed_vectors = 0;
    check_cuda(cudaEventElapsedTime(&elapsed_ms, first_event, last_event),
               "cudaEventElapsedTime");
    HammerDeviceCounters final_counters{};
    check_cuda(cudaMemcpy(&final_counters, device_counters,
                          sizeof(final_counters), cudaMemcpyDeviceToHost),
               "cudaMemcpy(hammer counters)");
    processed_vectors = final_counters.processed_vectors;
    if (final_counters.blocks_started != persistent_blocks ||
        final_counters.blocks_stopped != persistent_blocks) {
      throw std::runtime_error("persistent hammer block lifecycle counters are incomplete");
    }
    const uint64_t processed_bytes =
        static_cast<uint64_t>(processed_vectors) * 3ULL * sizeof(float4);
    {
      std::lock_guard<std::mutex> lock(mutex_);
      stats_.iterations = elements == 0 ? 0 : processed_vectors / elements;
      stats_.bytes_processed = processed_bytes;
      stats_.logical_bytes_moved = processed_bytes;
      stats_.active_seconds = static_cast<double>(elapsed_ms) / 1000.0;
      if (stats_.active_seconds > 0.0) {
        stats_.bandwidth_gbps = static_cast<double>(processed_bytes) /
                                stats_.active_seconds / 1.0e9;
      }
      stats_.active_end_unix_ns =
          std::chrono::duration_cast<std::chrono::nanoseconds>(
              std::chrono::system_clock::now().time_since_epoch()).count();
    }
    active_work_succeeded = true;
  } catch (const std::exception& e) {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      failure_ = e.what();
      stats_.failure = e.what();
    }
    ready_cv_.notify_all();
    std::cerr << "[MEMORY-HAMMER] failure: " << e.what() << std::endl;
  }

  if (active_range) nvtxRangePop();

  // An exception after launch must first make the persistent kernel finite.
  // Cleanup CUDA calls occur only after the stop flag has been acknowledged.
  if (persistent_kernel_running && host_control) {
    system_atomic_store_release(&host_control->stop, 1);
    const auto deadline = std::chrono::steady_clock::now() +
        std::chrono::seconds(env_uint("GC_HAMMER_STOP_TIMEOUT_S", 30));
    while (system_atomic_load_acquire(&host_control->stopped) == 0) {
      if (std::chrono::steady_clock::now() >= deadline) {
        fatal_exit("persistent memory hammer failed without bounded stop acknowledgment");
      }
      std::this_thread::yield();
    }
  }
  std::string teardown_failure;
  auto append_teardown_failure = [&teardown_failure](const std::string& failure) {
    if (!teardown_failure.empty()) teardown_failure += "; ";
    teardown_failure += failure;
  };
  auto check_teardown_cuda = [&append_teardown_failure](cudaError_t result,
                                                        const char* operation) {
    if (result != cudaSuccess) {
      append_teardown_failure(std::string(operation) + ": " + cudaGetErrorString(result));
    }
  };
  auto check_teardown_driver = [&append_teardown_failure](CUresult result,
                                                          const char* operation) {
    if (result != CUDA_SUCCESS) {
      const char* name = nullptr;
      const char* message = nullptr;
      cuGetErrorName(result, &name);
      cuGetErrorString(result, &message);
      append_teardown_failure(std::string(operation) + ": " +
                              (name ? name : "unknown") + " (" +
                              (message ? message : "no description") + ")");
    }
  };

  if (driver_stream) {
    // Also drains initialization/warmup work if startup failed before the
    // persistent launch. No allocation is released while its stream can
    // still reference it.
    check_teardown_cuda(
        cudaStreamSynchronize(reinterpret_cast<cudaStream_t>(driver_stream)),
        "cudaStreamSynchronize(teardown)");
  }

  // The hammer context remains current for every resource operation. Retire
  // queued work and destroy its stream before releasing device allocations.
  if (first_event) {
    check_teardown_cuda(cudaEventDestroy(first_event), "cudaEventDestroy(first)");
  }
  if (last_event) {
    check_teardown_cuda(cudaEventDestroy(last_event), "cudaEventDestroy(last)");
  }
  if (driver_stream) {
    check_teardown_driver(cuStreamDestroy(driver_stream), "cuStreamDestroy(hammer)");
    driver_stream = nullptr;
  }
  if (device_counters) {
    check_teardown_cuda(cudaFree(device_counters), "cudaFree(hammer counters)");
  }
  if (a) check_teardown_cuda(cudaFree(a), "cudaFree(a)");
  if (b) check_teardown_cuda(cudaFree(b), "cudaFree(b)");
  if (c) check_teardown_cuda(cudaFree(c), "cudaFree(c)");

  // Intentionally retain the single 192-byte mapped control page until
  // process exit. cudaFreeHost can synchronize CUDA teardown and was observed
  // in the prior GDB failure path. Each profile is a separate process, so the
  // OS/CUDA driver reclaims this bounded allocation immediately at exit.
  host_control = nullptr;
  device_control = nullptr;
  mapped_stop_flag_.store(nullptr, std::memory_order_release);
  if (context_pushed) {
    CUcontext popped = nullptr;
    const CUresult pop_result = cuCtxPopCurrent(&popped);
    check_teardown_driver(pop_result, "cuCtxPopCurrent");
    if (pop_result == CUDA_SUCCESS && popped != cuda_context) {
      append_teardown_failure("cuCtxPopCurrent returned an unexpected CUDA context");
    }
  }
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!teardown_failure.empty()) {
      if (!failure_.empty()) failure_ += "; ";
      failure_ += teardown_failure;
      stats_.failure = failure_;
      stats_.completed = false;
    } else if (active_work_succeeded && failure_.empty()) {
      // Commit success only after all normal teardown calls succeeded and the
      // expected hammer context was popped.
      stats_.completed = true;
    } else {
      stats_.completed = false;
    }
  }
  {
    std::lock_guard<std::mutex> lock(mutex_);
    worker_done_ = true;
  }
  worker_done_cv_.notify_all();
}

void MemoryHammer::write_stats() const {
  const char* path = std::getenv("GC_HAMMER_STATS_PATH");
  if (!path || !*path) return;
  std::lock_guard<std::mutex> lock(mutex_);
  if (stats_written_) return;
  std::ofstream out(path, std::ios::trunc);
  if (!out) {
    std::cerr << "[MEMORY-HAMMER] cannot write stats to " << path << std::endl;
    return;
  }
  out << std::setprecision(12)
      << "{\n"
      << "  \"hammer_protocol\": \"" << stats_.hammer_protocol << "\",\n"
      << "  \"active_kernel_launches\": " << stats_.active_kernel_launches << ",\n"
      << "  \"iterations\": " << stats_.iterations << ",\n"
      << "  \"bytes_per_iteration\": " << stats_.bytes_per_iteration << ",\n"
      << "  \"bytes_processed\": " << stats_.bytes_processed << ",\n"
      << "  \"logical_bytes_moved\": " << stats_.logical_bytes_moved << ",\n"
      << "  \"active_seconds\": " << stats_.active_seconds << ",\n"
      << "  \"bandwidth_gbps\": " << stats_.bandwidth_gbps << ",\n"
      << "  \"resident_blocks_per_sm\": " << stats_.resident_blocks_per_sm << ",\n"
      << "  \"grid_x\": " << stats_.grid_x << ",\n"
      << "  \"block_x\": " << stats_.block_x << ",\n"
      << "  \"device_sms\": " << stats_.device_sms << ",\n"
      << "  \"target_sms\": " << stats_.target_sms << ",\n"
      << "  \"hammer_sms\": " << stats_.hammer_sms << ",\n"
      << "  \"default_sms\": " << stats_.default_sms << ",\n"
      << "  \"array_bytes\": " << stats_.array_bytes << ",\n"
      << "  \"active_start_unix_ns\": " << stats_.active_start_unix_ns << ",\n"
      << "  \"active_end_unix_ns\": " << stats_.active_end_unix_ns << ",\n"
      << "  \"completed\": " << (stats_.completed ? "true" : "false") << ",\n"
      << "  \"failure\": \"" << stats_.failure << "\"\n"
      << "}\n";
  stats_written_ = true;
  std::cout << "[MEMORY-HAMMER] iterations=" << stats_.iterations
            << " bandwidth=" << stats_.bandwidth_gbps << " GB/s"
            << " target_sms=" << stats_.target_sms
            << " hammer_sms=" << stats_.hammer_sms
            << " default_sms=" << stats_.default_sms << std::endl;
}

}  // namespace gc_review
