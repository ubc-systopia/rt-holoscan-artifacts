#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <getopt.h>
#include <iostream>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

constexpr int BASELINE_TIMED_TRIALS = 5;
constexpr int GREEN_TIMED_TRIALS = 1;

struct Config {
  bool malloc_workload = true;
  bool matmul_workload = true;
  bool green_contexts = false;
  bool device_info = false;
  size_t malloc_size = 1024;
  int malloc_launches = 100;
  int matmul_launches = 100;
  int samples = 1000;
  int matmul_size = 512;
  int sm_partition = 0;
  std::string output;
};

__global__ void sgemm_naive(int n, const float* a, const float* b, float* c) {
  const int row = blockIdx.y * blockDim.y + threadIdx.y;
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= n || col >= n) return;
  float sum = 0;
  for (int i = 0; i < n; ++i) sum += a[row * n + i] * b[i * n + col];
  c[row * n + col] = sum;
}

[[noreturn]] void fail(const char* where, const char* detail) {
  std::cerr << where << ": " << detail << '\n';
  std::exit(EXIT_FAILURE);
}

void check(cudaError_t result, const char* where) {
  if (result != cudaSuccess) fail(where, cudaGetErrorString(result));
}

void check_driver(CUresult result, const char* where) {
  if (result != CUDA_SUCCESS) {
    const char* name = "unknown";
    cuGetErrorName(result, &name);
    fail(where, name);
  }
}

struct ThreadResult {
  ThreadResult(double average = 0, double maximum = 0)
      : average_ms(average), maximum_ms(maximum) {}
  double average_ms;
  double maximum_ms;
};

struct GreenResources {
  CUdevice device{};
  std::vector<CUdevResource> partitions;
};

GreenResources make_partitions(int threads, int sm_partition) {
  GreenResources resources;
  check_driver(cuDeviceGet(&resources.device, 0), "cuDeviceGet");
  CUdevResource all_sms{};
  check_driver(cuDeviceGetDevResource(resources.device, &all_sms,
                                      CU_DEV_RESOURCE_TYPE_SM),
               "cuDeviceGetDevResource");
  unsigned int groups = threads;
  resources.partitions.resize(threads);
  check_driver(cuDevSmResourceSplitByCount(resources.partitions.data(), &groups,
                                           &all_sms, nullptr, 0, sm_partition),
               "cuDevSmResourceSplitByCount");
  if (groups != static_cast<unsigned int>(threads)) {
    std::cerr << "cuDevSmResourceSplitByCount: requested " << threads
              << " distinct partitions with " << sm_partition
              << " SMs each, but created " << groups << '\n';
    std::exit(EXIT_FAILURE);
  }
  resources.partitions.resize(groups);
  return resources;
}

class ReusableBarrier {
 public:
  explicit ReusableBarrier(size_t participants)
      : participants_(participants), remaining_(participants) {}

  void wait() {
    std::unique_lock<std::mutex> lock(mutex_);
    const size_t generation = generation_;
    if (--remaining_ == 0) {
      remaining_ = participants_;
      ++generation_;
      condition_.notify_all();
      return;
    }
    condition_.wait(lock, [&] { return generation_ != generation; });
  }

 private:
  const size_t participants_;
  size_t remaining_;
  size_t generation_ = 0;
  std::mutex mutex_;
  std::condition_variable condition_;
};

struct GreenWorkerState {
  cudaStream_t stream{};
  CUgreenCtx green{};
  CUcontext context{};
  float* a = nullptr;
  float* b = nullptr;
  float* c = nullptr;
};

void pop_green_context(const GreenWorkerState& state, const char* where) {
  CUcontext popped{};
  check_driver(cuCtxPopCurrent(&popped), where);
  if (popped != state.context) fail(where, "unexpected context handle");
}

void initialize_green_worker(const Config& config, GreenWorkerState& state,
                             int worker_id,
                             const GreenResources& resources) {
  cudaStream_t stream{};
  CUdevResourceDesc descriptor{};
  CUdevResource partition = resources.partitions.at(worker_id);
  check_driver(cuDevResourceGenerateDesc(&descriptor, &partition, 1),
               "cuDevResourceGenerateDesc");
  check_driver(cuGreenCtxCreate(&state.green, descriptor, resources.device,
                                CU_GREEN_CTX_DEFAULT_STREAM),
               "cuGreenCtxCreate");
  check_driver(cuCtxFromGreenCtx(&state.context, state.green),
               "cuCtxFromGreenCtx");
  check_driver(cuCtxPushCurrent(state.context), "cuCtxPushCurrent");
  // CUDA 12.4 does not expose the older cuGreenCtxStreamCreate helper.
  // A driver stream created while the green context is current is attached
  // to that context automatically.
  check_driver(cuStreamCreate(reinterpret_cast<CUstream*>(&stream),
                              CU_STREAM_NON_BLOCKING),
               "cuStreamCreate");
  state.stream = stream;

  const size_t bytes = static_cast<size_t>(config.matmul_size) *
                       config.matmul_size * sizeof(float);
  const dim3 block(16, 16);
  const dim3 grid((config.matmul_size + 15) / 16,
                  (config.matmul_size + 15) / 16);
  if (config.matmul_workload) {
    check(cudaMallocAsync(&state.a, bytes, stream), "cudaMallocAsync(a)");
    check(cudaMallocAsync(&state.b, bytes, stream), "cudaMallocAsync(b)");
    check(cudaMallocAsync(&state.c, bytes, stream), "cudaMallocAsync(c)");
    check(cudaMemsetAsync(state.a, 0, bytes, stream), "cudaMemsetAsync(a)");
    check(cudaMemsetAsync(state.b, 0, bytes, stream), "cudaMemsetAsync(b)");
    check(cudaMemsetAsync(state.c, 0, bytes, stream), "cudaMemsetAsync(c)");
    sgemm_naive<<<grid, block, 0, stream>>>(config.matmul_size, state.a,
                                             state.b, state.c);
    check(cudaStreamSynchronize(stream), "kernel warmup synchronization");
  }
  pop_green_context(state, "cuCtxPopCurrent after Green initialization");
}

ThreadResult green_worker(const Config& config, GreenWorkerState& state,
                          int timed_trials, ReusableBarrier& barrier) {
  check_driver(cuCtxPushCurrent(state.context), "cuCtxPushCurrent");
  const cudaStream_t stream = state.stream;
  const dim3 block(16, 16);
  const dim3 grid((config.matmul_size + 15) / 16,
                  (config.matmul_size + 15) / 16);
  // Each trial independently measures one sequence of the requested calls.
  // Trials increase the number of samples, not the size of a timed sequence.
  double total_ms = 0;
  double maximum_ms = 0;
  for (int trial = 0; trial < timed_trials; ++trial) {
    check(cudaStreamSynchronize(stream),
          "Green cudaStreamSynchronize before timed trial");
    // All participating Green Context streams are now empty. Rendezvous on
    // the host instead of issuing a cross-context device synchronization.
    barrier.wait();
    const auto begin = std::chrono::high_resolution_clock::now();
    if (config.malloc_workload) {
      for (int i = 0; i < config.malloc_launches; ++i) {
        void* pointer = nullptr;
        check(cudaMallocAsync(&pointer, config.malloc_size, stream),
              "cudaMallocAsync");
        check(cudaFreeAsync(pointer, stream), "cudaFreeAsync");
      }
    }
    if (config.matmul_workload) {
      for (int i = 0; i < config.matmul_launches; ++i) {
        sgemm_naive<<<grid, block, 0, stream>>>(config.matmul_size, state.a,
                                                 state.b, state.c);
      }
    }
    const auto end = std::chrono::high_resolution_clock::now();
    const double elapsed_ms =
        std::chrono::duration<double, std::milli>(end - begin).count();
    total_ms += elapsed_ms;
    maximum_ms = std::max(maximum_ms, elapsed_ms);
    check(cudaStreamSynchronize(stream),
          "Green cudaStreamSynchronize after timed trial");
    // Do not allow any worker to advance while another trial remains active.
    barrier.wait();
  }
  pop_green_context(state, "cuCtxPopCurrent after Green sample");

  return {total_ms / timed_trials, maximum_ms};
}

ThreadResult baseline_worker(const Config& config, int timed_trials) {
  cudaStream_t stream{};
  check(cudaStreamCreate(&stream), "cudaStreamCreate");

  float* a = nullptr;
  float* b = nullptr;
  float* c = nullptr;
  const size_t bytes = static_cast<size_t>(config.matmul_size) *
                       config.matmul_size * sizeof(float);
  const dim3 block(16, 16);
  const dim3 grid((config.matmul_size + 15) / 16,
                  (config.matmul_size + 15) / 16);
  if (config.matmul_workload) {
    check(cudaMallocAsync(&a, bytes, stream), "cudaMallocAsync(a)");
    check(cudaMallocAsync(&b, bytes, stream), "cudaMallocAsync(b)");
    check(cudaMallocAsync(&c, bytes, stream), "cudaMallocAsync(c)");
    check(cudaMemsetAsync(a, 0, bytes, stream), "cudaMemsetAsync(a)");
    check(cudaMemsetAsync(b, 0, bytes, stream), "cudaMemsetAsync(b)");
    check(cudaMemsetAsync(c, 0, bytes, stream), "cudaMemsetAsync(c)");
    sgemm_naive<<<grid, block, 0, stream>>>(config.matmul_size, a, b, c);
    check(cudaStreamSynchronize(stream), "kernel warmup synchronization");
  }

  double total_ms = 0;
  double maximum_ms = 0;
  for (int trial = 0; trial < timed_trials; ++trial) {
    // Preserve the original Figure 8 device-wide start condition exactly.
    check(cudaDeviceSynchronize(), "cudaDeviceSynchronize before timed trial");
    const auto begin = std::chrono::high_resolution_clock::now();
    if (config.malloc_workload) {
      for (int i = 0; i < config.malloc_launches; ++i) {
        void* pointer = nullptr;
        check(cudaMallocAsync(&pointer, config.malloc_size, stream),
              "cudaMallocAsync");
        check(cudaFreeAsync(pointer, stream), "cudaFreeAsync");
      }
    }
    if (config.matmul_workload) {
      for (int i = 0; i < config.matmul_launches; ++i) {
        sgemm_naive<<<grid, block, 0, stream>>>(config.matmul_size, a, b, c);
      }
    }
    const auto end = std::chrono::high_resolution_clock::now();
    const double elapsed_ms =
        std::chrono::duration<double, std::milli>(end - begin).count();
    total_ms += elapsed_ms;
    maximum_ms = std::max(maximum_ms, elapsed_ms);
  }

  if (config.matmul_workload) {
    check(cudaFreeAsync(a, stream), "cudaFreeAsync(a)");
    check(cudaFreeAsync(b, stream), "cudaFreeAsync(b)");
    check(cudaFreeAsync(c, stream), "cudaFreeAsync(c)");
  }
  check(cudaStreamSynchronize(stream), "final cudaStreamSynchronize");
  check(cudaStreamDestroy(stream), "cudaStreamDestroy");
  return {total_ms / timed_trials, maximum_ms};
}

struct ExperimentResult {
  double average_ms = 0;
  double maximum_ms = 0;
  double total_seconds = 0;
};

struct ExperimentGroup {
  GreenResources green;
  std::vector<GreenWorkerState> workers;
};

std::unique_ptr<ExperimentGroup> make_green_experiment_group(
    const Config& config, int threads) {
  auto group = std::unique_ptr<ExperimentGroup>(new ExperimentGroup);
  group->green = make_partitions(threads, config.sm_partition);
  group->workers.resize(threads);
  for (int worker_id = 0; worker_id < threads; ++worker_id)
    initialize_green_worker(config, group->workers[worker_id], worker_id,
                            group->green);
  return group;
}

void destroy_green_experiment_group(const Config& config,
                                    ExperimentGroup& group) {
  for (auto& state : group.workers) {
    check_driver(cuCtxPushCurrent(state.context), "cuCtxPushCurrent cleanup");
    if (config.matmul_workload) {
      check(cudaFreeAsync(state.a, state.stream), "cudaFreeAsync(a)");
      check(cudaFreeAsync(state.b, state.stream), "cudaFreeAsync(b)");
      check(cudaFreeAsync(state.c, state.stream), "cudaFreeAsync(c)");
    }
    check(cudaStreamSynchronize(state.stream), "final cudaStreamSynchronize");
    check_driver(cuStreamDestroy(reinterpret_cast<CUstream>(state.stream)),
                 "cuStreamDestroy");
    pop_green_context(state, "cuCtxPopCurrent cleanup");
    check_driver(cuGreenCtxDestroy(state.green), "cuGreenCtxDestroy");
  }
}

ExperimentResult summarize_results(const std::vector<ThreadResult>& results,
                                   std::chrono::high_resolution_clock::time_point begin,
                                   std::chrono::high_resolution_clock::time_point end) {
  ExperimentResult result;
  for (const auto& worker_result : results) {
    result.average_ms += worker_result.average_ms;
    result.maximum_ms = std::max(result.maximum_ms, worker_result.maximum_ms);
  }
  result.average_ms /= results.size();
  result.total_seconds = std::chrono::duration<double>(end - begin).count();
  return result;
}

ExperimentResult run_baseline_experiment(const Config& config, int threads,
                                         int timed_trials) {
  const auto total_begin = std::chrono::high_resolution_clock::now();
  std::vector<std::thread> workers;
  std::vector<ThreadResult> results(threads);
  for (int worker_id = 0; worker_id < threads; ++worker_id) {
    workers.emplace_back([&, worker_id] {
      results[worker_id] = baseline_worker(config, timed_trials);
    });
  }
  for (auto& thread : workers) thread.join();
  const auto total_end = std::chrono::high_resolution_clock::now();
  return summarize_results(results, total_begin, total_end);
}

ExperimentResult run_green_experiment(const Config& config,
                                      ExperimentGroup& group,
                                      int timed_trials) {
  const auto total_begin = std::chrono::high_resolution_clock::now();
  ReusableBarrier barrier(group.workers.size());
  std::vector<std::thread> workers;
  std::vector<ThreadResult> results(group.workers.size());
  for (size_t worker_id = 0; worker_id < group.workers.size(); ++worker_id) {
    workers.emplace_back([&, worker_id] {
      results[worker_id] = green_worker(config, group.workers[worker_id],
                                        timed_trials, barrier);
    });
  }
  for (auto& thread : workers) thread.join();
  const auto total_end = std::chrono::high_resolution_clock::now();

  return summarize_results(results, total_begin, total_end);
}

void run(const Config& config) {
  std::ofstream output(config.output);
  if (!output) fail("output", "cannot open CSV file");
  output << "Experiment,Threads,AvgExecTime,MaxExecTime,TotalTime\n";

  const int max_threads = config.green_contexts ? 4 : 12;
  const int timed_trials = config.green_contexts ? GREEN_TIMED_TRIALS
                                                 : BASELINE_TIMED_TRIALS;
  std::printf("GPU RM Lock Contention Microbenchmark\n");
  std::printf("  Workload: %s\n",
              config.malloc_workload ? "cudaMallocAsync/cudaFreeAsync"
                                     : "matrix-multiplication launches");
  std::printf("  Calls per timed sequence: %d\n",
              config.malloc_workload ? config.malloc_launches
                                     : config.matmul_launches);
  std::printf("  Timed trials per worker: %d\n", timed_trials);
  std::printf("  Samples: %d; thread counts: 1--%d\n",
              config.samples, max_threads);
  if (config.green_contexts) {
    std::printf("  Green Context minimum SM count: %d\n",
                config.sm_partition);
  }
  std::printf("  Output: %s\n", config.output.c_str());
  std::fflush(stdout);

  if (!config.green_contexts) {
    // Preserve the original Figure 8 sample-major execution order, warmup,
    // device-wide synchronization, and per-sample stream lifetime.
    for (int sample = 1; sample <= config.samples; ++sample) {
      std::printf("\n--- Warmup for sample %d/%d ---\n", sample,
                  config.samples);
      std::fflush(stdout);
      run_baseline_experiment(config, 1, timed_trials);
      std::printf("--- Sample %d/%d ---\n", sample, config.samples);
      std::printf(" THD |    Avg (ms)    Max (ms) | Total (s)\n");
      for (int threads = 1; threads <= max_threads; ++threads) {
        const auto result =
            run_baseline_experiment(config, threads, timed_trials);
        output << sample << ',' << threads << ',' << result.average_ms << ','
               << result.maximum_ms << ',' << result.total_seconds << '\n';
        output.flush();
        std::printf("%4d | %11.3f %11.3f | %9.3f\n", threads,
                    result.average_ms, result.maximum_ms,
                    result.total_seconds);
        std::fflush(stdout);
      }
    }
  } else {
    // Keep one set of Green Contexts and streams alive for all samples of a
    // thread-count configuration. Recreating them for every sample leaks
    // driver-side state on some CUDA 12.4/535 combinations.
    for (int threads = 1; threads <= max_threads; ++threads) {
      auto group = make_green_experiment_group(config, threads);
      for (int sample = 1; sample <= config.samples; ++sample) {
        std::printf("\n--- Warmup for sample %d/%d ---\n", sample,
                    config.samples);
        std::fflush(stdout);
        ReusableBarrier warmup_barrier(1);
        green_worker(config, group->workers[0], timed_trials,
                     warmup_barrier);
        std::printf("--- Sample %d/%d ---\n", sample, config.samples);
        std::printf(" THD |    Avg (ms)    Max (ms) | Total (s)\n");
        const auto result = run_green_experiment(config, *group, timed_trials);
        output << sample << ',' << threads << ',' << result.average_ms << ','
               << result.maximum_ms << ',' << result.total_seconds << '\n';
        output.flush();
        std::printf("%4d | %11.3f %11.3f | %9.3f\n", threads,
                    result.average_ms, result.maximum_ms,
                    result.total_seconds);
        std::fflush(stdout);
      }
      destroy_green_experiment_group(config, *group);
    }
  }
  std::printf("Completed %d samples; results written to %s\n",
              config.samples, config.output.c_str());
  std::fflush(stdout);
}

void usage() {
  std::cout
      << "Usage: cuda_host_contention --output FILE [options]\n"
      << "       cuda_host_contention --device-info\n"
      << "  --malloc-only | --matmul-only\n"
      << "  --malloc-size BYTES --malloc-launches N\n"
      << "  --matmul-size N --matmul-launches N --samples N\n"
      << "  --green-contexts --sm-partition N\n";
}

int main(int argc, char** argv) {
  Config config;
  static option options[] = {
      {"output", required_argument, nullptr, 'o'},
      {"malloc-only", no_argument, nullptr, 'a'},
      {"matmul-only", no_argument, nullptr, 'b'},
      {"malloc-size", required_argument, nullptr, 'm'},
      {"matmul-size", required_argument, nullptr, 'n'},
      {"malloc-launches", required_argument, nullptr, 'k'},
      {"matmul-launches", required_argument, nullptr, 'l'},
      {"samples", required_argument, nullptr, 'r'},
      {"green-contexts", no_argument, nullptr, 'g'},
      {"sm-partition", required_argument, nullptr, 's'},
      {"device-info", no_argument, nullptr, 'd'},
      {"help", no_argument, nullptr, 'h'},
      {nullptr, 0, nullptr, 0}};
  for (int option;
       (option = getopt_long(argc, argv, "o:abm:n:k:l:r:gs:dh", options,
                             nullptr)) != -1;) {
    switch (option) {
      case 'o': config.output = optarg; break;
      case 'a': config.matmul_workload = false; break;
      case 'b': config.malloc_workload = false; break;
      case 'm': config.malloc_size = std::stoull(optarg); break;
      case 'n': config.matmul_size = std::stoi(optarg); break;
      case 'k': config.malloc_launches = std::stoi(optarg); break;
      case 'l': config.matmul_launches = std::stoi(optarg); break;
      case 'r': config.samples = std::stoi(optarg); break;
      case 'g': config.green_contexts = true; break;
      case 's': config.sm_partition = std::stoi(optarg); break;
      case 'd': config.device_info = true; break;
      default: usage(); return option == 'h' ? 0 : 1;
    }
  }

  if (config.device_info) {
    cudaDeviceProp properties{};
    check(cudaGetDeviceProperties(&properties, 0), "cudaGetDeviceProperties");
    std::cout << properties.name << '\t' << properties.major << '.'
              << properties.minor << '\t' << properties.multiProcessorCount
              << '\t' << properties.maxThreadsPerMultiProcessor
              << '\t' << properties.maxThreadsPerBlock
              << '\t' << properties.sharedMemPerBlock
              << '\n';
    return 0;
  }

  if (config.output.empty() || (!config.malloc_workload && !config.matmul_workload) ||
      config.malloc_launches < 0 || config.matmul_launches < 0 ||
      config.samples <= 0 ||
      config.matmul_size <= 0 || config.malloc_size == 0 ||
      (config.green_contexts && config.sm_partition <= 0)) {
    usage();
    return 1;
  }
  if (config.green_contexts) {
    check_driver(cuInit(0), "cuInit");
    CUdevice device{};
    CUcontext primary_context{};
    check_driver(cuDeviceGet(&device, 0), "cuDeviceGet");
    // Keep the primary context active across all Green Context lifetimes.
    // This avoids repeated primary-context initialization/deinitialization as
    // the last Green Context in each worker group is destroyed.
    check_driver(cuDevicePrimaryCtxRetain(&primary_context, device),
                 "cuDevicePrimaryCtxRetain");
    run(config);
    check_driver(cuDevicePrimaryCtxRelease(device),
                 "cuDevicePrimaryCtxRelease");
  } else {
    run(config);
  }
}
