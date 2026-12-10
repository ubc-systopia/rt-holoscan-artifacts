// Build the preserved Holoscan 3.6 FormatConverter implementation with the
// same manual NPP stream-context initialization NVIDIA uses for CUDA 13.
// CUDA 12.8's nppGetStreamContext also fails when a process owns multiple
// Green Context partitions, although the populated fields remain available
// through the runtime API.
#include <cuda.h>
#include <cuda_runtime.h>

#include <cerrno>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>

namespace {
long required_env_long(const char* name) {
  const char* value = std::getenv(name);
  if (!value || !*value) throw std::runtime_error(std::string("missing ") + name);
  errno = 0;
  char* end = nullptr;
  const long parsed = std::strtol(value, &end, 10);
  if (errno || !end || *end != '\0' || parsed < 0 ||
      parsed > std::numeric_limits<int>::max()) {
    throw std::runtime_error(std::string("invalid ") + name + "=" + value);
  }
  return parsed;
}

cudaError_t gc_review_get_device(int* device) {
  if (!device) return cudaErrorInvalidValue;
  try {
    *device = static_cast<int>(required_env_long("GC_NPP_DEVICE_ID"));
    return cudaSuccess;
  } catch (...) {
    return cudaErrorInvalidValue;
  }
}

cudaError_t gc_review_get_device_properties(cudaDeviceProp* prop, int device) {
  if (!prop) return cudaErrorInvalidValue;
  try {
    if (device != required_env_long("GC_NPP_DEVICE_ID")) return cudaErrorInvalidDevice;
    *prop = cudaDeviceProp{};
    prop->multiProcessorCount = required_env_long("GC_NPP_MULTIPROCESSOR_COUNT");
    prop->maxThreadsPerMultiProcessor =
        required_env_long("GC_NPP_MAX_THREADS_PER_MULTIPROCESSOR");
    prop->maxThreadsPerBlock = required_env_long("GC_NPP_MAX_THREADS_PER_BLOCK");
    prop->sharedMemPerBlock = required_env_long("GC_NPP_SHARED_MEM_PER_BLOCK");
    prop->major = required_env_long("GC_NPP_COMPUTE_CAPABILITY_MAJOR");
    prop->minor = required_env_long("GC_NPP_COMPUTE_CAPABILITY_MINOR");
    return cudaSuccess;
  } catch (...) {
    return cudaErrorInvalidValue;
  }
}
}  // namespace

#define cudaGetDevice gc_review_get_device
#define cudaGetDeviceProperties gc_review_get_device_properties
#undef CUDART_VERSION
#define CUDART_VERSION 13000
#include "format_converter_patched.cpp"
