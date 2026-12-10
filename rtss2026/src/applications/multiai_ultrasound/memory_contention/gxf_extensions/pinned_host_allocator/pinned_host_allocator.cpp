/*
 * SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "pinned_host_allocator.hpp"

#include <cstdint>

namespace nvidia::holoscan {

gxf_result_t PinnedHostAllocator::registerInterface(nvidia::gxf::Registrar* registrar) {
  if (!registrar) return GXF_ARGUMENT_NULL;
  return GXF_SUCCESS;
}

gxf_result_t PinnedHostAllocator::deinitialize() {
  std::lock_guard<std::mutex> lock(mutex_);
  // Do not call cudaFreeHost while GXF is tearing the graph down. The call is
  // device-synchronizing and has deadlocked under Nsight/CUPTI after the
  // measured application and memory hammer had both completed. This allocator
  // is experiment-local and each profile runs in a fresh process, so retain the
  // bounded pinned buffers until process exit and let CUDA/OS teardown reclaim
  // them. This changes no measured allocation or reuse behavior.
  active_.clear();
  pool_.clear();
  return GXF_SUCCESS;
}

gxf_result_t PinnedHostAllocator::is_available_abi(uint64_t size) {
  return GXF_SUCCESS;
}

gxf_result_t PinnedHostAllocator::allocate_abi(uint64_t size, int32_t type, void** pointer) {
  if (!pointer) return GXF_ARGUMENT_NULL;

  std::lock_guard<std::mutex> lock(mutex_);

  // Try to reuse a pooled buffer of the same size
  auto it = pool_.find(size);
  if (it != pool_.end() && !it->second.empty()) {
    *pointer = it->second.back();
    it->second.pop_back();
    active_[*pointer] = size;
    return GXF_SUCCESS;
  }

  // No pooled buffer available — allocate new pinned host memory
  cudaError_t err = cudaMallocHost(pointer, size);
  if (err != cudaSuccess) {
    GXF_LOG_ERROR("PinnedHostAllocator: cudaMallocHost failed for %lu bytes: %s",
                  size, cudaGetErrorString(err));
    return GXF_OUT_OF_MEMORY;
  }

  active_[*pointer] = size;
  return GXF_SUCCESS;
}

gxf_result_t PinnedHostAllocator::free_abi(void* pointer) {
  if (!pointer) return GXF_ARGUMENT_NULL;

  std::lock_guard<std::mutex> lock(mutex_);
  auto it = active_.find(pointer);
  if (it == active_.end()) {
    GXF_LOG_WARNING("PinnedHostAllocator: freeing unknown pointer %p", pointer);
    return GXF_FAILURE;
  }

  // Return to pool instead of calling cudaFreeHost (which syncs all streams)
  size_t size = it->second;
  active_.erase(it);
  pool_[size].push_back(pointer);
  return GXF_SUCCESS;
}

}  // namespace nvidia::holoscan
