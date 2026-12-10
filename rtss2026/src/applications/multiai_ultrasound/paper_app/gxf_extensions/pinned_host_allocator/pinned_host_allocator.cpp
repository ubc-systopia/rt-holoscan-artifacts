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
  for (auto& [ptr, size] : active_) {
    cudaFreeHost(ptr);
  }
  active_.clear();
  for (auto& [size, ptrs] : pool_) {
    for (void* ptr : ptrs) {
      cudaFreeHost(ptr);
    }
  }
  pool_.clear();
  return GXF_SUCCESS;
}

gxf_result_t PinnedHostAllocator::is_available_abi(uint64_t size) {
  return GXF_SUCCESS;
}

gxf_result_t PinnedHostAllocator::allocate_abi(uint64_t size, int32_t type, void** pointer) {
  if (!pointer) return GXF_ARGUMENT_NULL;

  std::lock_guard<std::mutex> lock(mutex_);
  auto it = pool_.find(size);
  if (it != pool_.end() && !it->second.empty()) {
    *pointer = it->second.back();
    it->second.pop_back();
    active_[*pointer] = size;
    return GXF_SUCCESS;
  }

  cudaError_t error = cudaMallocHost(pointer, size);
  if (error != cudaSuccess) {
    GXF_LOG_ERROR("PinnedHostAllocator: cudaMallocHost failed for %lu bytes: %s",
                  size, cudaGetErrorString(error));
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

  size_t size = it->second;
  active_.erase(it);
  pool_[size].push_back(pointer);
  return GXF_SUCCESS;
}

}  // namespace nvidia::holoscan
