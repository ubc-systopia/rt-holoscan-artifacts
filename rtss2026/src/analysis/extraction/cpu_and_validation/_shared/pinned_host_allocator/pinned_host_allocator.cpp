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
  for (auto& [pointer, size] : active_) {
    cudaFreeHost(pointer);
  }
  active_.clear();
  for (auto& [size, pointers] : pool_) {
    for (void* pointer : pointers) {
      cudaFreeHost(pointer);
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
  auto iterator = pool_.find(size);
  if (iterator != pool_.end() && !iterator->second.empty()) {
    *pointer = iterator->second.back();
    iterator->second.pop_back();
    active_[*pointer] = size;
    return GXF_SUCCESS;
  }

  const cudaError_t error = cudaMallocHost(pointer, size);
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
  const auto iterator = active_.find(pointer);
  if (iterator == active_.end()) {
    GXF_LOG_WARNING("PinnedHostAllocator: freeing unknown pointer %p", pointer);
    return GXF_FAILURE;
  }
  const size_t size = iterator->second;
  active_.erase(iterator);
  pool_[size].push_back(pointer);
  return GXF_SUCCESS;
}

}  // namespace nvidia::holoscan
