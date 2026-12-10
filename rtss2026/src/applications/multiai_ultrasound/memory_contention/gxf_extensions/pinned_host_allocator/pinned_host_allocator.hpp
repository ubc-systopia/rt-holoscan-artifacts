/*
 * SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef GXF_EXTENSIONS_PINNED_HOST_ALLOCATOR_HPP
#define GXF_EXTENSIONS_PINNED_HOST_ALLOCATOR_HPP

#include <cuda_runtime.h>

#include <mutex>
#include <unordered_map>
#include <vector>

#include "gxf/std/allocator.hpp"

namespace nvidia::holoscan {

// Pooled pinned host memory allocator for VideoStreamReplayerOp.
//
// Allocates pinned host memory (cudaMallocHost) but pools freed buffers to
// avoid per-frame cudaMallocHost/cudaFreeHost calls, which both synchronize
// with all CUDA streams and cause 90ms+ stalls.
//
// Used with libcudamemcpy_interposer.so (LD_PRELOAD) which replaces the
// GXF serializer's cudaMemcpy(pinned_host, ..., H2D) with plain memcpy.
class PinnedHostAllocator : public nvidia::gxf::Allocator {
 public:
  gxf_result_t registerInterface(nvidia::gxf::Registrar* registrar) override;
  gxf_result_t initialize() override { return GXF_SUCCESS; }
  gxf_result_t deinitialize() override;

  gxf_result_t is_available_abi(uint64_t size) override;
  gxf_result_t allocate_abi(uint64_t size, int32_t type, void** pointer) override;
  gxf_result_t free_abi(void* pointer) override;

 private:
  // Active allocations: pointer → size
  std::unordered_map<void*, size_t> active_;
  // Free pool: size → list of available buffers
  std::unordered_map<size_t, std::vector<void*>> pool_;
  std::mutex mutex_;
};

}  // namespace nvidia::holoscan

#endif  // GXF_EXTENSIONS_PINNED_HOST_ALLOCATOR_HPP
