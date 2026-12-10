/*
 * SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Holoscan resource wrapper for the PinnedHostAllocator GXF component.
 * Used as an allocator for VideoStreamReplayerOp to avoid implicit GPU
 * synchronization on the default CUDA stream during deserialization.
 */

#ifndef HOLOSCAN_PINNED_HOST_ALLOCATOR_HPP
#define HOLOSCAN_PINNED_HOST_ALLOCATOR_HPP

#include <string>

#include <holoscan/core/resources/gxf/allocator.hpp>

namespace holoscan {

class PinnedHostAllocator : public Allocator {
 public:
  HOLOSCAN_RESOURCE_FORWARD_ARGS_SUPER(PinnedHostAllocator, Allocator)
  PinnedHostAllocator() = default;

  const char* gxf_typename() const override {
    return "nvidia::holoscan::PinnedHostAllocator";
  }
};

}  // namespace holoscan

#endif  // HOLOSCAN_PINNED_HOST_ALLOCATOR_HPP
