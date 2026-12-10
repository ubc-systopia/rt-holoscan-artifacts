/*
 * SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef RANDOM_OFFSET_CPU_HOLOSCAN_PINNED_HOST_ALLOCATOR_HPP
#define RANDOM_OFFSET_CPU_HOLOSCAN_PINNED_HOST_ALLOCATOR_HPP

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

#endif  // RANDOM_OFFSET_CPU_HOLOSCAN_PINNED_HOST_ALLOCATOR_HPP
