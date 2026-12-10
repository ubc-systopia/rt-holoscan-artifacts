/*
 * SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "gxf/std/extension_factory_helper.hpp"

#include "pinned_host_allocator.hpp"

GXF_EXT_FACTORY_BEGIN()
GXF_EXT_FACTORY_SET_INFO(0xa1b2c3d4e5f60001, 0x1234567890abcde1,
                         "PinnedHostAllocatorExtension",
                         "Allocator that always returns pinned host memory",
                         "NVIDIA", "1.0.0", "Apache-2.0");
GXF_EXT_FACTORY_ADD(0xa1b2c3d4e5f60002, 0x1234567890abcde2,
                    nvidia::holoscan::PinnedHostAllocator,
                    nvidia::gxf::Allocator,
                    "Allocator returning pinned host memory for all requests");
GXF_EXT_FACTORY_END()
