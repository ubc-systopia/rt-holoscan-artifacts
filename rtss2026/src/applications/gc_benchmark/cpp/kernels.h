/*
 * SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Matrix-add kernels for microbench_app.
 *
 * Per-op kernel selection is by an op_id (1=Source, 2=Mid1, 3=Mid2, 4=Mid3, 100=Sink)
 * so that nsys traces distinguish each operator's GPU work by a unique kernel symbol name.
 *
 * Compute pattern: C[i] = A[i]; for k in 0..iters: C[i] += v(i, iter, op_id);
 * Anti-DCE: a single volatile write of element 0.
 */

#ifndef MICROBENCH_APP_KERNELS_H_
#define MICROBENCH_APP_KERNELS_H_

#include <cuda_runtime.h>
#include <cstdint>

// Op-id values bake the operator identity into the kernel symbol so nsys
// shows separate names for each of {Source, Mid1, Mid2, Mid3, Sink}.
enum class MicroOpId : int {
  kSource = 1,
  kMid1   = 2,
  kMid2   = 3,
  kMid3   = 4,
  kSink   = 100,
};

// Host launcher: matrix-add with `iters` accumulations on the given stream.
// `A`, `B`, `C` are device pointers (NxN float arrays). `B` is unused in the
// math (matches the spec's C = A + iter_value*iters anti-DCE pattern), but
// the signature is kept for clarity / future-flexibility.
void launch_matrix_add(MicroOpId op_id,
                       int N,
                       int iters,
                       const float* A,
                       const float* B,
                       float* C,
                       uint32_t iteration,
                       cudaStream_t stream);

#endif  // MICROBENCH_APP_KERNELS_H_
