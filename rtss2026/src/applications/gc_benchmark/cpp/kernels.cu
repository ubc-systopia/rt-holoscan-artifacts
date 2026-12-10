/*
 * SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Matrix-add kernels for microbench_app. One unique __global__ per op so
 * nsys can attribute GPU time per operator by kernel name (CUPTI_ACTIVITY_KIND_KERNEL.shortName).
 */

#include "kernels.h"

#include <cstdio>

namespace {

// Cheap per-element variable value: differs by element index, frame iteration, and op id
// so each kernel does genuine work (no constant-folding).
__device__ __forceinline__ float gen_iter_value(int idx, uint32_t iteration, int op_id) {
  uint32_t v = static_cast<uint32_t>(idx);
  v ^= iteration * 0x45d9f3bu;
  v ^= static_cast<uint32_t>(op_id) * 0x9e3779b1u;
  v ^= (v >> 16);
  return static_cast<float>(v & 0xFFFFu) / 65535.0f;  // in [0,1]
}

// Templated body shared by all five op-specific kernels. The OP_ID template
// parameter makes the kernel symbol unique per operator so nsys names them
// distinctly without needing per-launch labeling.
template <int OP_ID, int BLOCK_SIZE>
__device__ __forceinline__ void matrix_add_body(float* C, const float* A,
                                                int N, int iters, uint32_t iteration) {
  int row = blockIdx.y * BLOCK_SIZE + threadIdx.y;
  int col = blockIdx.x * BLOCK_SIZE + threadIdx.x;
  if (row >= N || col >= N) return;
  int idx = row * N + col;

  float v = gen_iter_value(idx, iteration, OP_ID);
  float value = A[idx];
#pragma unroll 4
  for (int k = 0; k < iters; ++k) { value += v; }

  // Anti-DCE: write only element 0 with a volatile store so the compiler
  // cannot drop the loop. Other threads do work, none of which is dead-stored.
  if (idx == 0) {
    volatile float* vo = reinterpret_cast<volatile float*>(C);
    *vo = value;
  }
}

}  // namespace

// Unique-symbol kernels (per-op) so nsys distinguishes them by name.
template <int BLOCK_SIZE>
__global__ void microbenchSourceKernel(float* C, const float* A, int N, int iters, uint32_t iter) {
  matrix_add_body<static_cast<int>(MicroOpId::kSource), BLOCK_SIZE>(C, A, N, iters, iter);
}
template <int BLOCK_SIZE>
__global__ void microbenchMid1Kernel(float* C, const float* A, int N, int iters, uint32_t iter) {
  matrix_add_body<static_cast<int>(MicroOpId::kMid1), BLOCK_SIZE>(C, A, N, iters, iter);
}
template <int BLOCK_SIZE>
__global__ void microbenchMid2Kernel(float* C, const float* A, int N, int iters, uint32_t iter) {
  matrix_add_body<static_cast<int>(MicroOpId::kMid2), BLOCK_SIZE>(C, A, N, iters, iter);
}
template <int BLOCK_SIZE>
__global__ void microbenchMid3Kernel(float* C, const float* A, int N, int iters, uint32_t iter) {
  matrix_add_body<static_cast<int>(MicroOpId::kMid3), BLOCK_SIZE>(C, A, N, iters, iter);
}
template <int BLOCK_SIZE>
__global__ void microbenchSinkKernel(float* C, const float* A, int N, int iters, uint32_t iter) {
  matrix_add_body<static_cast<int>(MicroOpId::kSink), BLOCK_SIZE>(C, A, N, iters, iter);
}

void launch_matrix_add(MicroOpId op_id,
                       int N,
                       int iters,
                       const float* A,
                       const float* /*B*/,  // currently unused (see header)
                       float* C,
                       uint32_t iteration,
                       cudaStream_t stream) {
  constexpr int BLOCK = 16;
  dim3 threads(BLOCK, BLOCK);
  dim3 grid((N + BLOCK - 1) / BLOCK, (N + BLOCK - 1) / BLOCK);

  switch (op_id) {
    case MicroOpId::kSource:
      microbenchSourceKernel<BLOCK><<<grid, threads, 0, stream>>>(C, A, N, iters, iteration); break;
    case MicroOpId::kMid1:
      microbenchMid1Kernel<BLOCK><<<grid, threads, 0, stream>>>(C, A, N, iters, iteration); break;
    case MicroOpId::kMid2:
      microbenchMid2Kernel<BLOCK><<<grid, threads, 0, stream>>>(C, A, N, iters, iteration); break;
    case MicroOpId::kMid3:
      microbenchMid3Kernel<BLOCK><<<grid, threads, 0, stream>>>(C, A, N, iters, iteration); break;
    case MicroOpId::kSink:
      microbenchSinkKernel<BLOCK><<<grid, threads, 0, stream>>>(C, A, N, iters, iteration); break;
  }
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) {
    std::fprintf(stderr, "launch_matrix_add: cuda error: %s\n", cudaGetErrorString(err));
  }
}
