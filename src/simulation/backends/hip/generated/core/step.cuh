// Generated from src/simulation/backends/cuda/core/step.cuh by tools/hipify_backend.py. Do not edit.
#include "hip/hip_runtime.h"
// The warps of a block of the core kernel go through the code together where the card waits for instructions: before the RTX 30 a warp runs
// through more code in one pass than a multiprocessor keeps at hand, and eight warps at eight places wait for it most of the time (Tesla
// T4, measured: 67 % of all waiting; in step 11 %). There all warps of a multiprocessor are one block and meet twice in each pass, so that
// what the first one fetched serves all. On the later cards each warp has a block of its own.
#pragma once
#include <cstdint>
#if !defined(FOREVERVALIDATOR_CORE_STEP)
#if defined(__HIPCC__) && !defined(__HIPCC__) && defined(__HIP_ARCH__) && __HIP_ARCH__ < 800
#define FOREVERVALIDATOR_CORE_STEP 12   // (of 168 registers and 5 KB of shared memory)
#else
#define FOREVERVALIDATOR_CORE_STEP 1
#endif
#endif
namespace nearlist {
constexpr std::uint32_t StepWarps = FOREVERVALIDATOR_CORE_STEP;   // of a block
// (at the most: with few cars it is launched in blocks of one warp, for which the meetings cost nothing: meetings pay when the card is full)
__device__ __forceinline__ std::uint32_t BlockWarps() { return StepWarps == 1u ? 1u : blockDim.x >> 5u; }
// The car's place in its warp, the warp's number in the launch, a barrier of the warp (that makes its shared memory good for all of it).
__device__ __forceinline__ std::uint32_t WarpLane() { return StepWarps == 1u ? threadIdx.x : threadIdx.x & 31u; }
__device__ __forceinline__ std::uint32_t WarpAt() { return StepWarps == 1u ? blockIdx.x : blockIdx.x * BlockWarps() + (threadIdx.x >> 5u); }
__device__ __forceinline__ void SyncWarp() { if constexpr (StepWarps == 1u) __syncthreads(); else __syncwarp(); }
// The rounds of a block's warps. All that still go come to every meeting; one that has no more cars meets until all are there (Rest).
struct Steps {
    std::uint32_t pass = 0u;   // (the same in all warps that still go)
    bool away = false;         // the warp does something else this round (near.cuh, Depart)
    __device__ __forceinline__ static void All() { if constexpr (StepWarps != 1u) __syncthreads_or(1); }
    __device__ __forceinline__ static void Rest() { if constexpr (StepWarps != 1u) while (__syncthreads_or(0) != 0) {} }
};
}  // namespace nearlist
