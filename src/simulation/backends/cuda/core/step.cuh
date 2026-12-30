// The warps of a block of the core kernel go through the code together where the card waits for instructions: before the RTX 30 a warp runs
// through more code in one pass than a multiprocessor keeps at hand, and eight warps at eight places wait for it most of the time (Tesla
// T4, measured: 67 % of all waiting; in step 11 %). There all warps of a multiprocessor are one block and meet twice in each pass, so that
// what the first one fetched serves all. On the later cards each warp has a block of its own.
#pragma once
#include <cstdint>
#if !defined(FOREVERVALIDATOR_CORE_STEP)
#if defined(__CUDACC__) && !defined(__HIPCC__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
#define FOREVERVALIDATOR_CORE_STEP 12   // (of 168 registers and 5 KB of shared memory)
#else
#define FOREVERVALIDATOR_CORE_STEP 1
#endif
#endif
namespace nearlist {
constexpr std::uint32_t StepWarps = FOREVERVALIDATOR_CORE_STEP;   // of a block
// The car's place in its warp, the warp's number in the launch, a barrier of the warp (that makes its shared memory good for all of it).
__device__ __forceinline__ std::uint32_t WarpLane() { return StepWarps == 1u ? threadIdx.x : threadIdx.x & 31u; }
__device__ __forceinline__ std::uint32_t WarpAt() { return StepWarps == 1u ? blockIdx.x : blockIdx.x * StepWarps + (threadIdx.x >> 5u); }
__device__ __forceinline__ void SyncWarp() { if constexpr (StepWarps == 1u) __syncthreads(); else __syncwarp(); }
// A warp's view of the two meeting places of a pass. Each meeting takes all warps of the block: one that comes to the other place meets
// once more, and one that has no more cars meets until all are there (Rest).
struct Steps {
    std::uint32_t next = 0u;   // the place whose turn it is (the same in all warps that still go)
    __device__ __forceinline__ void Meet([[maybe_unused]] std::uint32_t place) {
        if constexpr (StepWarps != 1u) {
            if (next != place) __syncthreads_or(1);
            __syncthreads_or(1);
            next = place ^ 1u;
        }
    }
    __device__ __forceinline__ static void Rest() { if constexpr (StepWarps != 1u) while (__syncthreads_or(0) != 0) {} }
};
}  // namespace nearlist
