// The search core (generated/core) on a HIP card: what its CUDA source says about a warp of 32, for a wave of 32.
// All 32 lanes of a block come to each of these together (a core kernel's blocks have 32 threads), so nothing has to be waited for.
// Waves of 64 (Radeon VII, Vega, Instinct) are not used by the core: HipCoreFitsCard.
#ifndef FOREVERVALIDATOR_HIP_CORE_ADAPTER_H
#define FOREVERVALIDATOR_HIP_CORE_ADAPTER_H

#include "simulation/backends/hip/hip_scratch_guard.h"
#include <hip/hip_runtime.h>
#include <cstdint>

#if defined(__HIP_PLATFORM_NVIDIA__)
__device__ __forceinline__ std::uint32_t HipCoreBallot(std::uint32_t mask, bool here) { return __ballot_sync(mask, here); }
__device__ __forceinline__ bool HipCoreAny(std::uint32_t mask, bool here) { return __any_sync(mask, here); }
template <typename T> __device__ __forceinline__ T HipCoreShuffle(std::uint32_t mask, T value, std::uint32_t lane) { return __shfl_sync(mask, value, lane); }
template <typename T> __device__ __forceinline__ T HipCoreShuffleUp(std::uint32_t mask, T value, std::uint32_t by) { return __shfl_up_sync(mask, value, by); }
template <typename T> __device__ __forceinline__ T HipCoreShuffleXor(std::uint32_t mask, T value, std::uint32_t with) { return __shfl_xor_sync(mask, value, with); }
inline bool HipCoreFitsCard() { return true; }
#else
__device__ __forceinline__ std::uint32_t HipCoreBallot(std::uint32_t, bool here) { return static_cast<std::uint32_t>(__ballot(here)); }
__device__ __forceinline__ bool HipCoreAny(std::uint32_t, bool here) { return static_cast<std::uint32_t>(__ballot(here)) != 0u; }
template <typename T> __device__ __forceinline__ T HipCoreShuffle(std::uint32_t, T value, std::uint32_t lane) { return __shfl(value, static_cast<int>(lane), 32); }
template <typename T> __device__ __forceinline__ T HipCoreShuffleUp(std::uint32_t, T value, std::uint32_t by) { return __shfl_up(value, static_cast<int>(by), 32); }
template <typename T> __device__ __forceinline__ T HipCoreShuffleXor(std::uint32_t, T value, std::uint32_t with) { return __shfl_xor(value, static_cast<int>(with), 32); }
inline bool HipCoreFitsCard() {
    int device = 0, lanes = 0;
    return hipGetDevice(&device) == hipSuccess && hipDeviceGetAttribute(&lanes, hipDeviceAttributeWarpSize, device) == hipSuccess && lanes == 32;
}
#endif

#endif
