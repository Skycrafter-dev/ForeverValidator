// Generated from src/simulation/backends/cuda/cuda_slice_timer.cuh by tools/hipify_backend.py. Do not edit.
#include "hip/hip_runtime.h"
#ifndef FOREVERVALIDATOR_SIMULATION_BACKENDS_HIP_HIP_SLICE_TIMER_CUH
#define FOREVERVALIDATOR_SIMULATION_BACKENDS_HIP_HIP_SLICE_TIMER_CUH

#include <hip/hip_runtime.h>

#include <cstdint>

namespace forevervalidator::simulation::hip {

// The device's timer, for the time limit of one of several launches that do
// one long run in turns: %globaltimer (ns) on NVIDIA, the constant-rate wall
// clock on AMD (hipDeviceAttributeWallClockRate).
__device__ __forceinline__ std::uint64_t SliceTimer() {
#if defined(__HIP_PLATFORM_AMD__)
    return static_cast<std::uint64_t>(wall_clock64());
#else
    std::uint64_t time;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(time));
    return time;
#endif
}

// SliceTimer's units in a millisecond; 0 when the device does not say.
inline double SliceTimerTicksPerMillisecond([[maybe_unused]] int device) {
#if defined(__HIP_PLATFORM_AMD__)
    // (the rate is in kHz)
    int wallClockRate = 0;
    if (hipDeviceGetAttribute(&wallClockRate, hipDeviceAttributeWallClockRate,
                              device) != hipSuccess ||
        wallClockRate <= 0) {
        return 0.0;
    }
    return static_cast<double>(wallClockRate);
#else
    return 1.0e6;
#endif
}

}  // namespace forevervalidator::simulation::hip

#endif
