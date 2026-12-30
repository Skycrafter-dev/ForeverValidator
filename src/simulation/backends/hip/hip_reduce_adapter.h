#ifndef FOREVERVALIDATOR_HIP_REDUCE_ADAPTER_H
#define FOREVERVALIDATOR_HIP_REDUCE_ADAPTER_H

#include <cstddef>

#if defined(__HIP_PLATFORM_NVIDIA__)
#include <cub/device/device_reduce.cuh>
#else
#include <hip/hip_runtime.h>

#include "simulation/backends/hip/hip_scratch_guard.h"

#include <algorithm>
#include <new>
#endif

namespace forevervalidator::simulation {

#if defined(__HIP_PLATFORM_NVIDIA__)

struct HipDeviceReduce {
    template<typename... Arguments>
    static hipError_t Reduce(Arguments &&...arguments) {
        return hipCUDAErrorTohipError(cub::DeviceReduce::Reduce(
                static_cast<Arguments &&>(arguments)...));
    }
};

#else

// The search's own reduction instead of hipCUB's: rocPRIM picks its kernels
// by the card's name at run time but fills only those for the chip it was
// compiled for, so code built for a whole family (gfx11-generic, ...) ran
// empty kernels. The operator must be associative and commutative, as CUB's.
namespace hip_reduce_detail {

constexpr unsigned kBlock = 128u;     // a block's values fit in shared memory (a sample is ~330 bytes)
constexpr unsigned kMaxBlocks = 64u;

// A block's values, uninitialized: a sample has default member initializers,
// which shared memory cannot run.
template<typename T>
struct alignas(T) Storage {
    unsigned char bytes[sizeof(T) * kBlock];
};

// Folds the block's values into values[0]; present[i]: values[i] holds one.
template<typename T, typename Op>
__device__ void ReduceBlock(T *values, bool *present, Op op) {
    const unsigned thread = threadIdx.x;
    __syncthreads();
    for (unsigned width = kBlock / 2u; width > 0u; width /= 2u) {
        if (thread < width && present[thread + width]) {
            if (present[thread]) {
                values[thread] = op(values[thread], values[thread + width]);
            } else {
                new (&values[thread]) T(values[thread + width]);
                present[thread] = true;
            }
        }
        __syncthreads();
    }
}

template<typename T, typename Input, typename Op>
__global__ __launch_bounds__(kBlock) void ReducePartsKernel(
        Input input, std::size_t count, Op op, T *parts, bool *partPresent) {
    __shared__ Storage<T> storage;
    __shared__ bool present[kBlock];
    T *const values = reinterpret_cast<T *>(storage.bytes);
    const unsigned thread = threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * kBlock;
    std::size_t index = static_cast<std::size_t>(blockIdx.x) * kBlock + thread;
    present[thread] = index < count;
    if (index < count) {
        T value = input[index];
        for (index += stride; index < count; index += stride) value = op(value, input[index]);
        new (&values[thread]) T(value);
    }
    ReduceBlock(values, present, op);
    if (thread == 0u) {
        partPresent[blockIdx.x] = present[0];
        if (present[0]) new (&parts[blockIdx.x]) T(values[0]);
    }
}

template<typename T, typename Output, typename Op>
__global__ __launch_bounds__(kBlock) void ReduceFinalKernel(
        const T *parts, const bool *partPresent, unsigned partCount, Op op, T initial, Output output) {
    __shared__ Storage<T> storage;
    __shared__ bool present[kBlock];
    T *const values = reinterpret_cast<T *>(storage.bytes);
    const unsigned thread = threadIdx.x;
    present[thread] = thread < partCount && partPresent[thread];
    if (present[thread]) new (&values[thread]) T(parts[thread]);
    ReduceBlock(values, present, op);
    if (thread == 0u) *output = present[0] ? op(initial, values[0]) : initial;
}

}  // namespace hip_reduce_detail

struct HipDeviceReduce {
    // CUB's DeviceReduce::Reduce: a null temporary asks for its size.
    template<typename Input, typename Output, typename Count, typename Op, typename T>
    static hipError_t Reduce(void *temporary, std::size_t &temporaryBytes, Input input, Output output,
                             Count count, Op op, T initial, hipStream_t stream = nullptr) {
        using namespace hip_reduce_detail;
        static_assert(kMaxBlocks <= kBlock);
        const std::size_t bytes = sizeof(T) * kMaxBlocks + sizeof(bool) * kMaxBlocks;
        if (temporary == nullptr) {
            temporaryBytes = bytes;
            return hipSuccess;
        }
        if (temporaryBytes < bytes) return hipErrorInvalidValue;
        if (!hip_scratch::Safe({{"reduction", reinterpret_cast<const void *>(ReducePartsKernel<T, Input, Op>)},
                                {"reduction", reinterpret_cast<const void *>(ReduceFinalKernel<T, Output, Op>)}},
                               nullptr)) {
            return hipErrorNotSupported;
        }
        const std::size_t items = count > 0 ? static_cast<std::size_t>(count) : 0u;
        const unsigned blocks = static_cast<unsigned>(
                std::clamp<std::size_t>((items + kBlock - 1u) / kBlock, 1u, kMaxBlocks));
        T *const parts = static_cast<T *>(temporary);
        bool *const partPresent = reinterpret_cast<bool *>(parts + kMaxBlocks);
        ReducePartsKernel<T><<<blocks, kBlock, 0, stream>>>(input, items, op, parts, partPresent);
        ReduceFinalKernel<T><<<1u, kBlock, 0, stream>>>(parts, partPresent, blocks, op, initial, output);
        return hipGetLastError();
    }
};

#endif

}  // namespace forevervalidator::simulation

#endif
