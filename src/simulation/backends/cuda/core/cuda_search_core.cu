// The search's core kernel (core/cuda_core_kernel.h).
#include <cuda_runtime.h>
#include <cub/device/device_reduce.cuh>
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <set>
#include <string>
#include <thread>
#include <tuple>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

#define FOREVERVALIDATOR_CUDA_CORE_KERNEL 1
// FOREVERVALIDATOR_CORE_ALL_INLINE: whatever is not marked __noinline__ goes into the kernel.
#if defined(__CUDACC__) && defined(FOREVERVALIDATOR_CORE_ALL_INLINE)
#define inline __forceinline__
#endif
#include "simulation/backends/cuda/cuda_search_device.cuh"

namespace forevervalidator::simulation {

#include "simulation/backends/cuda/core/cuda_search_core.cuh"

}  // namespace forevervalidator::simulation
