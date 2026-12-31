// Generated from src/simulation/backends/cuda/core/cuda_search_core.cu by tools/hipify_backend.py. Do not edit.
// The search's core kernel (core/hip_core_kernel.h).
#include <hip/hip_runtime.h>
#include "simulation/backends/hip/hip_reduce_adapter.h"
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

#define FOREVERVALIDATOR_HIP_CORE_KERNEL 1
// FOREVERVALIDATOR_CORE_ALL_INLINE: whatever is not marked __noinline__ goes into the kernel.
#if defined(__HIPCC__) && defined(FOREVERVALIDATOR_CORE_ALL_INLINE)
#define inline __forceinline__
#endif
#include "simulation/backends/hip/generated/hip_search_device.cuh"

namespace forevervalidator::simulation {

#include "simulation/backends/hip/generated/core/hip_search_core.cuh"

}  // namespace forevervalidator::simulation
