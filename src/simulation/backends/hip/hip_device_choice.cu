// Which graphics card the calling thread's HIP work runs on.
#include <forevervalidator/validation.h>

#include <hip/hip_runtime_api.h>

#include <cstddef>

namespace forevervalidator {

namespace {

// The card with the most compute units, then the most memory: HIP lists the
// cards in its own order, which can put a computer's integrated graphics first.
int StrongestHipDevice() {
    int count = 0;
    if (hipGetDeviceCount(&count) != hipSuccess || count <= 1) return 0;
    int best = 0;
    int bestUnits = -1;
    std::size_t bestMemory = 0u;
    for (int device = 0; device < count; ++device) {
        hipDeviceProp_t properties{};
        if (hipGetDeviceProperties(&properties, device) != hipSuccess) continue;
        if (properties.multiProcessorCount > bestUnits ||
            (properties.multiProcessorCount == bestUnits && properties.totalGlobalMem > bestMemory)) {
            best = device;
            bestUnits = properties.multiProcessorCount;
            bestMemory = properties.totalGlobalMem;
        }
    }
    return best;
}

}  // namespace

void UseStrongestHipDevice() noexcept {
    static const int device = StrongestHipDevice();
    static_cast<void>(hipSetDevice(device));
}

}  // namespace forevervalidator
