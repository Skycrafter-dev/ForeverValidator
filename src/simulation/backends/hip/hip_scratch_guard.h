#ifndef FOREVERVALIDATOR_HIP_SCRATCH_GUARD_H
#define FOREVERVALIDATOR_HIP_SCRATCH_GUARD_H

#include "simulation/backends/hip/hip_scratch_size.h"

#include <hip/hip_runtime.h>

#include <cstddef>
#include <initializer_list>
#include <string>
#include <utility>

namespace forevervalidator::simulation::hip_scratch {

// Whether every one of these kernels has a scratch size its waves may run
// with on the current AMD card (ScratchSizeSafe: some hold the card until the
// driver resets the display). The build gives each kernel one
// (tools/hip_scratch_sizes.py); a binary that skipped that step is refused
// here, before the launch.
inline bool Safe(std::initializer_list<std::pair<const char *, const void *>> kernels,
                 std::string *diagnostic) {
    for (const auto &[name, kernel] : kernels) {
        hipFuncAttributes attributes{};
        const hipError_t error = hipFuncGetAttributes(&attributes, kernel);
        const bool known = error == hipSuccess && attributes.localSizeBytes >= 0;
        // (0: the kernel uses none)
        if (known && (attributes.localSizeBytes == 0 ||
                      ScratchSizeSafe(static_cast<std::size_t>(attributes.localSizeBytes)))) {
            continue;
        }
        if (diagnostic != nullptr) {
            *diagnostic = std::string("not started on this AMD GPU: the ") + name +
                    " kernel's scratch size is " +
                    (known ? "unsafe (" + std::to_string(attributes.localSizeBytes) + " bytes a thread)"
                           : "not known (" + std::string(hipGetErrorString(error)) + ")");
        }
        return false;
    }
    return true;
}

}  // namespace forevervalidator::simulation::hip_scratch

#endif
