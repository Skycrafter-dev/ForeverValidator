#ifndef FOREVERVALIDATOR_HIP_SCRATCH_SIZE_H
#define FOREVERVALIDATOR_HIP_SCRATCH_SIZE_H

#include <cstddef>

namespace forevervalidator::simulation::hip_scratch {

// AMD: whether a kernel's `bytesPerThread` of scratch is a size its waves may
// run with. A wave's scratch (32 threads, rounded up to 256 bytes or 1 KB by
// the runtime) follows the one before: when they are whole multiples of 4 KB
// apart, every wave's hot stack slots share the same few places of the memory
// system. Measured on an RX 9070 XT: multiples of 4 KB 7% slower, of 16 KB
// 3 times slower; of 8 KB the driver reset the display. 0 (not known) is not
// safe either. (ForeverTAS's packaging/release/verify_hip_targets.py checks
// the same rule in the compiled code.)
constexpr bool ScratchSizeSafe(std::size_t bytesPerThread) {
    constexpr std::size_t round = 1024u, spacing = 4096u;
    return bytesPerThread != 0u &&
           (bytesPerThread * 32u + round - 1u) / round * round % spacing != 0u;
}

}  // namespace forevervalidator::simulation::hip_scratch

#endif
