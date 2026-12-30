// The size of a kernel's scratch memory on Radeon cards.
#ifndef FOREVERVALIDATOR_HIP_SCRATCH_SIZE_H
#define FOREVERVALIDATOR_HIP_SCRATCH_SIZE_H

#include <hip/hip_runtime.h>
#include <cstddef>

// Whether a kernel's scratch a thread has a size that Radeon cards run at full speed. The waves' scratch lies one behind the other, rounded up to 1 KB: whole
// multiples of 4 KB apart, all of them use the same few places of the memory. Measured with Twin's kernel on an RX 9070 XT: multiples of 4 KB 7% slower, of 16 KB
// 3 times slower, of 8 KB the driver reset the display (src/twin/gpu/tw_gpu_capacity.h, ScratchSizeSafe).
constexpr bool HipScratchSizeSafe(std::size_t bytesPerThread) { return bytesPerThread != 0u && (bytesPerThread * 32u + 1023u) / 1024u % 4u != 0u; }
static_assert(!HipScratchSizeSafe(15360u) && !HipScratchSizeSafe(11008u) && !HipScratchSizeSafe(0u) && HipScratchSizeSafe(10400u));

// A kernel's entries differ in nothing but so many bytes of scratch that nobody uses: 64 is enough to leave an unsafe range, and the second step is for a size
// that the compiler rounds up to the next unsafe one.
constexpr std::size_t HipScratchStep = 64u;

// The first of a kernel's entries with a safe size on the present card, null if there is none.
template <std::size_t N>
inline const void *HipSafeScratchEntry(const void *const (&entries)[N]) {
    for (const void *const entry : entries) {
        hipFuncAttributes kernel{};
        if (hipFuncGetAttributes(&kernel, entry) == hipSuccess && kernel.localSizeBytes > 0 && HipScratchSizeSafe(static_cast<std::size_t>(kernel.localSizeBytes))) return entry;
    }
    return nullptr;
}

#endif
