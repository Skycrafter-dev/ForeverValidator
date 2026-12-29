// A capacity and the buffers it stands for (host).
#ifndef TW_GPU_CAPACITY_H
#define TW_GPU_CAPACITY_H

#include <cstddef>

namespace tw::gpu {

// `capacity` = `needed` once `allocate` has made every buffer it stands for, 0 when one of them failed: the buffers that
// failed are gone (DevBuffer::Alloc frees first), and a capacity kept or raised would make the next call skip them.
template <class T, class Allocate>
bool GrowCapacity(T &capacity, T needed, Allocate &&allocate) {
    capacity = T{};
    if (!allocate()) return false;
    capacity = needed;
    return true;
}

// AMD: whether a kernel's `bytesPerThread` of scratch is a size the lanes may run with. A wave's scratch (32 threads,
// rounded up to 256 bytes or 1 KB by the runtime) follows the one before: when they are whole multiples of 4 KB apart, every
// wave's hot stack slots share the same few places of the memory system. Measured on an RX 9070 XT: multiples of 4 KB 7%
// slower, of 16 KB 3 times slower; of 8 KB the driver reset the display. 0 (not known) is not safe either.
// (ForeverTAS's packaging/release/verify_hip_targets.py checks the same rule in the compiled code.)
constexpr bool ScratchSizeSafe(std::size_t bytesPerThread) {
    constexpr std::size_t kRound = 1024u, kSpacing = 4096u;
    return bytesPerThread != 0u && (bytesPerThread * 32u + kRound - 1u) / kRound * kRound % kSpacing != 0u;
}
// The scratch each further entry adds: enough to leave an unsafe range, too little to reach the next one. 64 because a
// kernel that holds an object aligned to 64 bytes (the scripts') has its size rounded to that: 32 more could change nothing.
constexpr std::size_t kScratchShift = 64u;
// Three entries: without any shift, with one and with two. The rounding can turn the first shift into 128 bytes, from one
// unsafe range to the next (the scripts' kernel on gfx1100 and gfx1101 with the Windows compiler: 21376 and 21504). The two
// shifted ones hold the same objects at the same places within 64 bytes, so they are 64 apart and one of them is safe.
constexpr int kScratchEntries = 3;
// The first entry with a safe size, or -1 (none).
template <std::size_t N>
constexpr int SafeScratchEntry(const std::size_t (&bytesPerThread)[N]) {
    for (std::size_t k = 0u; k < N; ++k) {
        if (ScratchSizeSafe(bytesPerThread[k])) return static_cast<int>(k);
    }
    return -1;
}

}  // namespace tw::gpu

#endif
