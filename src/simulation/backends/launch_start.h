#ifndef FOREVERVALIDATOR_LAUNCH_START_H
#define FOREVERVALIDATOR_LAUNCH_START_H

#include <cstdint>

#if defined(__CUDACC__) || defined(__HIPCC__) || defined(FOREVERVALIDATOR_CUDA_CODE_ON_PROCESSOR)
#define FV_LAUNCH_HD __host__ __device__
#else
#define FV_LAUNCH_HD
#endif

namespace forevervalidator::simulation {
// A launch may have more blocks than the card runs at once (an RX 9070 XT ran 192 of 384), and those that come later must not take a slice of time
// from their own beginning: the launch would last twice as long. The first block of a launch leaves its time in a word that was 0 before.
FV_LAUNCH_HD constexpr std::uint32_t LaunchMark(std::uint64_t now) { return static_cast<std::uint32_t>(now) | 1u; }
// When the launch began, by the clock of a block that found this in the word. (The word has the clock's lower half, enough for a launch of
// two seconds; a block whose clock is a little behind the first one's begins now.)
FV_LAUNCH_HD constexpr std::uint64_t LaunchBegan(std::uint64_t now, std::uint32_t found) {
    const std::uint32_t ago = LaunchMark(now) - found;
    return found == 0u || ago > 0x7fffffffu ? now : now - ago;
}
}  // namespace forevervalidator::simulation

#undef FV_LAUNCH_HD
#endif
