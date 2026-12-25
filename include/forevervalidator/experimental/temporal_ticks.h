#ifndef FOREVERVALIDATOR_EXPERIMENTAL_TEMPORAL_TICKS_H
#define FOREVERVALIDATOR_EXPERIMENTAL_TEMPORAL_TICKS_H

#include <cstdint>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define FV_TICK_HISTORY_INLINE __host__ __device__ inline
#else
#define FV_TICK_HISTORY_INLINE inline
#endif

namespace forevervalidator::experimental {

inline constexpr std::uint32_t kMaximumTemporalTicks = 32u;
inline constexpr std::uint32_t kMaximumTemporalPredicates = 8u;

// The latest physics sample is bit 0. Unknown means the predicate couldn't be
// evaluated at that tick, not that it was false. A comparison or negation
// must not turn a partially known history into a scored condition.
struct TemporalTickResult {
    bool known = false;
    bool holds = false;
};

struct TemporalTickHistory {
    std::uint32_t known[kMaximumTemporalPredicates]{};
    std::uint32_t matched[kMaximumTemporalPredicates]{};
    std::int64_t lastTimeMs = 0;
    std::uint32_t started = 0u;

    FV_TICK_HISTORY_INLINE void Clear() {
        for (std::uint32_t i = 0; i < kMaximumTemporalPredicates; ++i) known[i] = matched[i] = 0u;
        lastTimeMs = 0;
        started = 0u;
    }

    // Call once on each observed physics tick, BEFORE the predicates are
    // recorded. Retrying, branching, skipping a sample, or resetting a run
    // cannot count the same sample twice or reuse unrelated observations.
    FV_TICK_HISTORY_INLINE void Begin(std::int64_t timeMs,
                                     std::uint32_t tickDurationMs,
                                     std::uint32_t channels) {
        const auto count = channels < kMaximumTemporalPredicates ? channels : kMaximumTemporalPredicates;
        const bool consecutive = started != 0u && tickDurationMs != 0u &&
                timeMs >= static_cast<std::int64_t>(tickDurationMs) &&
                timeMs - static_cast<std::int64_t>(tickDurationMs) == lastTimeMs;
        for (std::uint32_t i = 0; i < count; ++i) {
            known[i] = consecutive ? known[i] << 1u : 0u;
            matched[i] = consecutive ? matched[i] << 1u : 0u;
        }
        started = 1u;
        lastTimeMs = timeMs;
    }

    FV_TICK_HISTORY_INLINE void Record(std::uint32_t slot, bool available, bool holds) {
        if (slot >= kMaximumTemporalPredicates) return;
        known[slot] |= static_cast<std::uint32_t>(available);
        matched[slot] |= static_cast<std::uint32_t>(available && holds);
    }

    // The slot of a program's first(): bit 0 says the rule holds on this tick,
    // bit 1 that it held on an earlier one. Begin moves both up, so anything
    // left there after it means an earlier tick, however long ago.
    FV_TICK_HISTORY_INLINE void RecordFirst(std::uint32_t slot, bool holds) {
        if (slot >= kMaximumTemporalPredicates) return;
        known[slot] |= 1u;
        matched[slot] = (matched[slot] != 0u ? 2u : 0u) | static_cast<std::uint32_t>(holds);
    }

    FV_TICK_HISTORY_INLINE bool First(std::uint32_t slot) const {
        return slot < kMaximumTemporalPredicates && matched[slot] == 1u;
    }

    FV_TICK_HISTORY_INLINE TemporalTickResult AtLeast(std::uint32_t slot, std::uint32_t count,
                                                std::uint32_t length) const {
        if (slot >= kMaximumTemporalPredicates || count == 0u || count > length ||
            length > kMaximumTemporalTicks) return {};
        const auto mask = ~std::uint32_t{0} >> (kMaximumTemporalTicks - length);
        if ((known[slot] & mask) != mask) return {};
        // Fixed-cost portable population count shared by CPU, CUDA and HIP.
        std::uint32_t x = matched[slot] & mask;
        x -= (x >> 1u) & 0x55555555u;
        x = (x & 0x33333333u) + ((x >> 2u) & 0x33333333u);
        x = (x + (x >> 4u)) & 0x0F0F0F0Fu;
        x = (x * 0x01010101u) >> 24u;
        return {true, x >= count};
    }
};

}  // namespace forevervalidator::experimental

#undef FV_TICK_HISTORY_INLINE
#endif
