#ifndef FOREVERVALIDATOR_EXPERIMENTAL_TEMPORAL_HISTORY_H
#define FOREVERVALIDATOR_EXPERIMENTAL_TEMPORAL_HISTORY_H

#include <forevervalidator/experimental/temporal_scalar_ticks.h>
#include <forevervalidator/experimental/temporal_ticks.h>

#include <cstddef>
#include <cstdint>
#include <type_traits>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define FV_TEMPORAL_HISTORY_INLINE __host__ __device__ inline
#else
#define FV_TEMPORAL_HISTORY_INLINE inline
#endif

namespace forevervalidator::experimental {

// What one attempt's condition and Custom programs remember of its latest
// ticks: ticks_at_least's answers, and ticks_ago/sum_ticks/max_ticks's values.
// A native judge keeps one per candidate, in Bytes(its value channels) bytes,
// only for a search whose programs read the past.
struct TemporalHistory {
    TemporalTickHistory ticks;
    TemporalScalarHistory scalars;   // last: see TemporalScalarHistory::Bytes

    FV_TEMPORAL_HISTORY_INLINE static constexpr std::size_t Bytes(std::uint32_t channels) {
        return sizeof(TemporalTickHistory) + TemporalScalarHistory::Bytes(channels);
    }
    FV_TEMPORAL_HISTORY_INLINE void Clear() {
        ticks.Clear();
        scalars.Clear();
    }
    // Once on each observed physics tick, before its answers and values are recorded.
    FV_TEMPORAL_HISTORY_INLINE void Begin(std::int64_t timeMs, std::uint32_t tickMs,
                                          std::uint32_t predicates, std::uint32_t channels) {
        ticks.Begin(timeMs, tickMs, predicates);
        scalars.Begin(timeMs, tickMs, channels);
    }
};

static_assert(std::is_trivially_copyable_v<TemporalHistory> && std::is_standard_layout_v<TemporalHistory>);
static_assert(alignof(TemporalHistory) == 8u && TemporalHistory::Bytes(0u) % 8u == 0u &&
              TemporalHistory::Bytes(kTemporalScalarChannels) == sizeof(TemporalHistory));

}  // namespace forevervalidator::experimental

#undef FV_TEMPORAL_HISTORY_INLINE
#endif
