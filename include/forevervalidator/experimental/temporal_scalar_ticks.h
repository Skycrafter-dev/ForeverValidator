#ifndef FOREVERVALIDATOR_EXPERIMENTAL_TEMPORAL_SCALAR_TICKS_H
#define FOREVERVALIDATOR_EXPERIMENTAL_TEMPORAL_SCALAR_TICKS_H

#include <cfloat>
#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define FV_SCALAR_TICKS_INLINE __host__ __device__ inline
#else
#define FV_SCALAR_TICKS_INLINE inline
#endif

namespace forevervalidator::experimental {

inline constexpr std::uint32_t kTemporalScalarChannels = 8u;
inline constexpr std::uint32_t kTemporalScalarSamples = 32u;
static_assert(kTemporalScalarSamples == 32u, "one validity-mask bit per physical sample");

struct TemporalScalarResult {
    bool known = false;
    double value = 0.0; // not a value when known == false
};

// Per-candidate, POD-like storage. Allocate only when a program needs numeric history.
// A cloned branch gets its own copy. A new attempt must start with an empty instance.
// The clock belongs to the whole frame; a missing channel reading is not a missing tick.
struct TemporalScalarHistory {
    // What the first `channels` channels take: the samples come last, so a judge
    // that keeps many histories allocates only its own channels (and then
    // starts one with Clear, and copies that many bytes of it).
    FV_SCALAR_TICKS_INLINE static constexpr std::size_t Bytes(std::uint32_t channels) {
        return sizeof(TemporalScalarHistory) -
                (kTemporalScalarChannels - channels) * kTemporalScalarSamples * sizeof(double);
    }

    // An empty history. It leaves the samples as they are: none is known.
    FV_SCALAR_TICKS_INLINE void Clear() {
        last_ = 0;
        for (std::uint32_t c = 0; c < kTemporalScalarChannels; ++c) known_[c] = 0u;
        period_ = head_ = active_ = 0u;
        largest_[0] = largest_[1] = 0u;
    }

    FV_SCALAR_TICKS_INLINE void Begin(std::int64_t ms, std::uint32_t tickMs, std::uint32_t channels) {
        const bool valid = tickMs != 0u && channels != 0u && channels <= kTemporalScalarChannels;
        // Test progression using unsigned distance only after strict signed ordering.
        // This avoids signed overflow at either int64 endpoint; a huge jump never wraps into a small step.
        const bool next = valid && active_ != 0u && tickMs == period_ && ms > last_ &&
                static_cast<std::uint64_t>(ms) - static_cast<std::uint64_t>(last_) == tickMs;
        head_ = next ? (head_ + 1u) & (kTemporalScalarSamples - 1u) : 0u;
        const auto mask = ~(std::uint32_t{1} << head_);
        const auto previouslyActive = active_;
        active_ = valid ? channels : 0u;
        for (std::uint32_t c = 0; c < active_; ++c) {
            // Newly re-enabled channels cannot recover stale bits from before deactivation.
            known_[c] = next && c < previouslyActive ? known_[c] & mask : 0u;
        }
        for (auto &entry : largest_) if (!next || (entry & 31u) == head_) entry = 0u;
        last_ = ms;
        period_ = tickMs;
    }

    // One final reading per channel and frame. Recording again replaces that frame's
    // value/validity; it never creates an additional tick.
    FV_SCALAR_TICKS_INLINE void Record(std::uint32_t channel, bool available, double finiteValue) {
        if (channel >= active_) return;
        const auto bit = std::uint32_t{1} << head_;
        auto &entry = largest_[channel & 1u];
        if (Largest(entry, channel)) {
            if ((entry & 31u) == head_) entry = 0u;   // (this tick's value goes)
            else if (available && Finite(finiteValue) && Above(finiteValue, values_[channel][entry & 31u])) entry = static_cast<std::uint16_t>((entry & ~31u) | head_);
        }
        if (available && Finite(finiteValue)) {
            values_[channel][head_] = finiteValue;
            known_[channel] |= bit;
        } else {
            known_[channel] &= ~bit;
        }
    }

    FV_SCALAR_TICKS_INLINE TemporalScalarResult Ago(std::uint32_t channel, std::uint32_t age) const {
        if (channel >= active_ || age >= kTemporalScalarSamples) return {};
        const auto i = Index(age);
        if ((known_[channel] & (std::uint32_t{1} << i)) == 0u) return {};
        return {true, values_[channel][i]};
    }

    FV_SCALAR_TICKS_INLINE TemporalScalarResult Sum(std::uint32_t channel, std::uint32_t count) const {
        if (count == 0u || count > kTemporalScalarSamples || channel >= active_ || !AllKnown(channel, count)) return {};
        // Add oldest to newest, from scratch. No incremental subtraction drift at wrap-around.
        double total = 0.0;
        for (auto remaining = count; remaining != 0u; --remaining) {
            total += values_[channel][Index(remaining - 1u)];
        }
        if (!Finite(total)) return {}; // finite inputs may still overflow their sum (and what overflowed stays so)
        return {true, total};
    }

    FV_SCALAR_TICKS_INLINE TemporalScalarResult Maximum(std::uint32_t channel, std::uint32_t count) const {
        if (count == 0u || count > kTemporalScalarSamples || channel >= active_ || !AllKnown(channel, count)) return {};
        auto &entry = largest_[channel & 1u];
        if (Largest(entry, channel) && (entry >> 5u & 31u) >= count - 1u && ((head_ - entry) & 31u) < count) return {true, values_[channel][entry & 31u]};
        std::uint32_t at = Index(count - 1u);
        double largest = values_[channel][at];
        for (auto remaining = count - 1u; remaining != 0u; --remaining) {
            const double sample = values_[channel][Index(remaining - 1u)];
            if (Above(sample, largest)) { largest = sample; at = Index(remaining - 1u); }
        }
        entry = static_cast<std::uint16_t>(0x8000u | channel << 10u | (count - 1u) << 5u | at);
        return {true, largest}; // all-negative windows keep their largest negative value
    }

private:
    // By their bits: a graphics card compares doubles at a fraction of the rate of integers.
    FV_SCALAR_TICKS_INLINE static std::uint64_t Bits(double x) {
        std::uint64_t bits;
        memcpy(&bits, &x, sizeof bits);
        return bits;
    }
    FV_SCALAR_TICKS_INLINE static bool Finite(double x) {
        return (Bits(x) >> 52u & 0x7ffu) != 0x7ffu;
    }
    // a > b, for finite numbers
    FV_SCALAR_TICKS_INLINE static bool Above(double a, double b) {
        const std::uint64_t x = Bits(a), y = Bits(b), sign = std::uint64_t{1} << 63u;
        if (((x | y) & ~sign) == 0u) return false; // 0 and -0
        return (x & sign) != 0u ? (y & sign) != 0u && x < y : (y & sign) != 0u || x > y;
    }
    FV_SCALAR_TICKS_INLINE static bool Largest(std::uint32_t entry, std::uint32_t channel) {
        return entry >> 10u == (32u | channel);
    }
    // Whether the last count ticks (1 to 32) all have a value.
    FV_SCALAR_TICKS_INLINE bool AllKnown(std::uint32_t channel, std::uint32_t count) const {
        const std::uint32_t known = known_[channel];
        // (turned so that the tick at hand has the highest bit, and the one before it the next)
        const std::uint32_t latest = head_ == kTemporalScalarSamples - 1u ? known : known << (kTemporalScalarSamples - 1u - head_) | known >> (head_ + 1u);
        const std::uint32_t wanted = ~std::uint32_t{0} << (kTemporalScalarSamples - count);
        return (latest & wanted) == wanted;
    }
    FV_SCALAR_TICKS_INLINE std::uint32_t Index(std::uint32_t age) const {
        return (head_ - age) & (kTemporalScalarSamples - 1u);
    }

    std::int64_t last_ = 0;
    std::uint32_t known_[kTemporalScalarChannels]{};
    std::uint32_t period_ = 0u;
    std::uint32_t head_ = 0u;
    std::uint32_t active_ = 0u;
    // Where Maximum found the largest value, for the next ticks' (reading up to 32 values again on every tick costs a graphics card more than the rest of
    // the program): 0 or 0x8000 | channel << 10 | (ticks looked at - 1) << 5 | its place. It is the oldest one of its size; Record moves it to a larger
    // one, Begin forgets it when its place is taken. Channels share the two by their lowest bit: who finds the other's looks at the values.
    mutable std::uint16_t largest_[2]{};
    double values_[kTemporalScalarChannels][kTemporalScalarSamples]{};
};

} // namespace forevervalidator::experimental
#undef FV_SCALAR_TICKS_INLINE
#endif
