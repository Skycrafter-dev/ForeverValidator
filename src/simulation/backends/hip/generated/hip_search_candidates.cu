// Generated from src/simulation/backends/cuda/cuda_search_candidates.cu by tools/hipify_backend.py. Do not edit.
#include "hip/hip_runtime.h"
// The kernels that make a batch's attempts: their inputs, which of them do the same, and the order in which they are driven.
#include "simulation/backends/hip/generated/hip_search_kernels.cuh"

namespace forevervalidator::simulation {
namespace {

class DeviceMt19937 {
public:
    __device__ DeviceMt19937(std::uint32_t *stateWords,
                             std::uint32_t slot,
                             std::uint32_t stride)
        : stateWords_(stateWords), slot_(slot), stride_(stride) {}

    __device__ void Seed(std::uint32_t seed,
                         std::uint64_t candidateId,
                         std::uint32_t passIndex) {
        const std::uint32_t seeds[4]{
                seed,
                static_cast<std::uint32_t>(candidateId),
                static_cast<std::uint32_t>(candidateId >> 32u),
                passIndex};
        // std::seed_seq's generate() for 624 words: in each of its two
        // passes a step from word k changes the words k + 306, k + 317 and
        // k. Only what the last of the three gets is stored, once a step:
        // it tells the other two as well, so every word is made from what
        // was stored 306, 317, 318 and 11 steps before. What a loop has
        // read or made in its last 13 steps stays in registers (unrolled
        // by 13 these are never moved). A half of the memory traffic of
        // keeping the words themselves.
        constexpr std::uint32_t n = 624u;
        constexpr std::uint32_t unchanged = 0x8b8b8b8bu;
        // (what was made in step k - 13 ... k - 1, and what is stored for
        // 13 neighbouring words)
        std::uint32_t made[13], kept[13];
#pragma unroll
        for (std::uint32_t index = 0u; index < 13u; ++index) {
            made[index] = 0u;
            kept[index] = 0u;
        }
        // The first pass. (Step 0, whose argument is 0 as its three words
        // are equal and cancel to one of them: 0x8b8b8b8b mixed gives
        // 1371501266.)
        std::uint32_t previous = 1371501266u + 4u;
        State(0u) = previous;
        Push(made, previous);
#pragma unroll 13
        for (std::uint32_t k = 1u; k < 306u; ++k) {
            // (made[2] is 0 before the 11th step)
            previous = 1664525u * Mixed(unchanged ^ (unchanged + made[2]) ^ previous) +
                       k + (k <= 4u ? seeds[k - 1u] : 0u);
            State(k) = previous;
            Push(made, previous);
        }
#pragma unroll 1
        for (std::uint32_t k = 306u; k < 318u; ++k) {
            const std::uint32_t from = k - 306u;
            Push(kept, State(from));
            const std::uint32_t own =
                    unchanged + kept[12] - from -
                    (from == 0u ? 4u : from <= 4u ? seeds[from - 1u] : 0u) +
                    kept[1];
            previous = 1664525u * Mixed(own ^ (unchanged + made[2]) ^ previous) + k;
            State(k) = previous;
            Push(made, previous);
        }
#pragma unroll 13
        for (std::uint32_t k = 318u; k < n; ++k) {
            const std::uint32_t from = k - 306u;
            Push(kept, State(from));
            const std::uint32_t own = unchanged + kept[12] - from + kept[1];
            previous = 1664525u * Mixed(own ^ (kept[0] + made[2]) ^ previous) + k;
            State(k) = previous;
            Push(made, previous);
        }
        // The second one. (kept: the words k + 306 ... k + 318)
#pragma unroll
        for (std::uint32_t index = 0u; index < 13u; ++index) {
            made[index] = 0u;
        }
#pragma unroll 1
        for (std::uint32_t index = 306u; index < 318u; ++index) {
            Push(kept, State(index));
        }
#pragma unroll 13
        for (std::uint32_t k = 0u; k < 306u; ++k) {
            Push(kept, State(k + 318u));
            const std::uint32_t own =
                    State(k) + (kept[12] - (k + 318u)) + kept[1];
            const std::uint32_t other =
                    (kept[0] + (k < 11u ? State(k + 613u) : 0u)) ^ made[2];
            previous = 1566083941u * Mixed(own + other + previous) - k;
            State(k) = previous;
            Push(made, previous);
        }
#pragma unroll 1
        for (std::uint32_t k = 306u; k < 318u; ++k) {
            Push(kept, State(k - 306u));
            const std::uint32_t own =
                    (State(k) + (k < 317u ? State(k + 307u) : 0u)) ^
                    (kept[12] + (k - 306u)) ^ (k < 317u ? 0u : kept[1]);
            previous = 1566083941u * Mixed(own + (State(k + 306u) ^ made[2]) + previous) - k;
            State(k) = previous;
            Push(made, previous);
        }
#pragma unroll 13
        for (std::uint32_t k = 318u; k < Ahead; ++k) {
            Push(kept, State(k - 306u));
            const std::uint32_t own =
                    State(k) ^ (kept[12] + (k - 306u)) ^ kept[1];
            previous = 1566083941u *
                               Mixed(own + (kept[0] ^ made[2]) + previous) -
                       k;
            State(k) = previous;
            Push(made, previous);
        }
        // (a number takes the word 397 later: the steps after the first 16
        // numbers' are done if more are asked for)
        made_ = Ahead;
        cursor_ = 0u;
        seeded_ = true;
        ahead_ = Seeded(0u);
    }

    __device__ std::uint32_t Next() {
        // (each word is renewed when it is taken: few are)
        if (cursor_ >= 624u) {
            cursor_ = 0u;
            seeded_ = false;
        }
        std::uint32_t value = Renew(cursor_++);
        value ^= value >> 11u;
        value ^= (value << 7u) & 0x9d2c5680u;
        value ^= (value << 15u) & 0xefc60000u;
        value ^= value >> 18u;
        return value;
    }

    // A number from 0 to range, of at most 32 bits.
    __device__ std::uint64_t UniformWord(std::uint64_t range) {
        if (range == UINT32_MAX) {
            return Next();
        }
        const std::uint32_t extendedRange =
                static_cast<std::uint32_t>(range + 1u);
        std::uint64_t product =
                static_cast<std::uint64_t>(Next()) * extendedRange;
        std::uint32_t low = static_cast<std::uint32_t>(product);
        if (low < extendedRange) {
            const std::uint32_t threshold =
                    static_cast<std::uint32_t>(-extendedRange) %
                    extendedRange;
            while (low < threshold) {
                product = static_cast<std::uint64_t>(Next()) * extendedRange;
                low = static_cast<std::uint32_t>(product);
            }
        }
        return product >> 32u;
    }

    // Does not call itself for the upper half: nvcc leaves the stack of a
    // function that does out of its kernel's size. And a function of its own: it
    // is called from some 40 places, and written out in each of them it took
    // nvcc 9.4 GB of memory for sm_120.
    __device__ __noinline__ std::uint64_t UniformUnsigned(std::uint64_t minimum,
                                             std::uint64_t maximum) {
        if (minimum > maximum) {
            const std::uint64_t swap = minimum;
            minimum = maximum;
            maximum = swap;
        }
        const std::uint64_t range = maximum - minimum;
        if (range <= UINT32_MAX) {
            return UniformWord(range) + minimum;
        }
        constexpr std::uint64_t generatorRange = UINT64_C(1) << 32u;
        std::uint64_t result = 0u;
        do {
            const std::uint64_t temporary =
                    generatorRange * UniformWord(range / generatorRange);
            result = temporary + Next();
            if (result <= range && result >= temporary) {
                break;
            }
        } while (true);
        return result + minimum;
    }

    __device__ std::uint32_t UniformU32(std::uint32_t minimum,
                                       std::uint32_t maximum) {
        return static_cast<std::uint32_t>(
                UniformUnsigned(minimum, maximum));
    }

    __device__ std::int32_t UniformS32(std::int32_t minimum,
                                      std::int32_t maximum) {
        if (minimum > maximum) {
            const std::int32_t swap = minimum;
            minimum = maximum;
            maximum = swap;
        }
        const std::uint32_t unsignedMinimum =
                static_cast<std::uint32_t>(minimum);
        const std::uint32_t range =
                static_cast<std::uint32_t>(maximum) - unsignedMinimum;
        return static_cast<std::int32_t>(
                static_cast<std::uint32_t>(
                        UniformUnsigned(0u, range)) +
                unsignedMinimum);
    }

    __device__ std::int64_t UniformS64(std::int64_t minimum,
                                      std::int64_t maximum) {
        if (minimum > maximum) {
            const std::int64_t swap = minimum;
            minimum = maximum;
            maximum = swap;
        }
        const std::uint64_t unsignedMinimum =
                static_cast<std::uint64_t>(minimum);
        const std::uint64_t range =
                static_cast<std::uint64_t>(maximum) - unsignedMinimum;
        return static_cast<std::int64_t>(
                UniformUnsigned(0u, range) + unsignedMinimum);
    }

private:
    __device__ std::uint32_t &State(std::uint32_t index) {
        return stateWords_[
                static_cast<std::uint64_t>(index) * stride_ + slot_];
    }

    static constexpr std::uint32_t Ahead = 397u + 16u;

    // A word that Seed has made: what the steps after its own did to it is not
    // stored with it.
    __device__ std::uint32_t Seeded(std::uint32_t index) {
        std::uint32_t value = State(index);
        if (index < 317u) value ^= State(index + 307u);
        if (index < 306u) value ^= State(index + 318u) + (index + 318u);
        return value;
    }

    // The next steps of the second pass, up to 52 of them.
    __device__ __noinline__ void Extend() {
        std::uint32_t made[13], kept[13];
#pragma unroll 1
        for (std::uint32_t index = 0u; index < 13u; ++index) {
            made[index] = State(made_ - 13u + index);
            kept[index] = State(made_ - 319u + index);
        }
        const std::uint32_t end = made_ + 52u < 624u ? made_ + 52u : 624u;
        std::uint32_t previous = made[12];
#pragma unroll 13
        for (std::uint32_t k = made_; k < end; ++k) {
            Push(kept, State(k - 306u));
            previous = 1566083941u *
                               Mixed((State(k) ^ (kept[12] + (k - 306u)) ^
                                      kept[1]) +
                                     (kept[0] ^ made[2]) + previous) -
                       k;
            State(k) = previous;
            Push(made, previous);
        }
        made_ = end;
    }

    __device__ static std::uint32_t Mixed(std::uint32_t value) {
        return value ^ (value >> 27u);
    }

    __device__ static void Push(std::uint32_t (&window)[13],
                                std::uint32_t last) {
#pragma unroll
        for (std::uint32_t index = 0u; index < 12u; ++index) {
            window[index] = window[index + 1u];
        }
        window[12] = last;
    }

    // (ahead_: the word at index as it was before)
    __device__ std::uint32_t Renew(std::uint32_t index) {
        if (seeded_ && index < 227u && index + 397u >= made_) Extend();
        const std::uint32_t old = ahead_;
        ahead_ = index == 623u ? State(0u)
                 : seeded_     ? Seeded(index + 1u)
                               : State(index + 1u);
        const std::uint32_t value =
                (old & 0x80000000u) | (ahead_ & 0x7fffffffu);
        const std::uint32_t renewed =
                State(index < 227u ? index + 397u : index - 227u) ^
                (value >> 1u) ^ ((value & 1u) ? 0x9908b0dfu : 0u);
        State(index) = renewed;
        return renewed;
    }

    std::uint32_t *stateWords_ = nullptr;
    std::uint32_t slot_ = 0u;
    std::uint32_t stride_ = 0u;
    std::uint32_t cursor_ = 624u;
    std::uint32_t ahead_ = 0u;
    std::uint32_t made_ = 0u;
    bool seeded_ = false;
};

__device__ void ShuffleIndices(std::uint32_t *indices,
                               std::uint32_t count,
                               DeviceMt19937 &random) {
    if (count <= 1u) {
        return;
    }
    const std::uint64_t generatorRange = UINT32_MAX;
    const std::uint64_t range = count;
    if (generatorRange / range >= range) {
        std::uint32_t index = 1u;
        if ((range % 2u) == 0u) {
            const std::uint32_t selected =
                    random.UniformU32(0u, 1u);
            const std::uint32_t swap = indices[index];
            indices[index] = indices[selected];
            indices[selected] = swap;
            ++index;
        }
        while (index != count) {
            const std::uint64_t swapRange =
                    static_cast<std::uint64_t>(index) + 1u;
            const std::uint64_t position = random.UniformUnsigned(
                    0u, swapRange * (swapRange + 1u) - 1u);
            const std::uint32_t first =
                    static_cast<std::uint32_t>(
                            position / (swapRange + 1u));
            const std::uint32_t second =
                    static_cast<std::uint32_t>(
                            position % (swapRange + 1u));
            std::uint32_t swap = indices[index];
            indices[index] = indices[first];
            indices[first] = swap;
            ++index;
            swap = indices[index];
            indices[index] = indices[second];
            indices[second] = swap;
            ++index;
        }
        return;
    }
    for (std::uint32_t index = 1u; index < count; ++index) {
        const std::uint32_t selected =
                random.UniformU32(0u, index);
        const std::uint32_t swap = indices[index];
        indices[index] = indices[selected];
        indices[selected] = swap;
    }
}

// The first places of a list of count indices after ShuffleIndices, by the
// same random numbers: what a step puts at one of them is the index it has
// come to, and nothing comes back from a later place. So the list itself is
// not needed.
constexpr std::uint32_t FirstShuffled = 8u;
__device__ void ShuffleFirstPlaces(std::uint32_t (&first)[FirstShuffled],
                                   std::uint32_t count,
                                   DeviceMt19937 &random) {
    for (std::uint32_t place = 0u; place < FirstShuffled; ++place) {
        first[place] = place;
    }
    if (count <= 1u) {
        return;
    }
    const auto exchange = [&](std::uint32_t index, std::uint32_t selected) {
        if (selected >= FirstShuffled) {
            return;
        }
        if (index < FirstShuffled) {
            const std::uint32_t other = first[index];
            first[index] = first[selected];
            first[selected] = other;
        } else {
            first[selected] = index;
        }
    };
    const std::uint64_t range = count;
    std::uint32_t index = 1u;
    if (UINT32_MAX / range < range) {
        for (; index < count; ++index) {
            exchange(index, random.UniformU32(0u, index));
        }
        return;
    }
    if ((range % 2u) == 0u) {
        exchange(index, random.UniformU32(0u, 1u));
        ++index;
    }
    while (index != count) {
        const std::uint64_t swapRange =
                static_cast<std::uint64_t>(index) + 1u;
        const std::uint64_t position = random.UniformUnsigned(
                0u, swapRange * (swapRange + 1u) - 1u);
        exchange(index++, static_cast<std::uint32_t>(
                position / (swapRange + 1u)));
        exchange(index++, static_cast<std::uint32_t>(
                position % (swapRange + 1u)));
    }
}

__device__ std::uint32_t NormalizeEvents(
        HipSearchInputEvent *events,
        std::uint32_t count,
        HipSearchInputEvent *temporary,
        const HipSearchInputEvent *passBaseline,
        std::uint32_t passBaselineCount,
        std::int64_t mutableFromTimeMs,
        bool legacyMutationPipeline,
        std::uint32_t capacity) {
    (void)legacyMutationPipeline;
    return hip::candidate_events::NormalizeWithPrefix(
            events, count, temporary,
            passBaseline, passBaselineCount,
            mutableFromTimeMs, capacity);
}

// The earliest time from which a candidate's inputs may differ from the
// baseline's, from the first entry of the two lists that does (INT32_MAX: no
// entry). Both are worked off in order, so up to it they do the same.
struct FirstChange {
    std::int32_t timeMs = INT32_MAX;
    bool found = false;

    __device__ void At(std::int32_t time) {
        if (!found) timeMs = time;
        found = true;
    }
    __device__ void At(std::int32_t left, std::int32_t right) {
        At(left < right ? left : right);
    }
    // The tick (from the branch) that first takes the changed input.
    __device__ std::uint32_t Tick(std::uint32_t tickDurationMs) const {
        return timeMs <= 0
                ? 0u
                : (static_cast<std::uint32_t>(timeMs) + tickDurationMs - 1u) /
                          tickDurationMs;
    }
};

__device__ std::uint32_t EffectiveChangeCount(
        const HipSearchInputEvent *baseline,
        std::uint32_t baselineCount,
        const HipSearchInputEvent *events,
        std::uint32_t eventCount,
        FirstChange *firstChange) {
    const std::uint32_t common =
            baselineCount < eventCount ? baselineCount : eventCount;
    std::uint32_t result = baselineCount > eventCount
            ? baselineCount - eventCount
            : eventCount - baselineCount;
    for (std::uint32_t index = 0u; index < common; ++index) {
        if (!SameEvent(baseline[index], events[index])) {
            firstChange->At(baseline[index].timeMs, events[index].timeMs);
            ++result;
        }
    }
    if (baselineCount != eventCount) {
        firstChange->At(baselineCount > eventCount
                ? baseline[common].timeMs : events[common].timeMs);
    }
    return result;
}

__device__ bool EncodeCandidateEdits(
        const HipSearchInputEvent *baseline,
        std::uint32_t baselineCount,
        const HipSearchInputEvent *events,
        std::uint32_t eventCount,
        std::uint32_t *sourceStates,
        hip::candidate_events::CoalescedEditStorage storage,
        std::uint32_t slot) {
    storage.counts[slot] = 0u;
    storage.erasedCounts[slot] = 0u;
    for (std::uint32_t source = 0u;
         source < baselineCount; ++source) {
        sourceStates[source] = 0u;
    }

    hip::candidate_events::EditWriter writer(storage, slot);
    std::uint32_t nextSource = 0u;
    for (std::uint32_t output = 0u;
         output < eventCount; ++output) {
        std::uint32_t source = nextSource;
        while (source < baselineCount &&
               !SameEvent(events[output], baseline[source])) {
            ++source;
        }
        if (source < baselineCount) {
            sourceStates[source] = 1u;
            nextSource = source + 1u;
        } else if (!writer.Insert(output, events[output])) {
            return false;
        }
    }
    for (std::uint32_t source = 0u;
         source < baselineCount; ++source) {
        if (sourceStates[source] != 1u &&
            !writer.Erase(source)) {
            return false;
        }
    }
    return true;
}

__device__ std::int32_t SteeringStateAt(
        const HipSearchInputEvent *events,
        std::uint32_t count,
        std::int64_t timeMs,
        std::int32_t initialState,
        bool sortedByTime = false) {
    return modifier_ops::ChannelStateAt(
            events, count, 4u, 2u, timeMs,
            sortedByTime, initialState);
}

__device__ bool SwitchStateAt(
        const HipSearchInputEvent *events,
        std::uint32_t count,
        std::uint32_t action,
        std::int64_t timeMs,
        bool initialState,
        bool sortedByTime = false) {
    return modifier_ops::ChannelStateAt(
                   events, count, action, 1u,
                   timeMs, sortedByTime,
                   initialState ? 1 : 0) != 0;
}

__device__ bool PushEvent(HipSearchInputEvent *events,
                          std::uint32_t *count,
                          std::uint32_t capacity,
                          HipSearchInputEvent event) {
    if (*count >= capacity) {
        return false;
    }
    events[*count] = event;
    ++*count;
    return true;
}

__device__ HipSearchInputEvent AnalogEvent(
        std::int64_t timeMs,
        std::uint32_t action,
        std::int32_t value) {
    return {static_cast<std::int32_t>(timeMs), action, 2u, value};
}

__device__ HipSearchInputEvent SwitchEvent(
        std::int64_t timeMs,
        std::uint32_t action,
        bool value) {
    return {static_cast<std::int32_t>(timeMs),
            action,
            1u,
            value ? 1 : 0};
}

__device__ std::uint32_t CollectEligible(
        const HipSearchInputEvent *events,
        std::uint32_t count,
        std::uint32_t *eligible,
        const HipSearchModifierConfiguration &modifier,
        bool sortedByTime) {
    return modifier_ops::CollectExistingEventEligible(
            events, count, eligible,
            modifier.window.minimumTimeMs,
            modifier.window.maximumTimeMs,
            modifier.optionFlags, sortedByTime);
}

// Both the dense and sparse insertion paths draw the same two clocks.
__device__ void DrawSteeringInsertionHold(
        const HipSearchModifierConfiguration &modifier,
        std::uint32_t tickDurationMs,
        DeviceMt19937 &random,
        std::int64_t *start,
        std::int64_t *end) {
    const std::int64_t minimumHold = modifier.timeParameterMs;
    const std::int64_t passEnd = modifier.window.maximumTimeMs;
    *start = random.UniformS64(
                     modifier.window.minimumTimeMs / tickDurationMs,
                     (passEnd - minimumHold) / tickDurationMs) * tickDurationMs;
    const std::int64_t maximumHold = modifier.steering.maximumHoldMs;
    if (maximumHold <= 0) {
        *end = *start;
        return;
    }
    const std::int64_t remaining = passEnd - *start;
    // At zero, draw from the old full range, then clip to the window.
    const std::int64_t drawLimit = minimumHold == 0 || maximumHold <= remaining
            ? maximumHold : remaining;
    const std::int64_t hold = random.UniformS64(
            minimumHold / tickDurationMs, drawLimit / tickDurationMs) * tickDurationMs;
    *end = *start + (hold <= remaining ? hold : remaining);
}

__device__ __noinline__ bool ApplyModifier(
        const HipSearchModifierConfiguration &modifier,
        std::uint32_t passIndex,
        std::uint64_t candidateId,
        DeviceMt19937 &random,
        std::uint32_t tickDurationMs,
        std::int64_t mutableFromTimeMs,
        const DeviceControlState &initialControls,
        const HipSearchInputEvent *globalBaseline,
        std::uint32_t globalBaselineCount,
        HipSearchInputEvent *events,
        std::uint32_t *eventCount,
        std::uint32_t eventCapacity,
        HipSearchInputEvent *temporary,
        HipSearchInputEvent *passBaseline,
        std::uint32_t *eligible,
        const double *smoothWeights,
        bool legacyMutationPipeline,
        bool *normalized) {
    const std::uint32_t passBaselineCount = *eventCount;
    const bool passBaselineCanonical = *normalized;
    const bool insertionRestoresHeldState =
            modifier.kind == HipSearchModifierKind::InputInsertion &&
            ((modifier.steering.enabled != 0u &&
              modifier.steering.maximumHoldMs > 0) ||
             (modifier.accelerate.enabled != 0u &&
              modifier.accelerate.maximumHoldMs > 0) ||
             (modifier.brake.enabled != 0u &&
              modifier.brake.maximumHoldMs > 0));
    const bool needsPassSnapshot =
            legacyMutationPipeline ||
            insertionRestoresHeldState ||
            (modifier.kind == HipSearchModifierKind::InputInsertion &&
             (modifier.optionFlags & 2u) != 0u) ||
            modifier.window.minimumTimeMs < mutableFromTimeMs;
    if (needsPassSnapshot) {
        for (std::uint32_t index = 0u;
             index < passBaselineCount; ++index) {
            passBaseline[index] = events[index];
        }
    }
    const HipSearchInputEvent *normalizationBaseline =
            needsPassSnapshot ? passBaseline : globalBaseline;
    const std::uint32_t normalizationBaselineCount =
            needsPassSnapshot ? passBaselineCount : globalBaselineCount;
    random.Seed(modifier.window.seed, candidateId, passIndex);

    switch (modifier.kind) {
    case HipSearchModifierKind::RandomSteering: {
        const std::uint32_t begin = *normalized
                ? modifier_ops::LowerBoundTime(
                          events, *eventCount,
                          modifier.window.minimumTimeMs)
                : 0u;
        const std::uint32_t end = *normalized
                ? modifier_ops::UpperBoundTime(
                          events, *eventCount,
                          modifier.window.maximumTimeMs)
                : *eventCount;
        for (std::uint32_t index = begin; index < end; ++index) {
            HipSearchInputEvent &event = events[index];
            if ((!*normalized &&
                 (event.timeMs < modifier.window.minimumTimeMs ||
                  event.timeMs > modifier.window.maximumTimeMs)) ||
                event.action != 4u || !IsAnalog(event)) {
                continue;
            }
            std::int32_t value =
                    random.UniformS32(-65536, 65536);
            if (value == event.value) {
                value = value == 65536 ? -65536 : 65536;
            }
            event.value = value;
        }
        if (!legacyMutationPipeline &&
            modifier.window.minimumTimeMs >= mutableFromTimeMs &&
            *normalized) {
            break;
        }
        *eventCount = NormalizeEvents(
                events, *eventCount, temporary,
                normalizationBaseline, normalizationBaselineCount,
                mutableFromTimeMs, legacyMutationPipeline,
                eventCapacity);
        if (*eventCount == UINT32_MAX) {
            return false;
        }
        *normalized = true;
        break;
    }
    case HipSearchModifierKind::ExistingEvent: {
        const std::uint32_t eligibleCount = CollectEligible(
                events, *eventCount, eligible, modifier, *normalized);
        if (eligibleCount == 0u) {
            break;
        }
        ShuffleIndices(eligible, eligibleCount, random);
        const std::uint32_t requested = random.UniformU32(
                modifier.minimumCount, modifier.maximumCount);
        const std::uint32_t count =
                requested < eligibleCount ? requested : eligibleCount;
        const std::int64_t maximumShiftTicks =
                modifier.timeParameterMs /
                static_cast<std::int64_t>(tickDurationMs);
        for (std::uint32_t index = 0u; index < count; ++index) {
            HipSearchInputEvent &event = events[eligible[index]];
            const std::int64_t shiftTicks = random.UniformS64(
                    -maximumShiftTicks, maximumShiftTicks);
            std::int64_t time =
                    static_cast<std::int64_t>(event.timeMs) +
                    shiftTicks * tickDurationMs;
            if (time < modifier.window.minimumTimeMs) {
                time = modifier.window.minimumTimeMs;
            }
            if (time > modifier.window.maximumTimeMs) {
                time = modifier.window.maximumTimeMs;
            }
            event.timeMs = static_cast<std::int32_t>(time);
            if (IsSteerAction(event.action)) {
                if ((modifier.optionFlags & 1u) != 0u) {
                    event.value = random.UniformS32(
                            modifier.secondaryAnalogMinimum,
                            modifier.secondaryAnalogMaximum);
                } else {
                    const std::int32_t delta = random.UniformS32(
                            modifier.analogMinimum,
                            modifier.analogMaximum);
                    event.value = SaturateAnalog(
                            static_cast<std::int64_t>(event.value) +
                            delta);
                }
            } else if (IsSwitch(event)) {
                event.value = event.value != 0 ? 0 : 1;
            }
        }
        if (!legacyMutationPipeline &&
            modifier.timeParameterMs == 0 &&
            modifier.window.minimumTimeMs >= mutableFromTimeMs &&
            *normalized) {
            break;
        }
        *eventCount = NormalizeEvents(
                events, *eventCount, temporary,
                normalizationBaseline, normalizationBaselineCount,
                mutableFromTimeMs, legacyMutationPipeline,
                eventCapacity);
        if (*eventCount == UINT32_MAX) {
            return false;
        }
        *normalized = true;
        break;
    }
    case HipSearchModifierKind::SmoothSteering:
        for (std::uint32_t deformation = 0u;
             deformation < modifier.minimumCount; ++deformation) {
            const std::uint32_t deformationBaselineCount =
                    *eventCount;
            const bool deformationBaselineCanonical =
                    *normalized;
            const std::int64_t minimumTick =
                    modifier.window.minimumTimeMs / tickDurationMs;
            const std::int64_t maximumTick =
                    modifier.window.maximumTimeMs / tickDurationMs;
            const std::int64_t center =
                    random.UniformS64(minimumTick, maximumTick) *
                    tickDurationMs;
            const std::int32_t amplitude = random.UniformS32(
                    modifier.analogMinimum, modifier.analogMaximum);
            std::int64_t start =
                    center - modifier.timeParameterMs;
            if (start < modifier.window.minimumTimeMs) {
                start = modifier.window.minimumTimeMs;
            }
            std::int64_t end = center + modifier.timeParameterMs;
            if (end > modifier.window.maximumTimeMs) {
                end = modifier.window.maximumTimeMs;
            }
            start = start <= 0
                    ? 0
                    : (start / tickDurationMs) * tickDurationMs;
            for (std::int64_t time = start;
                 time <= end; time += tickDurationMs) {
                const std::uint64_t distance =
                        static_cast<std::uint64_t>(
                                time > center ? time - center
                                              : center - time);
                const std::uint32_t weightIndex =
                        modifier.weightOffset +
                        static_cast<std::uint32_t>(
                                distance / tickDurationMs);
                const std::int64_t delta = static_cast<std::int64_t>(
                        llround(static_cast<double>(amplitude) *
                                smoothWeights[weightIndex]));
                const std::int32_t steeringState =
                        deformationBaselineCanonical
                        ? modifier_ops::
                                  ChannelStateAtWithAppendedRun(
                                          events,
                                          deformationBaselineCount,
                                          *eventCount,
                                          4u, 2u, time,
                                          initialControls.steerValue)
                        : SteeringStateAt(
                                  events, *eventCount, time,
                                  initialControls.steerValue);
                const std::int32_t value = SaturateAnalog(
                        static_cast<std::int64_t>(steeringState) +
                        delta);
                if (!PushEvent(
                            events, eventCount, eventCapacity,
                            AnalogEvent(time, 4u, value))) {
                    return false;
                }
            }
            *eventCount = NormalizeEvents(
                    events, *eventCount, temporary,
                    normalizationBaseline, normalizationBaselineCount,
                    mutableFromTimeMs, legacyMutationPipeline,
                    eventCapacity);
            if (*eventCount == UINT32_MAX) {
                return false;
            }
            *normalized = true;
        }
        break;
    case HipSearchModifierKind::InputInsertion: {
        const auto randomTime = [&]() {
            return random.UniformS64(
                           modifier.window.minimumTimeMs /
                                   tickDurationMs,
                           modifier.window.maximumTimeMs /
                                   tickDurationMs) *
                    tickDurationMs;
        };
        const auto randomHold = [&](std::int64_t maximum) {
            return maximum <= 0
                    ? INT64_C(0)
                    : random.UniformS64(
                                      0, maximum / tickDurationMs) *
                              tickDurationMs;
        };
        if (modifier.steering.enabled != 0u &&
            modifier.timeParameterMs <=
                    modifier.window.maximumTimeMs - modifier.window.minimumTimeMs) {
            const std::uint32_t count = random.UniformU32(
                    modifier.steering.minimumCount,
                    modifier.steering.maximumCount);
            for (std::uint32_t index = 0u; index < count; ++index) {
                std::int64_t start;
                std::int64_t end;
                DrawSteeringInsertionHold(modifier, tickDurationMs, random, &start, &end);
                const std::int32_t previous =
                        modifier_ops::RemoveActionRangeAndReadState(
                                events, eventCount, 4u, 2u,
                                start, end,
                                initialControls.steerValue);
                const std::int32_t value =
                        (modifier.optionFlags & 1u) != 0u
                        ? SaturateAnalog(
                                  static_cast<std::int64_t>(previous) +
                                  random.UniformS32(
                                          modifier.secondaryAnalogMinimum,
                                          modifier.secondaryAnalogMaximum))
                        : random.UniformS32(
                                  modifier.analogMinimum,
                                  modifier.analogMaximum);
                if (!PushEvent(
                            events, eventCount, eventCapacity,
                            AnalogEvent(start, 4u, value))) {
                    return false;
                }
                if (end > start &&
                    !PushEvent(
                            events, eventCount, eventCapacity,
                            AnalogEvent(
                                    end, 4u,
                                    SteeringStateAt(
                                            passBaseline,
                                            passBaselineCount,
                                            end,
                                            initialControls.steerValue,
                                            passBaselineCanonical)))) {
                    return false;
                }
            }
        }
        const auto insertSwitch =
                [&](const HipSearchChannel &channel,
                    std::uint32_t action) {
                    if (channel.enabled == 0u) {
                        return true;
                    }
                    const std::uint32_t count = random.UniformU32(
                            channel.minimumCount,
                            channel.maximumCount);
                    for (std::uint32_t index = 0u;
                         index < count; ++index) {
                        const std::int64_t start = randomTime();
                        std::int64_t end =
                                start + randomHold(
                                                channel.maximumHoldMs);
                        if (end > modifier.window.maximumTimeMs) {
                            end = modifier.window.maximumTimeMs;
                        }
                        const bool previous =
                                modifier_ops::
                                        RemoveActionRangeAndReadState(
                                                events, eventCount,
                                                action, 1u,
                                                start, end,
                                                action == 1u
                                                        ? initialControls.
                                                                  accelerate
                                                        : initialControls.
                                                                  brake) != 0;
                        if (!PushEvent(
                                    events, eventCount,
                                    eventCapacity,
                                    SwitchEvent(
                                            start, action, !previous))) {
                            return false;
                        }
                        if (end > start &&
                            !PushEvent(
                                    events, eventCount,
                                    eventCapacity,
                                    SwitchEvent(
                                            end, action,
                                            SwitchStateAt(
                                                    passBaseline,
                                                    passBaselineCount,
                                                    action, end,
                                                    action == 1u
                                                            ? initialControls.
                                                                      accelerate
                                                            : initialControls.
                                                                      brake,
                                                    passBaselineCanonical)))) {
                            return false;
                        }
                    }
                    return true;
                };
        if (!insertSwitch(modifier.accelerate, 1u) ||
            !insertSwitch(modifier.brake, 3u)) {
            return false;
        }
        *eventCount = NormalizeEvents(
                events, *eventCount, temporary,
                normalizationBaseline, normalizationBaselineCount,
                mutableFromTimeMs, legacyMutationPipeline,
                eventCapacity);
        if (*eventCount == UINT32_MAX) {
            return false;
        }
        if ((modifier.optionFlags & 2u) != 0u && passBaselineCanonical) {
            std::int32_t held = initialControls.steerValue;
            std::uint32_t source = 0u;
            std::uint32_t retained = 0u;
            for (std::uint32_t index = 0u; index < *eventCount; ++index) {
                const HipSearchInputEvent event = events[index];
                while (source < passBaselineCount && passBaseline[source].timeMs < event.timeMs) ++source;
                bool originalEvent = false;
                for (std::uint32_t match = source; match < passBaselineCount &&
                     passBaseline[match].timeMs == event.timeMs; ++match) {
                    originalEvent = originalEvent || SameEvent(passBaseline[match], event);
                }
                if (event.action == 4u && IsAnalog(event)) {
                    if (!originalEvent && event.value == held) continue;
                    held = event.value;
                }
                events[retained++] = event;
            }
            *eventCount = retained;
        }
        *normalized = true;
        break;
    }
    case HipSearchModifierKind::InputDeletion: {
        const auto deleteChannel =
                [&](const HipSearchChannel &channel,
                    std::uint32_t kind) {
                    if (channel.enabled == 0u) {
                        return;
                    }
                    const std::uint32_t requested =
                            random.UniformU32(
                                    0u, channel.maximumCount);
                    if (requested == 0u) {
                        return;
                    }
                    const std::uint32_t initialEligibleCount =
                            modifier_ops::CollectDeletionEligible(
                                    events, *eventCount, eligible,
                                    modifier.window.minimumTimeMs,
                                    modifier.window.maximumTimeMs,
                                    kind, *normalized);
                    std::uint32_t eligibleCount =
                            initialEligibleCount;
                    for (std::uint32_t removal = 0u;
                         removal < requested; ++removal) {
                        if (eligibleCount == 0u) {
                            break;
                        }
                        modifier_ops::SelectDeletionRank(
                                eligible, &eligibleCount,
                                random.UniformU32(
                                        0u, eligibleCount - 1u));
                    }
                    if (eligibleCount != initialEligibleCount) {
                        modifier_ops::CompactSelectedDeletionTail(
                                events, eventCount, eligible,
                                eligibleCount, initialEligibleCount);
                    }
                };
        deleteChannel(modifier.steering, 0u);
        deleteChannel(modifier.accelerate, 1u);
        deleteChannel(modifier.brake, 2u);
        if (!legacyMutationPipeline &&
            modifier.window.minimumTimeMs >= mutableFromTimeMs &&
            *normalized) {
            break;
        }
        *eventCount = NormalizeEvents(
                events, *eventCount, temporary,
                normalizationBaseline, normalizationBaselineCount,
                mutableFromTimeMs, legacyMutationPipeline,
                eventCapacity);
        if (*eventCount == UINT32_MAX) {
            return false;
        }
        *normalized = true;
        break;
    }
    }
    return true;
}

__device__ bool SparseExistingEventEligible(
        const HipSearchInputEvent &event,
        const HipSearchModifierConfiguration &modifier) {
    return event.timeMs >= modifier.window.minimumTimeMs &&
            event.timeMs <= modifier.window.maximumTimeMs &&
            ((event.action == 4u && event.valueKind == 2u) ||
             ((modifier.optionFlags & 2u) != 0u &&
              (event.action == 1u || event.action == 2u)) ||
             ((modifier.optionFlags & 4u) != 0u &&
              event.action == 3u));
}

__device__ bool SparseDeletionEligible(
        const HipSearchInputEvent &event,
        const HipSearchModifierConfiguration &modifier,
        std::uint32_t group) {
    return event.timeMs >= modifier.window.minimumTimeMs &&
            event.timeMs <= modifier.window.maximumTimeMs &&
            modifier_ops::ActionInGroup(event.action, group);
}

template<typename Predicate>
__device__ std::uint32_t CollectSparseEligible(
        const sparse_events::Candidate &candidate,
        std::uint32_t *eligible,
        const std::uint32_t *sharedEligible,
        std::uint32_t sharedEligibleCount,
        bool identityReferences,
        Predicate predicate) {
    std::uint32_t result = 0u;
    if (identityReferences && sharedEligible != nullptr) {
        for (std::uint32_t index = 0u;
             index < sharedEligibleCount; ++index) {
            const std::uint32_t ordinal = sharedEligible[index];
            if (ordinal < candidate.Count() &&
                predicate(candidate.EventAt(ordinal))) {
                eligible[result++] = ordinal;
            }
        }
        return result;
    }
    for (std::uint32_t ordinal = 0u;
         ordinal < candidate.Count(); ++ordinal) {
        if (predicate(candidate.EventAt(ordinal))) {
            eligible[result++] = ordinal;
        }
    }
    return result;
}

__device__ void EraseSparseSelectedTail(
        sparse_events::Candidate *candidate,
        std::uint32_t *eligible,
        std::uint32_t remaining,
        std::uint32_t initialEligibleCount) {
    for (std::uint32_t index = remaining + 1u;
         index < initialEligibleCount; ++index) {
        const std::uint32_t value = eligible[index];
        std::uint32_t insertion = index;
        while (insertion > remaining &&
               eligible[insertion - 1u] > value) {
            eligible[insertion] = eligible[insertion - 1u];
            --insertion;
        }
        eligible[insertion] = value;
    }
    candidate->EraseSortedOrdinals(
            eligible + remaining,
            initialEligibleCount - remaining);
}

__device__ std::uint32_t SparseEffectiveChangeCount(
        const HipSearchInputEvent *baseline,
        std::uint32_t baselineCount,
        const sparse_events::Candidate &candidate,
        FirstChange *firstChange) {
    const std::uint32_t eventCount = candidate.Count();
    const std::uint32_t common =
            baselineCount < eventCount ? baselineCount : eventCount;
    std::uint32_t result = baselineCount > eventCount
            ? baselineCount - eventCount
            : eventCount - baselineCount;
    for (std::uint32_t index = 0u; index < common; ++index) {
        if (candidate.IsBaselineAt(index)) {
            continue;
        }
        const HipSearchInputEvent event = candidate.EventAt(index);
        if (!SameEvent(baseline[index], event)) {
            firstChange->At(baseline[index].timeMs, event.timeMs);
            ++result;
        }
    }
    if (baselineCount != eventCount) {
        firstChange->At(baselineCount > eventCount
                ? baseline[common].timeMs
                : candidate.EventAt(common).timeMs);
    }
    return result;
}

__device__ bool ApplySparseModifier(
        const HipSearchModifierConfiguration &modifier,
        std::uint32_t passIndex,
        std::uint64_t candidateId,
        DeviceMt19937 &random,
        std::uint32_t tickDurationMs,
        const DeviceControlState &initialControls,
        sparse_events::Candidate *candidate,
        std::uint32_t *eligible,
        const std::uint32_t *sharedEligible,
        std::uint32_t sharedEligibleCount,
        bool identityReferences,
        const double *smoothWeights) {
    random.Seed(modifier.window.seed, candidateId, passIndex);

    switch (modifier.kind) {
    case HipSearchModifierKind::RandomSteering:
        for (std::uint32_t index = 0u;
             index < candidate->Count(); ++index) {
            HipSearchInputEvent event = candidate->EventAt(index);
            if (event.timeMs < modifier.window.minimumTimeMs ||
                event.timeMs > modifier.window.maximumTimeMs ||
                event.action != 4u || !IsAnalog(event)) {
                continue;
            }
            std::int32_t value =
                    random.UniformS32(-65536, 65536);
            if (value == event.value) {
                value = value == 65536 ? -65536 : 65536;
            }
            event.value = value;
            if (!candidate->SetAt(index, event)) {
                return false;
            }
        }
        break;
    case HipSearchModifierKind::ExistingEvent: {
        const std::uint32_t eligibleCount = CollectSparseEligible(
                *candidate, eligible, sharedEligible,
                sharedEligibleCount, identityReferences,
                [&](const HipSearchInputEvent &event) {
                    return SparseExistingEventEligible(event, modifier);
                });
        if (eligibleCount == 0u) {
            break;
        }
        std::uint32_t places[FirstShuffled];
        const bool few = modifier.maximumCount <= FirstShuffled;
        if (few) {
            ShuffleFirstPlaces(places, eligibleCount, random);
        } else {
            ShuffleIndices(eligible, eligibleCount, random);
        }
        const std::uint32_t requested = random.UniformU32(
                modifier.minimumCount, modifier.maximumCount);
        const std::uint32_t count =
                requested < eligibleCount ? requested : eligibleCount;
        const std::int64_t maximumShiftTicks =
                modifier.timeParameterMs /
                static_cast<std::int64_t>(tickDurationMs);
        for (std::uint32_t index = 0u; index < count; ++index) {
            const std::uint32_t ordinal =
                    eligible[few ? places[index] : index];
            HipSearchInputEvent event = candidate->EventAt(ordinal);
            const std::int64_t shiftTicks = random.UniformS64(
                    -maximumShiftTicks, maximumShiftTicks);
            std::int64_t time =
                    static_cast<std::int64_t>(event.timeMs) +
                    shiftTicks * tickDurationMs;
            if (time < modifier.window.minimumTimeMs) {
                time = modifier.window.minimumTimeMs;
            }
            if (time > modifier.window.maximumTimeMs) {
                time = modifier.window.maximumTimeMs;
            }
            event.timeMs = static_cast<std::int32_t>(time);
            if (IsSteerAction(event.action)) {
                if ((modifier.optionFlags & 1u) != 0u) {
                    event.value = random.UniformS32(
                            modifier.secondaryAnalogMinimum,
                            modifier.secondaryAnalogMaximum);
                } else {
                    const std::int32_t delta = random.UniformS32(
                            modifier.analogMinimum,
                            modifier.analogMaximum);
                    event.value = SaturateAnalog(
                            static_cast<std::int64_t>(event.value) +
                            delta);
                }
            } else if (IsSwitch(event)) {
                event.value = event.value != 0 ? 0 : 1;
            }
            if (!candidate->SetAt(ordinal, event)) {
                return false;
            }
        }
        candidate->Canonicalize();
        break;
    }
    case HipSearchModifierKind::SmoothSteering:
        for (std::uint32_t deformation = 0u;
             deformation < modifier.minimumCount; ++deformation) {
            const std::int64_t minimumTick =
                    modifier.window.minimumTimeMs / tickDurationMs;
            const std::int64_t maximumTick =
                    modifier.window.maximumTimeMs / tickDurationMs;
            const std::int64_t center =
                    random.UniformS64(minimumTick, maximumTick) *
                    tickDurationMs;
            const std::int32_t amplitude = random.UniformS32(
                    modifier.analogMinimum, modifier.analogMaximum);
            std::int64_t start =
                    center - modifier.timeParameterMs;
            if (start < modifier.window.minimumTimeMs) {
                start = modifier.window.minimumTimeMs;
            }
            std::int64_t end = center + modifier.timeParameterMs;
            if (end > modifier.window.maximumTimeMs) {
                end = modifier.window.maximumTimeMs;
            }
            start = start <= 0
                    ? 0
                    : (start / tickDurationMs) * tickDurationMs;
            if (!candidate->ApplySmoothSteeringRun(
                        start, end, tickDurationMs, center, amplitude,
                        smoothWeights, modifier.weightOffset,
                        initialControls.steerValue)) {
                return false;
            }
        }
        break;
    case HipSearchModifierKind::InputInsertion: {
        static_cast<void>(candidate->BeginInsertionBatch(
                (modifier.steering.enabled != 0u
                         ? modifier.steering.maximumCount : 0u) +
                (modifier.accelerate.enabled != 0u
                         ? modifier.accelerate.maximumCount : 0u) +
                (modifier.brake.enabled != 0u
                         ? modifier.brake.maximumCount : 0u)));
        auto *operationTimes =
                reinterpret_cast<std::int32_t *>(eligible);
        std::uint32_t operationCount = 0u;
        const auto randomTime = [&]() {
            return random.UniformS64(
                           modifier.window.minimumTimeMs /
                                   tickDurationMs,
                           modifier.window.maximumTimeMs /
                                   tickDurationMs) *
                    tickDurationMs;
        };
        const auto randomHold = [&](std::int64_t maximum) {
            return maximum <= 0
                    ? INT64_C(0)
                    : random.UniformS64(
                                      0, maximum / tickDurationMs) *
                              tickDurationMs;
        };
        std::uint32_t steeringOperationCount = 0u;
        if (modifier.steering.enabled != 0u &&
            modifier.timeParameterMs <=
                    modifier.window.maximumTimeMs - modifier.window.minimumTimeMs) {
            steeringOperationCount = random.UniformU32(
                    modifier.steering.minimumCount,
                    modifier.steering.maximumCount);
            for (std::uint32_t index = 0u;
                 index < steeringOperationCount; ++index) {
                std::int64_t start;
                std::int64_t end;
                DrawSteeringInsertionHold(modifier, tickDurationMs, random, &start, &end);
                // (the steering before it is asked only where it is added to: that goes through all operations so far)
                const std::int32_t previous = (modifier.optionFlags & 1u) == 0u
                        ? 0
                        : candidate->InsertionBatchChannelStateAt(
                                operationTimes,
                                0u, index, 4u, 2u, start,
                                initialControls.steerValue);
                const std::int32_t value =
                        (modifier.optionFlags & 1u) != 0u
                        ? SaturateAnalog(
                                  static_cast<std::int64_t>(previous) +
                                  random.UniformS32(
                                          modifier.secondaryAnalogMinimum,
                                          modifier.secondaryAnalogMaximum))
                        : random.UniformS32(
                                  modifier.analogMinimum,
                                  modifier.analogMaximum);
                const HipSearchInputEvent startEvent =
                        AnalogEvent(start, 4u, value);
                const HipSearchInputEvent endEvent =
                        AnalogEvent(
                                end, 4u,
                                candidate->ChannelStateAt(
                                        4u, 2u, end,
                                        initialControls.steerValue));
                if (!candidate->AppendInsertionBatchOperation(
                            operationTimes, operationCount++,
                            startEvent, endEvent, end > start)) {
                    return false;
                }
            }
        }
        std::uint32_t accelerateOperationCount = 0u;
        std::uint32_t brakeOperationCount = 0u;
        const auto insertSwitch =
                [&](const HipSearchChannel &channel,
                    std::uint32_t action,
                    std::uint32_t firstOperation,
                    std::uint32_t *channelOperationCount) {
                    if (channel.enabled == 0u) {
                        return true;
                    }
                    *channelOperationCount = random.UniformU32(
                            channel.minimumCount,
                            channel.maximumCount);
                    for (std::uint32_t index = 0u;
                         index < *channelOperationCount; ++index) {
                        const std::int64_t start = randomTime();
                        std::int64_t end =
                                start + randomHold(
                                                channel.maximumHoldMs);
                        if (end > modifier.window.maximumTimeMs) {
                            end = modifier.window.maximumTimeMs;
                        }
                        const std::int32_t initialState =
                                action == 1u
                                ? initialControls.accelerate
                                : initialControls.brake;
                        const bool previous =
                                candidate->InsertionBatchChannelStateAt(
                                        operationTimes,
                                        firstOperation, index,
                                        action, 1u, start,
                                        initialState) != 0;
                        const HipSearchInputEvent startEvent =
                                SwitchEvent(start, action, !previous);
                        const HipSearchInputEvent endEvent =
                                SwitchEvent(
                                        end, action,
                                        candidate->ChannelStateAt(
                                                action, 1u, end,
                                                initialState) != 0);
                        if (!candidate->AppendInsertionBatchOperation(
                                    operationTimes, operationCount++,
                                    startEvent, endEvent,
                                    end > start)) {
                            return false;
                        }
                    }
                    return true;
                };
        if (!insertSwitch(
                    modifier.accelerate, 1u,
                    steeringOperationCount,
                    &accelerateOperationCount) ||
            !insertSwitch(
                    modifier.brake, 3u,
                    steeringOperationCount +
                            accelerateOperationCount,
                    &brakeOperationCount) ||
            !candidate->FinishInsertionBatch(
                    operationTimes,
                    steeringOperationCount,
                    accelerateOperationCount,
                    brakeOperationCount,
                    (modifier.optionFlags & 2u) != 0u,
                    initialControls.steerValue)) {
            return false;
        }
        break;
    }
    case HipSearchModifierKind::InputDeletion: {
        bool sharedIdentityReferences = identityReferences;
        const auto deleteChannel =
                [&](const HipSearchChannel &channel,
                    std::uint32_t group) {
                    if (channel.enabled == 0u) {
                        return;
                    }
                    const std::uint32_t requested =
                            random.UniformU32(0u, channel.maximumCount);
                    if (requested == 0u) {
                        return;
                    }
                    const std::uint32_t initialEligibleCount =
                            CollectSparseEligible(
                                    *candidate, eligible,
                                    sharedEligible, sharedEligibleCount,
                                    sharedIdentityReferences,
                                    [&](const HipSearchInputEvent &event) {
                                        return SparseDeletionEligible(
                                                event, modifier, group);
                                    });
                    if (requested <= FirstShuffled) {
                        // (the ranks in the whole list, in order, and none
                        // of the list moves)
                        std::uint32_t removed[FirstShuffled];
                        std::uint32_t count = 0u;
                        while (count < requested &&
                               count < initialEligibleCount) {
                            std::uint32_t rank = random.UniformU32(
                                    0u, initialEligibleCount - count - 1u);
                            std::uint32_t place = 0u;
                            while (place < count && rank >= removed[place]) {
                                ++rank;
                                ++place;
                            }
                            for (std::uint32_t later = count; later > place;
                                 --later) {
                                removed[later] = removed[later - 1u];
                            }
                            removed[place] = rank;
                            ++count;
                        }
                        // (never before one that is still to be read)
                        for (std::uint32_t place = 0u; place < count;
                             ++place) {
                            eligible[place] = eligible[removed[place]];
                        }
                        if (count != 0u) {
                            candidate->EraseSortedOrdinals(eligible, count);
                            sharedIdentityReferences = false;
                        }
                        return;
                    }
                    std::uint32_t eligibleCount =
                            initialEligibleCount;
                    for (std::uint32_t removal = 0u;
                         removal < requested; ++removal) {
                        if (eligibleCount == 0u) {
                            break;
                        }
                        modifier_ops::SelectDeletionRank(
                                eligible, &eligibleCount,
                                random.UniformU32(
                                        0u, eligibleCount - 1u));
                    }
                    if (eligibleCount != initialEligibleCount) {
                        EraseSparseSelectedTail(
                                candidate, eligible, eligibleCount,
                                initialEligibleCount);
                        sharedIdentityReferences = false;
                    }
                };
        deleteChannel(modifier.steering, 0u);
        deleteChannel(modifier.accelerate, 1u);
        deleteChannel(modifier.brake, 2u);
        break;
    }
    }
    return true;
}

__global__ void ReadCandidateControlsKernel(AlikeCandidates alike, std::uint32_t firstSlot) {
    const std::uint32_t slot = firstSlot + blockIdx.x * blockDim.x + threadIdx.x;
    if (slot < alike.candidateCount && alike.activeCandidates[slot]) alike.Read(slot);
}

__global__ void JoinAlikeCandidatesKernel(AlikeCandidates alike, std::uint32_t firstSlot) {
    const std::uint32_t slot = firstSlot + blockIdx.x * blockDim.x + threadIdx.x;
    if (slot < alike.candidateCount) alike.Join(slot);
}

__global__ void SettleAlikeCandidatesKernel(AlikeCandidates alike, std::uint32_t firstSlot) {
    const std::uint32_t slot = firstSlot + blockIdx.x * blockDim.x + threadIdx.x;
    if (slot < alike.candidateCount) alike.Settle(slot);
}

__global__ void ReadBeginningsKernel(SharedBeginnings shared) {
    const std::uint32_t slot = blockIdx.x * blockDim.x + threadIdx.x;
    if (slot < shared.alike.candidateCount) shared.Read(slot);
}

__global__ void MeetInBeginningsKernel(SharedBeginnings shared, std::uint32_t level) {
    const std::uint32_t slot = blockIdx.x * blockDim.x + threadIdx.x;
    if (slot < shared.alike.candidateCount) shared.Meet(slot, level);
}

__global__ void LeaveBeginningsKernel(SharedBeginnings shared, std::uint32_t level) {
    const std::uint32_t slot = blockIdx.x * blockDim.x + threadIdx.x;
    if (slot < shared.alike.candidateCount) shared.Leave(slot, level);
}

__global__ void ProveBeginningsKernel(SharedBeginnings shared) {
    const std::uint32_t slot = blockIdx.x * blockDim.x + threadIdx.x;
    if (slot < shared.alike.candidateCount) shared.Prove(slot);
}

// A bitonic sort: runs of 2^run in order, compared 2^step apart.
__device__ __forceinline__ bool ForkOutOfOrder(std::uint64_t low, std::uint64_t high, std::uint32_t index, std::uint32_t run) {
    return (low > high) == ((index >> run & 1u) == 0u) && low != high;
}
__global__ void SortForksApartKernel(std::uint64_t *forks, std::uint32_t count, std::uint32_t run, std::uint32_t step) {
    const std::uint32_t pair = blockIdx.x * blockDim.x + threadIdx.x;
    if (pair >= count / 2u) return;
    const std::uint32_t low = (pair >> step << (step + 1u)) | (pair & ((1u << step) - 1u)), high = low + (1u << step);
    const std::uint64_t a = forks[low], b = forks[high];
    if (ForkOutOfOrder(a, b, low, run)) {
        forks[low] = b;
        forks[high] = a;
    }
}

__global__ void SortForksWithinKernel(std::uint64_t *forks, std::uint32_t firstRun, std::uint32_t lastRun) {
    __shared__ std::uint64_t part[SharedBeginnings::SortBlock];
    const std::uint32_t me = threadIdx.x, base = blockIdx.x * SharedBeginnings::SortBlock, half = SharedBeginnings::SortBlock / 2u;
    part[2u * me] = forks[base + 2u * me];
    part[2u * me + 1u] = forks[base + 2u * me + 1u];
    __syncthreads();
    for (std::uint32_t run = firstRun; run <= lastRun; ++run) {
        for (std::uint32_t step = run < SharedBeginnings::SortBlockBits ? run : SharedBeginnings::SortBlockBits; step-- != 0u;) {
            const std::uint32_t low = (me >> step << (step + 1u)) | (me & ((1u << step) - 1u)), high = low + (1u << step);
            const std::uint64_t a = part[low], b = part[high];
            if (me < half && ForkOutOfOrder(a, b, base + low, run)) {
                part[low] = b;
                part[high] = a;
            }
            __syncthreads();
        }
    }
    forks[base + 2u * me] = part[2u * me];
    forks[base + 2u * me + 1u] = part[2u * me + 1u];
}

// Each car that others leave learns where they are.
__global__ void PlaceForksKernel(SharedBeginnings shared) {
    const std::uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= shared.alike.candidateCount) return;
    const std::uint64_t fork = shared.forks[index];
    if (fork == ~std::uint64_t{0}) return;
    constexpr std::uint32_t Shift = SharedBeginnings::SlotBits + SharedBeginnings::TickBits;
    if (index == 0u || shared.forks[index - 1u] >> Shift != fork >> Shift) shared.firstForks[fork >> Shift] = index;
}

// And a part of the lanes, the last ones, is kept for those: as large a part as they are of all cars.
__global__ void PlaceLanesKernel(SharedBeginnings shared, std::uint32_t *words, std::uint32_t lanes, std::uint32_t later) {
    const std::uint32_t lane = blockIdx.x * blockDim.x + threadIdx.x;
    if (lane >= lanes) return;
    const std::uint64_t others = shared.counts[0], own = shared.counts[1];
    const std::uint32_t first = others == 0u ? lanes : own + others <= lanes ? static_cast<std::uint32_t>(own) : static_cast<std::uint32_t>(max(own * lanes / (own + others), std::uint64_t{1}));
    if (lane == 0u) shared.freeLanes[1] = lanes - first;
    if (lane < first) return;
    shared.freeLanes[2u + lane - first] = lane;
    words[lane] = later;
}

// What the driven one came to, as if each of its kind had driven.
__global__ void ShareCandidateResultsKernel(
        const std::uint32_t *drivers,
        const std::uint32_t *eventCounts,
        std::uint32_t candidateCount,
        std::uint64_t firstCandidateId,
        std::uint32_t evaluationTickCount,
        DeviceSample *candidateBestSamples,
        DeviceCandidateStatus *statuses,
        hip::finish::Refinement *finishRefinements,
        std::uint64_t *moreRows,   // (a Custom target's lines beyond those in its samples, scripted_lines.h; null: none)
        std::uint32_t moreRowWords,
        std::uint32_t moreRowStride) {
    const std::uint32_t slot = blockIdx.x * blockDim.x + threadIdx.x;
    if (slot >= candidateCount) return;
    std::uint32_t driver = drivers[slot];
    if (driver == slot) return;
    // (one that was to begin with another's record, but its run was over before)
    while (drivers[driver] != driver) driver = drivers[driver];
    DeviceSample sample = candidateBestSamples[driver + 1u];
    if (sample.valid) {
        sample.candidateId = firstCandidateId + slot;
        sample.candidateSlot = slot;
        sample.eventCount = eventCounts[slot];
        sample.logicalOrder += (static_cast<std::uint64_t>(slot) - driver) * evaluationTickCount;
    }
    candidateBestSamples[slot + 1u] = sample;
    statuses[slot] = statuses[driver];
    if (finishRefinements != nullptr) finishRefinements[slot] = finishRefinements[driver];
    for (std::uint32_t word = 0u; word < moreRowWords; ++word)
        moreRows[static_cast<std::size_t>(slot) * moreRowStride + word] = moreRows[static_cast<std::size_t>(driver) * moreRowStride + word];
}

__global__ void CountStartsKernel(
        StartKeys starts,
        const bool *activeCandidates,
        std::uint32_t candidateCount,
        const HipSearchInputEvent *candidateEvents,
        std::uint32_t eventCapacity,
        const std::int32_t *candidateInputValues,
        const std::uint32_t *compactInputOffsets,
        bool compactRandomSteeringPipeline,
        bool compactEditPipeline,
        bool sparseMutationPipeline,
        hip::candidate_events::CoalescedEditStorage candidateEdits,
        sparse_events::Storage sparseCandidateEvents,
        const std::uint32_t *eventCounts,
        std::uint32_t *keys,
        std::uint32_t *counts,
        std::uint32_t firstSlot) {
    const std::uint32_t slot = firstSlot + blockIdx.x * blockDim.x + threadIdx.x;
    if (slot >= candidateCount) return;
    CandidateInputCursor inputs(
            starts.baselineInputs, starts.baselineInputCount,
            candidateEvents == nullptr
                    ? nullptr
                    : candidateEvents +
                              static_cast<std::uint64_t>(slot) * eventCapacity,
            candidateInputValues, compactInputOffsets,
            compactRandomSteeringPipeline, compactEditPipeline,
            sparseMutationPipeline, candidateEdits, sparseCandidateEvents,
            eventCounts[slot], slot, candidateCount);
    const std::uint32_t key =
            starts.Key(slot, activeCandidates[slot], inputs);
    keys[slot] = key;
    atomicAdd(counts + key, 1u);
}

// One block: how many are in front of each bin.
__global__ void SumStartsKernel(
        std::uint32_t *counts, std::uint32_t countCount) {
    __shared__ std::uint32_t sums[SumBlockSize];
    const std::uint32_t each = (countCount + SumBlockSize - 1u) / SumBlockSize;
    const std::uint32_t begin = threadIdx.x * each;
    const std::uint32_t end =
            begin + each < countCount ? begin + each : countCount;
    std::uint32_t sum = 0u;
    for (std::uint32_t index = begin; index < end; ++index) {
        sum += counts[index];
    }
    sums[threadIdx.x] = sum;
    __syncthreads();
    std::uint32_t before = 0u;
    for (std::uint32_t lane = 0u; lane < threadIdx.x; ++lane) {
        before += sums[lane];
    }
    for (std::uint32_t index = begin; index < end; ++index) {
        const std::uint32_t own = counts[index];
        counts[index] = before;
        before += own;
    }
}

__global__ void PlaceStartsKernel(
        const std::uint32_t *keys,
        std::uint32_t candidateCount,
        std::uint32_t *places,
        std::uint32_t *order,
        std::uint32_t firstSlot) {
    const std::uint32_t slot = firstSlot + blockIdx.x * blockDim.x + threadIdx.x;
    if (slot >= candidateCount) return;
    order[atomicAdd(places + keys[slot], 1u)] = slot;
}

__device__ __forceinline__ void GenerateSearchCandidate(
        const std::uint32_t slot,
        const std::uint32_t worker,
        const std::uint32_t workers,
        const std::uint32_t firstStep,
        const std::uint32_t endStep,
        const HipSearchInputEvent *baselineInputs,
        std::uint32_t baselineInputCount,
        std::uint32_t immutableTailInputCount,
        const HipSearchModifierConfiguration *modifiers,
        std::uint32_t modifierCount,
        const HipSearchMutationSegment *segments,
        std::uint32_t segmentCount,
        std::uint32_t changedSegmentCount,
        const double *smoothWeights,
        const DeviceControlState *mutableBoundaryControls,
        std::uint32_t tickDurationMs,
        std::uint64_t firstCandidateId,
        std::uint32_t candidateCount,
        bool baseline,
        bool legacyMutationPipeline,
        bool baselineInputsCanonical,
        bool compactRandomSteeringPipeline,
        bool compactEditPipeline,
        bool sparseMutationPipeline,
        bool directDeletionPipeline,
        bool directExistingEventPipeline,
        std::uint32_t eventCapacity,
        const std::uint32_t *compactInputIndices,
        std::uint32_t compactInputCount,
        std::int32_t *candidateInputValues,
        DeviceSample *candidateBestSamples,
        std::uint32_t *randomStateWords,
        HipSearchInputEvent *candidateEvents,
        HipSearchInputEvent *temporaryEvents,
        HipSearchInputEvent *passBaselineEvents,
        std::uint32_t *eligibleIndices,
        const std::uint32_t *sharedEligibleIndices,
        std::uint32_t sharedEligibleCount,
        hip::candidate_events::CoalescedEditStorage candidateEdits,
        sparse_events::Storage sparseCandidateEvents,
        std::uint32_t *eventCounts,
        std::uint32_t *mutationCounts,
        DeviceCandidateStatus *statuses,
        bool *activeCandidates,
        std::uint32_t *startTicks,
        const std::uint32_t *cancellation) {
    // (what an earlier launch has begun: its counts are kept in the slot's)
    const bool goesOn = sparseMutationPipeline && firstStep != 0u;
    if (goesOn && statuses[slot] != DeviceCandidateStatus::Success) {
        return;
    }
    // (0 as long as the pipeline does not tell)
    startTicks[slot] = 0u;
    FirstChange firstChange;
    const std::uint64_t candidateId = firstCandidateId + slot;
    HipSearchInputEvent *events =
            candidateEvents == nullptr
            ? nullptr
            : candidateEvents +
                      static_cast<std::uint64_t>(slot) * eventCapacity;
    HipSearchInputEvent *temporary =
            temporaryEvents == nullptr
            ? nullptr
            : temporaryEvents +
                      static_cast<std::uint64_t>(slot) * eventCapacity;
    HipSearchInputEvent *passBaseline =
            passBaselineEvents == nullptr
            ? nullptr
            : passBaselineEvents +
                      static_cast<std::uint64_t>(slot) * eventCapacity;
    std::uint32_t *eligible =
            eligibleIndices == nullptr
            ? nullptr
            : eligibleIndices +
                      static_cast<std::uint64_t>(sparseMutationPipeline ? worker : slot) * eventCapacity;
    DeviceMt19937 random(randomStateWords, worker, workers);
    std::uint32_t eventCount = baselineInputCount;
    sparse_events::Candidate sparseCandidate(
            baselineInputs, baselineInputCount,
            sparseCandidateEvents, slot,
            goesOn ? eventCounts[slot] : 0u,
            goesOn ? mutationCounts[slot] : 0u);
    const bool fusedSparseRandomInitialization =
            sparseMutationPipeline && !goesOn && !baseline &&
            segmentCount == 0u && modifierCount != 0u &&
            modifiers[0].kind ==
                    HipSearchModifierKind::RandomSteering;
    if (sparseMutationPipeline && !goesOn &&
        !fusedSparseRandomInitialization) {
        sparseCandidate.Initialize();
    }
    if (compactRandomSteeringPipeline) {
        for (std::uint32_t index = 0u;
             index < compactInputCount; ++index) {
            candidateInputValues[
                    static_cast<std::uint64_t>(index) *
                            candidateCount +
                    slot] =
                    baselineInputs[compactInputIndices[index]].value;
        }
    } else if (events != nullptr) {
        for (std::uint32_t index = 0u;
             index < baselineInputCount; ++index) {
            events[index] = baselineInputs[index];
        }
    }
    if (compactEditPipeline &&
        (directDeletionPipeline ||
         directExistingEventPipeline)) {
        candidateEdits.counts[slot] = 0u;
        candidateEdits.erasedCounts[slot] = 0u;
    }
    statuses[slot] = DeviceCandidateStatus::Success;
    candidateBestSamples[slot + 1u] = {};
    if (*reinterpret_cast<volatile const std::uint32_t *>(
                cancellation) != 0u) {
        statuses[slot] = DeviceCandidateStatus::Cancelled;
        activeCandidates[slot] = false;
        eventCounts[slot] = eventCount;
        mutationCounts[slot] = 0u;
        return;
    }
    if ((compactRandomSteeringPipeline || compactEditPipeline ||
         sparseMutationPipeline) &&
        baseline) {
        eventCounts[slot] = baselineInputCount;
        mutationCounts[slot] = 0u;
        activeCandidates[slot] = true;
        return;
    }
    if (!baseline) {
        if (compactRandomSteeringPipeline) {
            for (std::uint32_t pass = 0u;
                 pass < modifierCount; ++pass) {
                const HipSearchModifierConfiguration modifier =
                        modifiers[pass];
                random.Seed(
                        modifier.window.seed, candidateId, pass);
                for (std::uint32_t compactIndex = 0u;
                     compactIndex < compactInputCount;
                     ++compactIndex) {
                    const HipSearchInputEvent &input =
                            baselineInputs[
                                    compactInputIndices[compactIndex]];
                    if (input.timeMs <
                                    modifier.window.minimumTimeMs ||
                        input.timeMs >
                                    modifier.window.maximumTimeMs) {
                        continue;
                    }
                    std::int32_t value =
                            random.UniformS32(
                                    -65536, 65536);
                    std::int32_t &compactValue =
                            candidateInputValues[
                                    static_cast<std::uint64_t>(
                                            compactIndex) *
                                            candidateCount +
                                    slot];
                    if (value == compactValue) {
                        value = value == 65536 ? -65536 : 65536;
                    }
                    compactValue = value;
                }
            }
            std::uint32_t mutationCount = 0u;
            for (std::uint32_t index = 0u;
                 index < compactInputCount; ++index) {
                if (candidateInputValues[
                            static_cast<std::uint64_t>(index) *
                                    candidateCount +
                            slot] !=
                    baselineInputs[compactInputIndices[index]].value) {
                    firstChange.At(baselineInputs[
                            compactInputIndices[index]].timeMs);
                    ++mutationCount;
                }
            }
            startTicks[slot] = firstChange.Tick(tickDurationMs);
            eventCounts[slot] = baselineInputCount;
            mutationCounts[slot] = mutationCount;
            activeCandidates[slot] = mutationCount != 0u;
            return;
        }
        if (sparseMutationPipeline) {
            const auto full = [&](std::uint32_t events) {
                statuses[slot] = DeviceCandidateStatus::CapacityExceeded;
                activeCandidates[slot] = false;
                eventCounts[slot] = events;
                mutationCounts[slot] = 0u;
            };
            const auto movesPlaces = [](const HipSearchModifierConfiguration
                                                &modifier) {
                return (modifier.kind ==
                                HipSearchModifierKind::ExistingEvent &&
                        modifier.timeParameterMs != 0) ||
                        modifier.kind ==
                                HipSearchModifierKind::SmoothSteering ||
                        modifier.kind ==
                                HipSearchModifierKind::InputInsertion ||
                        modifier.kind ==
                                HipSearchModifierKind::InputDeletion;
            };
            // A step is a pass, in each of the segments that change.
            const std::uint32_t steps = modifierCount *
                    (segmentCount == 0u ? 1u : changedSegmentCount);
            const hip_search_detail::SegmentSelection selection{
                    candidateId ^
                            (static_cast<std::uint64_t>(
                                     modifiers[0].window.seed)
                             << 32u),
                    segmentCount, changedSegmentCount};
            // Every event is at its baseline's place still.
            bool identityReferences = firstStep < modifierCount;
            for (std::uint32_t pass = 0u;
                 identityReferences && pass < firstStep; ++pass) {
                identityReferences = !movesPlaces(modifiers[pass]);
            }
            std::uint32_t step = firstStep;
            if (fusedSparseRandomInitialization) {
                const HipSearchModifierConfiguration modifier =
                        modifiers[0];
                random.Seed(
                        modifier.window.seed, candidateId, 0u);
                sparseCandidate.BeginInitialize();
                for (std::uint32_t index = 0u;
                     index < baselineInputCount; ++index) {
                    HipSearchInputEvent event =
                            baselineInputs[index];
                    if (event.timeMs <
                                    modifier.window.minimumTimeMs ||
                        event.timeMs >
                                    modifier.window.maximumTimeMs ||
                        event.action != 4u || !IsAnalog(event)) {
                        sparseCandidate.InitializeBaselineAt(index);
                        continue;
                    }
                    std::int32_t value =
                            random.UniformS32(-65536, 65536);
                    if (value == event.value) {
                        value = value == 65536 ? -65536 : 65536;
                    }
                    event.value = value;
                    if (!sparseCandidate.InitializeEditAt(
                                index, event)) {
                        full(baselineInputCount);
                        return;
                    }
                }
                step = 1u;
            }
            std::uint32_t segmentIndex = 0u;
            for (std::uint32_t begun = step;
                 step < steps && step < endStep; ++step) {
                const std::uint32_t pass = step % modifierCount;
                HipSearchModifierConfiguration modifier = modifiers[pass];
                bool applies = true;
                if (segmentCount != 0u) {
                    if (pass == 0u || step == begun) {
                        segmentIndex = selection.Place(step / modifierCount);
                    }
                    const HipSearchMutationSegment segment =
                            segments[segmentIndex];
                    modifier.window.minimumTimeMs =
                            max(modifier.window.minimumTimeMs,
                                segment.minimumTimeMs);
                    modifier.window.maximumTimeMs =
                            min(modifier.window.maximumTimeMs,
                                segment.maximumTimeMs);
                    applies = modifier.window.minimumTimeMs <=
                            modifier.window.maximumTimeMs;
                }
                if (applies) {
                    if (!ApplySparseModifier(
                                modifier, pass + segmentIndex * modifierCount,
                                candidateId, random, tickDurationMs,
                                *mutableBoundaryControls,
                                &sparseCandidate, eligible,
                                sharedEligibleIndices,
                                sharedEligibleCount,
                                identityReferences, smoothWeights)) {
                        full(sparseCandidate.Count());
                        return;
                    }
                    if (movesPlaces(modifier)) {
                        identityReferences = false;
                    }
                }
                if (segmentCount == 0u || pass + 1u != modifierCount) {
                    continue;
                }
                const std::int64_t end = segments[segmentIndex].maximumTimeMs;
                if (selection.Contains(segments, end + tickDurationMs)) {
                    continue;
                }
                HipSearchInputEvent
                        restored[hip_search_detail::MostRestoredControls];
                const std::uint32_t restoredCount =
                        hip_search_detail::SegmentControlsToRestore(
                                baselineInputs, baselineInputCount,
                                [&](std::uint32_t index) {
                                    return sparseCandidate.EventAt(index);
                                },
                                sparseCandidate.Count(),
                                *mutableBoundaryControls, end, tickDurationMs,
                                restored);
                for (std::uint32_t index = 0u; index < restoredCount;
                     ++index) {
                    identityReferences = false;
                    restored[index].value =
                            hip::candidate_events::SaturateValue(
                                    restored[index]);
                    if (!sparseCandidate.UpsertCanonical(restored[index])) {
                        full(sparseCandidate.Count());
                        return;
                    }
                }
            }
            if (endStep < steps) {
                eventCounts[slot] = sparseCandidate.Count();
                mutationCounts[slot] = sparseCandidate.EditCount();
                return;
            }
            eventCount = sparseCandidate.Count();
            std::uint32_t mutationCount =
                    SparseEffectiveChangeCount(
                            baselineInputs, baselineInputCount,
                            sparseCandidate, &firstChange);
            startTicks[slot] = firstChange.Tick(tickDurationMs);
            if (eventCount != baselineInputCount) {
                mutationCount += immutableTailInputCount;
            }
            eventCounts[slot] = eventCount;
            mutationCounts[slot] = mutationCount;
            activeCandidates[slot] = mutationCount != 0u;
            return;
        }
        if (directExistingEventPipeline) {
            const HipSearchModifierConfiguration modifier =
                    modifiers[0];
            random.Seed(
                    modifier.window.seed, candidateId, 0u);
            const std::uint32_t eligibleCount =
                    CollectEligible(
                            baselineInputs, baselineInputCount,
                            eligible, modifier, true);
            if (eligibleCount == 0u) {
                eventCounts[slot] = baselineInputCount;
                mutationCounts[slot] = 0u;
                activeCandidates[slot] = false;
                return;
            }
            ShuffleIndices(eligible, eligibleCount, random);
            const std::uint32_t requested = random.UniformU32(
                    modifier.minimumCount, modifier.maximumCount);
            const std::uint32_t count =
                    requested < eligibleCount
                    ? requested : eligibleCount;
            hip::candidate_events::EditWriter writer(
                    candidateEdits, slot);
            std::uint32_t mutationCount = 0u;
            for (std::uint32_t index = 0u;
                 index < count; ++index) {
                const std::uint32_t source = eligible[index];
                HipSearchInputEvent event =
                        baselineInputs[source];
                static_cast<void>(random.UniformS64(0, 0));
                if (IsSteerAction(event.action)) {
                    if ((modifier.optionFlags & 1u) != 0u) {
                        event.value = random.UniformS32(
                                modifier.secondaryAnalogMinimum,
                                modifier.secondaryAnalogMaximum);
                    } else {
                        const std::int32_t delta =
                                random.UniformS32(
                                        modifier.analogMinimum,
                                        modifier.analogMaximum);
                        event.value = SaturateAnalog(
                                static_cast<std::int64_t>(
                                        event.value) +
                                delta);
                    }
                } else if (IsSwitch(event)) {
                    event.value = event.value != 0 ? 0 : 1;
                }
                if (SameEvent(
                            event, baselineInputs[source])) {
                    continue;
                }
                if (!writer.Insert(source, event) ||
                    !writer.Erase(source)) {
                    statuses[slot] =
                            DeviceCandidateStatus::CapacityExceeded;
                    activeCandidates[slot] = false;
                    eventCounts[slot] = baselineInputCount;
                    mutationCounts[slot] = 0u;
                    return;
                }
                ++mutationCount;
            }
            hip::candidate_events::SortOutputEdits(
                    candidateEdits, slot);
            hip::candidate_events::SortErasedSources(
                    candidateEdits, slot);
            eventCounts[slot] = baselineInputCount;
            mutationCounts[slot] = mutationCount;
            activeCandidates[slot] = mutationCount != 0u;
            return;
        }
        if (directDeletionPipeline) {
            const HipSearchModifierConfiguration modifier =
                    modifiers[0];
            random.Seed(
                    modifier.window.seed, candidateId, 0u);
            hip::candidate_events::EditWriter writer(
                    candidateEdits, slot);
            const auto deleteChannel =
                    [&](const HipSearchChannel &channel,
                        std::uint32_t kind) {
                        if (channel.enabled == 0u) {
                            return true;
                        }
                        const std::uint32_t requested =
                                random.UniformU32(
                                        0u, channel.maximumCount);
                        if (requested == 0u) {
                            return true;
                        }
                        const std::uint32_t initialEligibleCount =
                                modifier_ops::CollectDeletionEligible(
                                        baselineInputs,
                                        baselineInputCount,
                                        eligible,
                                        modifier.window.minimumTimeMs,
                                        modifier.window.maximumTimeMs,
                                        kind, true);
                        std::uint32_t eligibleCount =
                                initialEligibleCount;
                        for (std::uint32_t removal = 0u;
                             removal < requested; ++removal) {
                            if (eligibleCount == 0u) {
                                break;
                            }
                            modifier_ops::SelectDeletionRank(
                                    eligible, &eligibleCount,
                                    random.UniformU32(
                                            0u,
                                            eligibleCount - 1u));
                        }
                        for (std::uint32_t selected = eligibleCount;
                             selected < initialEligibleCount;
                             ++selected) {
                            if (!writer.Erase(eligible[selected])) {
                                return false;
                            }
                        }
                        return true;
                    };
            if (!deleteChannel(modifier.steering, 0u) ||
                !deleteChannel(modifier.accelerate, 1u) ||
                !deleteChannel(modifier.brake, 2u)) {
                statuses[slot] =
                        DeviceCandidateStatus::CapacityExceeded;
                activeCandidates[slot] = false;
                eventCounts[slot] = baselineInputCount;
                mutationCounts[slot] = 0u;
                return;
            }
            hip::candidate_events::SortErasedSources(
                    candidateEdits, slot);
            eventCount = baselineInputCount -
                    candidateEdits.erasedCounts[slot];
            hip::candidate_events::CandidateCursor cursor({
                    {baselineInputs, baselineInputCount, 0},
                    candidateEdits,
                    slot,
                    eventCount});
            std::uint32_t mutationCount =
                    baselineInputCount - eventCount;
            for (std::uint32_t output = 0u;
                 output < eventCount; ++output) {
                HipSearchInputEvent event{};
                if (!cursor.Next(&event) ||
                    !SameEvent(baselineInputs[output], event)) {
                    ++mutationCount;
                }
            }
            if (eventCount != baselineInputCount) {
                mutationCount += immutableTailInputCount;
            }
            eventCounts[slot] = eventCount;
            mutationCounts[slot] = mutationCount;
            activeCandidates[slot] = mutationCount != 0u;
            return;
        }
        bool normalized = baselineInputsCanonical;
        const hip_search_detail::SegmentSelection selection{
                candidateId ^
                        (static_cast<std::uint64_t>(modifiers[0].window.seed)
                         << 32u),
                segmentCount, changedSegmentCount};
        for (std::uint32_t segmentIndex = 0u;
             segmentIndex < (segmentCount == 0u ? 1u : segmentCount);
             ++segmentIndex) {
            if (segmentCount != 0u && !selection.Selected(segmentIndex))
                continue;
            for (std::uint32_t pass = 0u; pass < modifierCount; ++pass) {
                HipSearchModifierConfiguration modifier = modifiers[pass];
                if (segmentCount != 0u) {
                    const auto segment = segments[segmentIndex];
                    modifier.window.minimumTimeMs =
                            max(modifier.window.minimumTimeMs,
                                segment.minimumTimeMs);
                    modifier.window.maximumTimeMs =
                            min(modifier.window.maximumTimeMs,
                                segment.maximumTimeMs);
                    if (modifier.window.minimumTimeMs >
                        modifier.window.maximumTimeMs)
                        continue;
                }
                if (!ApplyModifier(modifier,
                                   pass + segmentIndex * modifierCount,
                                   candidateId, random, tickDurationMs, 0,
                                   *mutableBoundaryControls, baselineInputs,
                                   baselineInputCount, events, &eventCount,
                                   eventCapacity, temporary, passBaseline,
                                   eligible, smoothWeights,
                                   legacyMutationPipeline, &normalized)) {
                    statuses[slot] = DeviceCandidateStatus::CapacityExceeded;
                    activeCandidates[slot] = false;
                    eventCounts[slot] = eventCount;
                    mutationCounts[slot] = 0u;
                    return;
                }
            }
            if (segmentCount != 0u) {
                if (!normalized) {
                    eventCount = NormalizeEvents(
                            events, eventCount, temporary, baselineInputs,
                            baselineInputCount, 0, legacyMutationPipeline,
                            eventCapacity);
                    if (eventCount == UINT32_MAX) {
                        statuses[slot] =
                                DeviceCandidateStatus::CapacityExceeded;
                        activeCandidates[slot] = false;
                        eventCounts[slot] = eventCapacity;
                        mutationCounts[slot] = 0u;
                        return;
                    }
                }
                const std::int64_t end = segments[segmentIndex].maximumTimeMs;
                if (!selection.Contains(segments, end + tickDurationMs) &&
                    !hip_search_detail::RestoreSegmentControls(
                            baselineInputs, baselineInputCount, events,
                            &eventCount, eventCapacity,
                            *mutableBoundaryControls, end, tickDurationMs)) {
                    statuses[slot] = DeviceCandidateStatus::CapacityExceeded;
                    activeCandidates[slot] = false;
                    eventCounts[slot] = eventCount;
                    mutationCounts[slot] = 0u;
                    return;
                }
                normalized = false;
            }
            if (legacyMutationPipeline || !normalized) {
                for (std::uint32_t index = 0u; index < baselineInputCount;
                     ++index) {
                    passBaseline[index] = baselineInputs[index];
                }
                eventCount =
                        NormalizeEvents(events, eventCount, temporary,
                                        passBaseline, baselineInputCount, 0,
                                        legacyMutationPipeline, eventCapacity);
                if (eventCount == UINT32_MAX) {
                    statuses[slot] = DeviceCandidateStatus::CapacityExceeded;
                    activeCandidates[slot] = false;
                    eventCounts[slot] = eventCapacity;
                    mutationCounts[slot] = 0u;
                    return;
                }
                normalized = true;
            }
        }
    }
    std::uint32_t mutationCount =
            baseline ? 0u
                     : EffectiveChangeCount(baselineInputs, baselineInputCount,
                                            events, eventCount, &firstChange);
    if (!baseline) {
        startTicks[slot] = firstChange.Tick(tickDurationMs);
    }
    if (!baseline && eventCount != baselineInputCount) {
        mutationCount += immutableTailInputCount;
    }
    eventCounts[slot] = eventCount;
    mutationCounts[slot] = mutationCount;
    const bool active = baseline || mutationCount != 0u;
    activeCandidates[slot] = active;
}

// Each worker makes one candidate after the other, so that the random numbers'
// state (624 words) is a worker's and not a candidate's: the GPU's cache has
// room for all of them.
__global__ void GenerateSearchCandidatesKernel(
        const std::uint32_t workers,
        const std::uint32_t firstSlot,   // (a launch makes one for each worker: a large batch in one would hold the card for long)
        const std::uint32_t endSlot,
        const std::uint32_t firstStep,   // (of the passes, of each segment that changes: many would hold the card for long too)
        const std::uint32_t endStep,
        const HipSearchInputEvent *baselineInputs,
        std::uint32_t baselineInputCount,
        std::uint32_t immutableTailInputCount,
        const HipSearchModifierConfiguration *modifiers,
        std::uint32_t modifierCount,
        const HipSearchMutationSegment *segments,
        std::uint32_t segmentCount,
        std::uint32_t changedSegmentCount,
        const double *smoothWeights,
        const DeviceControlState *mutableBoundaryControls,
        std::uint32_t tickDurationMs,
        std::uint64_t firstCandidateId,
        std::uint32_t candidateCount,
        bool baseline,
        bool legacyMutationPipeline,
        bool baselineInputsCanonical,
        bool compactRandomSteeringPipeline,
        bool compactEditPipeline,
        bool sparseMutationPipeline,
        bool directDeletionPipeline,
        bool directExistingEventPipeline,
        std::uint32_t eventCapacity,
        const std::uint32_t *compactInputIndices,
        std::uint32_t compactInputCount,
        std::int32_t *candidateInputValues,
        DeviceSample *candidateBestSamples,
        std::uint32_t *randomStateWords,
        HipSearchInputEvent *candidateEvents,
        HipSearchInputEvent *temporaryEvents,
        HipSearchInputEvent *passBaselineEvents,
        std::uint32_t *eligibleIndices,
        const std::uint32_t *sharedEligibleIndices,
        std::uint32_t sharedEligibleCount,
        hip::candidate_events::CoalescedEditStorage candidateEdits,
        sparse_events::Storage sparseCandidateEvents,
        std::uint32_t *eventCounts,
        std::uint32_t *mutationCounts,
        DeviceCandidateStatus *statuses,
        bool *activeCandidates,
        std::uint32_t *startTicks,
        const std::uint32_t *cancellation) {
    const std::uint32_t worker = blockIdx.x * blockDim.x + threadIdx.x;
    if (worker >= workers) return;
    for (std::uint32_t slot = firstSlot + worker; slot < endSlot; slot += workers) {
        GenerateSearchCandidate(
                slot, worker, workers, firstStep, endStep, baselineInputs, baselineInputCount, immutableTailInputCount, modifiers, modifierCount, segments, segmentCount, changedSegmentCount, smoothWeights, mutableBoundaryControls, tickDurationMs, firstCandidateId, candidateCount, baseline, legacyMutationPipeline, baselineInputsCanonical, compactRandomSteeringPipeline, compactEditPipeline, sparseMutationPipeline, directDeletionPipeline, directExistingEventPipeline, eventCapacity, compactInputIndices, compactInputCount, candidateInputValues, candidateBestSamples, randomStateWords, candidateEvents, temporaryEvents, passBaselineEvents, eligibleIndices, sharedEligibleIndices, sharedEligibleCount, candidateEdits, sparseCandidateEvents, eventCounts, mutationCounts, statuses, activeCandidates, startTicks, cancellation);
    }
}

__global__ void EncodeSearchCandidateEditsKernel(
        const HipSearchInputEvent *baselineInputs,
        std::uint32_t baselineInputCount,
        const HipSearchInputEvent *candidateEvents,
        std::uint32_t eventCapacity,
        const std::uint32_t *eventCounts,
        std::uint32_t *sourceStates,
        hip::candidate_events::CoalescedEditStorage candidateEdits,
        DeviceCandidateStatus *statuses,
        bool *activeCandidates,
        std::uint32_t candidateCount,
        std::uint32_t firstSlot) {
    const std::uint32_t slot =
            firstSlot + blockIdx.x * blockDim.x + threadIdx.x;
    if (slot >= candidateCount) {
        return;
    }
    candidateEdits.counts[slot] = 0u;
    candidateEdits.erasedCounts[slot] = 0u;
    if (statuses[slot] != DeviceCandidateStatus::Success) {
        return;
    }
    const HipSearchInputEvent *events =
            candidateEvents +
            static_cast<std::uint64_t>(slot) * eventCapacity;
    std::uint32_t *states =
            sourceStates +
            static_cast<std::uint64_t>(slot) * eventCapacity;
    if (!EncodeCandidateEdits(
                baselineInputs, baselineInputCount,
                events, eventCounts[slot], states,
                candidateEdits, slot)) {
        statuses[slot] = DeviceCandidateStatus::CapacityExceeded;
        activeCandidates[slot] = false;
    }
}

}  // namespace

const void *HipSearchCandidatesKernel(SearchKernel which) {
    switch (which) {
    case SearchKernel::GenerateSearchCandidates: return KernelOf<GenerateSearchCandidates>(GenerateSearchCandidatesKernel);
    case SearchKernel::EncodeSearchCandidateEdits: return KernelOf<EncodeSearchCandidateEdits>(EncodeSearchCandidateEditsKernel);
    case SearchKernel::CountStarts: return KernelOf<CountStarts>(CountStartsKernel);
    case SearchKernel::SumStarts: return KernelOf<SumStarts>(SumStartsKernel);
    case SearchKernel::PlaceStarts: return KernelOf<PlaceStarts>(PlaceStartsKernel);
    case SearchKernel::ReadCandidateControls: return KernelOf<ReadCandidateControls>(ReadCandidateControlsKernel);
    case SearchKernel::JoinAlikeCandidates: return KernelOf<JoinAlikeCandidates>(JoinAlikeCandidatesKernel);
    case SearchKernel::SettleAlikeCandidates: return KernelOf<SettleAlikeCandidates>(SettleAlikeCandidatesKernel);
    case SearchKernel::ReadBeginnings: return KernelOf<ReadBeginnings>(ReadBeginningsKernel);
    case SearchKernel::MeetInBeginnings: return KernelOf<MeetInBeginnings>(MeetInBeginningsKernel);
    case SearchKernel::LeaveBeginnings: return KernelOf<LeaveBeginnings>(LeaveBeginningsKernel);
    case SearchKernel::ProveBeginnings: return KernelOf<ProveBeginnings>(ProveBeginningsKernel);
    case SearchKernel::SortForksApart: return KernelOf<SortForksApart>(SortForksApartKernel);
    case SearchKernel::SortForksWithin: return KernelOf<SortForksWithin>(SortForksWithinKernel);
    case SearchKernel::PlaceForks: return KernelOf<PlaceForks>(PlaceForksKernel);
    case SearchKernel::PlaceLanes: return KernelOf<PlaceLanes>(PlaceLanesKernel);
    case SearchKernel::ShareCandidateResults: return KernelOf<ShareCandidateResults>(ShareCandidateResultsKernel);
    default: return nullptr;
    }
}

}  // namespace forevervalidator::simulation
