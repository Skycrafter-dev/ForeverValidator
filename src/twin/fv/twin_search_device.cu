// Twin search (GPU engine): a batch's per-candidate host work on the device (see twin_search_device.h).
#include "twin_search_device.h"
#include "../common/twin_stunt_tick.h"
// TW_SEARCH_DEVICE_ON_PROCESSOR: a processor's test brings CUDA's words and takes the kernels' code without what starts them
// (tests/twin/twin_search_device_tests.cpp).
#ifndef TW_SEARCH_DEVICE_ON_PROCESSOR
#include "../gpu/tw_gpu_arch.cuh"

#include <cuda_runtime.h>
#endif

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

#ifndef TW_SEARCH_DEVICE_ON_PROCESSOR
#include <cub/device/device_merge_sort.cuh>
#include <cub/device/device_scan.cuh>
#if defined(__HIPCC__)
#include "twin/gpu/tw_gpu_capacity.h"
#endif
#endif

#include "simulation/backends/cuda/cuda_candidate_events.cuh"
#include "simulation/backends/cuda/cuda_modifier_event_ops.cuh"
#include "simulation/backends/cuda/cuda_search_branch_state.cuh"
#include "simulation/backends/cuda/cuda_search_segments.cuh"

namespace forevervalidator::simulation::twin_search {

namespace device_extract {
// The names the extracted functions use, as cuda_search_executor.cu declares them.
using cuda_search_detail::ApplyControlEvent;
using cuda_search_detail::DeviceControlState;
namespace modifier_ops = cuda_search_modifier_detail;

// FV's DeviceMt19937 (cuda_search_executor.cu; extracted below as DeviceMt19937Fv) with the same draws (Next, Uniform*:
// FV's code) and the same words, its seeding and twist rewritten for the device (round 9, G: FV's version reads back
// every word it has just stored, so each step waits for a round trip to memory, and a pass's few draws pay a whole
// twist):
// - Seeding (std::seed_seq's generate over 624 words, steps k = 0 .. 1247): step k reads words k and k + 306 and the
//   word of step k - 1, and updates words k + 306, k + 317 and k (mod 624). Word k + 306 at step k is what step k - 11
//   left in it (its word k + 317), so those 11 words stay in registers (`window`): never stored there, never loaded.
//   Words k and k + 317 were last written 306 or more steps earlier, or never (the initial 0x8b8b8b8b, known from k: no
//   fill), so a group of 11 steps loads its 22 words together and no load waits for a store. 2 stores and at most 2
//   loads a step instead of 3 and 3, and no 624-word fill.
// - Twist: its first 227 words depend only on the seeding's words i, i + 1 and i + 397, so after a seeding each draw
//   twists its own word (in place, FV's arithmetic); the rest of the twist runs only if a 228th draw comes (FV's search
//   draws a few numbers a pass and seeds again).
// - With a draw budget D (SetBudget; a pass's few draws), the seeding stops after step 1020 + D and stores only the words
//   a later step or the first D draws read: draw i reads words i, i + 1 (last written by steps 942 + i, 943 + i) and
//   i + 397 (by step 1021 + i), and the steps after 1020 + D write no word these draws read; a step reads a round-2 word
//   306 or 307 steps after it is stored. The D + 1th draw seeds again fully (the seeds kept in words 624..627) and repeats
//   the first D draws.
// DeviceGeneration::Init checks it against DeviceMt19937Fv (draw counts around the lazy twist's edges and the budget,
// seeding again).
class DeviceMt19937 {
public:
    __device__ DeviceMt19937(std::uint32_t *stateWords, std::uint32_t slot, std::uint32_t stride)
        : stateWords_(stateWords), slot_(slot), stride_(stride) {}

    // the draws a seeding serves before it is completed (0: every draw; at most kMaxBudget)
    static constexpr std::uint32_t kMaxBudget = 160u;
    static constexpr std::uint32_t kWords = 628u;   // the state's words a slot (the seeds after FV's 624)
    __device__ void SetBudget(std::uint32_t draws) { budget_ = draws; }

    __device__ void Seed(std::uint32_t seed, std::uint64_t candidateId, std::uint32_t passIndex) {
        const std::uint32_t s0 = seed, s1 = static_cast<std::uint32_t>(candidateId), s2 = static_cast<std::uint32_t>(candidateId >> 32u),
                            s3 = passIndex;
        if (budget_ != 0u) {
            State(624u) = s0;
            State(625u) = s1;
            State(626u) = s2;
            State(627u) = s3;
        }
        Generate(s0, s1, s2, s3, budget_);
    }

private:
    // std::seed_seq's generate: every step (budget 0), or the steps and words the first `budget` draws need
    __device__ void Generate(std::uint32_t s0, std::uint32_t s1, std::uint32_t s2, std::uint32_t s3, std::uint32_t budget) {
        constexpr std::uint32_t n = 624u, p = 306u, q = 317u, G = q - p, init = 0x8b8b8b8bu;
        const std::uint32_t end = budget == 0u ? 2u * n : 1021u + budget;   // the steps 1 .. end - 1
        // step 0: every word is still `init`
        constexpr std::uint32_t r1 = 1371501266u, r2 = r1 + 4u;
        State(p) = init + r1;
        State(0u) = r2;
        std::uint32_t window[G];   // window[j]: word k + j + p before step k + j of the current group
#pragma unroll
        for (std::uint32_t j = 0; j < G; ++j) window[j] = init;
        window[G - 1u] = init + r2;   // step 11 reads word 317, step 0's
        std::uint32_t previous = r2;  // the word of step k - 1
        std::uint32_t a[G], c[G];
        std::uint32_t k = 1u;
        for (; k + G <= end; k += G) {
#pragma unroll
            for (std::uint32_t j = 0; j < G; ++j) Load(k + j, a[j], c[j]);
#pragma unroll
            for (std::uint32_t j = 0; j < G; ++j) Step(k + j, a[j], window[j], c[j], previous, s0, s1, s2, s3, budget);
        }
        // the last steps k .. end - 1 (fewer than G), then the window's words no later step reads (the draws within a budget
        // read none of them)
        const std::uint32_t tail = end - k;
#pragma unroll
        for (std::uint32_t j = 0; j < G; ++j) {
            if (j < tail) Load(k + j, a[j], c[j]);
        }
#pragma unroll
        for (std::uint32_t j = 0; j < G; ++j) {
            if (j < tail) Step(k + j, a[j], window[j], c[j], previous, s0, s1, s2, s3, budget);
        }
        if (budget == 0u) {
#pragma unroll
            for (std::uint32_t j = 0; j < G; ++j) {
                const std::uint32_t from = j < tail ? k + j : k + j - G;   // the step that left it (>= n)
                State(Wrap(from - n + q)) = window[j];
            }
        }
        cursor_ = n;
        lazy_ = 0u;
        limit_ = budget == 0u ? kNoLimit : budget;
    }

    // the budget's seeding completed: again in full, the draws so far repeated (rare: one copy of the seeding, called)
    __device__ __noinline__ void Complete() {
        const std::uint32_t drawn = lazy_;
        Generate(State(624u), State(625u), State(626u), State(627u), 0u);
        for (std::uint32_t i = 0u; i < drawn; ++i) Twist();
    }

    // FV's twist, part 0's step i = lazy_, on the seeding's words
    __device__ std::uint32_t Twist() {
        constexpr std::uint32_t upperMask = 0x80000000u, lowerMask = 0x7fffffffu, coefficient = 0x9908b0dfu;
        const std::uint32_t i = lazy_;
        const std::uint32_t current = i == 0u ? State(0u) : held_;
        const std::uint32_t next = State(i + 1u), distant = State(i + 397u);
        const std::uint32_t y = (current & upperMask) | (next & lowerMask);
        const std::uint32_t value = distant ^ (y >> 1u) ^ ((y & 1u) ? coefficient : 0u);
        State(i) = value;
        held_ = next;
        lazy_ = i + 1u;
        return value;
    }

public:

    __device__ std::uint32_t Next() {
        if (lazy_ == limit_) Complete();
        std::uint32_t value;
        if (lazy_ < 227u) {
            value = Twist();
        } else {
            if (lazy_ == 227u) {   // the rest of the twist, then FV's draws from word 227
                TwistFrom(227u);
                cursor_ = 227u;
                lazy_ = kNotLazy;
            }
            if (cursor_ >= 624u) {
                TwistFrom(0u);
            }
            value = State(cursor_++);
        }
        value ^= value >> 11u;
        value ^= (value << 7u) & 0x9d2c5680u;
        value ^= (value << 15u) & 0xefc60000u;
        value ^= value >> 18u;
        return value;
    }

    // A number from 0 to range, of at most 32 bits.
    __device__ std::uint64_t UniformWord(std::uint64_t range) {
        if (range == UINT32_MAX) return Next();
        const std::uint32_t extendedRange = static_cast<std::uint32_t>(range + 1u);
        std::uint64_t product = static_cast<std::uint64_t>(Next()) * extendedRange;
        std::uint32_t low = static_cast<std::uint32_t>(product);
        if (low < extendedRange) {
            const std::uint32_t threshold = static_cast<std::uint32_t>(-extendedRange) % extendedRange;
            while (low < threshold) {
                product = static_cast<std::uint64_t>(Next()) * extendedRange;
                low = static_cast<std::uint32_t>(product);
            }
        }
        return product >> 32u;
    }

    // (Does not call itself for the upper half: nvcc leaves the stack of a function that does out of its kernel's size.)
    __device__ std::uint64_t UniformUnsigned(std::uint64_t minimum, std::uint64_t maximum) {
        if (minimum > maximum) {
            const std::uint64_t swap = minimum;
            minimum = maximum;
            maximum = swap;
        }
        const std::uint64_t range = maximum - minimum;
        if (range <= UINT32_MAX) return UniformWord(range) + minimum;
        constexpr std::uint64_t generatorRange = UINT64_C(1) << 32u;
        std::uint64_t result = 0u;
        do {
            const std::uint64_t temporary = generatorRange * UniformWord(range / generatorRange);
            result = temporary + Next();
            if (result <= range && result >= temporary) break;
        } while (true);
        return result + minimum;
    }

    __device__ std::uint32_t UniformU32(std::uint32_t minimum, std::uint32_t maximum) {
        return static_cast<std::uint32_t>(UniformUnsigned(minimum, maximum));
    }

    __device__ std::int32_t UniformS32(std::int32_t minimum, std::int32_t maximum) {
        if (minimum > maximum) {
            const std::int32_t swap = minimum;
            minimum = maximum;
            maximum = swap;
        }
        const std::uint32_t unsignedMinimum = static_cast<std::uint32_t>(minimum);
        const std::uint32_t range = static_cast<std::uint32_t>(maximum) - unsignedMinimum;
        return static_cast<std::int32_t>(static_cast<std::uint32_t>(UniformUnsigned(0u, range)) + unsignedMinimum);
    }

    __device__ std::int64_t UniformS64(std::int64_t minimum, std::int64_t maximum) {
        if (minimum > maximum) {
            const std::int64_t swap = minimum;
            minimum = maximum;
            maximum = swap;
        }
        const std::uint64_t unsignedMinimum = static_cast<std::uint64_t>(minimum);
        const std::uint64_t range = static_cast<std::uint64_t>(maximum) - unsignedMinimum;
        return static_cast<std::int64_t>(UniformUnsigned(0u, range) + unsignedMinimum);
    }

private:
    static constexpr std::uint32_t kNotLazy = 0xFFFFFFFFu;
    static constexpr std::uint32_t kNoLimit = 0xFFFFFFFEu;

    __device__ std::uint32_t &State(std::uint32_t index) { return stateWords_[static_cast<std::uint64_t>(index) * stride_ + slot_]; }
    __device__ static std::uint32_t Wrap(std::uint32_t i) { return i >= 624u ? i - 624u : i; }

    // the seeding's step k: its words k (a) and k + 317 (c) as they are before it (the initial value if never written)
    __device__ void Load(std::uint32_t k, std::uint32_t &a, std::uint32_t &c) {
        constexpr std::uint32_t n = 624u, p = 306u, q = 317u, init = 0x8b8b8b8bu;
        const std::uint32_t kn = k < n ? k : k - n;
        a = k >= p ? State(kn) : init;
        c = k >= p + 1u ? State(Wrap(kn + q)) : init;
    }
    // step k (FV's: State(kpn) op= r1; State(kqn) op= r2; State(kn) = r2): w is word k + 306 before it and becomes its word
    // k + 317 (step k + 11's w)
    // (with a budget D, a round-2 step stores word k + 306 only for step k + 306 or the draws, word k only for step k + 307
    // or the draws)
    __device__ void Step(std::uint32_t k, std::uint32_t a, std::uint32_t &w, std::uint32_t c, std::uint32_t &previous, std::uint32_t s0,
                         std::uint32_t s1, std::uint32_t s2, std::uint32_t s3, std::uint32_t budget) {
        constexpr std::uint32_t n = 624u, p = 306u;
        const std::uint32_t kn = k < n ? k : k - n;
        std::uint32_t r;
        if (k < n) {
            const std::uint32_t argument = a ^ w ^ previous;
            const std::uint32_t x = 1664525u * (argument ^ (argument >> 27u));
            r = x + kn + (k == 1u ? s0 : k == 2u ? s1 : k == 3u ? s2 : k == 4u ? s3 : 0u);
            State(Wrap(kn + p)) = w + x;
            w = c + r;
        } else {
            const std::uint32_t argument = a + w + previous;
            const std::uint32_t x = 1566083941u * (argument ^ (argument >> 27u));
            r = x - kn;
            if (budget == 0u || kn <= 90u + budget || (kn >= 318u && kn <= 318u + budget)) State(Wrap(kn + p)) = w ^ x;
            w = c ^ r;
        }
        if (k < n || budget == 0u || kn <= 89u + budget || kn >= 397u) State(kn) = r;
        previous = r;
    }

    // FV's twist from word `begin` (0, or 227 after the lazy part): words 0..226 from words i + 1 and i + 397 (not yet
    // rewritten), 227..622 from i + 1 and i - 227 (rewritten 227 steps before), 623 from 0 and 396 (rewritten): groups of G
    // with their reads first.
    __device__ void TwistFrom(std::uint32_t begin) {
        constexpr std::uint32_t upperMask = 0x80000000u, lowerMask = 0x7fffffffu, coefficient = 0x9908b0dfu;
        constexpr std::uint32_t G = 8u;
        std::uint32_t current = State(begin);
        for (int part = begin == 0u ? 0 : 1; part < 2; ++part) {
            const std::uint32_t from = part == 0 ? 0u : 227u, end = part == 0 ? 227u : 623u;
            std::uint32_t i = from;
            for (; i + G <= end; i += G) {
                std::uint32_t next[G], distant[G];
#pragma unroll
                for (std::uint32_t j = 0; j < G; ++j) {
                    next[j] = State(i + j + 1u);
                    distant[j] = State(part == 0 ? i + j + 397u : i + j - 227u);
                }
#pragma unroll
                for (std::uint32_t j = 0; j < G; ++j) {
                    const std::uint32_t value = (current & upperMask) | (next[j] & lowerMask);
                    State(i + j) = distant[j] ^ (value >> 1u) ^ ((value & 1u) ? coefficient : 0u);
                    current = next[j];
                }
            }
            for (; i < end; ++i) {
                const std::uint32_t next = State(i + 1u);
                const std::uint32_t distant = State(part == 0 ? i + 397u : i - 227u);
                const std::uint32_t value = (current & upperMask) | (next & lowerMask);
                State(i) = distant ^ (value >> 1u) ^ ((value & 1u) ? coefficient : 0u);
                current = next;
            }
        }
        const std::uint32_t value = (State(623u) & upperMask) | (State(0u) & lowerMask);
        State(623u) = State(396u) ^ (value >> 1u) ^ ((value & 1u) ? coefficient : 0u);
        cursor_ = begin;
    }

    std::uint32_t *stateWords_ = nullptr;
    std::uint32_t slot_ = 0u;
    std::uint32_t stride_ = 0u;
    std::uint32_t cursor_ = 624u;
    std::uint32_t lazy_ = kNotLazy;   // after a seeding: the words twisted so distant (0..227); kNotLazy: FV's cursor
    std::uint32_t held_ = 0u;         // the lazy twist's word lazy_ as the seeding left it
    std::uint32_t budget_ = 0u;
    std::uint32_t limit_ = kNoLimit;  // the lazy draw that completes the seeding first (a budget's), else kNoLimit
};

// FV's NormalizeEvents (cuda_candidate_events.cuh's NormalizeWithPrefix; extracted below as NormalizeEventsFv) with the
// same results and a fraction of its memory traffic (the events live in local memory, which dense baselines push out of the
// caches): FV's stable merge sort by time is replaced by a merge of the natural runs from the first event out of place (the
// events before it stay where they are; a stable sort's order is unique), elements are stored only where they change, and
// groups of one or two events at the same time are deduplicated directly (larger groups take FV's hash deduplication).
// DeviceGeneration::Init checks it against NormalizeEventsFv. One copy, called (the passes normalize at many places, and
// copies at each fill the instruction cache).
using Event = CudaSearchInputEvent;

// The end of the run of events in time order from `begin` (< end).
__device__ __forceinline__ std::uint32_t RunEnd(const Event *a, std::uint32_t begin, std::uint32_t end) {
    std::int32_t last = a[begin].timeMs;
    std::uint32_t i = begin + 1u;
    for (; i < end; ++i) {
        const std::int32_t t = a[i].timeMs;
        if (t < last) break;
        last = t;
    }
    return i;
}

// a's runs [begin, middle) and [middle, end) merged into b (the first run's events first at equal times)
__device__ __forceinline__ void MergeRuns(const Event *a, Event *b, std::uint32_t begin, std::uint32_t middle, std::uint32_t end) {
    std::uint32_t l = begin, r = middle, o = begin;
    Event left = a[l], right = a[r];
    for (;;) {
        if (left.timeMs <= right.timeMs) {
            b[o++] = left;
            if (++l == middle) break;
            left = a[l];
        } else {
            b[o++] = right;
            if (++r == end) break;
            right = a[r];
        }
    }
    for (; l < middle; ++l) b[o++] = a[l];
    for (; r < end; ++r) b[o++] = a[r];
}

// [begin, end) of a sorted by time (stable) through b; returns the array holding the sorted range
__device__ Event *SortRuns(Event *a, Event *b, std::uint32_t begin, std::uint32_t end) {
    for (;;) {
        std::uint32_t i = begin;
        while (i < end) {
            const std::uint32_t middle = RunEnd(a, i, end);
            if (middle == end) {
                if (i == begin) return a;
                for (std::uint32_t k = i; k < end; ++k) b[k] = a[k];
                break;
            }
            const std::uint32_t stop = RunEnd(a, middle, end);
            MergeRuns(a, b, i, middle, stop);
            i = stop;
        }
        Event *const swap = a;
        a = b;
        b = swap;
    }
}

__device__ std::uint32_t NormalizeEventsFv(Event *events, std::uint32_t count, Event *temporary, const Event *passBaseline,
                                           std::uint32_t passBaselineCount, std::int64_t mutableFromTimeMs, bool legacyMutationPipeline,
                                           std::uint32_t capacity);
// 1: NormalizeEventsFv instead (FOREVERVALIDATOR_TWIN_SEARCH_GPU_NORMALIZE=fv, measurement)
__constant__ std::uint32_t gNormalizeFv;

__device__ __noinline__ std::uint32_t NormalizeEvents(Event *events, std::uint32_t count, Event *temporary, const Event *passBaseline,
                                         std::uint32_t passBaselineCount, std::int64_t mutableFromTimeMs, bool legacyMutationPipeline,
                                         std::uint32_t capacity) {
    if (gNormalizeFv != 0u) {
        return NormalizeEventsFv(events, count, temporary, passBaseline, passBaselineCount, mutableFromTimeMs, legacyMutationPipeline,
                                 capacity);
    }
    // the suffix (the events from mutableFromTimeMs on) compacted, its times clamped and values saturated; its first event
    // earlier than the one before it (`descent`) and the earliest time from there, the first before it at the time of the one
    // before it (`equal`)
    std::uint32_t n = 0u, descent = UINT32_MAX, equal = UINT32_MAX;
    std::int32_t last = INT32_MIN, earliest = INT32_MAX;
    for (std::uint32_t i = 0u; i < count; ++i) {
        Event e = events[i];
        if (e.timeMs < mutableFromTimeMs) continue;
        bool store = n != i;
        if (e.timeMs < 0) e.timeMs = 0, store = true;
        const std::int32_t value = cuda::candidate_events::SaturateValue(e);
        if (value != e.value) e.value = value, store = true;
        if (store) events[n] = e;
        if (descent != UINT32_MAX) {
            earliest = e.timeMs < earliest ? e.timeMs : earliest;
        } else if (e.timeMs < last) {
            descent = n;
            earliest = e.timeMs;
        } else {
            if (e.timeMs == last && equal == UINT32_MAX) equal = n;
            last = e.timeMs;
        }
        ++n;
    }
    // events [0, settled) are in place (none later than an event from the descent on); [settled, n) sorted into `sorted`
    std::uint32_t settled = n;
    const Event *sorted = events;
    if (descent != UINT32_MAX) {
        std::uint32_t lo = 0u, hi = descent;   // the first event later than `earliest`
        while (lo < hi) {
            const std::uint32_t middle = (lo + hi) >> 1;
            if (events[middle].timeMs <= earliest) lo = middle + 1u;
            else hi = middle;
        }
        settled = lo;
        sorted = SortRuns(events, temporary, settled, n);
    }
    const bool apart = sorted != events;   // the sorted events from `settled` on are in temporary
    // FV's deduplication of every group of equal times into events[0, out): per action the last event, at the place of its
    // first one. The groups before `start` are single events in place.
    std::uint32_t start = equal != UINT32_MAX ? equal - 1u : n;
    if (settled < n && settled < start + 1u) start = settled == 0u ? 0u : settled - 1u;
    std::uint32_t out = start;
    for (std::uint32_t g = start; g < n;) {
        const Event first = g < settled ? events[g] : sorted[g];
        std::uint32_t e = g + 1u;
        while (e < n && (e < settled ? events[e] : sorted[e]).timeMs == first.timeMs) ++e;
        const std::uint32_t groupCount = e - g;
        if (groupCount == 1u) {
            if (out != g || (apart && g >= settled)) events[out] = first;
            ++out;
        } else if (groupCount == 2u) {
            const Event second = g + 1u < settled ? events[g + 1u] : sorted[g + 1u];
            if (first.action != second.action) events[out++] = first;
            events[out++] = second;
        } else {
            // FV's hash deduplication with the group's copy in temporary[g, e) as its table
            for (std::uint32_t i = g; i < e; ++i) {
                if (i < settled || !apart) temporary[i] = i < settled ? events[i] : sorted[i];
            }
            Event *source = temporary;
            Event *destination = events;
            const std::uint32_t groupBegin = g, outputCount = out;
            for (std::uint32_t index = 0u; index < groupCount; ++index) {
                destination[outputCount + index] = source[groupBegin + index];
                source[groupBegin + index].timeMs = 0;
            }
            for (std::uint32_t index = 0u; index < groupCount; ++index) {
                const Event value = destination[outputCount + index];
                std::uint32_t bucket = cuda::candidate_events::HashAction(value.action) % groupCount;
                while (source[groupBegin + bucket].timeMs != 0 && source[groupBegin + bucket].action != value.action) {
                    bucket = bucket + 1u == groupCount ? 0u : bucket + 1u;
                }
                Event &entry = source[groupBegin + bucket];
                if (entry.timeMs == 0) {
                    entry.timeMs = 1;
                    entry.action = value.action;
                    entry.valueKind = index;
                } else {
                    destination[outputCount + entry.valueKind] = value;
                }
            }
            std::uint32_t uniqueCount = 0u;
            for (std::uint32_t index = 0u; index < groupCount; ++index) {
                const Event value = destination[outputCount + index];
                std::uint32_t bucket = cuda::candidate_events::HashAction(value.action) % groupCount;
                while (source[groupBegin + bucket].action != value.action) {
                    bucket = bucket + 1u == groupCount ? 0u : bucket + 1u;
                }
                if (source[groupBegin + bucket].valueKind == index) destination[outputCount + uniqueCount++] = value;
            }
            out += uniqueCount;
        }
        g = e;
    }
    // the pass baseline's events before mutableFromTimeMs in front
    std::uint32_t prefixCount = 0u;
    for (std::uint32_t i = 0u; i < passBaselineCount; ++i) {
        if (passBaseline[i].timeMs < mutableFromTimeMs) ++prefixCount;
    }
    if (prefixCount + out > capacity) return UINT32_MAX;
    if (prefixCount != 0u) {
        for (std::uint32_t i = out; i != 0u; --i) events[prefixCount + i - 1u] = events[i - 1u];
        std::uint32_t p = 0u;
        for (std::uint32_t i = 0u; i < passBaselineCount; ++i) {
            if (passBaseline[i].timeMs < mutableFromTimeMs) events[p++] = passBaseline[i];
        }
    }
    return prefixCount + out;
}

#include "twin_cuda_search_extract_device.inc"

// 1: ApplyModifier (FV's) for every pass (FOREVERVALIDATOR_TWIN_SEARCH_GPU_MODIFIERS=fv, measurement)
__constant__ std::uint32_t gModifiersFv;

// FV's ApplyModifier with the same results (DeviceGeneration::Init checks it against ApplyModifier), its smooth steering
// and input deletion passes rewritten for dense baselines (FV's legacy pipeline, the twin's; other passes are FV's):
// - the pass baseline is copied only when it has events before mutableFromTimeMs (the normalization reads no other): a
//   normalized event list has them in front;
// - smooth steering reads the steering state at its ascending ticks with a cursor over the deformation's canonical events
//   (FV: a binary search a tick) and the event it pushed last; on a normalized list without earlier events it writes its
//   events in place (FV: pushed, then the list normalized);
// - deletion counts the channels' eligible events once, maps the drawn ranks to them and compacts once, from the first
//   deleted event (FV: an eligible list a channel, shifted at every removal, and a compaction of every event); a normalized
//   list without earlier events stays normalized;
// - random steering changes values in place, which keeps such a list normalized; existing events and insertions are FV's with
//   the pass baseline copied only where it is read.
constexpr std::uint32_t kDeletionRanks = 8u;   // more removals a channel: FV's deletion
constexpr std::uint32_t kSmoothTicks = 64u;     // longer smooth deformations: pushed and normalized
// 1: the random steering, existing event and input insertion passes too (below); 0: FV's for these
#ifndef TW_GPU_GEN_FAST_PASSES
#define TW_GPU_GEN_FAST_PASSES 1
#endif
__device__ __forceinline__ bool FastPass(CudaSearchModifierKind kind) {
    return kind == CudaSearchModifierKind::SmoothSteering || kind == CudaSearchModifierKind::InputDeletion ||
           (TW_GPU_GEN_FAST_PASSES != 0 &&
            (kind == CudaSearchModifierKind::RandomSteering || kind == CudaSearchModifierKind::ExistingEvent ||
             kind == CudaSearchModifierKind::InputInsertion));
}
__device__ bool ApplyModifierTwin(const CudaSearchModifierConfiguration &modifier, std::uint32_t passIndex, std::uint64_t candidateId,
                                  DeviceMt19937 &random, std::uint32_t tickDurationMs, std::int64_t mutableFromTimeMs,
                                  const DeviceControlState &initialControls, const CudaSearchInputEvent *globalBaseline,
                                  std::uint32_t globalBaselineCount, CudaSearchInputEvent *events, std::uint32_t *eventCount,
                                  std::uint32_t eventCapacity, CudaSearchInputEvent *temporary, CudaSearchInputEvent *passBaseline,
                                  std::uint32_t *eligible, const double *smoothWeights, bool legacyMutationPipeline, bool *normalized) {
    if (gModifiersFv != 0u || !legacyMutationPipeline || !FastPass(modifier.kind)) {
        return ApplyModifier(modifier, passIndex, candidateId, random, tickDurationMs, mutableFromTimeMs, initialControls, globalBaseline,
                             globalBaselineCount, events, eventCount, eventCapacity, temporary, passBaseline, eligible, smoothWeights,
                             legacyMutationPipeline, normalized);
    }
    const std::uint32_t passBaselineCount = *eventCount;
    bool prefix = false;   // the pass baseline has events before mutableFromTimeMs
    if (*normalized) {
        prefix = passBaselineCount != 0u && events[0].timeMs < mutableFromTimeMs;
    } else {
        for (std::uint32_t index = 0u; index < passBaselineCount; ++index) prefix = prefix || events[index].timeMs < mutableFromTimeMs;
    }
    // the insertion reads the controls of the pass baseline where a held input ends, and its events when it drops the steering
    // events that change nothing
    const bool passRead = modifier.kind == CudaSearchModifierKind::InputInsertion &&
                          ((modifier.optionFlags & 2u) != 0u || (modifier.steering.enabled != 0u && modifier.steering.maximumHoldMs > 0) ||
                           (modifier.accelerate.enabled != 0u && modifier.accelerate.maximumHoldMs > 0) ||
                           (modifier.brake.enabled != 0u && modifier.brake.maximumHoldMs > 0));
    if (prefix || passRead) {
        for (std::uint32_t index = 0u; index < passBaselineCount; ++index) passBaseline[index] = events[index];
    }
    const std::uint32_t normalizationCount = prefix ? passBaselineCount : 0u;
    random.Seed(modifier.window.seed, candidateId, passIndex);
    const auto normalize = [&]() {
        *eventCount = NormalizeEvents(events, *eventCount, temporary, passBaseline, normalizationCount, mutableFromTimeMs,
                                      legacyMutationPipeline, eventCapacity);
        if (*eventCount == UINT32_MAX) return false;
        *normalized = true;
        return true;
    };

    if (modifier.kind == CudaSearchModifierKind::RandomSteering) {
        const bool sorted = *normalized;
        const std::uint32_t begin = sorted ? modifier_ops::LowerBoundTime(events, *eventCount, modifier.window.minimumTimeMs) : 0u;
        const std::uint32_t end = sorted ? modifier_ops::UpperBoundTime(events, *eventCount, modifier.window.maximumTimeMs) : *eventCount;
        for (std::uint32_t index = begin; index < end; ++index) {
            const CudaSearchInputEvent event = events[index];
            if ((!sorted && (event.timeMs < modifier.window.minimumTimeMs || event.timeMs > modifier.window.maximumTimeMs)) ||
                event.action != 4u || !IsAnalog(event)) {
                continue;
            }
            std::int32_t value = random.UniformS32(-65536, 65536);
            if (value == event.value) value = value == 65536 ? -65536 : 65536;
            events[index].value = value;
        }
        // other values within the limits at the same times keep a normalized list without earlier events normalized
        return sorted && !prefix ? true : normalize();
    }

    if (modifier.kind == CudaSearchModifierKind::ExistingEvent) {
        const std::uint32_t eligibleCount = CollectEligible(events, *eventCount, eligible, modifier, *normalized);
        if (eligibleCount == 0u) return true;
        ShuffleIndices(eligible, eligibleCount, random);
        const std::uint32_t requested = random.UniformU32(modifier.minimumCount, modifier.maximumCount);
        const std::uint32_t count = requested < eligibleCount ? requested : eligibleCount;
        const std::int64_t maximumShiftTicks = modifier.timeParameterMs / static_cast<std::int64_t>(tickDurationMs);
        for (std::uint32_t index = 0u; index < count; ++index) {
            CudaSearchInputEvent event = events[eligible[index]];
            const std::int64_t shiftTicks = random.UniformS64(-maximumShiftTicks, maximumShiftTicks);
            std::int64_t time = static_cast<std::int64_t>(event.timeMs) + shiftTicks * tickDurationMs;
            if (time < modifier.window.minimumTimeMs) time = modifier.window.minimumTimeMs;
            if (time > modifier.window.maximumTimeMs) time = modifier.window.maximumTimeMs;
            event.timeMs = static_cast<std::int32_t>(time);
            if (IsSteerAction(event.action)) {
                if ((modifier.optionFlags & 1u) != 0u) {
                    event.value = random.UniformS32(modifier.secondaryAnalogMinimum, modifier.secondaryAnalogMaximum);
                } else {
                    const std::int32_t delta = random.UniformS32(modifier.analogMinimum, modifier.analogMaximum);
                    event.value = SaturateAnalog(static_cast<std::int64_t>(event.value) + delta);
                }
            } else if (IsSwitch(event)) {
                event.value = event.value != 0 ? 0 : 1;
            }
            events[eligible[index]] = event;
        }
        return count == 0u && *normalized && !prefix ? true : normalize();
    }

    if (modifier.kind == CudaSearchModifierKind::InputInsertion) {
        const bool passBaselineCanonical = *normalized;
        const auto switchChannel = [&](const CudaSearchChannel &channel, std::uint32_t action, bool initial) {
            if (channel.enabled == 0u) return true;
            const std::uint32_t count = random.UniformU32(channel.minimumCount, channel.maximumCount);
            for (std::uint32_t index = 0u; index < count; ++index) {
                const std::int64_t start = random.UniformS64(modifier.window.minimumTimeMs / tickDurationMs,
                                                             modifier.window.maximumTimeMs / tickDurationMs) *
                                           tickDurationMs;
                std::int64_t end = start + (channel.maximumHoldMs <= 0
                                                    ? INT64_C(0)
                                                    : random.UniformS64(0, channel.maximumHoldMs / tickDurationMs) * tickDurationMs);
                if (end > modifier.window.maximumTimeMs) end = modifier.window.maximumTimeMs;
                const bool previous =
                        modifier_ops::RemoveActionRangeAndReadState(events, eventCount, action, 1u, start, end, initial) != 0;
                if (!PushEvent(events, eventCount, eventCapacity, SwitchEvent(start, action, !previous))) return false;
                if (end > start &&
                    !PushEvent(events, eventCount, eventCapacity,
                               SwitchEvent(end, action,
                                           SwitchStateAt(passBaseline, passBaselineCount, action, end, initial, passBaselineCanonical)))) {
                    return false;
                }
            }
            return true;
        };
        if (modifier.steering.enabled != 0u &&
            modifier.timeParameterMs <= modifier.window.maximumTimeMs - modifier.window.minimumTimeMs) {
            const std::uint32_t count = random.UniformU32(modifier.steering.minimumCount, modifier.steering.maximumCount);
            for (std::uint32_t index = 0u; index < count; ++index) {
                std::int64_t start, end;
                DrawSteeringInsertionHold(modifier, tickDurationMs, random, &start, &end);
                const std::int32_t previous = modifier_ops::RemoveActionRangeAndReadState(events, eventCount, 4u, 2u, start, end,
                                                                                          initialControls.steerValue);
                const std::int32_t value =
                        (modifier.optionFlags & 1u) != 0u
                                ? SaturateAnalog(static_cast<std::int64_t>(previous) +
                                                 random.UniformS32(modifier.secondaryAnalogMinimum, modifier.secondaryAnalogMaximum))
                                : random.UniformS32(modifier.analogMinimum, modifier.analogMaximum);
                if (!PushEvent(events, eventCount, eventCapacity, AnalogEvent(start, 4u, value))) return false;
                if (end > start &&
                    !PushEvent(events, eventCount, eventCapacity,
                               AnalogEvent(end, 4u,
                                           SteeringStateAt(passBaseline, passBaselineCount, end, initialControls.steerValue,
                                                           passBaselineCanonical)))) {
                    return false;
                }
            }
        }
        if (!switchChannel(modifier.accelerate, 1u, initialControls.accelerate) ||
            !switchChannel(modifier.brake, 3u, initialControls.brake)) {
            return false;
        }
        if (!normalize()) return false;
        if ((modifier.optionFlags & 2u) != 0u && passBaselineCanonical) {
            std::int32_t held = initialControls.steerValue;
            std::uint32_t source = 0u, retained = 0u;
            for (std::uint32_t index = 0u; index < *eventCount; ++index) {
                const CudaSearchInputEvent event = events[index];
                while (source < passBaselineCount && passBaseline[source].timeMs < event.timeMs) ++source;
                bool originalEvent = false;
                for (std::uint32_t match = source; match < passBaselineCount && passBaseline[match].timeMs == event.timeMs; ++match) {
                    originalEvent = originalEvent || SameEvent(passBaseline[match], event);
                }
                if (event.action == 4u && IsAnalog(event)) {
                    if (!originalEvent && event.value == held) continue;
                    held = event.value;
                }
                if (retained != index) events[retained] = event;
                ++retained;
            }
            *eventCount = retained;
        }
        return true;
    }

    if (modifier.kind == CudaSearchModifierKind::SmoothSteering) {
        for (std::uint32_t deformation = 0u; deformation < modifier.minimumCount; ++deformation) {
            const std::uint32_t deformationBaselineCount = *eventCount;
            const bool deformationBaselineCanonical = *normalized;
            const std::int64_t minimumTick = modifier.window.minimumTimeMs / tickDurationMs;
            const std::int64_t maximumTick = modifier.window.maximumTimeMs / tickDurationMs;
            const std::int64_t center = random.UniformS64(minimumTick, maximumTick) * tickDurationMs;
            const std::int32_t amplitude = random.UniformS32(modifier.analogMinimum, modifier.analogMaximum);
            std::int64_t start = center - modifier.timeParameterMs;
            if (start < modifier.window.minimumTimeMs) start = modifier.window.minimumTimeMs;
            std::int64_t end = center + modifier.timeParameterMs;
            if (end > modifier.window.maximumTimeMs) end = modifier.window.maximumTimeMs;
            start = start <= 0 ? 0 : (start / tickDurationMs) * tickDurationMs;
            const std::uint32_t baseCount = deformationBaselineCount;
            const std::uint64_t ticks = end >= start ? static_cast<std::uint64_t>(end - start) / tickDurationMs + 1u : 0u;
            // in place (no push, no normalization) on a normalized list without events before mutableFromTimeMs: FV's
            // normalization of the list and the pushed events puts each pushed event in place of the list's steering event at
            // its time, or after the list's events at its time
            const bool inPlace = deformationBaselineCanonical && !prefix && start >= mutableFromTimeMs && ticks <= kSmoothTicks &&
                                 baseCount + ticks <= eventCapacity;
            // canonical: the deformation baseline's last steering event at or before `time` (events before `cursor`); the
            // event pushed last
            std::uint32_t from = 0u, cursor = 0u;
            bool held = false, pushed = false;
            std::int32_t heldValue = 0, pushedValue = 0;
            std::int64_t heldTime = INT64_MIN, pushedTime = 0;
            if (deformationBaselineCanonical) {
                from = modifier_ops::LowerBoundTime(events, baseCount, start);
                cursor = from;
                for (std::uint32_t index = from; index != 0u;) {
                    const CudaSearchInputEvent &event = events[--index];
                    if (event.action == 4u && event.valueKind == 2u) {
                        held = true;
                        heldValue = event.value;
                        heldTime = event.timeMs;
                        break;
                    }
                }
            }
            std::int32_t values[kSmoothTicks];   // in place: the pushed values
            std::uint64_t exact = 0u;            // in place: the ticks whose time has a steering event in the list
            std::uint32_t inserts = 0u, tick = 0u;
            for (std::int64_t time = start; time <= end; time += tickDurationMs, ++tick) {
                const std::uint64_t distance = static_cast<std::uint64_t>(time > center ? time - center : center - time);
                const std::uint32_t weightIndex = modifier.weightOffset + static_cast<std::uint32_t>(distance / tickDurationMs);
                const std::int64_t delta =
                        static_cast<std::int64_t>(llround(static_cast<double>(amplitude) * smoothWeights[weightIndex]));
                std::int32_t steeringState;
                bool here = false;
                if (deformationBaselineCanonical) {
                    for (; cursor < baseCount; ++cursor) {
                        const CudaSearchInputEvent &event = events[cursor];
                        if (event.timeMs > time) break;
                        if (event.action == 4u && event.valueKind == 2u) {
                            held = true;
                            heldValue = event.value;
                            heldTime = event.timeMs;
                        }
                        here = here || (event.timeMs == time && event.action == 4u);
                    }
                    steeringState = held ? heldValue : initialControls.steerValue;
                    if (pushed && pushedTime >= heldTime) steeringState = pushedValue;   // the pushed events are before `time`
                } else {
                    steeringState = SteeringStateAt(events, *eventCount, time, initialControls.steerValue);
                }
                const std::int32_t value = SaturateAnalog(static_cast<std::int64_t>(steeringState) + delta);
                if (inPlace) {
                    values[tick] = value;
                    if (here) exact |= std::uint64_t{1} << tick;
                    else ++inserts;
                } else if (!PushEvent(events, eventCount, eventCapacity, AnalogEvent(time, 4u, value))) {
                    return false;
                }
                pushed = true;
                pushedValue = value;
                pushedTime = time;
            }
            if (!inPlace) {
                *eventCount = NormalizeEvents(events, *eventCount, temporary, passBaseline, normalizationCount, mutableFromTimeMs,
                                              legacyMutationPipeline, eventCapacity);
                if (*eventCount == UINT32_MAX) return false;
                *normalized = true;
                continue;
            }
            if (inserts == 0u) {   // every tick replaces the list's steering event at its time
                std::uint32_t index = from;
                for (std::uint32_t k = 0u; k < tick; ++k) {
                    const std::int64_t time = start + static_cast<std::int64_t>(k) * tickDurationMs;
                    while (events[index].timeMs != time || events[index].action != 4u) ++index;
                    events[index++] = AnalogEvent(time, 4u, values[k]);
                }
            } else {   // the list's events from `from` on moved up by the inserted ones, from the last
                std::uint32_t write = baseCount + inserts, read = baseCount;
                for (std::uint32_t k = tick; k != 0u; --k) {
                    const std::int64_t time = start + static_cast<std::int64_t>(k - 1u) * tickDurationMs;
                    while (read > from && events[read - 1u].timeMs > time) events[--write] = events[--read];
                    if ((exact >> (k - 1u)) & 1u) {
                        while (read > from && events[read - 1u].timeMs == time) {
                            const CudaSearchInputEvent event = events[--read];
                            events[--write] = event.action == 4u ? AnalogEvent(time, 4u, values[k - 1u]) : event;
                        }
                    } else {
                        events[--write] = AnalogEvent(time, 4u, values[k - 1u]);
                    }
                }
            }
            *eventCount = baseCount + inserts;
            *normalized = true;
        }
        return true;
    }

    // input deletion. The channels' action groups are disjoint, so a channel's eligible events and their ranks do not change
    // with another channel's removals: one count of the three groups, the removals drawn in FV's order, one compaction.
    const bool sorted = *normalized;
    const auto groupOf = [](std::uint32_t action) { return action == 4u ? 0u : action == 1u || action == 2u ? 1u : action == 3u ? 2u : 3u; };
    std::uint32_t begin = 0u, end = 0u;   // the window's events (all of them unsorted)
    std::uint32_t counts[3] = {0u, 0u, 0u};
    bool counted = false;
    std::uint32_t removed[3][kDeletionRanks];   // a group's removed events' ranks among its eligible ones, ascending
    std::uint32_t removedCount[3] = {0u, 0u, 0u};
    const auto eligibleGroup = [&](const CudaSearchInputEvent &event) {
        return sorted || (event.timeMs >= modifier.window.minimumTimeMs && event.timeMs <= modifier.window.maximumTimeMs)
                ? groupOf(event.action)
                : 3u;
    };
    const auto count = [&]() {
        begin = sorted ? modifier_ops::LowerBoundTime(events, *eventCount, modifier.window.minimumTimeMs) : 0u;
        end = sorted ? modifier_ops::UpperBoundTime(events, *eventCount, modifier.window.maximumTimeMs) : *eventCount;
        counts[0] = counts[1] = counts[2] = 0u;
        for (std::uint32_t index = begin; index < end; ++index) {
            const std::uint32_t group = eligibleGroup(events[index]);
            if (group < 3u) ++counts[group];
        }
        counted = true;
    };
    const auto compact = [&]() {
        if (removedCount[0] + removedCount[1] + removedCount[2] == 0u) return;
        std::uint32_t ranks[3] = {0u, 0u, 0u}, next[3] = {0u, 0u, 0u};
        std::uint32_t destination = begin;
        bool removing = false;
        for (std::uint32_t index = begin; index < *eventCount; ++index) {
            const CudaSearchInputEvent event = events[index];
            if (index < end) {
                const std::uint32_t group = eligibleGroup(event);
                if (group < 3u && next[group] < removedCount[group] && ranks[group]++ == removed[group][next[group]]) {
                    ++next[group];
                    removing = true;
                    continue;
                }
            }
            if (removing) events[destination] = event;
            ++destination;
        }
        *eventCount = destination;
        removedCount[0] = removedCount[1] = removedCount[2] = 0u;
        counted = false;
    };
    const CudaSearchChannel *channels[3] = {&modifier.steering, &modifier.accelerate, &modifier.brake};
    for (std::uint32_t group = 0u; group < 3u; ++group) {
        const CudaSearchChannel &channel = *channels[group];
        if (channel.enabled == 0u) continue;
        const std::uint32_t requested = random.UniformU32(0u, channel.maximumCount);
        if (requested == 0u) continue;
        if (requested > kDeletionRanks) {   // FV's
            compact();
            const std::uint32_t initialEligibleCount = modifier_ops::CollectDeletionEligible(
                    events, *eventCount, eligible, modifier.window.minimumTimeMs, modifier.window.maximumTimeMs, group, sorted);
            std::uint32_t eligibleCount = initialEligibleCount;
            for (std::uint32_t removal = 0u; removal < requested; ++removal) {
                if (eligibleCount == 0u) break;
                modifier_ops::SelectDeletionRank(eligible, &eligibleCount, random.UniformU32(0u, eligibleCount - 1u));
            }
            if (eligibleCount != initialEligibleCount) {
                modifier_ops::CompactSelectedDeletionTail(events, eventCount, eligible, eligibleCount, initialEligibleCount);
            }
            counted = false;
            continue;
        }
        if (!counted) count();
        std::uint32_t eligibleCount = counts[group];
        std::uint32_t *ranks = removed[group];
        std::uint32_t &ranked = removedCount[group];
        for (std::uint32_t removal = 0u; removal < requested && eligibleCount != 0u; ++removal) {
            std::uint32_t rank = random.UniformU32(0u, eligibleCount - 1u);   // among the remaining: past the removed
            std::uint32_t at = 0u;
            for (; at < ranked && ranks[at] <= rank; ++at) ++rank;
            for (std::uint32_t k = ranked; k > at; --k) ranks[k] = ranks[k - 1u];
            ranks[at] = rank;
            ++ranked;
            --eligibleCount;
        }
    }
    compact();
    if (sorted && !prefix) return true;   // deleting keeps a normalized list without earlier events normalized
    *eventCount = NormalizeEvents(events, *eventCount, temporary, passBaseline, normalizationCount, mutableFromTimeMs, legacyMutationPipeline,
                                  eventCapacity);
    if (*eventCount == UINT32_MAX) return false;
    *normalized = true;
    return true;
}
}  // namespace device_extract

namespace {

using cuda_search_detail::DeviceControlState;
using tw::gpu::JudgeState;
using tw::gpu::SearchJob;
using tw::gpu::SearchResult;

#ifndef TW_SEARCH_DEVICE_ON_PROCESSOR
bool Check(cudaError_t e, const char *what, std::string *error) {
    if (e == cudaSuccess) return true;
    if (error != nullptr) *error = std::string("twin search device: ") + what + ": " + cudaGetErrorString(e);
    return false;
}

// The start-up checks end within milliseconds. One that never ends (a fault of the compiler or the card) is reported instead of
// waited for: nothing can stop its kernel, and freeing memory would wait for it, so this says so at once.
bool Ended(const char *what, std::string *error) {
    cudaEvent_t done = nullptr;
    if (!Check(cudaEventCreate(&done), what, error) || !Check(cudaEventRecord(done), what, error)) return false;
    const auto start = std::chrono::steady_clock::now();
    cudaError_t state;
    while ((state = cudaEventQuery(done)) == cudaErrorNotReady) {
        if (std::chrono::steady_clock::now() - start > std::chrono::seconds(20)) {
            const std::string message = std::string("twin search device: ") + what +
                                        " has not ended after 20 s: the code that the compiler made for this card is faulty";
            std::fprintf(stderr, "%s\n", message.c_str());
            std::fflush(stderr);
            if (error != nullptr) *error = message;
            return false;
        }
        std::this_thread::sleep_for(std::chrono::microseconds(200));
    }
    cudaEventDestroy(done);
    return Check(state, what, error);
}

// A device (Host: pinned host) allocation that grows to twice its size at least (4 KB at first), its outgrown memory freed
// only with it: a free waits for the whole device, so a search whose baseline grows promotion after promotion never waits
// for the work in flight to grow one.
template <bool Host> struct Allocation {
    void *p = nullptr;
    std::size_t bytes = 0;
    std::vector<void *> outgrown;
    void Abandon() { p = nullptr, outgrown.clear(); }   // (never freed: its kernel does not end)
    Allocation() = default;
    Allocation(const Allocation &) = delete;
    Allocation &operator=(const Allocation &) = delete;
    ~Allocation() {
        outgrown.push_back(p);
        for (void *q : outgrown) {
            if (q == nullptr) continue;
            if constexpr (Host) (void)cudaFreeHost(q);
            else (void)cudaFree(q);
        }
    }
    bool Fit(std::size_t n, std::string *error) {
        if (n <= bytes) return true;
        n = std::max<std::size_t>({n, 2u * bytes, 4096u});
        void *q = nullptr;
        if constexpr (Host) {
            if (!Check(cudaMallocHost(&q, n), "cudaMallocHost", error)) return false;
        } else {
            if (!Check(cudaMalloc(&q, n), "cudaMalloc", error)) return false;
        }
        if (p != nullptr) outgrown.push_back(p);
        p = q;
        bytes = n;
        return true;
    }
    template <class T> T *As() const { return static_cast<T *>(p); }
};
using Buffer = Allocation<false>;
using HostBuffer = Allocation<true>;
#endif

// The program and the session's tables (device pointers), one generator thread's scratch, a chunk's outputs.
struct GenParams {
    const CudaSearchInputEvent *base;
    const CudaSearchModifierConfiguration *modifiers;
    const CudaSearchMutationSegment *segments;
    const double *smoothWeights;
    const std::uint32_t *actionBits, *snap;
    const JudgeState *prefix;
    std::uint32_t baseCount, modifierCount, segmentCount, changedSegmentCount;
    std::uint32_t tickDurationMs, capacity, tailCount, ticks, snapCount;
    std::uint32_t prefixStop, n, gen;
    std::uint32_t basePrefix;   // the baseline's events before 0
    std::uint32_t budget;       // the generator's draw budget (DrawBudget)
    std::int64_t branchTimeMs, mutableFromTimeMs;
    std::uint64_t firstId;
    DeviceControlState boundary;
    JudgeState initial;
    std::uint8_t canonical, baseline, stopStatus;
    // scratch: MT19937 words (word-major, `gen` threads), each thread's events / temporary / pass baseline / eligible
    std::uint32_t *mt;
    CudaSearchInputEvent *events, *temporary, *passBaseline;
    std::uint32_t *eligible;
    // outputs
    std::uint32_t *controls;   // slot-major rows of `ticks` words
    std::uint32_t *first;      // the first changed tick of a physics slot, UINT32_MAX for the others (the sort key)
    DeviceSlot *slots;
    std::uint32_t *counters;   // [0] physics slots, [1] jobs
    // a map with scripts (else null): what its scripts hear, as ScriptRun::inputsAt and inputs: beside the controls, the first of
    // the tick's inputs * 16 + their count; rows of `capacity` inputs
    std::uint32_t *heardAt;
    tw::gpu::ScriptInput *heard;
    // a Stunts map (else null): each slot's changes of a key, as StuntRun::changes; rows of capacity + 1
    tw::gpu::StuntChange *stuntChanges;
    std::uint32_t stuntPrestartMs;
    // scripted targets (else 0 and null): the objectives after each tick of the prefix, the slots' own
    std::uint32_t objectives;
    const double *prefixObjectives;
    double *slotObjectives;
    std::uint32_t moreWords, prefixCount;   // ... the lines beyond those (SetObjectives): behind all ticks', and behind each slot's
};

// cuda::race_scripts::AddInput into a tick's list of `count` inputs.
__device__ __forceinline__ void AddHeard(tw::gpu::ScriptInput *list, std::uint32_t &count, const CudaSearchInputEvent &event) {
    ReplayScriptInputKind kind;
    std::int32_t value = cuda_search_detail::IsActiveSwitch(event) ? 1 : 0;
    switch (event.action) {
    case 1u: kind = ReplayScriptInputKind::Accelerate; break;
    case 2u: kind = ReplayScriptInputKind::Gas, value = event.value; break;
    case 3u: kind = ReplayScriptInputKind::Brake; break;
    case 4u: kind = ReplayScriptInputKind::Steer, value = event.value; break;
    case 5u: kind = ReplayScriptInputKind::SteerLeft; break;
    case 6u: kind = ReplayScriptInputKind::SteerRight; break;
    case 9u: kind = ReplayScriptInputKind::Respawn; break;
    case 10u: kind = ReplayScriptInputKind::Horn; break;
    case 11u: kind = ReplayScriptInputKind::TMUnlimiterKey1; break;
    case 12u: kind = ReplayScriptInputKind::TMUnlimiterKey2; break;
    default: return;
    }
    const tw::gpu::ScriptInput input{static_cast<std::uint32_t>(kind), value};
    if (count < ReplayScriptInputs::Capacity) {
        list[count++] = input;
        return;
    }
    for (std::uint32_t i = ReplayScriptInputs::Capacity; i-- > 0u;) {
        if (list[i].kind != input.kind) continue;
        list[i] = input;
        return;
    }
}

// ApplyControlEvent's time of a key's last change, as StuntsFromState gives it to the points.
__device__ __forceinline__ void AddStuntChange(tw::gpu::StuntChange *list, std::uint32_t &count, std::uint32_t tick,
                                               const CudaSearchInputEvent &event, std::int64_t originMs, std::uint32_t prestartMs) {
    const int index = cuda_search_detail::StuntActionIndex(event.action);
    if (index < 0) return;
    const std::int64_t time = static_cast<std::int64_t>(prestartMs) + originMs + event.timeMs;
    list[count++] = tw::gpu::StuntChange{tick * 8u + static_cast<std::uint32_t>(index),
                                         time <= 0 ? 0u : time >= UINT32_MAX ? UINT32_MAX : static_cast<std::uint32_t>(time)};
}

// CandidateGenerator::Generate (twin_search_candidates.cpp) on the device: GenerateSearchCandidatesKernel's
// materialized path over the window-local inputs, normalising after every pass. Returns the event count;
// *status 2 = capacity exceeded.
__device__ std::uint32_t GenerateOne(const GenParams &P, std::uint64_t candidateId, device_extract::DeviceMt19937 &random,
                                     CudaSearchInputEvent *events, CudaSearchInputEvent *temporary,
                                     CudaSearchInputEvent *passBaseline, std::uint32_t *eligible, std::uint8_t *status,
                                     std::uint32_t *mutationCount) {
    const CudaSearchInputEvent *base = P.base;
    const std::uint32_t baseCount = P.baseCount, capacity = P.capacity;
    for (std::uint32_t i = 0u; i < baseCount; ++i) events[i] = base[i];
    std::uint32_t eventCount = baseCount;
    *status = 0u;
    *mutationCount = 0u;
    if (!P.baseline) {
        const std::uint32_t modifierCount = P.modifierCount;
        const std::uint32_t segmentCount = P.segmentCount;
        bool normalized = P.canonical != 0u;
        const cuda_search_detail::SegmentSelection selection{
                candidateId ^ (static_cast<std::uint64_t>(P.modifiers[0].window.seed) << 32u), segmentCount,
                P.changedSegmentCount};
        for (std::uint32_t segmentIndex = 0u; segmentIndex < (segmentCount == 0u ? 1u : segmentCount); ++segmentIndex) {
            if (segmentCount != 0u && !selection.Selected(segmentIndex)) continue;
            for (std::uint32_t pass = 0u; pass < modifierCount; ++pass) {
                CudaSearchModifierConfiguration modifier = P.modifiers[pass];
                if (segmentCount != 0u) {
                    const CudaSearchMutationSegment segment = P.segments[segmentIndex];
                    modifier.window.minimumTimeMs = modifier.window.minimumTimeMs > segment.minimumTimeMs
                                                            ? modifier.window.minimumTimeMs
                                                            : segment.minimumTimeMs;
                    modifier.window.maximumTimeMs = modifier.window.maximumTimeMs < segment.maximumTimeMs
                                                            ? modifier.window.maximumTimeMs
                                                            : segment.maximumTimeMs;
                    if (modifier.window.minimumTimeMs > modifier.window.maximumTimeMs) continue;
                }
                if (!device_extract::ApplyModifierTwin(modifier, pass + segmentIndex * modifierCount, candidateId, random,
                                                       P.tickDurationMs, 0, P.boundary, base, baseCount, events, &eventCount,
                                                       capacity, temporary, passBaseline, eligible, P.smoothWeights, true,
                                                       &normalized)) {
                    *status = 2u;
                    return eventCount;
                }
            }
            if (segmentCount != 0u) {
                if (!normalized) {
                    eventCount = device_extract::NormalizeEvents(events, eventCount, temporary, base, baseCount, 0, true,
                                                                 capacity);
                    if (eventCount == UINT32_MAX) {
                        *status = 2u;
                        return capacity;
                    }
                }
                const std::int64_t end = P.segments[segmentIndex].maximumTimeMs;
                if (!selection.Contains(P.segments, end + P.tickDurationMs) &&
                    !cuda_search_detail::RestoreSegmentControls(base, baseCount, events, &eventCount, capacity, P.boundary,
                                                                end, P.tickDurationMs)) {
                    *status = 2u;
                    return eventCount;
                }
                normalized = false;
            }
            // (a normalized list without events before 0, the baseline's being none, is its own normalization)
            if (!normalized || P.basePrefix != 0u) {
                eventCount = device_extract::NormalizeEvents(events, eventCount, temporary, base, baseCount, 0, true, capacity);
            }
            if (eventCount == UINT32_MAX) {
                *status = 2u;
                return capacity;
            }
            normalized = true;
        }
    }
    device_extract::FirstChange firstChange;   // (the exact search's; the Twin finds its own)
    std::uint32_t mutations = P.baseline ? 0u : device_extract::EffectiveChangeCount(base, baseCount, events, eventCount, &firstChange);
    if (!P.baseline && eventCount != baseCount) mutations += P.tailCount;
    *mutationCount = mutations;
    return eventCount;
}

__device__ __forceinline__ void JudgeInto(DeviceSlot &d, const JudgeState &j) {
    d.score = j.score;
    d.timeMs = j.timeMs;
    d.detail0 = j.detail0;
    d.detail1 = j.detail1;
    d.evaluationTick = j.evaluationTick;
    d.valid = j.valid;
    d.preciseFinish = j.preciseFinish;
    d.windowsMet = j.windowsMet;
    d.flags |= kSlotJudge;
}

// A slot's objectives from kScriptedDoubles of a job or a prefix tick.
__device__ __forceinline__ void ObjectivesInto(double *slots, std::uint32_t slot, std::uint32_t count, std::uint32_t moreWords, const double *from,
                                               const void *more) {
    double *to = slots + static_cast<std::size_t>(slot) * (2u * count + moreWords);
    for (std::uint32_t i = 0u; i < count; ++i) {
        to[i] = from[i];
        to[count + i] = from[tw::gpu::kScriptedDoubles / 2u + i];
    }
    for (std::uint32_t i = 0u; i < moreWords; ++i) {
        reinterpret_cast<std::uint64_t *>(to + 2u * count)[i] = static_cast<const std::uint64_t *>(more)[i];
    }
}
__device__ __forceinline__ void PrefixObjectivesInto(const GenParams &P, std::uint32_t slot, std::uint32_t tick) {
    ObjectivesInto(P.slotObjectives, slot, P.objectives, P.moreWords, P.prefixObjectives + tw::gpu::kScriptedDoubles * tick,
                   P.prefixObjectives + tw::gpu::kScriptedDoubles * P.prefixCount + static_cast<std::size_t>(P.moreWords) * tick);
}

// GenerateKernel's block, 3 a SM (at most 168 registers: with 2 a SM, 8,192 threads' 64 blocks took two waves on 30 SMs)
constexpr std::uint32_t kGenBlock = 128u;

// (A) of the batch path per slot: generation, controls, the first change, the shared prefix's judge. Grid-stride:
// `gen` threads, each with its own scratch.
__device__ __forceinline__ void GenerateSlots(const GenParams &P, std::uint32_t g, CudaSearchInputEvent *events,
                                              CudaSearchInputEvent *temporary, CudaSearchInputEvent *passBaseline,
                                              std::uint32_t *eligible) {
    device_extract::DeviceMt19937 random(P.mt, g, P.gen);
    random.SetBudget(P.budget);
    for (std::uint32_t s = g; s < P.n; s += P.gen) {
        DeviceSlot d{};
        d.job = UINT32_MAX;
        std::uint8_t status = 0u;
        std::uint32_t mutations = 0u;
        const std::uint32_t eventCount =
                GenerateOne(P, P.firstId + s, random, events, temporary, passBaseline, eligible, &status, &mutations);
        std::uint32_t firstKey = UINT32_MAX;
        d.eventCount = eventCount;
        if (status != 0u) {   // capacity exceeded: inactive, no mutation
            d.status = 2u;
            d.eventCount = eventCount < P.capacity ? eventCount : P.capacity;
        } else {
            d.mutationCount = mutations;
            const bool active = P.baseline != 0u || mutations != 0u;
            if (active) {
                d.flags = kSlotActive;
                // BuildTwinControls, and the first tick whose control differs from the baseline's
                std::uint32_t *row = P.controls + static_cast<std::size_t>(s) * P.ticks;
                DeviceControlState control = P.boundary;
                std::uint32_t next = 0u, first = 0u;
                bool differ = false;
                const std::size_t heardRow = static_cast<std::size_t>(s) * P.capacity;
                std::uint32_t heardAll = 0u, stuntChanges = 0u;
                tw::gpu::StuntChange *stuntRow =
                        P.stuntChanges != nullptr ? P.stuntChanges + static_cast<std::size_t>(s) * (P.capacity + 1u) : nullptr;
                for (std::uint32_t t = 0u; t < P.ticks; ++t) {
                    std::uint32_t heardNow = 0u;
                    const std::int64_t publicTime = P.branchTimeMs + static_cast<std::int64_t>(t + 1u) * P.tickDurationMs;
                    const std::int64_t suffixTime = publicTime - P.mutableFromTimeMs;
                    while (next < eventCount && events[next].timeMs <= suffixTime) {
                        cuda_search_detail::ApplyControlEvent(control, events[next], P.mutableFromTimeMs);
                        if (P.heard != nullptr) AddHeard(P.heard + heardRow + heardAll, heardNow, events[next]);
                        if (stuntRow != nullptr) AddStuntChange(stuntRow, stuntChanges, t, events[next], P.mutableFromTimeMs, P.stuntPrestartMs);
                        ++next;
                    }
                    const auto c = cuda_search_detail::ControlsFromState(control);
                    std::uint32_t word = static_cast<std::uint32_t>(static_cast<std::int32_t>(c.steering * 65536.0f)) & 0x3FFFFu;
                    if (c.lowSpeedGateA > 0.0f) word |= 1u << 18;
                    if (c.lowSpeedGateB > 0.0f) word |= 1u << 19;
                    word |= P.actionBits[t];
                    row[t] = word;
                    if (P.heard != nullptr) {
                        P.heardAt[static_cast<std::size_t>(s) * P.ticks + t] = static_cast<std::uint32_t>(heardRow + heardAll) * 16u + heardNow;
                        heardAll += heardNow;
                    }
                    if (!differ) {
                        if (t < P.snapCount && word == P.snap[t]) first = t + 1u;
                        else differ = true;
                    }
                }
                if (stuntRow != nullptr) stuntRow[stuntChanges] = tw::gpu::StuntChange{UINT32_MAX, 0u};
                d.first = first;
                // the shared prefix's judge (PrepareSlot)
                if (first > 0u && P.prefixStop < first) {
                    JudgeInto(d, P.prefix[P.prefixStop]);
                    if (P.objectives != 0u) PrefixObjectivesInto(P, s, P.prefixStop);
                    d.status = P.stopStatus;
                } else if (first == P.ticks) {
                    JudgeInto(d, P.prefix[first - 1u]);
                    if (P.objectives != 0u) PrefixObjectivesInto(P, s, first - 1u);
                } else {
                    d.flags |= kSlotPhysics;
                    firstKey = first;
                    atomicAdd(&P.counters[0], 1u);
                }
            }
        }
        P.first[s] = firstKey;
        P.slots[s] = d;
    }
}

// The thread's event arrays (FV's events, temporary, pass baseline, eligible): kLocal > 0 (capacity <= kLocal), in local
// memory, which the hardware interleaves across a warp's threads word by word, so the warp's accesses to the same event index
// (the copies, the normalization's passes) coalesce; 0, in the set's global scratch, thread-major (each thread's array
// contiguous: a warp's access to one index touches 32 sectors, 4-5 times slower). Three sizes: a promoted baseline with a
// steering event every tick passes 128 within a second of window.
constexpr std::uint32_t kLocalEvents = 128u;
constexpr std::uint32_t kLocalEventsLarge = 256u;
constexpr std::uint32_t kLocalEventsHuge = 512u;
template <std::uint32_t kLocal>
__global__ void __launch_bounds__(kGenBlock, 3) GenerateKernel(const TW_GRID_CONSTANT GenParams P) {
    const std::uint32_t g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= P.gen) return;
    if constexpr (kLocal != 0u) {
        uint4 events[kLocal], temporary[kLocal], passBaseline[kLocal];   // no initializers (CudaSearchInputEvent zeroes its fields)
        std::uint32_t eligible[kLocal];
        GenerateSlots(P, g, reinterpret_cast<CudaSearchInputEvent *>(events), reinterpret_cast<CudaSearchInputEvent *>(temporary),
                      reinterpret_cast<CudaSearchInputEvent *>(passBaseline), eligible);
    } else {
        const std::size_t cap = P.capacity > 0u ? P.capacity : 1u;
        GenerateSlots(P, g, P.events + g * cap, P.temporary + g * cap, P.passBaseline + g * cap, P.eligible + g * cap);
    }
}

// The pool's order: physics slots first, by first changed tick, then their controls from there (numeric words),
// then slot; the rest after them.
struct SlotOrder {
    const std::uint32_t *first;
    const std::uint32_t *controls;
    std::uint32_t ticks;
    std::uint32_t rows;   // 0: first change, then slot (measurement: duplicates are not all neighbours, so fewer fold)
    __device__ bool operator()(std::uint32_t a, std::uint32_t b) const {
        const std::uint32_t fa = first[a], fb = first[b];
        if (fa != fb) return fa < fb;
        if (fa != UINT32_MAX && rows != 0u) {
            const std::uint32_t *ra = controls + static_cast<std::size_t>(a) * ticks;
            const std::uint32_t *rb = controls + static_cast<std::size_t>(b) * ticks;
            for (std::uint32_t t = fa; t < ticks; ++t) {
                if (ra[t] != rb[t]) return ra[t] < rb[t];
            }
        }
        return a < b;
    }
};

__global__ void IotaKernel(std::uint32_t *keys, std::uint32_t n) {
    const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) keys[i] = i;
}

// One pass of a merge sort without shared memory (cub's merge sort runs at a large shared memory configuration and its
// partition kernel at a small one, so beside the lane runner's blocks each waits for an SM of its own): the runs of `width` in
// `in` merged in pairs into `out`, each key placed by its rank in the other run (the order is total: no two keys are equal).
__global__ void MergePassKernel(const std::uint32_t *in, std::uint32_t *out, std::uint32_t n, std::uint32_t width, const SlotOrder order) {
    const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const std::uint32_t key = in[i];
    const std::uint32_t base = i / (2u * width) * (2u * width);
    const bool left = i - base < width;
    const std::uint32_t lo = left ? min(n, base + width) : base;   // the other run [lo, hi)
    const std::uint32_t hi = left ? min(n, base + 2u * width) : base + width;
    std::uint32_t a = lo, b = hi;   // its first key not before `key`
    while (a < b) {
        const std::uint32_t m = (a + b) >> 1;
        if (order(in[m], key))
            a = m + 1u;
        else
            b = m;
    }
    out[base + (left ? i - base : i - base - width) + (a - lo)] = key;
}

// The inclusive sum of in[0, n) into out without shared memory (cub's scan takes 32 KB of shared memory a block, so beside the
// lane runner's blocks it waits for an SM of its own): each warp's 32 values (ScanWarps, the warps' sums), the sums' exclusive
// prefix by one warp (ScanSums), each warp's prefix added (ScanAdd).
__global__ void ScanWarpsKernel(const std::uint32_t *in, std::uint32_t *out, std::uint32_t *sums, std::uint32_t n) {
    const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x, lane = threadIdx.x & 31u;
    std::uint32_t v = i < n ? in[i] : 0u;
    for (std::uint32_t d = 1u; d < 32u; d <<= 1) {
        const std::uint32_t u = __shfl_up_sync(0xFFFFFFFFu, v, d);
        if (lane >= d) v += u;
    }
    if (i < n) out[i] = v;
    if (lane == 31u && (i >> 5) < (n + 31u) / 32u) sums[i >> 5] = v;
}
__global__ void ScanSumsKernel(std::uint32_t *sums, std::uint32_t m) {   // one warp: the m sums' exclusive prefix, in place
    const std::uint32_t lane = threadIdx.x, per = (m + 31u) / 32u, b = lane * per, e = min(m, b + per);
    std::uint32_t t = 0u;
    for (std::uint32_t k = b; k < e; ++k) t += sums[k];
    std::uint32_t x = t;
    for (std::uint32_t d = 1u; d < 32u; d <<= 1) {
        const std::uint32_t u = __shfl_up_sync(0xFFFFFFFFu, x, d);
        if (lane >= d) x += u;
    }
    std::uint32_t run = x - t;
    for (std::uint32_t k = b; k < e; ++k) {
        const std::uint32_t v = sums[k];
        sums[k] = run;
        run += v;
    }
}
__global__ void ScanAddKernel(std::uint32_t *out, const std::uint32_t *sums, std::uint32_t n) {
    const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] += sums[i >> 5];
}

// A physics slot equal to the one before it in the order (same first change, same controls) is a duplicate (!fold: none is,
// scripts hear more than the controls).
__global__ void HeadsKernel(const std::uint32_t *order, const std::uint32_t *first, const std::uint32_t *controls, std::uint32_t ticks,
                            const std::uint32_t *counters, std::uint32_t n, std::uint32_t *head, bool fold) {
    const std::uint32_t p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= n) return;
    const std::uint32_t physics = counters[0];
    std::uint32_t h = 0u;
    if (p < physics) {
        h = 1u;
        if (fold && p > 0u) {
            const std::uint32_t a = order[p], b = order[p - 1u];
            if (first[a] == first[b]) {
                const std::uint32_t *ra = controls + static_cast<std::size_t>(a) * ticks;
                const std::uint32_t *rb = controls + static_cast<std::size_t>(b) * ticks;
                bool same = true;
                for (std::uint32_t t = first[a]; t < ticks && same; ++t) same = ra[t] == rb[t];
                h = same ? 0u : 1u;
            }
        }
    }
    head[p] = h;
}

// The jobs in pool order (a run's first slot), every physics slot's job.
__global__ void JobsKernel(const TW_GRID_CONSTANT GenParams P, const std::uint32_t *order, const std::uint32_t *head,
                           const std::uint32_t *rank, SearchJob *jobs) {
    const std::uint32_t p = blockIdx.x * blockDim.x + threadIdx.x;
    const std::uint32_t physics = P.counters[0];
    if (p >= physics) return;
    const std::uint32_t s = order[p];
    const std::uint32_t j = rank[p] - 1u;
    P.slots[s].job = j;
    if (head[p] != 0u) {
        const std::uint32_t f = P.first[s];
        SearchJob job;
        job.start = f;   // 0: the branch, k: the snapshot after tick k - 1
        job.controls = static_cast<std::uint32_t>(static_cast<std::size_t>(s) * P.ticks + f);
        job.ticks = P.ticks - f;
        job.firstTick = f;
        job.before = f != 0u ? P.controls[job.controls - 1u] : 0u;
        job.iteration = ProgramIteration(P.firstId + s, P.baseline != 0u);
        job.judge = f > 0u ? P.prefix[f - 1u] : P.initial;
        jobs[j] = job;
    }
    if (p == physics - 1u) P.counters[1] = rank[p];
}

// Every physics slot takes its job's result.
__global__ void ResultsKernel(DeviceSlot *slots, std::uint32_t n, const SearchResult *results, const unsigned long long *open, bool pose,
                              const double *scripted, double *slotObjectives, std::uint32_t objectives,
                              const std::uint64_t *histories, std::uint32_t historyWords, std::uint32_t moreWords) {
    if (*open != 0ull) return;   // jobs are left: launched again after them
    const std::uint32_t s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= n) return;
    DeviceSlot d = slots[s];
    if ((d.flags & kSlotPhysics) == 0u) return;
    const SearchResult &r = results[d.job];
    if (r.lost != 0u || r.poseOverflow != 0u) {
        d.flags |= kSlotHost;
    } else {
        d.status = r.verdict == tw::gpu::kJudgeUnsupported ? 3u : 0u;
        if (pose) d.flags |= kSlotPose;
        else JudgeInto(d, r.judge);
        if (objectives != 0u) {
            ObjectivesInto(slotObjectives, s, objectives, moreWords, scripted + tw::gpu::kScriptedDoubles * d.job,
                           histories + static_cast<std::size_t>(d.job) * historyWords + (historyWords - moreWords));
        }
    }
    slots[s] = d;
}

// DeviceMt19937 against FV's DeviceMt19937Fv: per thread its own (seed, id, pass), 2,000 draws (the lazy twist, its rest, full
// twists) and one draw of each Uniform kind, then seedings again over the used state with draw counts around the lazy twist's
// edges (each thread 4 of them), then seedings with draw budgets (1 .. kMaxBudget) and draw counts around them; *bad counts the
// threads that differ.
__global__ void GeneratorCheckKernel(std::uint32_t *wordsA, std::uint32_t *wordsB, std::uint32_t threads, unsigned *bad) {
    const std::uint32_t t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= threads) return;
    device_extract::DeviceMt19937 a(wordsA, t, threads);
    device_extract::DeviceMt19937Fv b(wordsB, t, threads);
    const std::uint32_t seed = 0x9e3779b9u * (t + 1u);
    const std::uint64_t id = (static_cast<std::uint64_t>(t) << 33u) ^ (0x123456789abcdefull * (t + 7u));
    a.Seed(seed, id, t & 7u);
    b.Seed(seed, id, t & 7u);
    bool same = true;
    for (int k = 0; k < 2000; ++k) same = same && a.Next() == b.Next();
    same = same && a.UniformS32(-65536, 65536) == b.UniformS32(-65536, 65536) && a.UniformU32(0u, t) == b.UniformU32(0u, t) &&
           a.UniformS64(-5, 1ll << 40) == b.UniformS64(-5, 1ll << 40);
    const std::uint32_t counts[13]{0u, 1u, 2u, 5u, 226u, 227u, 228u, 229u, 623u, 624u, 625u, 851u, 852u};
    for (std::uint32_t r = 0; r < 4u; ++r) {   // seeding again over a used state
        const std::uint32_t c = counts[(t + r * 5u) % 13u];
        a.Seed(seed ^ (r + 1u), id + r + 1u, 3u + r);
        b.Seed(seed ^ (r + 1u), id + r + 1u, 3u + r);
        for (std::uint32_t k = 0; k < c; ++k) same = same && a.Next() == b.Next();
        same = same && a.UniformS32(-65536, 65536) == b.UniformS32(-65536, 65536) && a.UniformU32(0u, t) == b.UniformU32(0u, t);
    }
    a.Seed(seed ^ 1u, id + 1u, 3u);
    b.Seed(seed ^ 1u, id + 1u, 3u);
    for (int k = 0; k < 700; ++k) same = same && a.Next() == b.Next();
    for (std::uint32_t r = 0; r < 4u; ++r) {   // budgets
        const std::uint32_t budget = 1u + (t * 7u + r * 37u) % device_extract::DeviceMt19937::kMaxBudget;
        const std::uint32_t around[7]{0u, 1u, budget - 1u, budget, budget + 1u, budget + 3u, 2u * budget + 230u};
        const std::uint32_t c = around[(t + r) % 7u];
        a.SetBudget(budget);
        a.Seed(seed ^ (r + 9u), id ^ r, 2u + r);
        b.Seed(seed ^ (r + 9u), id ^ r, 2u + r);
        for (std::uint32_t k = 0; k < c; ++k) same = same && a.Next() == b.Next();
        same = same && a.UniformS32(-65536, 65536) == b.UniformS32(-65536, 65536) && a.UniformU32(0u, t) == b.UniformU32(0u, t);
    }
    if (!same) atomicAdd(bad, 1u);
}

// NormalizeEvents against FV's NormalizeEventsFv: per thread 8 event arrays (in any order, sorted, sorted with a sorted run
// appended, sorted with two swaps; times from a narrow range, some negative, so that groups of equal times form), each with
// a pass baseline that has events before mutableFromTimeMs, and some with a capacity they do not fit; *bad counts the threads
// that differ. Each thread's arrays: kCheckEvents events x 5 (two to normalize, their scratch, the pass baseline).
constexpr std::uint32_t kCheckEvents = 64u;
__global__ void NormalizeCheckKernel(CudaSearchInputEvent *arrays, std::uint32_t threads, unsigned *bad) {
    const std::uint32_t t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= threads) return;
    constexpr std::uint32_t K = kCheckEvents;
    CudaSearchInputEvent *a = arrays + static_cast<std::size_t>(t) * 5u * K, *ta = a + K, *b = ta + K, *tb = b + K, *base = tb + K;
    std::uint32_t x = 0x9e3779b9u * (t + 1u) ^ 0x85ebca6bu;
    auto next = [&](std::uint32_t range) {
        x ^= x << 13u;
        x ^= x >> 17u;
        x ^= x << 5u;
        return x % range;
    };
    auto event = [&](std::int32_t time) {
        const std::uint32_t action = 1u + next(4u);
        const std::uint32_t kind = next(16u) == 0u ? 0u : action == 4u ? 2u : 1u;
        const std::int32_t value = kind == 2u ? static_cast<std::int32_t>(next(140001u)) - 70000 : static_cast<std::int32_t>(next(3u));
        return CudaSearchInputEvent{time, action, kind, value};
    };
    bool same = true;
    for (std::uint32_t r = 0u; r < 8u; ++r) {
        const std::uint32_t mode = (t + r) & 3u;
        const std::uint32_t count = next(49u);
        const std::int32_t step = 1 + static_cast<std::int32_t>(next(3u));   // ticks between distinct times
        std::int32_t time = -20;
        const std::uint32_t appendAt = mode == 2u ? next(count + 1u) : count;
        for (std::uint32_t i = 0u; i < count; ++i) {
            if (mode == 0u) {
                time = static_cast<std::int32_t>(next(count / 2u + 2u)) * 10 - 20;
            } else if (i == appendAt) {
                time = static_cast<std::int32_t>(next(count / 2u + 2u)) * 10 - 20;
            } else if (next(3u) != 0u) {
                time += 10 * step;
            }
            a[i] = event(time);
        }
        if (mode == 3u && count > 1u) {
            for (int s = 0; s < 2; ++s) {
                const std::uint32_t i = next(count), j = next(count);
                const CudaSearchInputEvent swap = a[i];
                a[i] = a[j];
                a[j] = swap;
            }
        }
        for (std::uint32_t i = 0u; i < count; ++i) b[i] = a[i];
        const std::uint32_t baseCount = next(16u);
        for (std::uint32_t i = 0u; i < baseCount; ++i) base[i] = event(static_cast<std::int32_t>(next(7u)) * 10 - 30);
        const std::int64_t from = next(3u) == 0u ? 0 : next(2u) == 0u ? -20 : 10;
        const std::uint32_t capacity = r == 7u ? count / 2u : K;
        const std::uint32_t mine = device_extract::NormalizeEvents(a, count, ta, base, baseCount, from, true, capacity);
        const std::uint32_t fv = device_extract::NormalizeEventsFv(b, count, tb, base, baseCount, from, true, capacity);
        same = same && mine == fv;
        if (same && mine != UINT32_MAX) {
            for (std::uint32_t i = 0u; i < mine; ++i) {
                same = same && a[i].timeMs == b[i].timeMs && a[i].action == b[i].action && a[i].valueKind == b[i].valueKind &&
                       a[i].value == b[i].value;
            }
        }
    }
    if (!same) atomicAdd(bad, 1u);
}

// ApplyModifierTwin against FV's ApplyModifier: per thread 8 smooth steering and input deletion passes (alternating) on
// event lists like NormalizeCheckKernel's or with a steering event nearly every tick, normalized by FV (with or without
// events before mutableFromTimeMs in front) or not, with random windows, counts (deletion: past kDeletionRanks too), radii
// (smooth: past kSmoothTicks too) and capacities (some too small); the outcome, event count, events and normalized flag
// compared. Each thread: kCheckEvents events x 7 and eligible x 2 (`arrays`, `lists`), two generators' words (`words`,
// word-major), kCheckWeights smooth weights shared.
constexpr std::uint32_t kCheckWeights = 128u;
__global__ void ModifierCheckKernel(CudaSearchInputEvent *arrays, std::uint32_t *lists, std::uint32_t *words, const double *weights,
                                    std::uint32_t threads, unsigned *bad) {
    const std::uint32_t t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= threads) return;
    constexpr std::uint32_t K = kCheckEvents;
    CudaSearchInputEvent *a = arrays + static_cast<std::size_t>(t) * 7u * K, *ta = a + K, *pa = ta + K, *b = pa + K, *tb = b + K,
                         *pb = tb + K, *base = pb + K;
    std::uint32_t *ea = lists + static_cast<std::size_t>(t) * 2u * K, *eb = ea + K;
    device_extract::DeviceMt19937 ra(words, t, threads);
    device_extract::DeviceMt19937 rb(words + static_cast<std::size_t>(624u) * threads, t, threads);
    std::uint32_t x = 0x2545f491u * (t + 3u) ^ 0x6a09e667u;
    auto next = [&](std::uint32_t range) {
        x ^= x << 13u;
        x ^= x >> 17u;
        x ^= x << 5u;
        return x % range;
    };
    auto event = [&](std::int32_t time) {
        const std::uint32_t action = 1u + next(4u);
        const std::uint32_t kind = next(16u) == 0u ? 0u : action == 4u ? 2u : 1u;
        const std::int32_t value = kind == 2u ? static_cast<std::int32_t>(next(140001u)) - 70000 : static_cast<std::int32_t>(next(3u));
        return CudaSearchInputEvent{time, next(3u) == 0u ? action : 4u, next(3u) == 0u ? kind : 2u, value};
    };
    bool same = true;
    for (std::uint32_t r = 0u; r < 8u; ++r) {
        const std::int64_t from = next(4u) == 0u ? 10 : 0;
        std::uint32_t count = next(41u);
        std::int32_t time = -20;
        const bool dense = (r & 2u) != 0u;   // a steering event every tick, some other events
        for (std::uint32_t i = 0u; i < count; ++i) {
            if (dense) {
                if (next(4u) != 0u) time += 10;
                a[i] = next(4u) != 0u ? CudaSearchInputEvent{time, 4u, 2u, static_cast<std::int32_t>(next(131073u)) - 65536} : event(time);
                continue;
            }
            if (next(3u) != 0u) time += 10 * (1 + static_cast<std::int32_t>(next(3u)));
            a[i] = event(next(8u) == 0u ? static_cast<std::int32_t>(next(40u)) * 10 - 20 : time);
        }
        bool normalized = next(4u) != 0u;
        if (normalized) {   // FV's normalization, with a pass baseline that has events before `from` (or none)
            const std::uint32_t baseCount = next(2u) == 0u ? 0u : next(6u);
            for (std::uint32_t i = 0u; i < baseCount; ++i) base[i] = event(static_cast<std::int32_t>(next(5u)) * 10 - 40);
            count = device_extract::NormalizeEventsFv(a, count, ta, base, baseCount, from, true, K);
            if (count == UINT32_MAX) count = 0u;
        }
        for (std::uint32_t i = 0u; i < count; ++i) b[i] = a[i];
        CudaSearchModifierConfiguration m{};
        const std::uint32_t kind = (r + t) % 5u;
        m.kind = kind == 0u ? CudaSearchModifierKind::SmoothSteering
                 : kind == 1u ? CudaSearchModifierKind::InputDeletion
                 : kind == 2u ? CudaSearchModifierKind::RandomSteering
                 : kind == 3u ? CudaSearchModifierKind::ExistingEvent
                              : CudaSearchModifierKind::InputInsertion;
        m.window.minimumTimeMs = static_cast<std::int64_t>(next(30u)) * 10 - 20 + (next(4u) == 0u ? 3 : 0);
        m.window.maximumTimeMs = m.window.minimumTimeMs + static_cast<std::int64_t>(next(50u)) * 10;
        m.window.seed = x;
        m.minimumCount = next(4u);
        m.timeParameterMs = static_cast<std::int64_t>(next(8u) == 0u ? 40u : next(25u)) * 10 + (next(4u) == 0u ? 5 : 0);
        m.analogMinimum = static_cast<std::int32_t>(next(131073u)) - 65536;
        m.analogMaximum = static_cast<std::int32_t>(next(131073u)) - 65536;
        m.weightOffset = next(kCheckWeights - 50u);
        const auto channel = [&]() {
            CudaSearchChannel c{};
            c.enabled = next(4u) != 0u ? 1u : 0u;
            c.maximumCount = next(5u) == 0u ? device_extract::kDeletionRanks + next(6u) : next(device_extract::kDeletionRanks + 1u);
            if (kind == 4u) {
                c.maximumCount = next(4u);
                c.minimumCount = next(c.maximumCount + 1u);
                c.maximumHoldMs = next(2u) == 0u ? 0 : static_cast<std::int64_t>(next(30u)) * 10;
            }
            return c;
        };
        m.steering = channel();
        m.accelerate = channel();
        m.brake = channel();
        if (kind >= 3u) {
            m.optionFlags = next(8u);
            m.maximumCount = m.minimumCount + next(4u);
            m.secondaryAnalogMinimum = static_cast<std::int32_t>(next(131073u)) - 65536;
            m.secondaryAnalogMaximum = static_cast<std::int32_t>(next(131073u)) - 65536;
        }
        DeviceControlState controls{};
        controls.steerValue = static_cast<std::int32_t>(next(131073u)) - 65536;
        controls.accelerate = next(2u) != 0u;
        controls.brake = next(2u) != 0u;
        const std::uint32_t capacity = next(4u) == 0u ? count + next(20u) : K;
        const std::uint64_t id = (static_cast<std::uint64_t>(x) << 20u) ^ t;
        const std::uint32_t pass = next(4u);
        std::uint32_t countA = count, countB = count;
        bool normalizedA = normalized, normalizedB = normalized;
        const bool okA = device_extract::ApplyModifierTwin(m, pass, id, ra, 10u, from, controls, base, 0u, a, &countA, capacity, ta, pa,
                                                           ea, weights, true, &normalizedA);
        const bool okB = device_extract::ApplyModifier(m, pass, id, rb, 10u, from, controls, base, 0u, b, &countB, capacity, tb, pb, eb,
                                                       weights, true, &normalizedB);
        same = same && okA == okB && countA == countB;
        if (same && okA) {
            same = normalizedA == normalizedB;
            for (std::uint32_t i = 0u; i < countA && same; ++i) {
                same = a[i].timeMs == b[i].timeMs && a[i].action == b[i].action && a[i].valueKind == b[i].valueKind && a[i].value == b[i].value;
            }
        }
    }
    if (!same) atomicAdd(bad, 1u);
}

constexpr std::uint32_t kBlock = 128u;
#ifndef TW_SEARCH_DEVICE_ON_PROCESSOR
// The local event arrays' size for a capacity (0: the global scratch). Local memory is reserved for every thread the device
// can hold: a size whose reservation passes an eighth of the device's memory is not used.
// FOREVERVALIDATOR_TWIN_SEARCH_GPU_GEN_EVENTS=global (measurement): the generator's event arrays in the global scratch.
std::uint32_t LocalEvents(std::uint32_t capacity) {
    static const bool global = [] {
        const char *v = std::getenv("FOREVERVALIDATOR_TWIN_SEARCH_GPU_GEN_EVENTS");
        return v != nullptr && std::strcmp(v, "global") == 0;
    }();
    static const std::uint64_t budget = [] {
        int device = 0;
        cudaDeviceProp p{};
        if (cudaGetDevice(&device) != cudaSuccess || cudaGetDeviceProperties(&p, device) != cudaSuccess) return std::uint64_t{0};
        const std::uint64_t threads = static_cast<std::uint64_t>(p.maxThreadsPerMultiProcessor) * p.multiProcessorCount;
        return threads == 0u ? 0u : static_cast<std::uint64_t>(p.totalGlobalMem) / 8u / threads;   // bytes a thread
    }();
    if (global) return 0u;
    for (const std::uint32_t size : {kLocalEvents, kLocalEventsLarge, kLocalEventsHuge}) {
        const std::uint64_t bytes = std::uint64_t{size} * (3u * sizeof(CudaSearchInputEvent) + sizeof(std::uint32_t));
        if (capacity <= size) return size == kLocalEvents || bytes <= budget ? size : 0u;
    }
    return 0u;
}
bool UseLocalEvents(std::uint32_t capacity) { return LocalEvents(capacity) != 0u; }
#endif

// The generator's draw budget for a program's passes (DeviceMt19937::SetBudget): the draws its smooth steering and input
// deletion passes take (a few more for the rare rejected draw; more are served all the same, after a full seeding); 0 (every
// draw) with another kind of pass or past kMaxBudget. FOREVERVALIDATOR_TWIN_SEARCH_GPU_BUDGET=0 (measurement): 0.
std::uint32_t DrawBudget(const MutationProgram &program) {
    const std::vector<CudaSearchModifierConfiguration> &modifiers = program.modifiers;
    std::uint64_t more = 0u;   // events the passes before may have added
    static const bool off = [] {
        const char *v = std::getenv("FOREVERVALIDATOR_TWIN_SEARCH_GPU_BUDGET");
        return v != nullptr && std::strcmp(v, "0") == 0;
    }();
    std::uint64_t most = 0u;
    for (const CudaSearchModifierConfiguration &m : modifiers) {
        std::uint64_t draws = 0u;
        if (m.kind == CudaSearchModifierKind::SmoothSteering) {
            draws = 2u * static_cast<std::uint64_t>(m.minimumCount);
            more += m.minimumCount * (2u * static_cast<std::uint64_t>(std::max<std::int64_t>(m.timeParameterMs, 0)) /
                                              std::max(program.tickDurationMs, 1u) + 1u);
        } else if (m.kind == CudaSearchModifierKind::InputDeletion) {
            for (const CudaSearchChannel *c : {&m.steering, &m.accelerate, &m.brake}) {
                if (c->enabled != 0u) draws += 1u + c->maximumCount;
            }
        } else if (TW_GPU_GEN_FAST_PASSES != 0 &&
                   (m.kind == CudaSearchModifierKind::RandomSteering || m.kind == CudaSearchModifierKind::ExistingEvent)) {
            const bool steering = m.kind == CudaSearchModifierKind::RandomSteering;
            std::uint64_t events = more;
            for (const CudaSearchInputEvent &e : program.baselineInputs) {
                if (e.timeMs >= m.window.minimumTimeMs && e.timeMs <= m.window.maximumTimeMs && (!steering || e.action == 4u)) ++events;
            }
            // (existing events: the shuffle draws one number for two of them)
            draws = steering ? events : events / 2u + 2u + 2u * std::min<std::uint64_t>(events, std::max(m.minimumCount, m.maximumCount));
        } else if (TW_GPU_GEN_FAST_PASSES != 0 && m.kind == CudaSearchModifierKind::InputInsertion) {
            for (const CudaSearchChannel *c : {&m.steering, &m.accelerate, &m.brake}) {
                if (c->enabled == 0u) continue;
                draws += 1u + (c == &m.steering ? 3u : 2u) * static_cast<std::uint64_t>(c->maximumCount);
                more += 2u * static_cast<std::uint64_t>(c->maximumCount);
            }
        } else {
            return 0u;
        }
        most = std::max(most, draws);
    }
    most += 4u;
    return off || most > device_extract::DeviceMt19937::kMaxBudget ? 0u : static_cast<std::uint32_t>(most);
}

inline std::uint32_t Blocks(std::size_t n) { return static_cast<std::uint32_t>((n + kBlock - 1u) / kBlock); }

}  // namespace

#ifndef TW_SEARCH_DEVICE_ON_PROCESSOR

struct DeviceGeneration::Dev {
    // the session
    Buffer base, modifiers, segments, smoothWeights, actionBits, snap, stuntTicks;
    GenParams params{};
    std::uint32_t gen = 0u;   // generator threads per set
    bool pose = false;        // Pose: the jobs' results to the host too
    bool scripts = false;     // SetScripts
    bool allRun = false;      // SetAllRun
    bool stunts = false;      // SetStunts
    std::uint32_t stuntStartMs[6] = {};
    std::uint32_t objectives = 0u, moreWords = 0u, historyWords = 0u;   // SetObjectives
    struct Set {
        Buffer mt, events, temporary, passBaseline, eligible;
        Buffer controls, first, slots, counters, prefix;
        Buffer order, orderTmp, head, rank, jobs, sortTemp, scanTemp, sums;
        Buffer heardAt, heard, stuntChanges;
        Buffer prefixObjectives, slotObjectives;
        HostBuffer hSlots, hResults, hCounters, hObjectives;
        cudaEvent_t g0 = nullptr, g1 = nullptr, g2 = nullptr;   // the generation's kernels, the outcomes copied (trace)
        std::size_t slotsCap = 0u;
        std::uint32_t n = 0u;
        bool pose = false;
        ~Set() {
            if (g0 != nullptr) cudaEventDestroy(g0);
            if (g1 != nullptr) cudaEventDestroy(g1);
            if (g2 != nullptr) cudaEventDestroy(g2);
        }
    } sets[tw::gpu::SearchEngine::kMaxSets];
    int used = 2;   // SetSets
};

DeviceGeneration::DeviceGeneration() = default;
DeviceGeneration::~DeviceGeneration() = default;

bool DeviceGeneration::Init(const MutationProgram &program, std::int64_t branchTimeMs, const std::uint32_t *actionBits,
                            std::uint32_t ticks, const std::uint32_t *snap, std::uint32_t snapCount, const JudgeState &initial,
                            bool pose, std::string *error) {
    auto d = std::make_unique<Dev>();
    d->pose = pose;
    auto put = [&](Buffer &b, const void *src, std::size_t bytes) {
        if (!b.Fit(std::max<std::size_t>(bytes, 16u), error)) return false;
        return bytes == 0u || Check(cudaMemcpy(b.p, src, bytes, cudaMemcpyHostToDevice), "upload", error);
    };
    if (!put(d->base, program.baselineInputs.data(), sizeof(CudaSearchInputEvent) * program.baselineInputs.size()) ||
        !put(d->modifiers, program.modifiers.data(), sizeof(CudaSearchModifierConfiguration) * program.modifiers.size()) ||
        !put(d->segments, program.segments.data(), sizeof(CudaSearchMutationSegment) * program.segments.size()) ||
        !put(d->smoothWeights, program.smoothWeights.data(), sizeof(double) * program.smoothWeights.size()) ||
        !put(d->actionBits, actionBits, sizeof(std::uint32_t) * ticks) || !put(d->snap, snap, sizeof(std::uint32_t) * snapCount))
        return false;
    GenParams &P = d->params;
    P = GenParams{};
    P.base = d->base.As<CudaSearchInputEvent>();
    P.modifiers = d->modifiers.As<CudaSearchModifierConfiguration>();
    P.segments = d->segments.As<CudaSearchMutationSegment>();
    P.smoothWeights = program.smoothWeights.empty() ? nullptr : d->smoothWeights.As<double>();
    P.actionBits = d->actionBits.As<std::uint32_t>();
    P.snap = d->snap.As<std::uint32_t>();
    P.baseCount = static_cast<std::uint32_t>(program.baselineInputs.size());
    P.modifierCount = static_cast<std::uint32_t>(program.modifiers.size());
    P.segmentCount = static_cast<std::uint32_t>(program.segments.size());
    P.tickDurationMs = program.tickDurationMs;
    P.capacity = program.eventCapacity;
    P.tailCount = static_cast<std::uint32_t>(program.immutableTail.size());
    P.ticks = ticks;
    P.snapCount = std::min(snapCount, ticks);
    P.branchTimeMs = branchTimeMs;
    P.mutableFromTimeMs = program.mutableFromTimeMs;
    P.boundary = program.mutableBoundaryControls;
    P.initial = initial;
    P.canonical = program.baselineInputsCanonical ? 1u : 0u;
    P.basePrefix = static_cast<std::uint32_t>(std::count_if(program.baselineInputs.begin(), program.baselineInputs.end(),
                                                            [](const CudaSearchInputEvent &e) { return e.timeMs < 0; }));
    P.budget = DrawBudget(program);
    // generator threads per set (FOREVERVALIDATOR_TWIN_SEARCH_GPU_GEN_THREADS): each owns its scratch
    d->gen = 8192u;
    if (const char *v = std::getenv("FOREVERVALIDATOR_TWIN_SEARCH_GPU_GEN_THREADS"); v != nullptr && std::atoi(v) >= 32) {
        d->gen = static_cast<std::uint32_t>(std::atoi(v));
    }
    for (Dev::Set &s : d->sets) {
        if (!Check(cudaEventCreate(&s.g0), "cudaEventCreate", error) || !Check(cudaEventCreate(&s.g1), "cudaEventCreate", error) ||
            !Check(cudaEventCreate(&s.g2), "cudaEventCreate", error))
            return false;
    }
    {   // every kernel loaded now (lazy loading: a kernel's first launch makes the work queued after it, on any stream, wait
        // for the work queued before it, so a batch run ahead would wait for the first batch's kernels)
        cudaFuncAttributes a;
#if defined(__HIPCC__)
        // (AMD: the build gives every kernel a scratch size its waves may run with, tools/hip_scratch_sizes.py)
        for (const auto kernel : {&GenerateKernel<kLocalEvents>, &GenerateKernel<kLocalEventsLarge>,
                                  &GenerateKernel<kLocalEventsHuge>, &GenerateKernel<0u>}) {
            if (!Check(cudaFuncGetAttributes(&a, kernel), "load", error)) return false;
            if (a.localSizeBytes < 0 || (a.localSizeBytes != 0 && !tw::gpu::ScratchSizeSafe(static_cast<std::size_t>(a.localSizeBytes)))) {
                *error = "the attempts' kernel has an unsafe scratch size on this GPU (" + std::to_string(a.localSizeBytes) + " bytes a thread)";
                return false;
            }
        }
#endif
        if (!Check(cudaFuncGetAttributes(&a, GenerateKernel<kLocalEvents>), "load", error) ||
            !Check(cudaFuncGetAttributes(&a, GenerateKernel<kLocalEventsLarge>), "load", error) ||
            !Check(cudaFuncGetAttributes(&a, GenerateKernel<kLocalEventsHuge>), "load", error) ||
            !Check(cudaFuncGetAttributes(&a, GenerateKernel<0u>), "load", error) || !Check(cudaFuncGetAttributes(&a, IotaKernel), "load", error) ||
            !Check(cudaFuncGetAttributes(&a, MergePassKernel), "load", error) || !Check(cudaFuncGetAttributes(&a, HeadsKernel), "load", error) ||
            !Check(cudaFuncGetAttributes(&a, ScanWarpsKernel), "load", error) || !Check(cudaFuncGetAttributes(&a, ScanSumsKernel), "load", error) ||
            !Check(cudaFuncGetAttributes(&a, ScanAddKernel), "load", error) || !Check(cudaFuncGetAttributes(&a, JobsKernel), "load", error) ||
            !Check(cudaFuncGetAttributes(&a, ResultsKernel), "load", error))
            return false;
    }
    {   // the device generator draws FV's numbers
        constexpr std::uint32_t threads = 4096u;
        Buffer a, b, bad;
        unsigned count = 0u;
        if (!a.Fit(sizeof(std::uint32_t) * device_extract::DeviceMt19937::kWords * threads, error) ||
            !b.Fit(sizeof(std::uint32_t) * 624u * threads, error) ||
            !bad.Fit(sizeof(unsigned), error) || !Check(cudaMemset(bad.p, 0, sizeof(unsigned)), "memset", error))
            return false;
        GeneratorCheckKernel<<<Blocks(threads), kBlock>>>(a.As<std::uint32_t>(), b.As<std::uint32_t>(), threads, bad.As<unsigned>());
        if (!Check(cudaGetLastError(), "generator check", error)) return false;
        if (!Ended("generator check", error)) {
            for (Buffer *buffer : {&a, &b, &bad}) buffer->Abandon();
            return false;
        }
        if (!Check(cudaMemcpy(&count, bad.p, sizeof count, cudaMemcpyDeviceToHost), "generator check", error))
            return false;
        if (count != 0u) {
            if (error != nullptr) *error = "twin search device: the device MT19937 differs from FV's (" + std::to_string(count) + " of 4096)";
            return false;
        }
    }
    {   // the device normalization is FV's
        static const std::uint32_t fv = [] {
            const char *v = std::getenv("FOREVERVALIDATOR_TWIN_SEARCH_GPU_NORMALIZE");
            return v != nullptr && std::strcmp(v, "fv") == 0 ? 1u : 0u;
        }();
        const std::uint32_t off = 0u;
        if (!Check(cudaMemcpyToSymbol(device_extract::gNormalizeFv, &off, sizeof off), "normalization", error)) return false;
        constexpr std::uint32_t threads = 2048u;
        Buffer arrays, bad;
        unsigned count = 0u;
        if (!arrays.Fit(sizeof(CudaSearchInputEvent) * 5u * kCheckEvents * threads, error) || !bad.Fit(sizeof(unsigned), error) ||
            !Check(cudaMemset(bad.p, 0, sizeof(unsigned)), "memset", error))
            return false;
        NormalizeCheckKernel<<<Blocks(threads), kBlock>>>(arrays.As<CudaSearchInputEvent>(), threads, bad.As<unsigned>());
        if (!Check(cudaGetLastError(), "normalization check", error)) return false;
        if (!Ended("normalization check", error)) {
            for (Buffer *buffer : {&arrays, &bad}) buffer->Abandon();
            return false;
        }
        if (!Check(cudaMemcpy(&count, bad.p, sizeof count, cudaMemcpyDeviceToHost), "normalization check", error))
            return false;
        if (count != 0u) {
            if (error != nullptr)
                *error = "twin search device: the device normalization differs from FV's (" + std::to_string(count) + " of 2048)";
            return false;
        }
        if (!Check(cudaMemcpyToSymbol(device_extract::gNormalizeFv, &fv, sizeof fv), "normalization", error)) return false;
    }
    {   // the device's smooth steering and input deletion passes are FV's
        static const std::uint32_t fv = [] {
            const char *v = std::getenv("FOREVERVALIDATOR_TWIN_SEARCH_GPU_MODIFIERS");
            return v != nullptr && std::strcmp(v, "fv") == 0 ? 1u : 0u;
        }();
        const std::uint32_t off = 0u;
        if (!Check(cudaMemcpyToSymbol(device_extract::gModifiersFv, &off, sizeof off), "modifiers", error)) return false;
        constexpr std::uint32_t threads = 2048u;
        Buffer arrays, lists, words, weights, bad;
        std::vector<double> w(kCheckWeights);
        for (std::uint32_t i = 0u; i < kCheckWeights; ++i) w[i] = static_cast<double>((i * 2654435761u) % 1000u) / 999.0;
        unsigned count = 0u;
        if (!arrays.Fit(sizeof(CudaSearchInputEvent) * 7u * kCheckEvents * threads, error) ||
            !lists.Fit(sizeof(std::uint32_t) * 2u * kCheckEvents * threads, error) ||
            !words.Fit(sizeof(std::uint32_t) * 2u * 624u * threads, error) || !weights.Fit(sizeof(double) * kCheckWeights, error) ||
            !bad.Fit(sizeof(unsigned), error) || !Check(cudaMemset(bad.p, 0, sizeof(unsigned)), "memset", error) ||
            !Check(cudaMemcpy(weights.p, w.data(), sizeof(double) * kCheckWeights, cudaMemcpyHostToDevice), "upload", error))
            return false;
        ModifierCheckKernel<<<Blocks(threads), kBlock>>>(arrays.As<CudaSearchInputEvent>(), lists.As<std::uint32_t>(),
                                                         words.As<std::uint32_t>(), weights.As<const double>(), threads, bad.As<unsigned>());
        if (!Check(cudaGetLastError(), "modifier check", error)) return false;
        if (!Ended("modifier check", error)) {
            for (Buffer *buffer : {&arrays, &lists, &words, &weights, &bad}) buffer->Abandon();
            return false;
        }
        if (!Check(cudaMemcpy(&count, bad.p, sizeof count, cudaMemcpyDeviceToHost), "modifier check", error))
            return false;
        if (count != 0u) {
            if (error != nullptr)
                *error = "twin search device: the device modifier passes differ from FV's (" + std::to_string(count) + " of 2048)";
            return false;
        }
        if (!Check(cudaMemcpyToSymbol(device_extract::gModifiersFv, &fv, sizeof fv), "modifiers", error)) return false;
    }
    dev_ = std::move(d);
    return true;
}

void DeviceGeneration::SetSets(int sets) { dev_->used = std::max(2, std::min(sets, tw::gpu::SearchEngine::kMaxSets)); }

void DeviceGeneration::SetScripts() { dev_->scripts = true; }
bool DeviceGeneration::SetStunts(const tw::stunts::TickInputs *ticks, const std::uint32_t *startMs, std::uint32_t prestartMs,
                                 std::string *error) {
    Dev &d = *dev_;
    const std::size_t bytes = sizeof(tw::stunts::TickInputs) * d.params.ticks;
    if (!d.stuntTicks.Fit(std::max<std::size_t>(bytes, 16u), error) ||
        (bytes != 0u && !Check(cudaMemcpy(d.stuntTicks.p, ticks, bytes, cudaMemcpyHostToDevice), "upload", error)))
        return false;
    std::copy_n(startMs, 6, d.stuntStartMs);
    d.params.stuntPrestartMs = prestartMs;
    d.stunts = d.allRun = true;
    return true;
}
void DeviceGeneration::SetAllRun() { dev_->allRun = true; }
void DeviceGeneration::SetObjectives(std::uint32_t count, std::uint32_t moreWords, std::uint32_t historyWords) {
    dev_->objectives = std::min<std::uint32_t>(count, tw::gpu::kScriptedDoubles / 2u);
    dev_->moreWords = moreWords;
    dev_->historyWords = historyWords;
}

bool DeviceGeneration::Rebase(const MutationProgram &program, std::int64_t branchTimeMs, const std::uint32_t *actionBits,
                              std::uint32_t ticks, const std::uint32_t *snap, std::uint32_t snapCount, const JudgeState &initial,
                              std::string *error) {
    Dev &d = *dev_;
    auto put = [&](Buffer &b, const void *src, std::size_t bytes) {
        if (!b.Fit(std::max<std::size_t>(bytes, 16u), error)) return false;
        return bytes == 0u || Check(cudaMemcpy(b.p, src, bytes, cudaMemcpyHostToDevice), "upload", error);
    };
    if (!put(d.base, program.baselineInputs.data(), sizeof(CudaSearchInputEvent) * program.baselineInputs.size()) ||
        !put(d.modifiers, program.modifiers.data(), sizeof(CudaSearchModifierConfiguration) * program.modifiers.size()) ||
        !put(d.segments, program.segments.data(), sizeof(CudaSearchMutationSegment) * program.segments.size()) ||
        !put(d.smoothWeights, program.smoothWeights.data(), sizeof(double) * program.smoothWeights.size()) ||
        !put(d.actionBits, actionBits, sizeof(std::uint32_t) * ticks) || !put(d.snap, snap, sizeof(std::uint32_t) * snapCount))
        return false;
    GenParams &P = d.params;
    P.base = d.base.As<CudaSearchInputEvent>();
    P.modifiers = d.modifiers.As<CudaSearchModifierConfiguration>();
    P.segments = d.segments.As<CudaSearchMutationSegment>();
    P.smoothWeights = program.smoothWeights.empty() ? nullptr : d.smoothWeights.As<double>();
    P.actionBits = d.actionBits.As<std::uint32_t>();
    P.snap = d.snap.As<std::uint32_t>();
    P.baseCount = static_cast<std::uint32_t>(program.baselineInputs.size());
    P.modifierCount = static_cast<std::uint32_t>(program.modifiers.size());
    P.segmentCount = static_cast<std::uint32_t>(program.segments.size());
    P.tickDurationMs = program.tickDurationMs;
    P.capacity = program.eventCapacity;
    P.tailCount = static_cast<std::uint32_t>(program.immutableTail.size());
    P.ticks = ticks;
    P.snapCount = std::min(snapCount, ticks);
    P.branchTimeMs = branchTimeMs;
    P.mutableFromTimeMs = program.mutableFromTimeMs;
    P.boundary = program.mutableBoundaryControls;
    P.initial = initial;
    P.canonical = program.baselineInputsCanonical ? 1u : 0u;
    P.basePrefix = static_cast<std::uint32_t>(std::count_if(program.baselineInputs.begin(), program.baselineInputs.end(),
                                                            [](const CudaSearchInputEvent &e) { return e.timeMs < 0; }));
    P.budget = DrawBudget(program);
    for (int k = 0; k < d.used; ++k) d.sets[k].slotsCap = 0u;   // capacity and ticks may differ: Reserve fits again
    return true;
}

bool DeviceGeneration::Reserve(std::size_t slots, std::string *error) {
    Dev &d = *dev_;
    slots = std::max<std::size_t>(slots, 1u);
    const std::size_t cap = std::max<std::uint32_t>(d.params.capacity, 1u);
    const std::size_t gen = std::min<std::size_t>(d.gen, slots);
    const std::size_t ticks = std::max<std::uint32_t>(d.params.ticks, 1u);
    if (d.scripts && slots * cap >= (std::size_t{1u} << 28u)) return *error = "twin search device: too many inputs for the scripts", false;
    for (int k = 0; k < d.used; ++k) {
        Dev::Set &s = d.sets[k];
        if (s.slotsCap >= slots) continue;
        if (d.scripts && (!s.heardAt.Fit(sizeof(std::uint32_t) * ticks * slots, error) ||
                          !s.heard.Fit(sizeof(tw::gpu::ScriptInput) * cap * slots, error)))
            return false;
        if (d.stunts && !s.stuntChanges.Fit(sizeof(tw::gpu::StuntChange) * (cap + 1u) * slots, error)) return false;
        if (d.objectives != 0u && (!s.prefixObjectives.Fit(sizeof(double) * (tw::gpu::kScriptedDoubles + d.moreWords) * ticks, error) ||
                                   !s.slotObjectives.Fit(sizeof(double) * (2u * d.objectives + d.moreWords) * slots, error) ||
                                   !s.hObjectives.Fit(sizeof(double) * (2u * d.objectives + d.moreWords) * slots, error)))
            return false;
        std::size_t sortBytes = 0u, scanBytes = 0u;
        SlotOrder order{nullptr, nullptr, 0u, 1u};
        if (!Check(cub::DeviceMergeSort::SortKeys(nullptr, sortBytes, static_cast<std::uint32_t *>(nullptr),
                                                  static_cast<std::int64_t>(slots), order, nullptr),
                   "sort size", error) ||
            !Check(cub::DeviceScan::InclusiveSum(nullptr, scanBytes, static_cast<const std::uint32_t *>(nullptr),
                                                 static_cast<std::uint32_t *>(nullptr), static_cast<std::int64_t>(slots), nullptr),
                   "scan size", error))
            return false;
        const std::size_t scratch = UseLocalEvents(d.params.capacity) ? 1u : cap * gen;   // the event arrays in local memory: none here
        if (!s.mt.Fit(sizeof(std::uint32_t) * device_extract::DeviceMt19937::kWords * gen, error) || !s.events.Fit(sizeof(CudaSearchInputEvent) * scratch, error) ||
            !s.temporary.Fit(sizeof(CudaSearchInputEvent) * scratch, error) ||
            !s.passBaseline.Fit(sizeof(CudaSearchInputEvent) * scratch, error) ||
            !s.eligible.Fit(sizeof(std::uint32_t) * scratch, error) || !s.controls.Fit(sizeof(std::uint32_t) * ticks * slots, error) ||
            !s.first.Fit(sizeof(std::uint32_t) * slots, error) || !s.slots.Fit(sizeof(DeviceSlot) * slots, error) ||
            !s.counters.Fit(sizeof(std::uint32_t) * 4u, error) || !s.prefix.Fit(sizeof(JudgeState) * ticks, error) ||
            !s.order.Fit(sizeof(std::uint32_t) * slots, error) || !s.orderTmp.Fit(sizeof(std::uint32_t) * slots, error) ||
            !s.head.Fit(sizeof(std::uint32_t) * slots, error) ||
            !s.rank.Fit(sizeof(std::uint32_t) * slots, error) || !s.jobs.Fit(sizeof(SearchJob) * slots, error) ||
            !s.sortTemp.Fit(std::max<std::size_t>(sortBytes, 16u), error) || !s.scanTemp.Fit(std::max<std::size_t>(scanBytes, 16u), error) ||
            !s.sums.Fit(sizeof(std::uint32_t) * ((slots + 31u) / 32u), error) ||
            !s.hSlots.Fit(sizeof(DeviceSlot) * slots, error) || !s.hCounters.Fit(sizeof(std::uint32_t) * 4u, error) ||
            (d.pose && !s.hResults.Fit(sizeof(SearchResult) * slots, error)))
            return false;
        s.slotsCap = slots;
    }
    return true;
}

bool DeviceGeneration::Generate(int set, void *stream, std::uint64_t firstId, std::uint32_t n, bool baseline,
                                std::uint32_t changedSegmentCount, const JudgeState *prefix, std::uint32_t prefixCount,
                                std::uint32_t prefixStop, std::uint8_t stopStatus, const double *prefixObjectives, std::string *error) {
    Dev &d = *dev_;
    if (!Reserve(n, error)) return false;
    Dev::Set &s = d.sets[set];
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    s.n = n;
    GenParams P = d.params;
    P.changedSegmentCount = changedSegmentCount;
    P.prefix = s.prefix.As<JudgeState>();
    P.prefixStop = prefixStop;
    P.stopStatus = stopStatus;
    P.n = n;
    P.gen = static_cast<std::uint32_t>(std::min<std::size_t>(d.gen, std::max<std::uint32_t>(n, 1u)));
    P.firstId = firstId;
    P.baseline = baseline ? 1u : 0u;
    P.mt = s.mt.As<std::uint32_t>();
    P.events = s.events.As<CudaSearchInputEvent>();
    P.temporary = s.temporary.As<CudaSearchInputEvent>();
    P.passBaseline = s.passBaseline.As<CudaSearchInputEvent>();
    P.eligible = s.eligible.As<std::uint32_t>();
    P.controls = s.controls.As<std::uint32_t>();
    P.first = s.first.As<std::uint32_t>();
    P.slots = s.slots.As<DeviceSlot>();
    P.counters = s.counters.As<std::uint32_t>();
    P.heardAt = d.scripts ? s.heardAt.As<std::uint32_t>() : nullptr;
    P.heard = d.scripts ? s.heard.As<tw::gpu::ScriptInput>() : nullptr;
    P.stuntChanges = d.stunts ? s.stuntChanges.As<tw::gpu::StuntChange>() : nullptr;
    P.objectives = d.objectives;
    P.moreWords = d.moreWords;
    P.prefixCount = prefixCount;
    if (d.moreWords != 0u && prefixCount > d.params.ticks) return *error = "twin search device: the prefix is longer than the search", false;
    P.prefixObjectives = s.prefixObjectives.As<const double>();
    P.slotObjectives = s.slotObjectives.As<double>();
    if (d.objectives != 0u && prefixCount > 0u &&
        !Check(cudaMemcpyAsync(s.prefixObjectives.p, prefixObjectives, sizeof(double) * (tw::gpu::kScriptedDoubles + d.moreWords) * std::min(prefixCount, d.params.ticks),
                               cudaMemcpyHostToDevice, st),
               "prefix objectives H2D", error))
        return false;
    if (prefixCount > 0u && !Check(cudaMemcpyAsync(s.prefix.p, prefix, sizeof(JudgeState) * std::min(prefixCount, d.params.ticks),
                                                   cudaMemcpyHostToDevice, st),
                                   "prefix H2D", error))
        return false;
    if (!Check(cudaMemsetAsync(s.counters.p, 0, sizeof(std::uint32_t) * 4u, st), "counters", error)) return false;
    if (n == 0u) return true;
    cudaEventRecord(s.g0, st);
    static const std::uint32_t genBlock = [] {   // FOREVERVALIDATOR_TWIN_SEARCH_GPU_GEN_BLOCK (measurement; at most kGenBlock)
        const char *v = std::getenv("FOREVERVALIDATOR_TWIN_SEARCH_GPU_GEN_BLOCK");
        const int b = v != nullptr ? std::atoi(v) : 0;
        return b >= 32 && b <= static_cast<int>(kGenBlock) ? static_cast<std::uint32_t>(b) : kGenBlock;
    }();
    const std::uint32_t genBlocks = (P.gen + genBlock - 1u) / genBlock;
    switch (LocalEvents(P.capacity)) {
    case kLocalEvents: GenerateKernel<kLocalEvents><<<genBlocks, genBlock, 0, st>>>(P); break;
    case kLocalEventsLarge: GenerateKernel<kLocalEventsLarge><<<genBlocks, genBlock, 0, st>>>(P); break;
    case kLocalEventsHuge: GenerateKernel<kLocalEventsHuge><<<genBlocks, genBlock, 0, st>>>(P); break;
    default: GenerateKernel<0u><<<genBlocks, genBlock, 0, st>>>(P); break;
    }
    IotaKernel<<<Blocks(n), kBlock, 0, st>>>(s.order.As<std::uint32_t>(), n);
    std::size_t sortBytes = s.sortTemp.bytes, scanBytes = s.scanTemp.bytes;
    // FOREVERVALIDATOR_TWIN_SEARCH_GPU_SORT=cub (measurement): cub's merge sort and scan (their kernels' shared memory
    // configurations differ from the lane runner's: beside its blocks each waits for an SM of its own)
    static const bool own = [] {
        const char *v = std::getenv("FOREVERVALIDATOR_TWIN_SEARCH_GPU_SORT");
        return v == nullptr || std::strcmp(v, "cub") != 0;
    }();
    static const std::uint32_t rows = [] {   // FOREVERVALIDATOR_TWIN_SEARCH_GPU_ORDER=first (measurement)
        const char *v = std::getenv("FOREVERVALIDATOR_TWIN_SEARCH_GPU_ORDER");
        return v != nullptr && std::strcmp(v, "first") == 0 ? 0u : 1u;
    }();
    const SlotOrder order{P.first, P.controls, P.ticks, rows};
    if (!Check(cudaGetLastError(), "generate launch", error)) return false;
    std::uint32_t *sorted = s.order.As<std::uint32_t>();
    if (own) {
        std::uint32_t *other = s.orderTmp.As<std::uint32_t>();
        for (std::uint32_t w = 1u; w < n; w <<= 1) {
            MergePassKernel<<<Blocks(n), kBlock, 0, st>>>(sorted, other, n, w, order);
            std::swap(sorted, other);
        }
    } else if (!Check(cub::DeviceMergeSort::SortKeys(s.sortTemp.p, sortBytes, sorted, static_cast<std::int64_t>(n), order, st), "sort",
                      error)) {
        return false;
    }
    HeadsKernel<<<Blocks(n), kBlock, 0, st>>>(sorted, P.first, P.controls, P.ticks, P.counters, n,
                                               s.head.As<std::uint32_t>(), !d.scripts && !d.allRun);
    if (own) {
        ScanWarpsKernel<<<Blocks(n), kBlock, 0, st>>>(s.head.As<const std::uint32_t>(), s.rank.As<std::uint32_t>(),
                                                      s.sums.As<std::uint32_t>(), n);
        ScanSumsKernel<<<1, 32, 0, st>>>(s.sums.As<std::uint32_t>(), (n + 31u) / 32u);
        ScanAddKernel<<<Blocks(n), kBlock, 0, st>>>(s.rank.As<std::uint32_t>(), s.sums.As<const std::uint32_t>(), n);
    } else if (!Check(cub::DeviceScan::InclusiveSum(s.scanTemp.p, scanBytes, s.head.As<const std::uint32_t>(), s.rank.As<std::uint32_t>(),
                                                    static_cast<std::int64_t>(n), st),
                      "scan", error)) {
        return false;
    }
    JobsKernel<<<Blocks(n), kBlock, 0, st>>>(P, sorted, s.head.As<std::uint32_t>(), s.rank.As<std::uint32_t>(),
                                             s.jobs.As<SearchJob>());
    cudaEventRecord(s.g1, st);
    return Check(cudaGetLastError(), "jobs launch", error);
}

const SearchJob *DeviceGeneration::Jobs(int set) const { return dev_->sets[set].jobs.As<SearchJob>(); }
const std::uint32_t *DeviceGeneration::Controls(int set) const { return dev_->sets[set].controls.As<std::uint32_t>(); }
tw::gpu::StuntRun DeviceGeneration::Stunts(int set) const {
    tw::gpu::StuntRun run;
    const Dev &d = *dev_;
    if (!d.stunts) return run;
    run.ticks = d.stuntTicks.As<const tw::stunts::TickInputs>();
    run.changes = d.sets[set].stuntChanges.As<const tw::gpu::StuntChange>();
    run.tickCount = d.params.ticks;
    run.stride = d.params.capacity + 1u;
    std::copy_n(d.stuntStartMs, 6, run.startMs);
    return run;
}
tw::gpu::ScriptRun DeviceGeneration::Heard(int set) const {
    tw::gpu::ScriptRun run;
    if (dev_->scripts) run.inputsAt = dev_->sets[set].heardAt.As<std::uint32_t>(), run.inputs = dev_->sets[set].heard.As<tw::gpu::ScriptInput>();
    return run;
}
const std::uint32_t *DeviceGeneration::JobCount(int set) const { return dev_->sets[set].counters.As<std::uint32_t>() + 1; }

bool DeviceGeneration::Finish(int set, void *stream, const SearchResult *results, const unsigned long long *open, bool pose,
                              const double *scripted, const std::uint64_t *histories, std::string *error) {
    Dev::Set &s = dev_->sets[set];
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    s.pose = pose;
    if (s.n == 0u) return true;
    ResultsKernel<<<Blocks(s.n), kBlock, 0, st>>>(s.slots.As<DeviceSlot>(), s.n, results, open, pose, scripted,
                                                 s.slotObjectives.As<double>(), dev_->objectives, histories, dev_->historyWords, dev_->moreWords);
    if (dev_->objectives != 0u &&
        !Check(cudaMemcpyAsync(s.hObjectives.p, s.slotObjectives.p, sizeof(double) * (2u * dev_->objectives + dev_->moreWords) * s.n, cudaMemcpyDeviceToHost, st),
               "objectives D2H", error))
        return false;
    if (!Check(cudaGetLastError(), "results launch", error) ||
        !Check(cudaMemcpyAsync(s.hSlots.p, s.slots.p, sizeof(DeviceSlot) * s.n, cudaMemcpyDeviceToHost, st), "slots D2H", error) ||
        !Check(cudaMemcpyAsync(s.hCounters.p, s.counters.p, sizeof(std::uint32_t) * 4u, cudaMemcpyDeviceToHost, st), "counters D2H", error))
        return false;
    if (pose) {
        if (s.hResults.bytes < sizeof(SearchResult) * s.n) return *error = "twin search device: results not reserved", false;
        if (!Check(cudaMemcpyAsync(s.hResults.p, results, sizeof(SearchResult) * s.n, cudaMemcpyDeviceToHost, st), "results D2H", error))
            return false;
    }
    cudaEventRecord(s.g2, st);
    return true;
}

const DeviceSlot *DeviceGeneration::Slots(int set) const { return dev_->sets[set].hSlots.As<DeviceSlot>(); }
const double *DeviceGeneration::Objectives(int set) const { return dev_->sets[set].hObjectives.As<double>(); }
const SearchResult *DeviceGeneration::Results(int set) const { return dev_->sets[set].hResults.As<SearchResult>(); }
std::uint32_t DeviceGeneration::PhysicsSlots(int set) const { return dev_->sets[set].hCounters.As<std::uint32_t>()[0]; }
float DeviceGeneration::GenerationMs(int set) const {
    const Dev::Set &s = dev_->sets[set];
    float ms = 0.0f;
    if (s.n == 0u || cudaEventElapsedTime(&ms, s.g0, s.g1) != cudaSuccess) return 0.0f;
    return ms;
}
float DeviceGeneration::OutcomesMs(int set) const {
    const Dev::Set &s = dev_->sets[set];
    float ms = 0.0f;
    if (s.n == 0u || cudaEventElapsedTime(&ms, s.g1, s.g2) != cudaSuccess) return 0.0f;
    return ms;
}
std::size_t DeviceGeneration::SetBytes() const {
    const Dev::Set &s = dev_->sets[0];
    return s.mt.bytes + s.events.bytes + s.temporary.bytes + s.passBaseline.bytes + s.eligible.bytes + s.controls.bytes + s.first.bytes +
           s.slots.bytes + s.counters.bytes + s.prefix.bytes + s.order.bytes + s.orderTmp.bytes + s.head.bytes + s.rank.bytes + s.jobs.bytes +
           s.sortTemp.bytes + s.scanTemp.bytes + s.sums.bytes + s.heardAt.bytes + s.heard.bytes + s.stuntChanges.bytes;
}
std::uint32_t DeviceGeneration::GeneratorThreads() const { return dev_->gen; }
std::uint32_t DeviceGeneration::JobsRun(int set) const { return dev_->sets[set].hCounters.As<std::uint32_t>()[1]; }

#endif

}  // namespace forevervalidator::simulation::twin_search
