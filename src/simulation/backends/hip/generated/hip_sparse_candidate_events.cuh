// Generated from src/simulation/backends/cuda/cuda_sparse_candidate_events.cuh by tools/hipify_backend.py. Do not edit.
#include "hip/hip_runtime.h"
#ifndef FOREVERVALIDATOR_HIP_SPARSE_CANDIDATE_EVENTS_CUH
#define FOREVERVALIDATOR_HIP_SPARSE_CANDIDATE_EVENTS_CUH

#include <cmath>
#include <cstdint>

#include "simulation/backends/hip/generated/hip_search_executor.h"

#if defined(__HIPCC__)
#define FOREVERVALIDATOR_SPARSE_HD __host__ __device__
#else
#define FOREVERVALIDATOR_SPARSE_HD
#endif

namespace forevervalidator::simulation::hip::sparse_candidate_events {

using Event = HipSearchInputEvent;

constexpr std::uint32_t SparseReferenceBit = UINT32_C(0x80000000);
constexpr std::uint32_t ReferenceIndexMask = UINT32_C(0x7fffffff);

// The snapshot and the scratch edits serve a candidate only while it is made:
// they are there for so many candidates, that many made side by side at most
// (Storage::madeAtOnce: fewer where the memory is little).
#if !defined(FOREVERVALIDATOR_SEARCH_MADE_AT_ONCE)
#define FOREVERVALIDATOR_SEARCH_MADE_AT_ONCE 16384u
#endif
constexpr std::uint32_t MadeAtOnce = FOREVERVALIDATOR_SEARCH_MADE_AT_ONCE;   // (a power of two)
static_assert((MadeAtOnce & (MadeAtOnce - 1u)) == 0u);

struct Storage {
    std::uint32_t *references = nullptr;
    std::uint32_t *snapshotReferences = nullptr;
    Event *edits = nullptr;
    Event *scratchEdits = nullptr;
    std::uint32_t candidateStride = 0u;
    std::uint32_t eventCapacity = 0u;
    // Of the edits alone: most passes change a few events of a thousand (0: as many as events).
    std::uint32_t editCapacity = 0u;
    std::uint32_t madeAtOnce = MadeAtOnce;   // a power of two
    bool narrow = false;                     // references of 16 bits (NarrowFits)
    // A candidate's words lie side by side (or neighbouring candidates' of the
    // same ordinal: lanes that walk their lists each at their own pace then
    // fetch a line of memory for every word).
    bool together = true;

    FOREVERVALIDATOR_SPARSE_HD std::uint32_t Edits() const {
        return editCapacity != 0u ? editCapacity : eventCapacity;
    }
};

FOREVERVALIDATOR_SPARSE_HD inline std::uint64_t Offset(
        const Storage &storage,
        std::uint32_t candidate,
        std::uint32_t ordinal,
        std::uint32_t capacity) {
    return storage.together
            ? static_cast<std::uint64_t>(candidate) * capacity + ordinal
            : static_cast<std::uint64_t>(ordinal) * storage.candidateStride +
                      candidate;
}

FOREVERVALIDATOR_SPARSE_HD inline std::uint32_t ScratchStride(
        std::uint32_t candidateStride, std::uint32_t madeAtOnce) {
    return candidateStride < madeAtOnce ? candidateStride : madeAtOnce;
}

FOREVERVALIDATOR_SPARSE_HD inline std::uint64_t ScratchOffset(
        const Storage &storage,
        std::uint32_t candidate,
        std::uint32_t ordinal,
        std::uint32_t capacity) {
    const std::uint32_t made = candidate & (storage.madeAtOnce - 1u);
    return storage.together
            ? static_cast<std::uint64_t>(made) * capacity + ordinal
            : static_cast<std::uint64_t>(ordinal) *
                              ScratchStride(storage.candidateStride,
                                            storage.madeAtOnce) +
                      made;
}

// A reference takes 16 bits where every event and edit has a number below
// 2^15: a whole race's lists are the most of what its attempts need.
constexpr bool NarrowFits(std::uint64_t events, std::uint64_t edits) {
    return events <= 0x8000u && edits <= 0x8000u;
}
constexpr std::uint64_t ReferenceWords(std::uint64_t references, bool narrow) {
    return narrow ? (references + 1u) / 2u : references;
}
FOREVERVALIDATOR_SPARSE_HD inline std::uint32_t ReadReference(
        const std::uint32_t *references, std::uint64_t at, bool narrow) {
    if (!narrow) return references[at];
    const std::uint32_t half = reinterpret_cast<const std::uint16_t *>(references)[at];
    return (half & 0x8000u) << 16u | (half & 0x7fffu);
}
FOREVERVALIDATOR_SPARSE_HD inline void WriteReference(
        std::uint32_t *references, std::uint64_t at, bool narrow, std::uint32_t reference) {
    if (narrow) reinterpret_cast<std::uint16_t *>(references)[at] = static_cast<std::uint16_t>(reference >> 16u | reference);
    else references[at] = reference;
}

FOREVERVALIDATOR_SPARSE_HD inline bool IsSparseReference(
        std::uint32_t reference) {
    return (reference & SparseReferenceBit) != 0u;
}

FOREVERVALIDATOR_SPARSE_HD inline std::uint32_t ReferenceIndex(
        std::uint32_t reference) {
    return reference & ReferenceIndexMask;
}

FOREVERVALIDATOR_SPARSE_HD inline std::uint32_t SparseReference(
        std::uint32_t editIndex) {
    return SparseReferenceBit | editIndex;
}

FOREVERVALIDATOR_SPARSE_HD inline std::uint32_t LoadReference(
        const Storage &storage,
        std::uint32_t candidate,
        std::uint32_t ordinal) {
    return ReadReference(storage.references, Offset(storage, candidate, ordinal, storage.eventCapacity), storage.narrow);
}

FOREVERVALIDATOR_SPARSE_HD inline void StoreReference(
        const Storage &storage,
        std::uint32_t candidate,
        std::uint32_t ordinal,
        std::uint32_t reference) {
    WriteReference(storage.references, Offset(storage, candidate, ordinal, storage.eventCapacity), storage.narrow, reference);
}

FOREVERVALIDATOR_SPARSE_HD inline std::uint32_t LoadSnapshotReference(
        const Storage &storage, std::uint32_t candidate, std::uint32_t ordinal) {
    return ReadReference(storage.snapshotReferences, ScratchOffset(storage, candidate, ordinal, storage.eventCapacity), storage.narrow);
}

FOREVERVALIDATOR_SPARSE_HD inline void StoreSnapshotReference(
        const Storage &storage, std::uint32_t candidate, std::uint32_t ordinal, std::uint32_t reference) {
    WriteReference(storage.snapshotReferences, ScratchOffset(storage, candidate, ordinal, storage.eventCapacity), storage.narrow, reference);
}

FOREVERVALIDATOR_SPARSE_HD inline Event LoadEdit(
        const Storage &storage,
        std::uint32_t candidate,
        std::uint32_t editIndex) {
    return storage.edits[Offset(storage, candidate, editIndex, storage.Edits())];
}

FOREVERVALIDATOR_SPARSE_HD inline void StoreEdit(
        const Storage &storage,
        std::uint32_t candidate,
        std::uint32_t editIndex,
        const Event &event) {
    storage.edits[Offset(storage, candidate, editIndex, storage.Edits())] = event;
}

FOREVERVALIDATOR_SPARSE_HD inline Event LoadScratchEdit(
        const Storage &storage,
        std::uint32_t candidate,
        std::uint32_t editIndex) {
    return storage.scratchEdits[ScratchOffset(storage, candidate, editIndex, storage.Edits())];
}

FOREVERVALIDATOR_SPARSE_HD inline void StoreScratchEdit(
        const Storage &storage,
        std::uint32_t candidate,
        std::uint32_t editIndex,
        const Event &event) {
    storage.scratchEdits[ScratchOffset(storage, candidate, editIndex, storage.Edits())] = event;
}

FOREVERVALIDATOR_SPARSE_HD inline Event EventForReference(
        const Event *baseline,
        const Storage &storage,
        std::uint32_t candidate,
        std::uint32_t reference) {
    return IsSparseReference(reference)
            ? LoadEdit(storage, candidate, ReferenceIndex(reference))
            : baseline[reference];
}

FOREVERVALIDATOR_SPARSE_HD inline Event SnapshotEventForReference(
        const Event *baseline,
        const Storage &storage,
        std::uint32_t candidate,
        std::uint32_t reference) {
    return IsSparseReference(reference)
            ? LoadScratchEdit(
                      storage, candidate, ReferenceIndex(reference))
            : baseline[reference];
}

class Candidate {
public:
    FOREVERVALIDATOR_SPARSE_HD Candidate(
            const Event *baseline,
            std::uint32_t baselineCount,
            Storage storage,
            std::uint32_t candidate,
            std::uint32_t count = 0u,
            std::uint32_t editCount = 0u)
        : baseline_(baseline),
          baselineCount_(baselineCount),
          storage_(storage),
          candidate_(candidate),
          count_(count),
          editCount_(editCount) {}

    FOREVERVALIDATOR_SPARSE_HD void Initialize() {
        count_ = baselineCount_;
        editCount_ = 0u;
        for (std::uint32_t index = 0u; index < count_; ++index) {
            StoreReference(storage_, candidate_, index, index);
        }
    }

    FOREVERVALIDATOR_SPARSE_HD void BeginInitialize() {
        count_ = baselineCount_;
        editCount_ = 0u;
    }

    FOREVERVALIDATOR_SPARSE_HD void InitializeBaselineAt(
            std::uint32_t ordinal) {
        StoreReference(storage_, candidate_, ordinal, ordinal);
    }

    FOREVERVALIDATOR_SPARSE_HD bool InitializeEditAt(
            std::uint32_t ordinal,
            const Event &event) {
        // (the list is not whole yet: nothing to be made room in)
        if (editCount_ >= storage_.Edits()) {
            return false;
        }
        StoreEdit(storage_, candidate_, editCount_, event);
        StoreReference(
                storage_, candidate_, ordinal,
                SparseReference(editCount_++));
        return true;
    }

    FOREVERVALIDATOR_SPARSE_HD std::uint32_t Count() const {
        return count_;
    }

    FOREVERVALIDATOR_SPARSE_HD std::uint32_t EditCount() const {
        return editCount_;
    }

    FOREVERVALIDATOR_SPARSE_HD Event EventAt(
            std::uint32_t ordinal) const {
        return EventForReference(
                baseline_, storage_, candidate_,
                LoadReference(storage_, candidate_, ordinal));
    }

    // The baseline's own event at its own place.
    FOREVERVALIDATOR_SPARSE_HD bool IsBaselineAt(std::uint32_t ordinal) const {
        return LoadReference(storage_, candidate_, ordinal) == ordinal;
    }

    FOREVERVALIDATOR_SPARSE_HD Event SnapshotEventAt(
            std::uint32_t ordinal) const {
        return SnapshotEventForReference(
                baseline_, storage_, candidate_,
                LoadSnapshotReference(storage_, candidate_, ordinal));
    }

    FOREVERVALIDATOR_SPARSE_HD bool SetAt(
            std::uint32_t ordinal,
            const Event &event) {
        const std::uint32_t reference =
                LoadReference(storage_, candidate_, ordinal);
        if (IsSparseReference(reference)) {
            StoreEdit(
                    storage_, candidate_, ReferenceIndex(reference), event);
            return true;
        }
        const std::uint32_t editIndex = AllocateEdit(event);
        if (editIndex == UINT32_MAX) {
            return false;
        }
        StoreReference(
                storage_, candidate_, ordinal,
                SparseReference(editIndex));
        return true;
    }

    FOREVERVALIDATOR_SPARSE_HD bool Append(const Event &event) {
        if (count_ >= storage_.eventCapacity) {
            return false;
        }
        const std::uint32_t editIndex = AllocateEdit(event);
        if (editIndex == UINT32_MAX) {
            return false;
        }
        StoreReference(
                storage_, candidate_, count_,
                SparseReference(editIndex));
        ++count_;
        return true;
    }

    FOREVERVALIDATOR_SPARSE_HD void EraseAt(
            std::uint32_t ordinal) {
        for (std::uint32_t index = ordinal + 1u;
             index < count_; ++index) {
            StoreReference(
                    storage_, candidate_, index - 1u,
                    LoadReference(storage_, candidate_, index));
        }
        --count_;
    }

    FOREVERVALIDATOR_SPARSE_HD void EraseSortedOrdinals(
            const std::uint32_t *ordinals,
            std::uint32_t ordinalCount) {
        if (ordinalCount == 0u) {
            return;
        }
        std::uint32_t destination = ordinals[0];
        std::uint32_t erased = 0u;
        for (std::uint32_t source = destination;
             source < count_; ++source) {
            if (erased < ordinalCount && source == ordinals[erased]) {
                ++erased;
                continue;
            }
            StoreReference(
                    storage_, candidate_, destination++,
                    LoadReference(storage_, candidate_, source));
        }
        count_ = destination;
    }

    FOREVERVALIDATOR_SPARSE_HD std::int32_t ChannelStateAt(
            std::uint32_t action,
            std::uint32_t valueKind,
            std::int64_t timeMs,
            std::int32_t initialState) const {
        std::uint32_t index = UpperBoundTime(timeMs);
        while (index != 0u) {
            const Event event = EventAt(--index);
            if (event.action == action && event.valueKind == valueKind) {
                return event.value;
            }
        }
        return initialState;
    }

    FOREVERVALIDATOR_SPARSE_HD std::int32_t SnapshotChannelStateAt(
            std::uint32_t snapshotCount,
            std::uint32_t action,
            std::uint32_t valueKind,
            std::int64_t timeMs,
            std::int32_t initialState) const {
        std::uint32_t index = SnapshotUpperBoundTime(
                snapshotCount, timeMs);
        while (index != 0u) {
            const Event event = SnapshotEventAt(--index);
            if (event.action == action && event.valueKind == valueKind) {
                return event.value;
            }
        }
        return initialState;
    }

    FOREVERVALIDATOR_SPARSE_HD std::int32_t
    RemoveActionRangeAndReadState(
            std::uint32_t action,
            std::uint32_t valueKind,
            std::int64_t start,
            std::int64_t end,
            std::int32_t initialState) {
        const std::int32_t state = ChannelStateAt(
                action, valueKind, start, initialState);
        const std::uint32_t rangeBegin = LowerBoundTime(start);
        const std::uint32_t rangeEnd = UpperBoundTime(end);
        std::uint32_t destination = rangeBegin;
        for (std::uint32_t index = rangeBegin;
             index < rangeEnd; ++index) {
            const std::uint32_t reference =
                    LoadReference(storage_, candidate_, index);
            const Event event = EventForReference(
                    baseline_, storage_, candidate_, reference);
            if (event.action == action) {
                continue;
            }
            StoreReference(
                    storage_, candidate_, destination++, reference);
        }
        const std::uint32_t removed = rangeEnd - destination;
        for (std::uint32_t index = rangeEnd;
             index < count_; ++index) {
            StoreReference(
                    storage_, candidate_, index - removed,
                    LoadReference(storage_, candidate_, index));
        }
        count_ -= removed;
        return state;
    }

    FOREVERVALIDATOR_SPARSE_HD bool UpsertCanonical(
            const Event &event) {
        const std::uint32_t insertion = UpperBoundTime(event.timeMs);
        const std::uint32_t groupBegin = LowerBoundTime(event.timeMs);
        for (std::uint32_t duplicate = groupBegin;
             duplicate < insertion; ++duplicate) {
            const Event candidate = EventAt(duplicate);
            if (candidate.action == event.action) {
                return SetAt(duplicate, event);
            }
        }
        if (count_ >= storage_.eventCapacity) {
            return false;
        }
        const std::uint32_t editIndex = AllocateEdit(event);
        if (editIndex == UINT32_MAX) {
            return false;
        }
        for (std::uint32_t index = count_;
             index > insertion; --index) {
            StoreReference(
                    storage_, candidate_, index,
                    LoadReference(storage_, candidate_, index - 1u));
        }
        StoreReference(
                storage_, candidate_, insertion,
                SparseReference(editIndex));
        ++count_;
        return true;
    }

    // Smooth steering writes a complete ordered run at once. This avoids an
    // ordered insertion and state lookup for every tick in the deformation.
    FOREVERVALIDATOR_SPARSE_HD bool ApplySmoothSteeringRun(
            std::int64_t start,
            std::int64_t end,
            std::uint32_t tickDurationMs,
            std::int64_t center,
            std::int32_t amplitude,
            const double *weights,
            std::uint32_t weightOffset,
            std::int32_t initialState) {
        if (start > end || tickDurationMs == 0u) {
            return true;
        }
        const std::uint64_t tickCount64 =
                static_cast<std::uint64_t>(end - start) /
                        tickDurationMs +
                1u;
        if (tickCount64 > UINT32_MAX ||
            !EnsureEditCapacity(
                    static_cast<std::uint32_t>(tickCount64))) {
            return false;
        }

        const std::uint32_t rangeBegin = LowerBoundTime(start);
        std::int32_t state = initialState;
        for (std::uint32_t index = rangeBegin; index != 0u;) {
            const Event event = EventAt(--index);
            if (event.action == 4u && event.valueKind == 2u) {
                state = event.value;
                break;
            }
        }

        // The run is put together in the snapshot's list; what is before it
        // stays, and what is after it is moved as it is.
        std::uint32_t input = rangeBegin;
        std::uint32_t output = rangeBegin;
        std::uint32_t reference = 0u;
        Event event{};
        const auto read = [&]() {
            if (input < count_) {
                reference = LoadReference(storage_, candidate_, input);
                event = EventForReference(
                        baseline_, storage_, candidate_, reference);
            }
        };
        const auto put = [&](std::uint32_t what) {
            if (output >= storage_.eventCapacity) {
                return false;
            }
            StoreSnapshotReference(storage_, candidate_, output++, what);
            return true;
        };
        read();
        for (std::int64_t time = start;
             time <= end; time += tickDurationMs) {
            while (input < count_ && event.timeMs < time) {
                if (event.action == 4u && event.valueKind == 2u) {
                    state = event.value;
                }
                if (!put(reference)) {
                    return false;
                }
                ++input;
                read();
            }
            std::uint32_t steering = UINT32_MAX;
            while (input < count_ && event.timeMs == time) {
                if (steering == UINT32_MAX && event.action == 4u &&
                    event.valueKind == 2u) {
                    state = event.value;
                    steering = output;
                }
                if (!put(reference)) {
                    return false;
                }
                ++input;
                read();
            }

            const std::uint64_t distance =
                    static_cast<std::uint64_t>(
                            time > center ? time - center : center - time);
            const std::uint32_t weightIndex =
                    weightOffset +
                    static_cast<std::uint32_t>(
                            distance / tickDurationMs);
            const std::int64_t delta = static_cast<std::int64_t>(
                    llround(static_cast<double>(amplitude) *
                            weights[weightIndex]));
            std::int64_t next = static_cast<std::int64_t>(state) + delta;
            if (next < -65536) {
                next = -65536;
            }
            if (next > 65536) {
                next = 65536;
            }
            state = static_cast<std::int32_t>(next);
            const Event replacement{
                    static_cast<std::int32_t>(time), 4u, 2u, state};
            const std::uint32_t editIndex = AllocateEdit(replacement);
            if (editIndex == UINT32_MAX) {
                return false;
            }
            if (steering != UINT32_MAX) {
                StoreSnapshotReference(
                        storage_, candidate_, steering,
                        SparseReference(editIndex));
            } else if (!put(SparseReference(editIndex))) {
                return false;
            }
        }
        return ReplaceRange(rangeBegin, input, output);
    }

    // Stable ordering preserves source order for shifted events with equal
    // timestamps. Deduplication keeps the first output position and the last
    // value, matching NormalizeSuffix without copying Event arrays.
    // (A list that is in order already is read once and not written.)
    FOREVERVALIDATOR_SPARSE_HD void Canonicalize() {
        if (count_ == 0u) {
            return;
        }
        // From here on two events of one time may have the same action.
        std::uint32_t begin = UINT32_MAX;
        std::int32_t latest = EventAt(0u).timeMs;
        for (std::uint32_t index = 1u; index < count_; ++index) {
            const std::uint32_t reference =
                    LoadReference(storage_, candidate_, index);
            const Event event = EventForReference(
                    baseline_, storage_, candidate_, reference);
            if (latest < event.timeMs) {
                latest = event.timeMs;
                continue;
            }
            std::uint32_t insertion = index;
            if (latest == event.timeMs) {
                for (std::uint32_t previous = index;
                     previous != 0u && begin > index;) {
                    const Event other = EventAt(--previous);
                    if (other.timeMs != event.timeMs) {
                        break;
                    }
                    if (other.action == event.action) {
                        begin = previous;
                    }
                }
                continue;
            }
            while (insertion != 0u &&
                   EventAt(insertion - 1u).timeMs > event.timeMs) {
                StoreReference(
                        storage_, candidate_, insertion,
                        LoadReference(
                                storage_, candidate_, insertion - 1u));
                --insertion;
            }
            StoreReference(
                    storage_, candidate_, insertion, reference);
            if (insertion < begin) {
                begin = insertion;
            }
        }
        if (begin == UINT32_MAX) {
            return;
        }
        const std::int32_t groupTime = EventAt(begin).timeMs;
        while (begin != 0u && EventAt(begin - 1u).timeMs == groupTime) {
            --begin;
        }

        std::uint32_t output = begin;
        latest = INT32_MIN;
        for (std::uint32_t index = begin; index < count_; ++index) {
            const std::uint32_t reference =
                    LoadReference(storage_, candidate_, index);
            const Event event = EventForReference(
                    baseline_, storage_, candidate_, reference);
            std::uint32_t duplicate = UINT32_MAX;
            std::uint32_t previous = event.timeMs == latest ? output : 0u;
            latest = event.timeMs;
            while (previous != 0u) {
                const Event candidate = EventForReference(
                        baseline_, storage_, candidate_,
                        LoadReference(
                                storage_, candidate_, previous - 1u));
                if (candidate.timeMs != event.timeMs) {
                    break;
                }
                --previous;
                if (candidate.action == event.action) {
                    duplicate = previous;
                    break;
                }
            }
            if (duplicate != UINT32_MAX) {
                StoreReference(
                        storage_, candidate_, duplicate, reference);
            } else {
                if (output != index) {
                    StoreReference(
                            storage_, candidate_, output, reference);
                }
                ++output;
            }
        }
        count_ = output;
    }

    FOREVERVALIDATOR_SPARSE_HD std::uint32_t Snapshot() {
        std::uint32_t snapshotEditCount = 0u;
        for (std::uint32_t index = 0u; index < count_; ++index) {
            const std::uint32_t reference =
                    LoadReference(storage_, candidate_, index);
            std::uint32_t snapshotReference = reference;
            if (IsSparseReference(reference)) {
                StoreScratchEdit(
                        storage_, candidate_, snapshotEditCount,
                        LoadEdit(
                                storage_, candidate_,
                                ReferenceIndex(reference)));
                snapshotReference = SparseReference(snapshotEditCount++);
            }
            StoreSnapshotReference(storage_, candidate_, index, snapshotReference);
        }
        return count_;
    }

    // Input insertion is sequential within each control channel, but applying
    // every interval with immediate ordered erases/inserts repeatedly moves the
    // whole global event stream. The stream stays as it is at the pass's start,
    // the compact interval boundaries are kept in the scratch edits, and the
    // final result is merged once, from the first interval to the last.
    // (There is to be room for two edits an operation.)
    FOREVERVALIDATOR_SPARSE_HD std::uint32_t BeginInsertionBatch(
            std::uint32_t mostOperations) {
        static_cast<void>(EnsureEditCapacity(mostOperations * 2u));
        return count_;
    }

    FOREVERVALIDATOR_SPARSE_HD std::int32_t
    InsertionBatchChannelStateAt(
            const std::int32_t *operationTimes,
            std::uint32_t firstOperation,
            std::uint32_t operationCount,
            std::uint32_t action,
            std::uint32_t valueKind,
            std::int64_t timeMs,
            std::int32_t initialState) const {
        bool present = false;
        Event best{};
        std::uint32_t snapshotIndex = UpperBoundTime(timeMs);
        while (snapshotIndex != 0u) {
            const Event event = EventAt(--snapshotIndex);
            if (event.action != action || event.valueKind != valueKind ||
                OperationRangeCovers(
                        operationTimes, firstOperation,
                        operationCount, event.timeMs)) {
                continue;
            }
            best = event;
            present = true;
            break;
        }

        for (std::uint32_t relative = 0u;
             relative < operationCount; ++relative) {
            const std::uint32_t operation = firstOperation + relative;
            const Event start = LoadScratchEdit(
                    storage_, candidate_, operation * 2u);
            if (start.timeMs <= timeMs &&
                !OperationRangeCovers(
                        operationTimes, operation + 1u,
                        operationCount - relative - 1u,
                        start.timeMs) &&
                (!present || start.timeMs >= best.timeMs)) {
                best = start;
                present = true;
            }
            const Event end = LoadScratchEdit(
                    storage_, candidate_, operation * 2u + 1u);
            if (end.action != UINT32_MAX && end.timeMs <= timeMs &&
                !OperationRangeCovers(
                        operationTimes, operation + 1u,
                        operationCount - relative - 1u,
                        end.timeMs) &&
                (!present || end.timeMs >= best.timeMs)) {
                best = end;
                present = true;
            }
        }
        return present ? best.value : initialState;
    }

    FOREVERVALIDATOR_SPARSE_HD bool AppendInsertionBatchOperation(
            std::int32_t *operationTimes,
            std::uint32_t operation,
            const Event &start,
            const Event &end,
            bool hasEnd) {
        const std::uint64_t required =
                static_cast<std::uint64_t>(operation + 1u) * 2u;
        if (required > storage_.Edits()) {
            return false;
        }
        operationTimes[operation * 2u] = start.timeMs;
        operationTimes[operation * 2u + 1u] =
                hasEnd ? end.timeMs : start.timeMs;
        StoreScratchEdit(storage_, candidate_, operation * 2u, start);
        StoreScratchEdit(
                storage_, candidate_, operation * 2u + 1u,
                hasEnd ? end
                       : Event{start.timeMs, UINT32_MAX, 0u, 0});
        return true;
    }

    FOREVERVALIDATOR_SPARSE_HD bool FinishInsertionBatch(
            const std::int32_t *operationTimes,
            std::uint32_t steeringOperationCount,
            std::uint32_t accelerateOperationCount,
            std::uint32_t brakeOperationCount,
            // (steering that changes nothing is left out)
            bool leavesOutHeldSteering = false,
            std::int32_t initialSteering = 0) {
        const std::uint32_t accelerateFirst = steeringOperationCount;
        const std::uint32_t brakeFirst =
                accelerateFirst + accelerateOperationCount;
        const std::uint32_t totalOperations =
                brakeFirst + brakeOperationCount;

        auto *const times = const_cast<std::int32_t *>(operationTimes);
        const std::uint32_t mergedSteeringOperationCount =
                JoinOperations(times, 0u, steeringOperationCount);
        const std::uint32_t mergedAccelerateOperationCount =
                JoinOperations(times, accelerateFirst, accelerateOperationCount);
        const std::uint32_t mergedBrakeOperationCount =
                JoinOperations(times, brakeFirst, brakeOperationCount);

        std::uint32_t liveBoundaryCount = 0u;
        for (std::uint32_t boundary = 0u;
             boundary < totalOperations * 2u; ++boundary) {
            const Event event = LoadScratchEdit(storage_, candidate_, boundary);
            if (event.action == UINT32_MAX) {
                continue;
            }
            if (liveBoundaryCount != boundary) {
                StoreScratchEdit(storage_, candidate_, liveBoundaryCount, event);
            }
            ++liveBoundaryCount;
        }
        SortBoundaries(liveBoundaryCount);

        if (liveBoundaryCount > storage_.Edits() - editCount_) {
            return false;
        }
        if (totalOperations == 0u) {
            return true;
        }
        // Nothing before the first operation or after the last one changes.
        std::int32_t firstTime = INT32_MAX;
        std::int32_t lastTime = INT32_MIN;
        const auto reach = [&](std::uint32_t first, std::uint32_t operations) {
            if (operations == 0u) {
                return;
            }
            if (operationTimes[first * 2u] < firstTime) {
                firstTime = operationTimes[first * 2u];
            }
            const std::int32_t end =
                    operationTimes[(first + operations - 1u) * 2u + 1u];
            if (end > lastTime) {
                lastTime = end;
            }
        };
        reach(0u, mergedSteeringOperationCount);
        reach(accelerateFirst, mergedAccelerateOperationCount);
        reach(brakeFirst, mergedBrakeOperationCount);

        std::uint32_t steeringRange = 0u;
        std::uint32_t accelerateRange = 0u;
        std::uint32_t brakeRange = 0u;
        const auto coveredByMergedRanges =
                [&](const Event &event) {
                    std::uint32_t firstOperation = 0u;
                    std::uint32_t operationCount = 0u;
                    std::uint32_t *range = nullptr;
                    if (event.action == 4u) {
                        operationCount = mergedSteeringOperationCount;
                        range = &steeringRange;
                    } else if (event.action == 1u) {
                        firstOperation = accelerateFirst;
                        operationCount = mergedAccelerateOperationCount;
                        range = &accelerateRange;
                    } else if (event.action == 3u) {
                        firstOperation = brakeFirst;
                        operationCount = mergedBrakeOperationCount;
                        range = &brakeRange;
                    } else {
                        return false;
                    }
                    while (*range < operationCount &&
                           operationTimes[
                                   (firstOperation + *range) * 2u + 1u] <
                                   event.timeMs) {
                        ++*range;
                    }
                    return *range < operationCount &&
                            operationTimes[
                                    (firstOperation + *range) * 2u] <=
                                    event.timeMs;
                };
        const std::uint32_t rangeBegin = LowerBoundTime(firstTime);
        std::int32_t held = initialSteering;
        if (leavesOutHeldSteering) {
            for (std::uint32_t index = rangeBegin; index != 0u;) {
                const Event event = EventAt(--index);
                if (event.action == 4u && event.valueKind == 2u) {
                    held = event.value;
                    break;
                }
            }
        }
        std::uint32_t input = rangeBegin;
        std::uint32_t output = rangeBegin;
        std::uint32_t boundary = 0u;
        while (true) {
            // The next event that stays, as far as the operations reach.
            std::uint32_t reference = 0u;
            Event event{};
            bool present = false;
            while (input < count_) {
                reference = LoadReference(storage_, candidate_, input);
                event = EventForReference(
                        baseline_, storage_, candidate_, reference);
                if (event.timeMs > lastTime) {
                    break;
                }
                if (!coveredByMergedRanges(event)) {
                    present = true;
                    break;
                }
                ++input;
            }
            // The boundaries before it. (At the same time it is first.)
            while (boundary < liveBoundaryCount) {
                const Event edge =
                        LoadScratchEdit(storage_, candidate_, boundary);
                if (present && event.timeMs <= edge.timeMs) {
                    break;
                }
                ++boundary;
                if (leavesOutHeldSteering && edge.action == 4u &&
                    edge.valueKind == 2u) {
                    if (edge.value == held && !HasEvent(edge)) {
                        continue;
                    }
                    held = edge.value;
                }
                if (output >= storage_.eventCapacity) {
                    return false;
                }
                StoreEdit(storage_, candidate_, editCount_, edge);
                StoreSnapshotReference(
                        storage_, candidate_, output++,
                        SparseReference(editCount_++));
            }
            if (!present) {
                break;
            }
            if (output >= storage_.eventCapacity) {
                return false;
            }
            StoreSnapshotReference(
                    storage_, candidate_, output++, reference);
            if (event.action == 4u && event.valueKind == 2u) {
                held = event.value;
            }
            ++input;
        }
        return ReplaceRange(rangeBegin, input, output);
    }

    FOREVERVALIDATOR_SPARSE_HD void CompactEdits() {
        std::uint32_t live = 0u;
        for (std::uint32_t index = 0u; index < count_; ++index) {
            const std::uint32_t reference =
                    LoadReference(storage_, candidate_, index);
            if (!IsSparseReference(reference)) {
                continue;
            }
            StoreScratchEdit(
                    storage_, candidate_, live,
                    LoadEdit(
                            storage_, candidate_,
                            ReferenceIndex(reference)));
            StoreReference(
                    storage_, candidate_, index,
                    SparseReference(live++));
        }
        for (std::uint32_t index = 0u; index < live; ++index) {
            StoreEdit(
                    storage_, candidate_, index,
                    LoadScratchEdit(storage_, candidate_, index));
        }
        editCount_ = live;
    }

private:
    FOREVERVALIDATOR_SPARSE_HD bool HasEvent(const Event &event) const {
        for (std::uint32_t index = LowerBoundTime(event.timeMs);
             index < count_; ++index) {
            const Event other = EventAt(index);
            if (other.timeMs != event.timeMs) {
                break;
            }
            if (other.action == event.action &&
                other.valueKind == event.valueKind &&
                other.value == event.value) {
                return true;
            }
        }
        return false;
    }

    // The snapshot's references from 'begin' to 'end' take the place of the
    // list's from 'begin' to 'oldEnd'.
    FOREVERVALIDATOR_SPARSE_HD bool ReplaceRange(
            std::uint32_t begin,
            std::uint32_t oldEnd,
            std::uint32_t end) {
        const std::uint32_t after = count_ - oldEnd;
        if (after > storage_.eventCapacity - end) {
            return false;
        }
        if (end > oldEnd) {
            for (std::uint32_t index = after; index != 0u; --index) {
                StoreReference(
                        storage_, candidate_, end + index - 1u,
                        LoadReference(
                                storage_, candidate_, oldEnd + index - 1u));
            }
        } else if (end < oldEnd) {
            for (std::uint32_t index = 0u; index < after; ++index) {
                StoreReference(
                        storage_, candidate_, end + index,
                        LoadReference(storage_, candidate_, oldEnd + index));
            }
        }
        for (std::uint32_t index = begin; index < end; ++index) {
            StoreReference(
                    storage_, candidate_, index,
                    LoadSnapshotReference(storage_, candidate_, index));
        }
        count_ = end + after;
        return true;
    }

    FOREVERVALIDATOR_SPARSE_HD static bool OperationRangeCovers(
            const std::int32_t *operationTimes,
            std::uint32_t firstOperation,
            std::uint32_t operationCount,
            std::int64_t timeMs) {
        for (std::uint32_t relative = 0u;
             relative < operationCount; ++relative) {
            const std::uint32_t operation = firstOperation + relative;
            if (timeMs >= operationTimes[operation * 2u] &&
                timeMs <= operationTimes[operation * 2u + 1u]) {
                return true;
            }
        }
        return false;
    }

    // The ranges of a channel's operations made into those that they cover together, in order, from 'first' on (how many there are is returned),
    // and each boundary that a later operation covers struck out. From the last operation to the first, whose ranges after it are joined already.
    FOREVERVALIDATOR_SPARSE_HD std::uint32_t JoinOperations(
            std::int32_t *times,
            std::uint32_t first,
            std::uint32_t operations) const {
        const std::uint32_t end = first + operations;
        std::uint32_t top = end;   // the joined ones: [top, end)
        const auto copy = [&](std::uint32_t to, std::uint32_t from) {
            const std::int32_t begins = times[from * 2u], ends = times[from * 2u + 1u];
            times[to * 2u] = begins;
            times[to * 2u + 1u] = ends;
        };
        for (std::uint32_t operation = end; operation-- > first;) {
            const std::int32_t start = times[operation * 2u], stop = times[operation * 2u + 1u];
            std::uint32_t at = top;
            while (at < end && times[at * 2u + 1u] < start) {
                ++at;
            }
            std::int32_t from = start, to = stop;
            bool coversStart = false, coversStop = false;
            std::uint32_t after = at;
            for (; after < end; ++after) {
                const std::int32_t begins = times[after * 2u];
                if (begins > stop) {
                    break;
                }
                const std::int32_t ends = times[after * 2u + 1u];
                coversStart = coversStart || begins <= start;
                coversStop = coversStop || ends >= stop;
                from = begins < from ? begins : from;
                to = ends > to ? ends : to;
            }
            const Event none{start, UINT32_MAX, 0u, 0};
            if (coversStart) {
                StoreScratchEdit(storage_, candidate_, operation * 2u, none);
            }
            if (coversStop) {
                StoreScratchEdit(storage_, candidate_, operation * 2u + 1u, none);
            }
            // It takes the place of those that it meets; the ones before them close up.
            const std::uint32_t met = after - at;
            if (met == 0u) {
                for (std::uint32_t index = top; index < at; ++index) {
                    copy(index - 1u, index);
                }
                --top;
            } else if (met > 1u) {
                for (std::uint32_t index = at; index-- > top;) {
                    copy(index + met - 1u, index);
                }
                top += met - 1u;
            }
            times[(after - 1u) * 2u] = from;
            times[(after - 1u) * 2u + 1u] = to;
        }
        if (top != first) {
            for (std::uint32_t index = top; index < end; ++index) {
                copy(first + (index - top), index);
            }
        }
        return end - top;
    }

    // The scratch edits by time; at one time in the order of the channels' operations (steering, gas, brake). There are no two of a
    // channel at one time: the later operation has covered the other's.
    FOREVERVALIDATOR_SPARSE_HD void SortBoundaries(std::uint32_t count) const {
        const auto rank = [](const Event &event) {
            return event.action == 4u ? 0u : event.action == 1u ? 1u : 2u;
        };
        std::uint32_t gap = 1u;
        while (gap < count / 3u) {
            gap = gap * 3u + 1u;
        }
        for (; gap != 0u; gap /= 3u) {
            for (std::uint32_t index = gap; index < count; ++index) {
                const Event event = LoadScratchEdit(storage_, candidate_, index);
                std::uint32_t place = index;
                while (place >= gap) {
                    const Event other = LoadScratchEdit(storage_, candidate_, place - gap);
                    if (other.timeMs < event.timeMs ||
                        (other.timeMs == event.timeMs && rank(other) <= rank(event))) {
                        break;
                    }
                    StoreScratchEdit(storage_, candidate_, place, other);
                    place -= gap;
                }
                if (place != index) {
                    StoreScratchEdit(storage_, candidate_, place, event);
                }
            }
        }
    }

    FOREVERVALIDATOR_SPARSE_HD bool EnsureEditCapacity(
            std::uint32_t additional) {
        if (additional <= storage_.Edits() - editCount_) {
            return true;
        }
        CompactEdits();
        return additional <= storage_.Edits() - editCount_;
    }

    FOREVERVALIDATOR_SPARSE_HD std::uint32_t LowerBoundTime(
            std::int64_t timeMs) const {
        std::uint32_t first = 0u;
        std::uint32_t last = count_;
        while (first < last) {
            const std::uint32_t middle = first + (last - first) / 2u;
            if (EventAt(middle).timeMs < timeMs) {
                first = middle + 1u;
            } else {
                last = middle;
            }
        }
        return first;
    }

    FOREVERVALIDATOR_SPARSE_HD std::uint32_t UpperBoundTime(
            std::int64_t timeMs) const {
        std::uint32_t first = 0u;
        std::uint32_t last = count_;
        while (first < last) {
            const std::uint32_t middle = first + (last - first) / 2u;
            if (EventAt(middle).timeMs <= timeMs) {
                first = middle + 1u;
            } else {
                last = middle;
            }
        }
        return first;
    }

    FOREVERVALIDATOR_SPARSE_HD std::uint32_t SnapshotUpperBoundTime(
            std::uint32_t snapshotCount,
            std::int64_t timeMs) const {
        std::uint32_t first = 0u;
        std::uint32_t last = snapshotCount;
        while (first < last) {
            const std::uint32_t middle = first + (last - first) / 2u;
            if (SnapshotEventAt(middle).timeMs <= timeMs) {
                first = middle + 1u;
            } else {
                last = middle;
            }
        }
        return first;
    }

    // (Edits that no reference has any more leave their places when all are
    // taken.)
    FOREVERVALIDATOR_SPARSE_HD std::uint32_t AllocateEdit(
            const Event &event) {
        if (editCount_ >= storage_.Edits()) {
            CompactEdits();
            if (editCount_ >= storage_.Edits()) {
                return UINT32_MAX;
            }
        }
        StoreEdit(storage_, candidate_, editCount_, event);
        return editCount_++;
    }

    const Event *baseline_ = nullptr;
    std::uint32_t baselineCount_ = 0u;
    Storage storage_{};
    std::uint32_t candidate_ = 0u;
    std::uint32_t count_ = 0u;
    std::uint32_t editCount_ = 0u;
};

class Cursor {
public:
    FOREVERVALIDATOR_SPARSE_HD Cursor(
            const Event *baseline,
            Storage storage,
            std::uint32_t candidate,
            std::uint32_t count)
        : baseline_(baseline),
          storage_(storage),
          candidate_(candidate),
          count_(count) {}

    FOREVERVALIDATOR_SPARSE_HD bool Next(Event *event) {
        if (index_ >= count_) {
            return false;
        }
        *event = EventForReference(
                baseline_, storage_, candidate_,
                LoadReference(storage_, candidate_, index_++));
        return true;
    }

private:
    const Event *baseline_ = nullptr;
    Storage storage_{};
    std::uint32_t candidate_ = 0u;
    std::uint32_t count_ = 0u;
    std::uint32_t index_ = 0u;
};

#undef FOREVERVALIDATOR_SPARSE_HD

}  // namespace forevervalidator::simulation::hip::sparse_candidate_events

#endif
