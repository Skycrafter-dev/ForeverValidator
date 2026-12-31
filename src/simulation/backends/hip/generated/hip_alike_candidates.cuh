// Generated from src/simulation/backends/cuda/cuda_alike_candidates.cuh by tools/hipify_backend.py. Do not edit.
#include "hip/hip_runtime.h"
#ifndef FOREVERVALIDATOR_HIP_ALIKE_CANDIDATES_CUH
#define FOREVERVALIDATOR_HIP_ALIKE_CANDIDATES_CUH

// Included by hip_search_executor.cu behind CandidateInputCursor.
//
// Of a batch's candidates many do the same to the car in every tick: a pass
// with few choices draws the same again and again, a press before a press
// changes nothing, a steering past its end stays there. One of them drives,
// and the others take its result under their own number. And one that does as
// the baseline for a while begins where it first does not, whatever its list
// of inputs says.

// The controls of a tick, bit for bit.
__device__ __forceinline__ std::uint64_t PackedControls(const DeviceControlState &state) {
    const ReplayVehicleControlState controls = ControlsFromState(state);
    return __float_as_uint(controls.steering) |
            (controls.lowSpeedGateA != 0.0f ? std::uint64_t{1} << 32u : 0u) |
            (controls.lowSpeedGateB != 0.0f ? std::uint64_t{1} << 33u : 0u);
}

struct ControlChange {
    std::uint32_t tick = 0u;
    std::uint64_t controls = 0u;
};

// The baseline's inputs, one after the other.
struct BaselineInputCursor {
    const HipSearchInputEvent *events = nullptr;
    std::uint32_t count = 0u;
    __device__ bool Next(HipSearchInputEvent *event) {
        if (count == 0u) return false;
        --count;
        *event = *events++;
        return true;
    }
};

// The ticks (from the branch) in which a list of inputs changes the controls,
// as the simulation's loop applies them: the first tick, and each whose
// controls are not those of the one before.
template <typename Cursor>
class ControlChanges {
public:
    __device__ ControlChanges(const Cursor &cursor, const DeviceControlState &before, std::int64_t mutableFromTimeMs,
                              std::uint32_t tickDurationMs, std::uint32_t tickCount)
        : cursor_(cursor), controls_(before), mutableFromTimeMs_(mutableFromTimeMs), tickDurationMs_(tickDurationMs), tickCount_(tickCount) {
        more_ = cursor_.Next(&event_);
    }

    // False: none any more before the last tick.
    __device__ bool Next(ControlChange *change) {
        for (;;) {
            std::uint32_t tick = 0u;
            if (begun_) {
                if (!more_) return false;
                if (event_.timeMs > 0) tick = (static_cast<std::uint32_t>(event_.timeMs) + tickDurationMs_ - 1u) / tickDurationMs_;
                if (tick >= tickCount_) return false;
            }
            const std::int64_t time = static_cast<std::int64_t>(tick) * tickDurationMs_;
            while (more_ && event_.timeMs <= time) {
                ApplyControlEvent(controls_, event_, mutableFromTimeMs_);
                more_ = cursor_.Next(&event_);
            }
            const std::uint64_t now = PackedControls(controls_);
            if (begun_ && now == last_) continue;
            begun_ = true;
            last_ = now;
            *change = {tick, now};
            return true;
        }
    }

private:
    Cursor cursor_;
    HipSearchInputEvent event_{};
    DeviceControlState controls_;
    std::int64_t mutableFromTimeMs_ = 0;
    std::uint64_t last_ = 0u;
    std::uint32_t tickDurationMs_ = 0u;
    std::uint32_t tickCount_ = 0u;
    bool more_ = false;
    bool begun_ = false;
};

struct AlikeCandidates {
    static constexpr std::uint32_t Free = UINT32_MAX;   // a place of the table

    const HipSearchInputEvent *baselineInputs = nullptr;
    std::uint32_t baselineInputCount = 0u;
    const HipSearchInputEvent *candidateEvents = nullptr;
    std::uint32_t eventCapacity = 0u;
    const std::int32_t *candidateInputValues = nullptr;
    const std::uint32_t *compactInputOffsets = nullptr;
    bool compactRandomSteeringPipeline = false;
    bool compactEditPipeline = false;
    bool sparseMutationPipeline = false;
    // Scripts read the inputs themselves, and stunts when they came: there
    // only candidates with the same inputs are alike.
    bool sameInputs = false;
    hip::candidate_events::CoalescedEditStorage candidateEdits;
    sparse_events::Storage sparseCandidateEvents;
    const std::uint32_t *eventCounts = nullptr;
    std::uint32_t candidateCount = 0u;
    const DeviceControlState *boundaryControls = nullptr;
    std::int64_t mutableFromTimeMs = 0;
    std::uint32_t tickDurationMs = 0u;
    std::uint32_t tickCount = 0u;
    const bool *activeCandidates = nullptr;

    std::uint32_t *startTicks = nullptr;
    std::uint64_t *keys = nullptr;       // of what each does: only a hint of whom to compare
    std::uint32_t *drivers = nullptr;    // whose result each takes
    bool *driving = nullptr;             // those that drive
    std::uint32_t *table = nullptr;      // of drivers, by their keys
    std::uint32_t tableMask = 0u;

    // (of the words of a session)
    static std::uint32_t Places(std::size_t candidates) {
        std::uint32_t places = 64u;
        while (places < 2u * candidates) places *= 2u;
        return places;
    }
    static std::size_t Words(std::size_t candidates) { return 3u * candidates + Places(candidates) + 1u; }

    __device__ CandidateInputCursor Inputs(std::uint32_t slot) const {
        return CandidateInputCursor(
                baselineInputs, baselineInputCount,
                candidateEvents == nullptr ? nullptr : candidateEvents + static_cast<std::uint64_t>(slot) * eventCapacity,
                candidateInputValues, compactInputOffsets, compactRandomSteeringPipeline, compactEditPipeline,
                sparseMutationPipeline, candidateEdits, sparseCandidateEvents, eventCounts[slot], slot, candidateCount);
    }
    template <typename Cursor>
    __device__ ControlChanges<Cursor> Changes(const Cursor &cursor) const {
        return ControlChanges<Cursor>(cursor, *boundaryControls, mutableFromTimeMs, tickDurationMs, tickCount);
    }
    __device__ static std::uint64_t Mixed(std::uint64_t key, std::uint64_t value) {
        key = (key ^ value) * 0xff51afd7ed558ccdull;
        return key ^ key >> 32u;
    }

    __device__ void Read(std::uint32_t slot) const {
        std::uint64_t key = 0x9e3779b97f4a7c15ull;
        CandidateInputCursor inputs = Inputs(slot);
        if (sameInputs) {
            HipSearchInputEvent event{};
            while (inputs.Next(&event)) {
                key = Mixed(key, static_cast<std::uint64_t>(static_cast<std::uint32_t>(event.timeMs)) << 32u | event.action << 8u | event.valueKind);
                key = Mixed(key, static_cast<std::uint32_t>(event.value));
            }
        } else {
            ControlChanges<CandidateInputCursor> own = Changes(inputs);
            ControlChanges<BaselineInputCursor> base = Changes(BaselineInputCursor{baselineInputs, baselineInputCount});
            std::uint32_t first = tickCount;   // that does not as the baseline
            bool asBaseline = true;
            for (;;) {
                ControlChange change{tickCount, 0u}, theirs{tickCount, 0u};
                const bool more = own.Next(&change);
                if (asBaseline) {
                    static_cast<void>(base.Next(&theirs));
                    if (change.tick != theirs.tick || change.controls != theirs.controls) {
                        first = change.tick < theirs.tick ? change.tick : theirs.tick;
                        asBaseline = false;
                    }
                }
                if (!more) break;
                key = Mixed(key, change.tick);
                key = Mixed(key, change.controls);
            }
            startTicks[slot] = first;
        }
        keys[slot] = key;
    }

    __device__ bool Same(std::uint32_t left, std::uint32_t right) const {
        CandidateInputCursor leftInputs = Inputs(left), rightInputs = Inputs(right);
        if (sameInputs) {
            if (eventCounts[left] != eventCounts[right]) return false;
            for (;;) {
                HipSearchInputEvent a{}, b{};
                const bool more = leftInputs.Next(&a);
                if (more != rightInputs.Next(&b)) return false;
                if (!more) return true;
                if (a.timeMs != b.timeMs || a.action != b.action || a.valueKind != b.valueKind || a.value != b.value) return false;
            }
        }
        ControlChanges<CandidateInputCursor> leftChanges = Changes(leftInputs), rightChanges = Changes(rightInputs);
        for (;;) {
            ControlChange a{tickCount, 0u}, b{tickCount, 0u};
            const bool more = leftChanges.Next(&a);
            static_cast<void>(rightChanges.Next(&b));
            if (a.tick != b.tick || a.controls != b.controls) return false;
            if (!more) return true;
        }
    }

    // Which place of the table is its kind's, where the lowest number of the kind is left: for now in 'drivers'.
    __device__ void Join(std::uint32_t slot) const {
        if (activeCandidates[slot]) {
            const std::uint64_t key = keys[slot];
            for (std::uint32_t place = static_cast<std::uint32_t>(key) & tableMask;; place = (place + 1u) & tableMask) {
                std::uint32_t there = *static_cast<volatile std::uint32_t *>(table + place);
                if (there == Free) there = atomicCAS(table + place, Free, slot);
                if (there == Free || (keys[there] == key && Same(there, slot))) {
                    if (there != Free && slot < there) atomicMin(table + place, slot);
                    drivers[slot] = place;
                    break;
                }
            }
        }
    }
    // The lowest number of a kind drives. (Not the first to come: attempts are measured against those with lower numbers, and what
    // the lowest is spared, all of its kind are spared.)
    __device__ void Settle(std::uint32_t slot) const {
        const std::uint32_t driver = activeCandidates[slot] ? table[drivers[slot]] : slot;
        drivers[slot] = driver;
        driving[slot] = activeCandidates[slot] && driver == slot;
    }
};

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


// The candidates of a batch that do the same up to some change ("a tree of
// shared beginnings"): one of them drives that part, and leaves its record to
// each other one in the tick from which that does something else. Who leaves
// whom, at the end for the core in 'forks': by the leaving car, and then by
// the tick. Should there be no lane for the record in that moment, the other
// one drives all of it.
struct SharedBeginnings {
    static constexpr std::uint32_t None = UINT32_MAX;
    static constexpr std::uint32_t Alone = UINT32_MAX - 1u;   // (as a parent: there was no lane for it when its time came, it drives all of it)
    static constexpr std::uint32_t Levels = 4u;       // of changes that are looked at
    static constexpr std::uint32_t LeastTicks = 4u;   // that are worth it
    static constexpr std::uint32_t SlotBits = 20u, TickBits = 24u;
    static constexpr std::uint32_t SortBlock = 512u, SortBlockBits = 9u;

    AlikeCandidates alike;
    unsigned long long *keys = nullptr;     // of each candidate, for each level: its changes up to there
    unsigned long long *latest = nullptr;   // at each place of the table: who changes last behind it
    std::uint32_t *nextTicks = nullptr;     // ... and when the next one is (None: there is no such level)
    std::uint32_t *places = nullptr;        // (None: another one drives its beginning)
    std::uint32_t *parents = nullptr;       // who drives it
    std::uint32_t *ticks = nullptr;         // and up to where
    std::uint32_t *firstForks = nullptr;    // where a candidate's own begin in 'forks'
    std::uint64_t *forks = nullptr;
    std::uint32_t *counts = nullptr;        // of those that begin with another's record, and of the others that drive
    // The core's lanes for such cars, one after the other: 'freeLanes[0]' of them have been taken, 'freeLanes[1]' given (0 at the start: PlaceLanesKernel).
    std::uint32_t *freeLanes = nullptr;
    std::uint32_t *alone = nullptr;         // the attempts for which there was none

    static std::uint32_t Sorted(std::uint32_t candidates) {
        std::uint32_t count = SortBlock;
        while (count < candidates) count *= 2u;
        return count;
    }
    static std::size_t Words(std::size_t candidates) {
        return 2u * (Levels * candidates + AlikeCandidates::Places(candidates) + Sorted(static_cast<std::uint32_t>(candidates)) + 1u) + (Levels + 7u) * candidates + 2u * FreeLanesMore;
    }
    static constexpr std::uint32_t FreeLanesMore = 40u;   // (words besides one for each attempt and each lane)
    static std::size_t FreeLanesWords(std::size_t candidates) { return 2u * candidates + FreeLanesMore; }
    void Place(std::uint32_t *words) {
        const std::size_t candidates = alike.candidateCount;
        keys = reinterpret_cast<unsigned long long *>(words + (reinterpret_cast<std::uintptr_t>(words) / 4u & 1u));
        latest = keys + Levels * candidates;
        forks = reinterpret_cast<std::uint64_t *>(latest + alike.tableMask + 1u);
        nextTicks = reinterpret_cast<std::uint32_t *>(forks + Sorted(alike.candidateCount));
        places = nextTicks + Levels * candidates;
        parents = places + candidates;
        ticks = parents + candidates;
        firstForks = ticks + candidates;
        alone = firstForks + candidates;
        freeLanes = alone + candidates;
        counts = freeLanes + FreeLanesWords(candidates);
    }
    __device__ static std::uint64_t Fork(std::uint32_t parent, std::uint32_t tick, std::uint32_t child) {
        return static_cast<std::uint64_t>(parent) << (SlotBits + TickBits) | static_cast<std::uint64_t>(tick) << SlotBits | child;
    }

    __device__ void Read(std::uint32_t slot) const {
        for (std::uint32_t level = 0u; level < Levels; ++level) nextTicks[level * alike.candidateCount + slot] = None;
        places[slot] = parents[slot] = firstForks[slot] = None;
        ticks[slot] = 0u;
        const std::uint32_t start = alike.startTicks[slot];
        if (!alike.driving[slot] || start >= alike.tickCount) return;
        places[slot] = 0u;
        ControlChanges<CandidateInputCursor> own = alike.Changes(alike.Inputs(slot));
        ControlChange change{};
        std::uint64_t controls = 0u;   // in the tick at which it leaves the baseline
        bool more = own.Next(&change);
        while (more && change.tick <= start) {
            controls = change.controls;
            more = own.Next(&change);
        }
        std::uint64_t key = AlikeCandidates::Mixed(AlikeCandidates::Mixed(0x9e3779b97f4a7c15ull, start), controls);
        for (std::uint32_t level = 0u; level < Levels; ++level) {
            const std::size_t at = static_cast<std::size_t>(level) * alike.candidateCount + slot;
            keys[at] = key;
            nextTicks[at] = more ? change.tick : alike.tickCount;
            if (!more) break;
            key = AlikeCandidates::Mixed(AlikeCandidates::Mixed(key, change.tick), change.controls);
            more = own.Next(&change);
        }
    }

    // From the last level to the first: who goes on longest without another change, of those that no other one drives yet.
    __device__ void Meet(std::uint32_t slot, std::uint32_t level) const {
        const unsigned long long *const its = keys + static_cast<std::size_t>(level) * alike.candidateCount;
        const std::uint32_t next = nextTicks[static_cast<std::size_t>(level) * alike.candidateCount + slot];
        if (places[slot] == None || next == None) return;
        const std::uint32_t mask = alike.tableMask;
        std::uint32_t place = static_cast<std::uint32_t>(its[slot]) & mask;
        for (;; place = (place + 1u) & mask) {
            std::uint32_t there = *static_cast<volatile std::uint32_t *>(alike.table + place);
            if (there == AlikeCandidates::Free) there = atomicCAS(alike.table + place, AlikeCandidates::Free, slot);
            if (there == AlikeCandidates::Free || its[there] == its[slot]) break;
        }
        places[slot] = place;
        atomicMax(latest + place, static_cast<unsigned long long>(next) << 32u | slot);
    }
    __device__ void Leave(std::uint32_t slot, std::uint32_t level) const {
        const std::uint32_t next = nextTicks[static_cast<std::size_t>(level) * alike.candidateCount + slot];
        if (places[slot] == None || next == None) return;
        const std::uint32_t parent = static_cast<std::uint32_t>(latest[places[slot]]);
        if (parent == slot) return;
        places[slot] = None;
        if (next < alike.startTicks[slot] + LeastTicks) return;
        parents[slot] = parent;
        ticks[slot] = next;
    }

    // Compares the two, change by change: no attempt's result hangs on a hash.
    __device__ void Prove(std::uint32_t slot) const {
        const std::uint32_t parent = parents[slot];
        std::uint64_t fork = ~std::uint64_t{0};
        if (parent != None) {
            const std::uint32_t tick = ticks[slot];
            bool same = alike.startTicks[parent] == alike.startTicks[slot] && ticks[parent] < tick;
            ControlChanges<CandidateInputCursor> left = alike.Changes(alike.Inputs(slot)), right = alike.Changes(alike.Inputs(parent));
            while (same) {
                ControlChange a{alike.tickCount, 0u}, b{alike.tickCount, 0u};
                static_cast<void>(left.Next(&a));
                static_cast<void>(right.Next(&b));
                if (a.tick >= tick && b.tick >= tick) break;
                same = a.tick == b.tick && a.controls == b.controls;
            }
            if (same) {
                fork = Fork(parent, tick, slot);
                // (should the other one's run end before: with its result)
                alike.drivers[slot] = parent;
                alike.driving[slot] = false;
                atomicAdd(counts, 1u);
            } else {
                parents[slot] = None;
            }
        }
        if (alike.driving[slot]) atomicAdd(counts + 1u, 1u);
        forks[slot] = fork;
    }
};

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

#endif
