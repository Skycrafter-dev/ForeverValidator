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

    // The first of its kind to come here drives.
    __device__ void Join(std::uint32_t slot) const {
        std::uint32_t driver = slot;
        if (activeCandidates[slot]) {
            const std::uint64_t key = keys[slot];
            for (std::uint32_t place = static_cast<std::uint32_t>(key) & tableMask;; place = (place + 1u) & tableMask) {
                std::uint32_t there = *static_cast<volatile std::uint32_t *>(table + place);
                if (there == Free) there = atomicCAS(table + place, Free, slot);
                if (there == Free) break;
                if (keys[there] == key && Same(there, slot)) {
                    driver = there;
                    break;
                }
            }
        }
        drivers[slot] = driver;
        driving[slot] = activeCandidates[slot] && driver == slot;
    }
};

__global__ void ReadCandidateControlsKernel(AlikeCandidates alike) {
    const std::uint32_t slot = blockIdx.x * blockDim.x + threadIdx.x;
    if (slot < alike.candidateCount && alike.activeCandidates[slot]) alike.Read(slot);
}

__global__ void JoinAlikeCandidatesKernel(AlikeCandidates alike) {
    const std::uint32_t slot = blockIdx.x * blockDim.x + threadIdx.x;
    if (slot < alike.candidateCount) alike.Join(slot);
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
        hip::finish::Refinement *finishRefinements) {
    const std::uint32_t slot = blockIdx.x * blockDim.x + threadIdx.x;
    if (slot >= candidateCount) return;
    const std::uint32_t driver = drivers[slot];
    if (driver == slot) return;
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
}

#endif
