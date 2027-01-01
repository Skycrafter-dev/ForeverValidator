// Generated from src/simulation/backends/cuda/cuda_stunts.cuh by tools/hipify_backend.py. Do not edit.
#include "hip/hip_runtime.h"
#ifndef FOREVERVALIDATOR_HIP_STUNTS_CUH
#define FOREVERVALIDATOR_HIP_STUNTS_CUH

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <utility>

#include "simulation/backends/hip/generated/hip_exact_math.cuh"
#include "simulation/backends/hip/generated/hip_race.cuh"
#include "simulation/backends/hip/generated/hip_state_layout.h"
#include "simulation/backends/hip/generated/hip_timeline_executor.h"

namespace forevervalidator::simulation::hip::stunts {

enum class Status : std::uint32_t {
    Success = 0u,
    EventCapacityExceeded = 1u,
};

// What the ticks of a car at hand left since its record was written: one place for each of the last 32, with its input (the time, the six keys' last changes) and how
// the car lay (all that anybody reads of where it was), written in four strokes; and the points of each figure, once one of them has changed.
struct alignas(16) StuntsPushed {
    uint4 ticks[32][4];
    std::uint32_t figures[39];
};
static_assert(sizeof(StuntsPushed) <= sizeof(HipStuntState));

// The same as HipStuntState for a car that drives in the search core, without
// its histories: those are in the car's record as they were when it was
// written, and what the ticks since then pushed is in a StuntsPushed
// behind it. What a tick does not want (and no later one reads) stays
// there as well: the points of each figure, which a landing alone asks for, are
// in the record until the first one, and there from then on.
// stuntMasterJump and replayStuntState are not the record's: every tick
// writes the state anew before it reads it, and the first is read by nothing but
// its own next value.
struct alignas(16) StuntsAtHand {
    bool replayStuntsEnabled, replayStuntStateAvailable;
    std::uint32_t replayStuntsTimeLimitMs;
    std::uint32_t replayStuntsRaceStartTimeMs;
    ReplayStuntSimulationState replayStuntState;
    std::uint32_t stuntInputHistorySize;
    std::uint32_t stuntLocationHistorySize;
    GmIso4 stuntPreviousLocation;   // (as in HipStuntState from here on)
    GmIso4 stuntTakeoffLocation;
    GmVec3 stuntRotation;
    float stuntLandingDirection;
    std::uint32_t stuntTakeoffTick;
    std::uint32_t stuntLandingTick;
    std::uint32_t stuntPreviousLandingTick;
    std::uint32_t stuntChain;
    std::uint32_t stuntComboWindowMs;
    bool stuntInProgress;
    bool stuntMasterJump;
    bool stuntBadLanding;
    HipOptional<std::uint32_t> stuntScoreAtTimeLimit;
    std::uint32_t stuntsScore;
    struct { std::uint32_t count; } events;   // (behind HipStuntState in a record)
    std::uint32_t pushed;   // how many ticks since the record was written
    bool figures;           // their points are in 'latest'
    HipStuntState *record;
    StuntsPushed *latest;

    static constexpr std::uint32_t Head = offsetof(HipStuntState, replayStuntState) / 4u,
            Tail = offsetof(HipStuntState, stuntPreviousLocation) / 4u, Figures = offsetof(HipStuntState, stuntFigureScores) / 4u,
            Points = offsetof(HipStuntState, stuntsScore) / 4u;   // (and the events behind them)
    __device__ __forceinline__ void Load(HipStuntState *from, StuntsPushed *now) {
        constexpr std::uint32_t At = offsetof(StuntsAtHand, stuntPreviousLocation) / 4u;
        static_assert(Head == offsetof(StuntsAtHand, replayStuntState) / 4u && At + Figures - Tail == offsetof(StuntsAtHand, stuntsScore) / 4u &&
                      offsetof(StuntsAtHand, events) == offsetof(StuntsAtHand, stuntsScore) + 4u && sizeof(HipStuntState) / 4u == Points + 1u && Points == Figures + 39u);
        const auto *const words = reinterpret_cast<const std::uint32_t *>(from);
        auto *const here = reinterpret_cast<std::uint32_t *>(this);
        race::LoadWords(words, here, Head);
        race::LoadWords(words + Tail, here + At, Figures - Tail);
        stuntsScore = words[Points];
        events.count = words[Points + 1u];
        replayStuntState.tickTimeMs = 0u;
        stuntMasterJump = false;
        figures = false;
        stuntInputHistorySize = from->stuntInputHistorySize;
        stuntLocationHistorySize = from->stuntLocationHistorySize;
        pushed = 0u;
        record = from;
        latest = now;
    }
    // To where it was loaded from. ('this' stays as it is: what was pushed is in both then.)
    __device__ __forceinline__ void Save() {
        constexpr std::uint32_t At = offsetof(StuntsAtHand, stuntPreviousLocation) / 4u;
        auto *const words = reinterpret_cast<std::uint32_t *>(record);
        const auto *const here = reinterpret_cast<const std::uint32_t *>(this);
#pragma unroll 1
        for (std::uint32_t w = 0u; w < Head; ++w) words[w] = here[w];
#pragma unroll 1
        for (std::uint32_t w = Tail; w < Figures; ++w) words[w] = here[w - Tail + At];
        words[Points] = stuntsScore;
        words[Points + 1u] = events.count;
        if (figures) {
#pragma unroll 1
            for (std::uint32_t f = 0u; f < 39u; ++f) record->stuntFigureScores[f] = latest->figures[f];
            figures = false;
        }
        record->stuntInputHistorySize = stuntInputHistorySize;
        record->stuntLocationHistorySize = stuntLocationHistorySize;
#pragma unroll 1
        for (std::uint32_t k = 1u; k <= pushed && k <= 32u; ++k) {
            const std::uint32_t input = (stuntInputHistorySize + 32u - k) % 32u, location = (stuntLocationHistorySize + 40u - k) % 20u;
            static_assert(sizeof(CTrackManiaRace::ReplayStuntInputSnapshot) == 28u && sizeof(GmMat3) == 36u);
            const uint4 a = latest->ticks[input][0], b = latest->ticks[input][1], c = latest->ticks[input][2], d = latest->ticks[input][3];
            auto *const keys = reinterpret_cast<std::uint32_t *>(&record->stuntInputHistory[input]);
            keys[0] = a.x; keys[1] = a.y; keys[2] = a.z; keys[3] = a.w; keys[4] = b.x; keys[5] = b.y; keys[6] = b.z;
            if (k > 20u) continue;
            auto *const lay = reinterpret_cast<std::uint32_t *>(&record->stuntLocationHistory[location].rotation);
            lay[0] = b.w; lay[1] = c.x; lay[2] = c.y; lay[3] = c.z; lay[4] = c.w; lay[5] = d.x; lay[6] = d.y; lay[7] = d.z; lay[8] = d.w;
        }
    }
};

namespace detail {

constexpr float Pi = 3.1415927410125732f;
constexpr float HalfPi = 1.5707963705062866f;
constexpr float StraightLandingLimit = 0.39269909262657166f;
constexpr float ReverseLandingLimit = 2.7488937377929688f;
constexpr float LandingSpeedEpsilon = 0.000009999999747378752f;
constexpr std::uint32_t InterComboDelay = 2000u;
constexpr std::uint32_t MinimumStuntTime = 5u;
constexpr float FigureRepeatMalus = 0.2f;
constexpr float ChainBonus1 = 0.2f;
constexpr float ChainBonus2 = 0.15000001f;
constexpr float ChainBonus3 = 0.1f;
constexpr float ChainBonus4 = 0.050000001f;
constexpr float ChainBonus5 = 0.02f;
constexpr std::uint32_t RespawnPenalty = 50u;

__device__ inline float Dot(const GmVec3 &left, const GmVec3 &right) {
    const float xy = left.x * right.x + left.y * right.y;
    return xy + left.z * right.z;
}

__device__ inline GmMat3 MultiplyByTranspose(
        const GmMat3 &left,
        const GmMat3 &right) {
    GmMat3 result;
    result.basisX = {
            Dot(right.basisX, left.basisX),
            Dot(right.basisY, left.basisX),
            Dot(right.basisZ, left.basisX),
    };
    result.basisY = {
            Dot(right.basisX, left.basisY),
            Dot(right.basisY, left.basisY),
            Dot(right.basisZ, left.basisY),
    };
    result.basisZ = {
            Dot(right.basisX, left.basisZ),
            Dot(right.basisY, left.basisZ),
            Dot(right.basisZ, left.basisZ),
    };
    return result;
}

__device__ inline float MatrixElement(
        const GmMat3 &matrix,
        std::uint32_t row,
        std::uint32_t column) {
    const GmVec3 &basis = column == 0u
            ? matrix.basisX
            : (column == 1u ? matrix.basisY : matrix.basisZ);
    return row == 0u ? basis.x : (row == 1u ? basis.y : basis.z);
}

__device__ inline void SetQuaternionComponent(
        GmQuat &value, std::uint32_t index, float component) {
    if (index == 0u) value.x = component;
    else if (index == 1u) value.y = component;
    else value.z = component;
}

__device__ inline GmQuat QuaternionFromMatrix(const GmMat3 &matrix) {
    GmQuat result{};
    const float trace =
            (MatrixElement(matrix, 0u, 0u) +
             MatrixElement(matrix, 1u, 1u)) +
            MatrixElement(matrix, 2u, 2u);
    if (trace > 0.0f) {
        const float root = exact::Sqrt(trace + 1.0f);
        const float scale = exact::Divide(0.5f, root);
        result.w = root * 0.5f;
        result.x =
                (MatrixElement(matrix, 2u, 1u) -
                 MatrixElement(matrix, 1u, 2u)) *
                scale;
        result.y =
                (MatrixElement(matrix, 0u, 2u) -
                 MatrixElement(matrix, 2u, 0u)) *
                scale;
        result.z =
                (MatrixElement(matrix, 1u, 0u) -
                 MatrixElement(matrix, 0u, 1u)) *
                scale;
        return result;
    }

    constexpr std::uint32_t NextAxis[3] = {1u, 2u, 0u};
    std::uint32_t dominant = 0u;
    if (MatrixElement(matrix, 0u, 0u) <
        MatrixElement(matrix, 1u, 1u)) {
        dominant = 1u;
    }
    if (MatrixElement(matrix, dominant, dominant) <
        MatrixElement(matrix, 2u, 2u)) {
        dominant = 2u;
    }
    const std::uint32_t next = NextAxis[dominant];
    const std::uint32_t final = NextAxis[next];
    const float root = exact::Sqrt(
            (MatrixElement(matrix, dominant, dominant) -
             (MatrixElement(matrix, final, final) +
              MatrixElement(matrix, next, next))) +
            1.0f);
    const float scale = exact::Divide(0.5f, root);
    SetQuaternionComponent(result, dominant, root * 0.5f);
    result.w =
            (MatrixElement(matrix, final, next) -
             MatrixElement(matrix, next, final)) *
            scale;
    SetQuaternionComponent(result, next,
            (MatrixElement(matrix, dominant, next) +
             MatrixElement(matrix, next, dominant)) *
            scale);
    SetQuaternionComponent(result, final,
            (MatrixElement(matrix, dominant, final) +
             MatrixElement(matrix, final, dominant)) *
            scale);
    return result;
}

__device__ inline void QuaternionRotation(
        const GmQuat &rotation,
        float &angle,
        GmVec3 &axis) {
    axis = {rotation.x, rotation.y, rotation.z};
    const float lengthSquared =
            axis.z * axis.z + axis.y * axis.y + axis.x * axis.x;
    if (lengthSquared <= 9.9999994396249292e-11f) {
        axis = {1.0f, 0.0f, 0.0f};
        angle = 0.0f;
        return;
    }
    const float inverseLength =
            exact::Divide(1.0f, exact::Sqrt(lengthSquared));
    axis.x *= inverseLength;
    axis.y *= inverseLength;
    axis.z *= inverseLength;
    std::uint32_t dominant =
            fabsf(axis.x) < fabsf(axis.y) ? 1u : 0u;
    const float dominantMagnitude =
            dominant == 0u ? fabsf(axis.x) : fabsf(axis.y);
    if (dominantMagnitude < fabsf(axis.z)) {
        dominant = 2u;
    }
    const float quaternionComponent =
            dominant == 0u
                    ? rotation.x
                    : (dominant == 1u ? rotation.y : rotation.z);
    const float axisComponent =
            dominant == 0u
                    ? axis.x
                    : (dominant == 1u ? axis.y : axis.z);
    angle = 2.0f *
            exact::Atan2(
                    exact::Divide(
                            quaternionComponent, axisComponent),
                    rotation.w);
}

__device__ inline GmMat3 IdentityMatrix() {
    return {
            {1.0f, 0.0f, 0.0f},
            {0.0f, 1.0f, 0.0f},
            {0.0f, 0.0f, 1.0f},
    };
}

__device__ inline GmIso4 IdentityIso() {
    return {IdentityMatrix(), {}};
}

__device__ inline GmVec3 PointInTakeoffFrame(
        const GmIso4 &takeoff,
        const GmVec3 &worldPoint) {
    const GmVec3 relative = {
            worldPoint.x - takeoff.translation.x,
            worldPoint.y - takeoff.translation.y,
            worldPoint.z - takeoff.translation.z,
    };
    return {
            Dot(takeoff.rotation.basisX, relative),
            Dot(takeoff.rotation.basisY, relative),
            Dot(takeoff.rotation.basisZ, relative),
    };
}

__device__ inline std::uint32_t RotationCount(
        float rotation,
        bool badLanding) {
    const float magnitude = fabsf(rotation);
    return static_cast<std::uint32_t>(
            badLanding ? exact::Divide(magnitude, Pi)
                       : exact::Divide(magnitude + HalfPi, Pi));
}

// Where the oldest entry of a history lies: a full one is a ring here, whose
// size goes on from its capacity by that place (HipStuntState).
template <std::uint32_t Capacity>
__device__ inline std::uint32_t Oldest(std::uint32_t size) {
    return size < Capacity ? 0u : size - Capacity;
}

template <typename Entry, std::uint32_t Capacity>
__device__ inline void Push(
        Entry (&history)[Capacity], std::uint32_t &size, const Entry &entry) {
    if (size < Capacity) {
        history[size++] = entry;
        return;
    }
    const std::uint32_t oldest = size - Capacity;
    history[oldest] = entry;
    size = oldest + 1u == Capacity ? Capacity : size + 1u;
}

// An entry of a race's histories by its place.
__device__ inline CTrackManiaRace::ReplayStuntInputSnapshot InputAt(
        const HipStuntState &race, std::uint32_t place) {
    return race.stuntInputHistory[place];
}
__device__ inline GmIso4 LocationAt(
        const HipStuntState &race, std::uint32_t place) {
    return race.stuntLocationHistory[place];
}
// Whether the entry there is one of the last so many.
template <std::uint32_t Capacity>
__device__ inline bool IsLatest(
        std::uint32_t size, std::uint32_t place, std::uint32_t pushed) {
    const std::uint32_t newest =
            size < Capacity ? size - 1u : (size - 1u) % Capacity;
    return (newest + Capacity - place) % Capacity < pushed;
}
__device__ inline CTrackManiaRace::ReplayStuntInputSnapshot InputAt(
        const StuntsAtHand &race, std::uint32_t place) {
    if (!IsLatest<32u>(race.stuntInputHistorySize, place, race.pushed)) return race.record->stuntInputHistory[place];
    CTrackManiaRace::ReplayStuntInputSnapshot snapshot;
    const uint4 a = race.latest->ticks[place][0], b = race.latest->ticks[place][1];
    const std::uint32_t words[7] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z};
    __builtin_memcpy(&snapshot, words, sizeof snapshot);
    return snapshot;
}
// (Nobody reads where the car was then, only how it lay: that alone is pushed.)
__device__ inline GmIso4 LocationAt(
        const StuntsAtHand &race, std::uint32_t place) {
    if (!IsLatest<20u>(race.stuntLocationHistorySize, place, race.pushed)) return race.record->stuntLocationHistory[place];
    // (so many ticks ago: that one's place among the inputs)
    const std::uint32_t ago = ((race.stuntLocationHistorySize - 1u) % 20u + 20u - place) % 20u, input = (race.stuntInputHistorySize + 31u - ago) % 32u;
    const uint4 b = race.latest->ticks[input][1], c = race.latest->ticks[input][2], d = race.latest->ticks[input][3];
    GmIso4 location{};
    location.rotation = {{__uint_as_float(b.w), __uint_as_float(c.x), __uint_as_float(c.y)}, {__uint_as_float(c.z), __uint_as_float(c.w), __uint_as_float(d.x)},
                         {__uint_as_float(d.y), __uint_as_float(d.z), __uint_as_float(d.w)}};
    return location;
}

// The points of a figure so far.
__device__ inline std::uint32_t FigureScore(
        const HipStuntState &race, std::uint32_t figure) {
    return race.stuntFigureScores[figure];
}
__device__ inline void AddFigureScore(
        HipStuntState &race, std::uint32_t figure, std::uint32_t score) {
    race.stuntFigureScores[figure] += score;
}
__device__ inline std::uint32_t FigureScore(
        const StuntsAtHand &race, std::uint32_t figure) {
    return race.figures ? race.latest->figures[figure] : race.record->stuntFigureScores[figure];
}
__device__ inline void AddFigureScore(
        StuntsAtHand &race, std::uint32_t figure, std::uint32_t score) {
    if (!race.figures) {
#pragma unroll 1
        for (std::uint32_t f = 0u; f < 39u; ++f) race.latest->figures[f] = race.record->stuntFigureScores[f];
        race.figures = true;
    }
    race.latest->figures[figure] += score;
}

template <typename Race>
__device__ inline void Reset(Race &race) {
    race.stuntRotation = {};
    race.stuntTakeoffTick = UINT32_MAX;
    race.stuntLandingTick = UINT32_MAX;
    race.stuntInProgress = false;
    race.stuntMasterJump = false;
    race.stuntBadLanding = false;
    race.stuntLandingDirection = 0.0f;
    if (race.stuntLocationHistorySize != 0u) {
        race.stuntPreviousLocation = LocationAt(
                race, Oldest<20u>(race.stuntLocationHistorySize));
    } else if (race.replayStuntStateAvailable) {
        race.stuntPreviousLocation =
                race.replayStuntState.vehicleLocation;
    } else {
        race.stuntPreviousLocation = IdentityIso();
    }
}

template <typename Race>
__device__ inline CTrackManiaRace::ReplayStuntInputSnapshot InputNow(
        const Race &race) {
    CTrackManiaRace::ReplayStuntInputSnapshot snapshot;
    snapshot.tickTimeMs = race.replayStuntState.tickTimeMs;
    snapshot.lastChangeTimeMs =
            race.replayStuntState.inputLastChangeTimeMs;
    return snapshot;
}
// (both histories have one entry more, whose places are as Push has them)
__device__ __forceinline__ void PushTick(StuntsAtHand &race, std::uint32_t tickTimeMs, const std::uint32_t (&lastChange)[6], const GmMat3 &rotation) {
    const std::uint32_t inputs = race.stuntInputHistorySize, locations = race.stuntLocationHistorySize;
    uint4 *const to = race.latest->ticks[inputs % 32u];
    to[0] = {tickTimeMs, lastChange[0], lastChange[1], lastChange[2]};
    to[1] = {lastChange[3], lastChange[4], lastChange[5], __float_as_uint(rotation.basisX.x)};
    to[2] = {__float_as_uint(rotation.basisX.y), __float_as_uint(rotation.basisX.z), __float_as_uint(rotation.basisY.x), __float_as_uint(rotation.basisY.y)};
    to[3] = {__float_as_uint(rotation.basisY.z), __float_as_uint(rotation.basisZ.x), __float_as_uint(rotation.basisZ.y), __float_as_uint(rotation.basisZ.z)};
    race.stuntInputHistorySize = inputs + 1u == 64u ? 32u : inputs + 1u;
    race.stuntLocationHistorySize = locations + 1u == 40u ? 20u : locations + 1u;
    ++race.pushed;
}
__device__ inline void PushTick(HipStuntState &race) {
    Push(race.stuntInputHistory, race.stuntInputHistorySize, InputNow(race));
    Push(race.stuntLocationHistory, race.stuntLocationHistorySize,
         race.replayStuntState.vehicleLocation);
}
__device__ inline void PushTick(StuntsAtHand &race) {
    const auto now = InputNow(race);
    std::uint32_t lastChange[6];
    static_assert(sizeof now.lastChangeTimeMs == sizeof lastChange);
    __builtin_memcpy(lastChange, &now.lastChangeTimeMs, sizeof lastChange);
    PushTick(race, now.tickTimeMs, lastChange, race.replayStuntState.vehicleLocation.rotation);
}

template <typename Race>
__device__ inline bool IsStuntTimeOver(
        const Race &race,
        std::uint32_t tick) {
    if (race.replayStuntsRaceStartTimeMs == UINT32_MAX ||
        race.replayStuntsRaceStartTimeMs >= tick) {
        return false;
    }
    return race.replayStuntsTimeLimitMs <
           tick - race.replayStuntsRaceStartTimeMs;
}

template <typename Race>
__device__ inline bool IsMasterJump(
        const Race &race,
        std::uint32_t startTimeMs,
        std::uint32_t endTimeMs) {
    const std::uint32_t queryStart =
            startTimeMs +
            race.replayStuntState.inputQueryTimeOffsetMs;
    const std::uint32_t queryEnd =
            endTimeMs +
            race.replayStuntState.inputQueryTimeOffsetMs;
    CTrackManiaRace::ReplayStuntInputSnapshot selected{};
    bool found = false;
    constexpr std::uint32_t Capacity = 32u;
    const std::uint32_t oldest = Oldest<Capacity>(race.stuntInputHistorySize);
    std::uint32_t last = race.stuntInputHistorySize - oldest;
    if constexpr (std::is_same_v<Race, StuntsAtHand>) {
        // (One entry a tick, so its place is known but for ticks without one:
        // each read is a wait for the card's memory.)
        const std::uint32_t now = race.replayStuntState.tickTimeMs,
                            period = race.replayStuntState.inputQueryTimeOffsetMs;
        const std::uint32_t back = now > queryEnd && period != 0u
                ? (now - queryEnd + period - 1u) / period : 0u;
        if (back != 0u && back < last &&
            InputAt(race, (oldest + last - back) % Capacity).tickTimeMs > queryEnd) {
            last -= back;
        }
    }
    for (std::uint32_t index = last; index != 0u; --index) {
        const auto candidate =
                InputAt(race, (oldest + index - 1u) % Capacity);
        if (candidate.tickTimeMs <= queryEnd) {
            selected = candidate;
            found = true;
            break;
        }
    }
    if (!found) {
        return true;
    }
    for (std::uint32_t index = 0u; index < 6u; ++index) {
        if (selected.lastChangeTimeMs[index] > queryStart) {
            return false;
        }
    }
    return true;
}

// Events: with room for 2048 of them, or their count alone. Nothing of the race
// reads them, so those that find no room are only counted.
template <typename Events, typename = void>
struct KeepsEvents : std::false_type {};
template <typename Events>
struct KeepsEvents<Events, std::void_t<decltype(std::declval<Events &>().values[0])>>
    : std::true_type {};

template <typename Events>
__device__ inline Status AppendEvent(
        Events &stuntEvents,
        std::uint32_t figure,
        std::uint32_t degree,
        std::uint32_t score,
        float bonus,
        bool straightLanding,
        bool reverseLanding,
        bool masterJump,
        std::uint32_t chain) {
    const std::uint32_t index = stuntEvents.count++;
    if constexpr (KeepsEvents<Events>::value) {
        if (index >= 2048u) return Status::Success;
        ReplayStuntEvent &event = stuntEvents.values[index];
        event.figure = static_cast<EFigures>(figure);
        event.degree = degree;
        event.score = score;
        event.bonus = bonus;
        event.straightLanding = straightLanding;
        event.reverseLanding = reverseLanding;
        event.masterJump = masterJump;
        event.chain = chain;
    }
    return Status::Success;
}

template <typename Race>
__device__ inline void AddRotation(Race &race, const GmMat3 &rotation) {
    const GmMat3 relative = MultiplyByTranspose(
            rotation, race.stuntPreviousLocation.rotation);
    const GmQuat quaternion = QuaternionFromMatrix(relative);
    float angle = 0.0f;
    GmVec3 axis{};
    QuaternionRotation(quaternion, angle, axis);
    race.stuntRotation.x += axis.x * angle;
    race.stuntRotation.y += axis.y * angle;
    race.stuntRotation.z += axis.z * angle;
}

template <typename Race>
__device__ inline void UpdateRotation(Race &race) {
    AddRotation(race, race.replayStuntState.vehicleLocation.rotation);
    race.stuntPreviousLocation =
            race.replayStuntState.vehicleLocation;
}

template <typename Race, typename Events>
__device__ inline Status Compute(
        Race &race,
        Events &stuntEvents) {
    if (!race.replayStuntsEnabled ||
        race.stuntLandingTick == UINT32_MAX) {
        return Status::Success;
    }
    std::uint32_t duration = 0u;
    if (race.stuntTakeoffTick != UINT32_MAX) {
        duration =
                (race.stuntLandingTick - race.stuntTakeoffTick) / 100u;
        if (duration < MinimumStuntTime) {
            return Status::Success;
        }
    }

    const float absX = fabsf(race.stuntRotation.x);
    const float absY = fabsf(race.stuntRotation.y);
    const float absZ = fabsf(race.stuntRotation.z);
    const std::uint32_t countX =
            RotationCount(race.stuntRotation.x, race.stuntBadLanding);
    const std::uint32_t countY =
            RotationCount(race.stuntRotation.y, race.stuntBadLanding);
    const std::uint32_t countZ =
            RotationCount(race.stuntRotation.z, race.stuntBadLanding);

    std::uint32_t figure = 1u;
    std::uint32_t primaryCount = 0u;
    if (countZ == 0u) {
        if (countX == 0u) {
            if (countY != 0u) {
                if (fabsf(
                            race.stuntTakeoffLocation.rotation.basisY.y) >
                    0.20000000298023224f) {
                    figure = 4u;
                } else {
                    const GmVec3 relativeLanding = PointInTakeoffFrame(
                            race.stuntTakeoffLocation,
                            race.replayStuntState.vehicleLocation.translation);
                    figure =
                            (relativeLanding.x < 0.0f &&
                             race.stuntRotation.y > 0.0f) ||
                                            (relativeLanding.x > 0.0f &&
                                             race.stuntRotation.y < 0.0f)
                                    ? 6u
                                    : 5u;
                }
                primaryCount = countY;
            }
        } else if (countY == 0u) {
            figure = race.stuntRotation.x > 0.0f ? 2u : 3u;
            primaryCount = countX;
        } else if (absX > absY) {
            figure = 10u;
            primaryCount = countX;
        } else {
            figure = 8u;
            primaryCount = countY;
        }
    } else if (countX == 0u) {
        if (countY == 0u) {
            figure = 7u;
            primaryCount = countZ;
        } else if (absZ > absY) {
            figure = 12u;
            primaryCount = countZ;
        } else {
            figure = 9u;
            primaryCount = countY;
        }
    } else if (countY == 0u) {
        if (absZ <= absX) {
            figure = 11u;
            primaryCount = countX;
        } else {
            figure = 13u;
            primaryCount = countZ;
        }
    } else if (absZ > absX && absZ > absY) {
        figure = 16u;
        primaryCount = countZ;
    } else if (absX > absZ && absX > absY) {
        figure = 15u;
        primaryCount = countX;
    } else {
        figure = 14u;
        primaryCount = countY;
    }

    if (race.stuntBadLanding) {
        figure += 17u;
    }
    bool reverseLanding =
            fabsf(race.stuntLandingDirection) >= ReverseLandingLimit;
    bool straightLanding =
            fabsf(race.stuntLandingDirection) <= StraightLandingLimit;
    bool masterJump = false;
    if (figure >= 2u && figure <= 16u &&
        race.stuntLandingTick >= 100u) {
        masterJump = IsMasterJump(
                race,
                race.stuntTakeoffTick + 100u,
                race.stuntLandingTick - 100u);
        if (!straightLanding && !reverseLanding) {
            masterJump = false;
        }
    }

    const std::uint32_t previousLanding =
            race.stuntPreviousLandingTick;
    const std::uint32_t landingGap =
            previousLanding == UINT32_MAX
                    ? 0u
                    : race.stuntTakeoffTick - previousLanding;
    if (previousLanding == UINT32_MAX ||
        landingGap > race.stuntComboWindowMs) {
        race.stuntChain = 0u;
    } else {
        ++race.stuntChain;
    }
    race.stuntPreviousLandingTick = race.stuntLandingTick;

    if (race.stuntBadLanding) {
        masterJump = false;
        straightLanding = false;
        reverseLanding = false;
    }
    std::uint32_t baseScore =
            duration + 15u * countX +
            10u * (countY + 2u * countZ);
    if (figure == 6u) {
        baseScore += 5u;
    } else if (figure == 1u) {
        baseScore >>= 1u;
    }
    if (race.stuntBadLanding) {
        baseScore >>= 1u;
    }

    float bonus = 1.0f;
    if (reverseLanding || straightLanding) {
        bonus = 1.25f;
    }
    if (masterJump) {
        bonus += 0.25f;
    }
    if (race.stuntChain != 0u) bonus += ChainBonus1;
    if (race.stuntChain > 1u) bonus += ChainBonus2;
    if (race.stuntChain > 2u) bonus += ChainBonus3;
    if (race.stuntChain > 3u) bonus += ChainBonus4;
    if (race.stuntChain > 4u) {
        bonus +=
                static_cast<float>(race.stuntChain - 4u) *
                ChainBonus5;
    }

    float repeatMalus =
            exact::Divide(
                    static_cast<float>(FigureScore(race, figure)) *
                            FigureRepeatMalus,
                    100.0f);
    if (0.75f < repeatMalus) repeatMalus = 0.75f;
    std::uint32_t repeatedScore = static_cast<std::uint32_t>(
            (1.0f - repeatMalus) *
            static_cast<float>(baseScore));
    if (repeatedScore == 0u) repeatedScore = 1u;
    const std::uint32_t score = static_cast<std::uint32_t>(
            static_cast<float>(repeatedScore) * bonus);
    if (IsStuntTimeOver(
                race,
                race.replayStuntState.tickTimeMs +
                        race.replayStuntState.inputQueryTimeOffsetMs)) {
        return Status::Success;
    }

    race.stuntsScore += score;
    std::uint32_t interComboDelay = InterComboDelay;
    if (race.stuntComboWindowMs != 0u &&
        race.stuntComboWindowMs > InterComboDelay + landingGap) {
        interComboDelay = race.stuntComboWindowMs - landingGap;
    }
    race.stuntComboWindowMs = interComboDelay + 20u * score;
    const Status eventStatus = AppendEvent(
            stuntEvents, figure, 180u * primaryCount, score, bonus,
            straightLanding, reverseLanding, masterJump,
            race.stuntChain);
    if (eventStatus != Status::Success) {
        return eventStatus;
    }
    AddFigureScore(race, figure, score);
    return Status::Success;
}

}  // namespace detail

__device__ inline void Configure(
        HipRaceState &race,
        bool enabled,
        std::uint32_t timeLimitMs) {
    HipStuntState &stunts = race.stunts;
    stunts.replayStuntsEnabled = enabled;
    stunts.replayStuntStateAvailable = false;
    stunts.replayStuntsTimeLimitMs = timeLimitMs;
    stunts.replayStuntsRaceStartTimeMs = UINT32_MAX;
    stunts.replayStuntState = {};
    stunts.stuntInputHistorySize = 0u;
    stunts.stuntLocationHistorySize = 0u;
    stunts.stuntPreviousLocation = detail::IdentityIso();
    stunts.stuntTakeoffLocation = detail::IdentityIso();
    stunts.stuntPreviousLandingTick = UINT32_MAX;
    stunts.stuntChain = 0u;
    stunts.stuntComboWindowMs = 0u;
    stunts.stuntScoreAtTimeLimit = {};
    for (std::uint32_t index = 0u; index < 39u; ++index) {
        stunts.stuntFigureScores[index] = 0u;
    }
    stunts.stuntsScore = 0u;
    race.stuntEvents = {};
    detail::Reset(stunts);
}

// After a tick: the time for stunts is over, and no later one brings points.
template <typename Race>
__device__ inline bool NoMorePoints(const Race &race) {
    return !race.replayStuntsEnabled ||
            detail::IsStuntTimeOver(race, race.replayStuntState.tickTimeMs);
}

template <typename Race>
__device__ inline void ApplyRespawnPenalty(Race &race) {
    if (!race.replayStuntsEnabled) return;
    const std::uint32_t penalty =
            race.stuntsScore < detail::RespawnPenalty
                    ? race.stuntsScore
                    : detail::RespawnPenalty;
    race.stuntsScore -= penalty;
    detail::Reset(race);
}

__device__ inline Status ApplyTimePenalty(
        HipRaceState &race,
        std::uint32_t overtimeMs) {
    HipStuntState &stunts = race.stunts;
    if (!stunts.replayStuntsEnabled) return Status::Success;
    const std::uint32_t penalty = overtimeMs / 100u;
    const std::uint32_t scoreAtTimeLimit =
            stunts.stuntScoreAtTimeLimit.present
                    ? stunts.stuntScoreAtTimeLimit.value
                    : stunts.stuntsScore;
    stunts.stuntsScore =
            penalty < scoreAtTimeLimit
                    ? scoreAtTimeLimit - penalty
                    : 0u;
    if (penalty == 0u) return Status::Success;
    stunts.stuntComboWindowMs = detail::InterComboDelay;
    return detail::AppendEvent(
            race.stuntEvents, 34u, 0u, penalty, 0.0f,
            false, false, false, 0u);
}

// A tick whose state is in race.replayStuntState.
template <typename Race, typename Events>
__device__ inline Status UpdateStateInPlace(
        Race &race,
        Events &stuntEvents) {
    race.replayStuntStateAvailable = true;
    if (race.replayStuntState.raceStart) {
        race.replayStuntsRaceStartTimeMs = race.replayStuntState.tickTimeMs;
        race.stuntScoreAtTimeLimit = {};
        detail::Reset(race);
    }
    if (!race.replayStuntsEnabled) {
        return Status::Success;
    }

    const std::uint32_t currentTick =
            race.replayStuntState.tickTimeMs;
    if (race.replayStuntState.finishRace) {
        if (!race.stuntScoreAtTimeLimit.present &&
            detail::IsStuntTimeOver(race, currentTick)) {
            race.stuntScoreAtTimeLimit.present = true;
            race.stuntScoreAtTimeLimit.value = race.stuntsScore;
        }
        return Status::Success;
    }
    detail::PushTick(race);

    const bool hasGroundContact =
            race.replayStuntState.hasWheelContact ||
            race.replayStuntState.hasBodyContact;
    if (race.stuntInProgress) {
        if (race.replayStuntState.noGroundFrictionGuard) {
            detail::Reset(race);
        }
        if (hasGroundContact) {
            if (race.replayStuntState.hasBodyContact &&
                (race.replayStuntState.bodyContactHorizontalAngle > 0.5f ||
                 race.replayStuntState.bodyContactVerticalAngle > 0.5f)) {
                race.stuntBadLanding = true;
            }
            race.stuntLandingTick = currentTick;
            const float speedMagnitude = exact::Sqrt(
                    race.replayStuntState.forwardSpeed *
                                    race.replayStuntState.forwardSpeed +
                            race.replayStuntState.sideSpeed *
                                    race.replayStuntState.sideSpeed);
            race.stuntLandingDirection =
                    speedMagnitude <= detail::LandingSpeedEpsilon
                            ? 0.0f
                            : exact::Atan2(
                                      exact::Divide(
                                              race.replayStuntState.sideSpeed,
                                              speedMagnitude),
                                      exact::Divide(
                                              race.replayStuntState.forwardSpeed,
                                              speedMagnitude));
            const Status status =
                    detail::Compute(race, stuntEvents);
            if (status != Status::Success) return status;
            detail::Reset(race);
        } else {
            race.stuntLandingTick = UINT32_MAX;
            const std::uint32_t masterStart =
                    race.stuntTakeoffTick + 100u;
            if (currentTick <= race.stuntTakeoffTick + 200u) {
                race.stuntMasterJump = true;
            } else if (!std::is_same_v<Race, StuntsAtHand> && race.stuntMasterJump) {
                // (told to whoever looks at the race; a landing asks anew)
                race.stuntMasterJump = detail::IsMasterJump(
                        race, masterStart, currentTick - 100u);
            }
            detail::UpdateRotation(race);
        }
    }

    if (!race.stuntInProgress && !hasGroundContact &&
        !race.replayStuntState.noGroundFrictionGuard &&
        race.replayStuntsRaceStartTimeMs != UINT32_MAX &&
        currentTick > race.replayStuntsRaceStartTimeMs) {
        detail::Reset(race);
        race.stuntTakeoffTick = currentTick;
        race.stuntInProgress = true;
        race.stuntTakeoffLocation =
                race.replayStuntState.vehicleLocation;
    }
    if (!race.stuntScoreAtTimeLimit.present &&
        detail::IsStuntTimeOver(race, currentTick)) {
        race.stuntScoreAtTimeLimit.present = true;
        race.stuntScoreAtTimeLimit.value = race.stuntsScore;
    }
    return Status::Success;
}

// The same for the ticks that are neither a takeoff nor a landing: on the ground, or on through the air. False: this is none of them, and nothing was done.
// rotation: how the car lay when the tick began. lastChange: the six keys' last changes.
template <typename = void>
__device__ __noinline__ void GoOnInAir(StuntsAtHand &race, const GmMat3 &rotation) {
    detail::AddRotation(race, rotation);
    race.stuntPreviousLocation.rotation = rotation;
}
// What it asks of the car's memory it reads first, all at once, and the questions come after: each read just before its question was a wait of its own, and there were 15 of them.
// over: the time for stunts is over; points: as many as there are (-1: none are counted).
__device__ __forceinline__ bool UpdateQuickly(
        StuntsAtHand &race, std::uint32_t actionFlags, std::uint32_t tickTimeMs, bool contact, bool guarded, const GmMat3 &rotation, const std::uint32_t (&lastChange)[6], bool &over, std::int64_t &points) {
    const bool enabled = race.replayStuntsEnabled, flies = race.stuntInProgress, kept = race.stuntScoreAtTimeLimit.present;
    const std::uint32_t start = race.replayStuntsRaceStartTimeMs, limit = race.replayStuntsTimeLimitMs, score = race.stuntsScore;
    const GmMat3 lay = rotation;
    const std::uint32_t keys[6] = {lastChange[0], lastChange[1], lastChange[2], lastChange[3], lastChange[4], lastChange[5]};
    const bool late = (start != UINT32_MAX) & (start < tickTimeMs) & (limit < tickTimeMs - start), touches = contact | guarded;   // (IsStuntTimeOver)
    if (!(enabled & ((actionFlags & (HipControlActionResetAtRaceStart | HipControlActionFinishRace)) == 0u) & (flies != touches) & (kept | !late))) return false;
    over = late;
    points = score;
    race.replayStuntStateAvailable = true;
    race.replayStuntState.tickTimeMs = tickTimeMs;
    detail::PushTick(race, tickTimeMs, keys, lay);
    if (flies) GoOnInAir(race, rotation);
    return true;
}

template <typename Race, typename Events>
__device__ inline Status UpdateState(
        Race &race,
        Events &stuntEvents,
        const ReplayStuntSimulationState &state) {
    race.replayStuntState = state;
    return UpdateStateInPlace(race, stuntEvents);
}

__device__ inline Status UpdateState(
        HipRaceState &race,
        const ReplayStuntSimulationState &state) {
    return UpdateState(
            race.stunts, race.stuntEvents, state);
}

// Candidate: HipCandidateState, or a search's (HipSearchStuntState,
// HipCaptureState).
template <typename Candidate>
__device__ inline Status Update(
        Candidate &candidate,
        const HipControlTick &tick) {
    ReplayStuntSimulationState state;
    state.tickTimeMs = tick.timeMs;
    state.inputQueryTimeOffsetMs = tick.periodMs;
    state.raceStart =
            (tick.actionFlags &
             HipControlActionResetAtRaceStart) != 0u;
    state.finishRace =
            (tick.actionFlags &
             HipControlActionFinishRace) != 0u;
    state.vehicleLocation = {
            candidate.body.write.rotation,
            candidate.body.write.position,
    };
    const auto &physics =
            candidate.vehicle.frameHistory.physicsCurrent;
    state.forwardSpeed = physics.forwardSpeed;
    state.sideSpeed = physics.sideSpeed;
    state.hasWheelContact = physics.hasWheelContact;
    state.hasBodyContact = physics.hasBodyContact;
    state.bodyContactVerticalAngle =
            physics.bodyContactVerticalAngle;
    state.bodyContactHorizontalAngle =
            physics.bodyContactHorizontalAngle;
    state.noGroundFrictionGuard =
            physics.noGroundFrictionGuard;
    state.inputLastChangeTimeMs =
            tick.stuntsInput.lastChangeTimeMs;
    return UpdateState(
            candidate.stunts, candidate.stuntEvents, state);
}

}  // namespace forevervalidator::simulation::hip::stunts

#endif
