#ifndef FOREVERVALIDATOR_SIMULATION_REPLAY_STUNT_JUDGE_H
#define FOREVERVALIDATOR_SIMULATION_REPLAY_STUNT_JUDGE_H

#include <cmath>
#include <cstdint>

#include "engine/game/trackmania_race.h"

// A portable copy of the exact-device state machine for establishing
// same-packet parity before replacing the current exact adapters.
// Math supplies binary32 Divide, Sqrt and Atan2. The caller owns a
// complete score state and append-only event sink, including their
// snapshots. This layer knows nothing about physics, candidates or lanes.
#if defined(__CUDACC__) || defined(__HIPCC__)
#define FV_STUNT_INLINE __device__ inline
#else
#define FV_STUNT_INLINE inline
#endif

namespace forevervalidator::simulation::stunts {

enum class Status : std::uint32_t {
    Success = 0u,
    EventCapacityExceeded = 1u,
    DiscontinuousTick = 2u,
    NotReady = 3u,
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

FV_STUNT_INLINE float Dot(const GmVec3 &left, const GmVec3 &right) {
    const float xy = left.x * right.x + left.y * right.y;
    return xy + left.z * right.z;
}

FV_STUNT_INLINE GmMat3 MultiplyByTranspose(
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

FV_STUNT_INLINE float MatrixElement(
        const GmMat3 &matrix,
        std::uint32_t row,
        std::uint32_t column) {
    const GmVec3 &basis = column == 0u
            ? matrix.basisX
            : (column == 1u ? matrix.basisY : matrix.basisZ);
    return row == 0u ? basis.x : (row == 1u ? basis.y : basis.z);
}

FV_STUNT_INLINE void SetQuaternionComponent(
        GmQuat &value, std::uint32_t index, float component) {
    if (index == 0u) value.x = component;
    else if (index == 1u) value.y = component;
    else value.z = component;
}

template <class Math>
FV_STUNT_INLINE GmQuat QuaternionFromMatrix(const GmMat3 &matrix) {
    GmQuat result{};
    const float trace =
            (MatrixElement(matrix, 0u, 0u) +
             MatrixElement(matrix, 1u, 1u)) +
            MatrixElement(matrix, 2u, 2u);
    if (trace > 0.0f) {
        const float root = Math::Sqrt(trace + 1.0f);
        const float scale = Math::Divide(0.5f, root);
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
    const float root = Math::Sqrt(
            (MatrixElement(matrix, dominant, dominant) -
             (MatrixElement(matrix, final, final) +
              MatrixElement(matrix, next, next))) +
            1.0f);
    const float scale = Math::Divide(0.5f, root);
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

template <class Math>
FV_STUNT_INLINE void QuaternionRotation(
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
            Math::Divide(1.0f, Math::Sqrt(lengthSquared));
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
            Math::Atan2(
                    Math::Divide(
                            quaternionComponent, axisComponent),
                    rotation.w);
}

FV_STUNT_INLINE GmMat3 IdentityMatrix() {
    return {
            {1.0f, 0.0f, 0.0f},
            {0.0f, 1.0f, 0.0f},
            {0.0f, 0.0f, 1.0f},
    };
}

FV_STUNT_INLINE GmIso4 IdentityIso() {
    return {IdentityMatrix(), {}};
}

FV_STUNT_INLINE GmVec3 PointInTakeoffFrame(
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

template <class Math>
FV_STUNT_INLINE std::uint32_t RotationCount(
        float rotation,
        bool badLanding) {
    const float magnitude = fabsf(rotation);
    return static_cast<std::uint32_t>(
            badLanding ? Math::Divide(magnitude, Pi)
                       : Math::Divide(magnitude + HalfPi, Pi));
}

template <class State>
FV_STUNT_INLINE void Reset(State &race) {
    race.stuntRotation = {};
    race.stuntTakeoffTick = UINT32_MAX;
    race.stuntLandingTick = UINT32_MAX;
    race.stuntInProgress = false;
    race.stuntMasterJump = false;
    race.stuntBadLanding = false;
    race.stuntLandingDirection = 0.0f;
    if (race.stuntLocationHistorySize != 0u) {
        race.stuntPreviousLocation = race.stuntLocationHistory[0];
    } else if (race.replayStuntStateAvailable) {
        race.stuntPreviousLocation =
                race.replayStuntState.vehicleLocation;
    } else {
        race.stuntPreviousLocation = IdentityIso();
    }
}

template <class State>
FV_STUNT_INLINE void PushInput(State &race) {
    CTrackManiaRace::ReplayStuntInputSnapshot snapshot;
    snapshot.tickTimeMs = race.replayStuntState.tickTimeMs;
    snapshot.lastChangeTimeMs =
            race.replayStuntState.inputLastChangeTimeMs;
    constexpr std::uint32_t Capacity = 32u;
    if (race.stuntInputHistorySize == Capacity) {
        for (std::uint32_t index = 1u; index < Capacity; ++index) {
            race.stuntInputHistory[index - 1u] =
                    race.stuntInputHistory[index];
        }
        race.stuntInputHistory[Capacity - 1u] = snapshot;
    } else {
        race.stuntInputHistory[race.stuntInputHistorySize++] = snapshot;
    }
}

template <class State>
FV_STUNT_INLINE void PushLocation(State &race) {
    constexpr std::uint32_t Capacity = 20u;
    if (race.stuntLocationHistorySize == Capacity) {
        for (std::uint32_t index = 1u; index < Capacity; ++index) {
            race.stuntLocationHistory[index - 1u] =
                    race.stuntLocationHistory[index];
        }
        race.stuntLocationHistory[Capacity - 1u] =
                race.replayStuntState.vehicleLocation;
    } else {
        race.stuntLocationHistory[race.stuntLocationHistorySize++] =
                race.replayStuntState.vehicleLocation;
    }
}

template <class State>
FV_STUNT_INLINE bool IsStuntTimeOver(
        const State &race,
        std::uint32_t tick) {
    if (race.replayStuntsRaceStartTimeMs == UINT32_MAX ||
        race.replayStuntsRaceStartTimeMs >= tick) {
        return false;
    }
    return race.replayStuntsTimeLimitMs <
           tick - race.replayStuntsRaceStartTimeMs;
}

template <class State>
FV_STUNT_INLINE bool IsMasterJump(
        const State &race,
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
    for (std::uint32_t index = race.stuntInputHistorySize;
         index != 0u; --index) {
        const auto candidate = race.stuntInputHistory[index - 1u];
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

template <class EventSink>
FV_STUNT_INLINE Status AppendEvent(
        EventSink &stuntEvents,
        std::uint32_t figure,
        std::uint32_t degree,
        std::uint32_t score,
        float bonus,
        bool straightLanding,
        bool reverseLanding,
        bool masterJump,
        std::uint32_t chain) {
    ReplayStuntEvent event{};
    event.figure = static_cast<EFigures>(figure);
    event.degree = degree;
    event.score = score;
    event.bonus = bonus;
    event.straightLanding = straightLanding;
    event.reverseLanding = reverseLanding;
    event.masterJump = masterJump;
    event.chain = chain;
    return stuntEvents.Append(event) ? Status::Success
                                     : Status::EventCapacityExceeded;
}

template <class Math, class State>
FV_STUNT_INLINE void UpdateRotation(State &race) {
    const GmMat3 relative = MultiplyByTranspose(
            race.replayStuntState.vehicleLocation.rotation,
            race.stuntPreviousLocation.rotation);
    const GmQuat quaternion = QuaternionFromMatrix<Math>(relative);
    float angle = 0.0f;
    GmVec3 axis{};
    QuaternionRotation<Math>(quaternion, angle, axis);
    race.stuntRotation.x += axis.x * angle;
    race.stuntRotation.y += axis.y * angle;
    race.stuntRotation.z += axis.z * angle;
    race.stuntPreviousLocation =
            race.replayStuntState.vehicleLocation;
}

template <class Math, class State, class EventSink>
FV_STUNT_INLINE Status Compute(
        State &race,
        EventSink &stuntEvents) {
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
            RotationCount<Math>(race.stuntRotation.x, race.stuntBadLanding);
    const std::uint32_t countY =
            RotationCount<Math>(race.stuntRotation.y, race.stuntBadLanding);
    const std::uint32_t countZ =
            RotationCount<Math>(race.stuntRotation.z, race.stuntBadLanding);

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
            Math::Divide(
                    static_cast<float>(race.stuntFigureScores[figure]) *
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
    race.stuntFigureScores[figure] += score;
    return Status::Success;
}

}  // namespace detail

template <class State, class EventSink>
FV_STUNT_INLINE void Configure(
        State &stunts, EventSink &events, bool enabled,
        std::uint32_t timeLimitMs) {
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
    events.Reset();
    detail::Reset(stunts);
}

template <class State>
FV_STUNT_INLINE void ApplyRespawnPenalty(State &race, std::uint32_t count = 1u) {
    if (!race.replayStuntsEnabled || count == 0u) return;
    // Multiple successful respawns before one physics tick cannot add a
    // history sample in between. Reset is idempotent and score saturates.
    const std::uint64_t penalty =
            static_cast<std::uint64_t>(detail::RespawnPenalty) * count;
    race.stuntsScore = penalty >= race.stuntsScore
            ? 0u : race.stuntsScore - static_cast<std::uint32_t>(penalty);
    detail::Reset(race);
}

template <class State, class EventSink>
FV_STUNT_INLINE Status ApplyTimePenalty(
        State &stunts, EventSink &events, std::uint32_t overtimeMs) {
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
            events, 34u, 0u, penalty, 0.0f,
            false, false, false, 0u);
}

template <class Math, class State, class EventSink>
FV_STUNT_INLINE Status UpdateState(
        State &race,
        EventSink &stuntEvents,
        const ReplayStuntSimulationState &state) {
    race.replayStuntState = state;
    race.replayStuntStateAvailable = true;
    if (state.raceStart) {
        race.replayStuntsRaceStartTimeMs = state.tickTimeMs;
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
    detail::PushInput(race);
    detail::PushLocation(race);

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
            const float speedMagnitude = Math::Sqrt(
                    race.replayStuntState.forwardSpeed *
                                    race.replayStuntState.forwardSpeed +
                            race.replayStuntState.sideSpeed *
                                    race.replayStuntState.sideSpeed);
            race.stuntLandingDirection =
                    speedMagnitude <= detail::LandingSpeedEpsilon
                            ? 0.0f
                            : Math::Atan2(
                                      Math::Divide(
                                              race.replayStuntState.sideSpeed,
                                              speedMagnitude),
                                      Math::Divide(
                                              race.replayStuntState.forwardSpeed,
                                              speedMagnitude));
            const Status status =
                    detail::Compute<Math>(race, stuntEvents);
            if (status != Status::Success) return status;
            detail::Reset(race);
        } else {
            race.stuntLandingTick = UINT32_MAX;
            const std::uint32_t masterStart =
                    race.stuntTakeoffTick + 100u;
            if (currentTick <= race.stuntTakeoffTick + 200u) {
                race.stuntMasterJump = true;
            } else if (race.stuntMasterJump) {
                race.stuntMasterJump = detail::IsMasterJump(
                        race, masterStart, currentTick - 100u);
            }
            detail::UpdateRotation<Math>(race);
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

}  // namespace forevervalidator::simulation::stunts

#undef FV_STUNT_INLINE
#endif
