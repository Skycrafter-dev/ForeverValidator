#ifndef REPLAY_GHOST_TRAJECTORY_H
#define REPLAY_GHOST_TRAJECTORY_H

#include <stddef.h>
#include <stdint.h>

#include <algorithm>
#include <limits>
#include <utility>
#include <vector>

#include "engine/core/finite_values.h"
enum class ReplayGhostTrajectoryCreateResult {
    Success,
    MissingOutput,
    InvalidFixedStep,
    InvalidTimes,
    TimestampOutOfRange,
    NonFinitePosition,
};

class ReplayGhostTrajectory {
public:
    ReplayGhostTrajectory() = default;

    static ReplayGhostTrajectoryCreateResult CreateFixedStep(
            uint32_t fixedStepMs,
            std::vector<GmVec3> positions,
            ReplayGhostTrajectory *out) {
        if (out == nullptr) {
            return ReplayGhostTrajectoryCreateResult::MissingOutput;
        }
        if (!positions.empty()) {
            if (fixedStepMs == 0u ||
                fixedStepMs > static_cast<uint32_t>(
                        std::numeric_limits<int32_t>::max())) {
                return ReplayGhostTrajectoryCreateResult::InvalidFixedStep;
            }
            const size_t lastSampleIndex = positions.size() - 1u;
            const size_t lastTimeLimit = static_cast<size_t>(
                    std::numeric_limits<int32_t>::max());
            if (lastSampleIndex > lastTimeLimit / fixedStepMs) {
                return ReplayGhostTrajectoryCreateResult::TimestampOutOfRange;
            }
            for (const GmVec3 &position : positions) {
                if (!FiniteValues::IsFinite(position)) {
                    return ReplayGhostTrajectoryCreateResult::NonFinitePosition;
                }
            }
        }

        ReplayGhostTrajectory trajectory;
        trajectory.fixedStepMs_ = fixedStepMs;
        trajectory.positions_ = std::move(positions);
        *out = std::move(trajectory);
        return ReplayGhostTrajectoryCreateResult::Success;
    }

    // Samples that each have a time of their own, in ascending order.
    static ReplayGhostTrajectoryCreateResult CreateTimed(
            std::vector<uint32_t> timesMs,
            std::vector<GmVec3> positions,
            ReplayGhostTrajectory *out) {
        if (out == nullptr) {
            return ReplayGhostTrajectoryCreateResult::MissingOutput;
        }
        if (timesMs.size() != positions.size() ||
            std::adjacent_find(timesMs.begin(), timesMs.end(),
                               [](uint32_t left, uint32_t right) {
                                   return left >= right;
                               }) != timesMs.end()) {
            return ReplayGhostTrajectoryCreateResult::InvalidTimes;
        }
        if (!timesMs.empty() &&
            timesMs.back() > static_cast<uint32_t>(
                    std::numeric_limits<int32_t>::max())) {
            return ReplayGhostTrajectoryCreateResult::TimestampOutOfRange;
        }
        for (const GmVec3 &position : positions) {
            if (!FiniteValues::IsFinite(position)) {
                return ReplayGhostTrajectoryCreateResult::NonFinitePosition;
            }
        }
        ReplayGhostTrajectory trajectory;
        trajectory.timesMs_ = std::move(timesMs);
        trajectory.positions_ = std::move(positions);
        *out = std::move(trajectory);
        return ReplayGhostTrajectoryCreateResult::Success;
    }

    bool HasOwnTimes() const {
        return !timesMs_.empty();
    }

    // The samples from `clockMs` on, as if they began then. For samples with
    // times of their own.
    ReplayGhostTrajectory From(uint32_t clockMs) const {
        const size_t first = static_cast<size_t>(
                std::lower_bound(timesMs_.begin(), timesMs_.end(), clockMs) -
                timesMs_.begin());
        ReplayGhostTrajectory trajectory;
        for (size_t index = first; index < timesMs_.size(); ++index) {
            trajectory.timesMs_.push_back(timesMs_[index] - clockMs);
            trajectory.positions_.push_back(positions_[index]);
        }
        return trajectory;
    }

    // 0 for samples with times of their own.
    uint32_t FixedStepMs() const {
        return fixedStepMs_;
    }

    size_t SampleCount() const {
        return positions_.size();
    }

    bool Empty() const {
        return positions_.empty();
    }

    size_t SampleTimeMs(size_t sampleIndex) const {
        return timesMs_.empty()
                       ? sampleIndex * static_cast<size_t>(fixedStepMs_)
                       : static_cast<size_t>(timesMs_[sampleIndex]);
    }

    const GmVec3 &PositionAt(size_t sampleIndex) const {
        return positions_[sampleIndex];
    }

    size_t CountThrough(int32_t inclusiveTimeMs) const {
        if (inclusiveTimeMs < 0) {
            return SampleCount();
        }
        if (positions_.empty()) {
            return 0u;
        }
        if (!timesMs_.empty()) {
            return static_cast<size_t>(
                    std::upper_bound(timesMs_.begin(), timesMs_.end(),
                                     static_cast<uint32_t>(inclusiveTimeMs)) -
                    timesMs_.begin());
        }
        const size_t samplesThroughTime =
                static_cast<size_t>(inclusiveTimeMs) / fixedStepMs_ + 1u;
        return samplesThroughTime < positions_.size()
                       ? samplesThroughTime
                       : positions_.size();
    }

private:
    uint32_t fixedStepMs_ = 0u;
    std::vector<uint32_t> timesMs_;  // empty with a fixed step
    std::vector<GmVec3> positions_;
};

#endif
