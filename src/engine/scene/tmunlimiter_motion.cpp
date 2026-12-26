#include "engine/scene/tmunlimiter_motion.h"

#include <algorithm>

#include "engine/core/binary32_math.h"
#include "engine/scene/tmunlimiter_placement.h"
namespace {

// Which part of its keys a block has gone through after `part` of the period.
float WaveAt(TMUnlimiterMotion::Wave wave, float part) {
    switch (wave) {
    case TMUnlimiterMotion::Wave::Sine: {
        const float angle = Binary32::FromDouble(
                static_cast<double>(part) * 6.2831854820251465);
        const float half = CIsin(angle) * 0.5f;
        return half + 0.5f;
    }
    case TMUnlimiterMotion::Wave::Triangle: {
        const float twice = part * 2.0f;
        return part < 0.5f ? twice : 2.0f - twice;
    }
    case TMUnlimiterMotion::Wave::Square:
        return part < 0.5f ? 0.0f : 1.0f;
    case TMUnlimiterMotion::Wave::SawUp:
        break;
    case TMUnlimiterMotion::Wave::SawDown:
        return 1.0f - part;
    }
    return part;
}

float Between(float from, float to, float part) {
    const float distance = to - from;
    const float gone = distance * part;
    return gone + from;
}

GmVec3 Radians(const GmVec3 &degrees) {
    return {TMUnlimiterRadians(degrees.x), TMUnlimiterRadians(degrees.y),
            TMUnlimiterRadians(degrees.z)};
}

GmVec3 Between(const GmVec3 &from, const GmVec3 &to, float part) {
    return {Between(from.x, to.x, part), Between(from.y, to.y, part),
            Between(from.z, to.z, part)};
}

}  // namespace

GmIso4 TMUnlimiterMovedLocation(const TMUnlimiterMotion &motion,
                                const GmIso4 &placed,
                                std::uint32_t clockMs) {
    if (motion.keys.empty() || motion.keys.back().timeMs == 0u) return placed;
    const std::uint32_t periodMs = motion.keys.back().timeMs;
    const float period = Binary32::FromUnsignedInteger(periodMs);
    const float part =
            Binary32::FromUnsignedInteger(clockMs % periodMs) / period;
    const float wave = WaveAt(motion.wave, part);
    const std::uint32_t timeMs =
            Binary32::TruncateToUint32Modulo(wave * period);
    const auto next = std::find_if(
            motion.keys.begin(), motion.keys.end(),
            [timeMs](const TMUnlimiterMotion::Key &key) {
                return timeMs <= key.timeMs;
            });
    if (next == motion.keys.end()) return placed;
    // The way to the first key starts where the block was placed.
    const TMUnlimiterMotion::Key previous =
            next == motion.keys.begin() ? TMUnlimiterMotion::Key{}
                                        : *(next - 1);
    const float gone =
            next->timeMs == 0u
                    ? 1.0f
                    : Binary32::FromUnsignedInteger(timeMs - previous.timeMs) /
                              Binary32::FromUnsignedInteger(next->timeMs -
                                                            previous.timeMs);
    const GmVec3 angles =
            Between(Radians(previous.rotation), Radians(next->rotation), gone);

    GmIso4 location = placed;
    GmIso4 step;
    step.SetIdentity();
    step.SetTranslation(Between(previous.position, next->position, gone));
    location.LeftMult(step);
    step.SetIdentity();
    step.RotateX(angles.x);
    location.LeftMult(step);
    step.SetIdentity();
    step.RotateY(angles.y);
    location.LeftMult(step);
    step.SetIdentity();
    step.RotateZ(angles.z);
    location.LeftMult(step);
    return location;
}
