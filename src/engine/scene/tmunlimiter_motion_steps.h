#ifndef TMNF_TMUNLIMITER_MOTION_STEPS_H
#define TMNF_TMUNLIMITER_MOTION_STEPS_H

#include <cstdint>

#include "engine/core/gm_types.h"

#if defined(__CUDACC__) || defined(__HIPCC__)
#define FV_MOTION_HD __host__ __device__
#else
#define FV_MOTION_HD
#endif

// Where a moving block is (TMUnlimiterMovedLocation), for every engine: the
// same code runs on the processor and on graphics cards. `Math` gives an
// engine's own exact Sin, Cos, Divide, FromDouble, FromUnsignedInteger and
// TruncateToUint32Modulo.
namespace tmunlimiter_motion {

// A key of TMUnlimiterMotion with its turn in radians.
struct Key {
    std::uint32_t timeMs = 0u;
    GmVec3 position{0.0f, 0.0f, 0.0f};
    GmVec3 angles{0.0f, 0.0f, 0.0f};
};

struct Keys {
    const Key *keys = nullptr;
    std::uint32_t count = 0u;
    std::uint32_t wave = 0u;  // TMUnlimiterMotion::Wave
};

FV_MOTION_HD inline GmVec3 Turned(const GmMat3 &matrix, const GmVec3 &value) {
    return {(matrix.basisX.x * value.x + matrix.basisY.x * value.y) +
                    matrix.basisZ.x * value.z,
            (matrix.basisX.y * value.x + matrix.basisY.y * value.y) +
                    matrix.basisZ.y * value.z,
            (matrix.basisX.z * value.x + matrix.basisY.z * value.y) +
                    matrix.basisZ.z * value.z};
}

// GmIso4::SetMult
FV_MOTION_HD inline GmIso4 Compose(const GmIso4 &first, const GmIso4 &second) {
    const GmVec3 turned = Turned(second.rotation, first.translation);
    return {{Turned(second.rotation, first.rotation.basisX),
             Turned(second.rotation, first.rotation.basisY),
             Turned(second.rotation, first.rotation.basisZ)},
            {turned.x + second.translation.x, turned.y + second.translation.y,
             turned.z + second.translation.z}};
}

// What takes a part's points from where the map places them to where it is now.
FV_MOTION_HD inline GmIso4 FromRest(const GmIso4 &rest, const GmIso4 &now) {
    const GmMat3 &axes = rest.rotation;
    GmIso4 moved{};
    moved.rotation.basisX = Turned(
            now.rotation, {axes.basisX.x, axes.basisY.x, axes.basisZ.x});
    moved.rotation.basisY = Turned(
            now.rotation, {axes.basisX.y, axes.basisY.y, axes.basisZ.y});
    moved.rotation.basisZ = Turned(
            now.rotation, {axes.basisX.z, axes.basisY.z, axes.basisZ.z});
    const GmVec3 turned = Turned(moved.rotation, rest.translation);
    moved.translation = {now.translation.x - turned.x,
                         now.translation.y - turned.y,
                         now.translation.z - turned.z};
    return moved;
}

FV_MOTION_HD inline GmIso4 Identity() {
    return {{{1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, {0.0f, 0.0f, 1.0f}},
            {0.0f, 0.0f, 0.0f}};
}

// GmMat3::RotateX, RotateY and RotateZ: two rows of the matrix.
FV_MOTION_HD inline void TurnRows(float &x1, float &y1, float &z1, float &x2,
                                  float &y2, float &z2, float cosine,
                                  float sine) {
    const auto turn = [cosine, sine](float &first, float &second) {
        const float a = first;
        const float b = second;
        first = a * cosine + b * sine;
        second = a * -sine + b * cosine;
    };
    turn(x1, x2);
    turn(y1, y2);
    turn(z1, z2);
}

FV_MOTION_HD inline float Between(float from, float to, float part) {
    const float distance = to - from;
    const float gone = distance * part;
    return gone + from;
}

FV_MOTION_HD inline GmVec3 Between(const GmVec3 &from, const GmVec3 &to,
                                   float part) {
    return {Between(from.x, to.x, part), Between(from.y, to.y, part),
            Between(from.z, to.z, part)};
}

// Which part of its keys a block has gone through after `part` of the period.
template <typename Math>
FV_MOTION_HD inline float WaveAt(std::uint32_t wave, float part) {
    switch (wave) {
    case 0u: {  // Sine
        const float angle = Math::FromDouble(
                static_cast<double>(part) * 6.2831854820251465);
        const float half = Math::Sin(angle) * 0.5f;
        return half + 0.5f;
    }
    case 1u: {  // Triangle
        const float twice = part * 2.0f;
        return part < 0.5f ? twice : 2.0f - twice;
    }
    case 2u:  // Square
        return part < 0.5f ? 0.0f : 1.0f;
    case 4u:  // SawDown
        return 1.0f - part;
    default:  // SawUp
        return part;
    }
}

template <typename Math>
FV_MOTION_HD inline GmIso4 MovedLocation(const Keys &motion,
                                         const GmIso4 &placed,
                                         std::uint32_t clockMs) {
    if (motion.count == 0u || motion.keys[motion.count - 1u].timeMs == 0u) {
        return placed;
    }
    const std::uint32_t periodMs = motion.keys[motion.count - 1u].timeMs;
    const float period = Math::FromUnsignedInteger(periodMs);
    const float part = Math::Divide(
            Math::FromUnsignedInteger(clockMs % periodMs), period);
    const float wave = WaveAt<Math>(motion.wave, part);
    const std::uint32_t timeMs = Math::TruncateToUint32Modulo(wave * period);
    // The first key that is not over yet.
    std::uint32_t next = 0u;
    std::uint32_t end = motion.count;
    while (next < end) {
        const std::uint32_t middle = next + (end - next) / 2u;
        if (timeMs <= motion.keys[middle].timeMs) {
            end = middle;
        } else {
            next = middle + 1u;
        }
    }
    if (next == motion.count) return placed;
    const Key &to = motion.keys[next];
    // The way to the first key starts where the block was placed.
    const Key from = next == 0u ? Key{} : motion.keys[next - 1u];
    const float gone =
            to.timeMs == 0u
                    ? 1.0f
                    : Math::Divide(
                              Math::FromUnsignedInteger(timeMs - from.timeMs),
                              Math::FromUnsignedInteger(to.timeMs -
                                                        from.timeMs));
    const GmVec3 angles = Between(from.angles, to.angles, gone);

    GmIso4 step = Identity();
    step.translation = Between(from.position, to.position, gone);
    GmIso4 location = Compose(step, placed);
    step = Identity();
    GmMat3 &turn = step.rotation;
    TurnRows(turn.basisX.y, turn.basisY.y, turn.basisZ.y, turn.basisX.z,
             turn.basisY.z, turn.basisZ.z, Math::Cos(angles.x),
             -Math::Sin(angles.x));
    location = Compose(step, location);
    step = Identity();
    TurnRows(turn.basisX.x, turn.basisY.x, turn.basisZ.x, turn.basisX.z,
             turn.basisY.z, turn.basisZ.z, Math::Cos(angles.y),
             Math::Sin(angles.y));
    location = Compose(step, location);
    step = Identity();
    TurnRows(turn.basisX.x, turn.basisY.x, turn.basisZ.x, turn.basisX.y,
             turn.basisY.y, turn.basisZ.y, Math::Cos(angles.z),
             -Math::Sin(angles.z));
    return Compose(step, location);
}

}  // namespace tmunlimiter_motion

#endif
