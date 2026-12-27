#include "engine/scene/tmunlimiter_motion.h"

#include "engine/core/binary32_math.h"
#include "engine/scene/tmunlimiter_placement.h"
namespace {

struct EngineMath {
    static float Sin(float value) { return CIsin(value); }
    static float Cos(float value) { return CIcos(value); }
    static float Divide(float above, float below) { return above / below; }
    static float FromDouble(double value) {
        return Binary32::FromDouble(value);
    }
    static float FromUnsignedInteger(std::uint32_t value) {
        return Binary32::FromUnsignedInteger(value);
    }
    static std::uint32_t TruncateToUint32Modulo(float value) {
        return Binary32::TruncateToUint32Modulo(value);
    }
};

}  // namespace

std::vector<tmunlimiter_motion::Key> TMUnlimiterMotionKeys(
        const TMUnlimiterMotion &motion) {
    std::vector<tmunlimiter_motion::Key> keys;
    keys.reserve(motion.keys.size());
    for (const TMUnlimiterMotion::Key &key : motion.keys) {
        keys.push_back({key.timeMs, key.position,
                        {TMUnlimiterRadians(key.rotation.x),
                         TMUnlimiterRadians(key.rotation.y),
                         TMUnlimiterRadians(key.rotation.z)}});
    }
    return keys;
}

GmIso4 TMUnlimiterMovedLocation(const tmunlimiter_motion::Keys &motion,
                                const GmIso4 &placed,
                                std::uint32_t clockMs) {
    return tmunlimiter_motion::MovedLocation<EngineMath>(motion, placed,
                                                         clockMs);
}

GmIso4 TMUnlimiterMovedLocation(
        const std::vector<tmunlimiter_motion::Key> &keys,
        TMUnlimiterMotion::Wave wave,
        const GmIso4 &placed,
        std::uint32_t clockMs) {
    return TMUnlimiterMovedLocation(
            tmunlimiter_motion::Keys{keys.data(), static_cast<std::uint32_t>(keys.size()),
             static_cast<std::uint32_t>(wave)},
            placed, clockMs);
}

GmIso4 TMUnlimiterMovedLocation(const TMUnlimiterMotion &motion,
                                const GmIso4 &placed,
                                std::uint32_t clockMs) {
    return TMUnlimiterMovedLocation(TMUnlimiterMotionKeys(motion), motion.wave,
                                    placed, clockMs);
}
