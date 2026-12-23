#ifndef FOREVERVALIDATOR_TWIN_STUNT_TICK_H
#define FOREVERVALIDATOR_TWIN_STUNT_TICK_H

#include <cmath>
#include <cstdint>

#include "engine/game/trackmania_race.h"
#include "twin/model/tw_state.h"
#include "twin/model/vec3.h"

#if defined(__CUDACC__) || defined(__HIPCC__)
#define FV_TWIN_STUNT_INLINE __device__ inline
#else
#define FV_TWIN_STUNT_INLINE inline
#endif

namespace tw::stunts {

// Preserved separately from TwinControl: the same packed controls can be
// produced by different steering events, which may change the master jump.
struct TickInputs {
    std::uint32_t tickTimeMs = 0u;
    std::uint32_t periodMs = 0u;
    std::uint32_t inputLastChangeTimeMs[6] = {};
    bool raceStart = false;
    bool recordedFinish = false;
};

struct TickContacts {
    std::uint32_t wheels = 0u;
    std::uint32_t body = 0u;
    float bodyNormal[3] = {};
    std::uint32_t executedRespawns = 0u;
};

template <class Math>
FV_TWIN_STUNT_INLINE float BodyAngle(float tangent, float up) {
    constexpr float epsilonSquared = 1.0e-10f;
    constexpr float pi = 3.1415927410125732f;
    const float squared = tangent * tangent + up * up;
    if (squared > epsilonSquared) {
        const float k = Math::Divide(1.0f, Math::Sqrt(squared));
        tangent *= k;
        up *= k;
    }
    return Math::Divide(fabsf(Math::Atan2(fabsf(tangent), -up)), pi);
}

// Equivalent sampling phase to the exact Stunts adapter, with the
// committed native Twin physics data instead of FV's physics history.
// Body normals are summed in the car frame by collision response and
// negated by FV's AfterContacts feedback. Do not infer this from synthetic
// wheel springs, an interpolated view, or earlier discarded substeps.
template <class Math>
FV_TWIN_STUNT_INLINE ReplayStuntSimulationState MakeSample(const model::TwinState &s,
        const TickContacts &contacts, const TickInputs &inputs) {
    ReplayStuntSimulationState out{};
    out.tickTimeMs = inputs.tickTimeMs;
    out.inputQueryTimeOffsetMs = inputs.periodMs;
    out.raceStart = inputs.raceStart;
    out.finishRace = inputs.recordedFinish;
    const auto axes = model::rot_from_quat(s.quat);
    out.vehicleLocation = {{{axes.c0.x, axes.c0.y, axes.c0.z},
                            {axes.c1.x, axes.c1.y, axes.c1.z},
                            {axes.c2.x, axes.c2.y, axes.c2.z}},
                           {s.pos[0], s.pos[1], s.pos[2]}};
    const auto localSpeed = model::mul_t(axes, model::v3(s.vel));
    out.forwardSpeed = localSpeed.z;
    out.sideSpeed = localSpeed.x;
    out.hasWheelContact = contacts.wheels != 0u;
    out.hasBodyContact = contacts.body != 0u;
    out.noGroundFrictionGuard = s.inWater != 0u;
    if (out.hasBodyContact) {
        auto n = model::v3(contacts.bodyNormal);
        const float squared = model::len2(n);
        if (squared > 1.0e-10f) n = n * Math::Divide(1.0f, Math::Sqrt(squared));
        n = n * -1.0f;
        out.bodyContactHorizontalAngle = BodyAngle<Math>(n.x, n.y);
        out.bodyContactVerticalAngle = BodyAngle<Math>(n.z, n.y);
    }
    for (std::uint32_t i = 0u; i < 6u; ++i)
        out.inputLastChangeTimeMs[i] = inputs.inputLastChangeTimeMs[i];
    return out;
}

}  // namespace tw::stunts

#undef FV_TWIN_STUNT_INLINE
#endif
