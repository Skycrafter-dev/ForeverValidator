// Twin: the MediaTracker clips and triggers of a TMUnlimiter map, which change the car during the race
// (engine/game/race_clip_steps.h: the same steps as FV's engines). A car that a map can bring into N states ("setups")
// has N CarForceConsts; TwinState::raceClips says which one it has now. A map without clips has none of this
// (TwinRaceClips pointers are null) and one CarForceConsts.
#ifndef TW_RACE_CLIP_CARS_H
#define TW_RACE_CLIP_CARS_H

#include <cstdint>
#include <cstring>

#include "car_force_consts.h"
#include "engine/game/race_clip_steps.h"
#include "forces_io.h"
#include "moving_blocks.h"
#include "tw_race.h"
#include "tw_state.h"
#include "vec3.h"

namespace tw::collide {
struct CarShapes;
}

namespace tw::model {

struct TwinRaceClips {
    const CarForceConsts *cars = nullptr;   // one a setup: the cars of fv::RaceClipCars, which has a few more
                                            // than FV's plan has setups when the body does not follow a setup at once
    RaceClipTables tables{};
    // One a setup when they change the car's size or the car, else null: its collision shapes (the host's, on a device too) and
    // how many times as large it is.
    const collide::CarShapes *shapes = nullptr;
    const float *scales = nullptr;
    const std::uint32_t *afterRespawn = nullptr;   // the setup that a respawn brings each to; null: always the first
    // Triggers put other car models in place of the Stadium car, else null: which one (RaceCarSetup::car) each setup is of,
    // and [setup * MaximumRaceCars + model] how high above its origin a model's centre of mass is when it comes back
    // (of the setup's own model: now).
    const std::uint8_t *models = nullptr;
    const float *centreHeights = nullptr;
    std::uint32_t raceClockMs = 0u;         // TwRaceMap::raceClockMs
    std::uint32_t magnets = 0u;             // one of the cars at least has them
    std::uint32_t waitsForStart = 0u;       // triggers: nothing before the race start, and once right before its first step
    std::uint32_t resetsBeforeRespawn = 0u; // the car's own setup comes back before the game resets it, else after
    const MovingBlocks *blocks = nullptr;   // null: none moves
    std::uint32_t carCount = 0u, clipCount = 0u, boxGroupCount = 0u, groupCount = 0u, carChangeCount = 0u;   // the arrays' sizes, for a copy
    std::uint32_t scriptByteCount = 0u;
};

// The clips change nothing but the car's setup and size: no other car, none that is not geared, no magnets, no blocks that
// move, no scripts. The functions below with kOnlySetups leave the rest out, for such a map only (the GPU's lanes have a
// kernel for them). On the processor: reads the cars.
inline bool OnlySetups(const TwinRaceClips &clips) {
    if (clips.models != nullptr || clips.carChangeCount != 0u || clips.magnets != 0u || clips.blocks != nullptr || clips.scriptByteCount != 0u) return false;
    for (std::uint32_t i = 0u; i < clips.carCount; ++i)
        if (clips.cars[i].older != kGeared) return false;
    return true;
}

// What a clip step reads and changes of a car.
struct RaceClipCar {
    float pos[3], vel[3], spin[3];
    M3 rot;
    std::uint32_t tickMs, raceStartMs;
    bool contact;                  // any wheel
    std::uint32_t groundedPrev;    // TwinState::groundedPrev
    std::uint32_t magnetPull;      // TwinState::magnetPull
    std::uint32_t freewheel;       // TwinState::freewheel
    bool replaced;                 // out: another car model took its place (StartOtherCar has to follow)
    bool placed;                   // out: a script or another car model changed pos
};

// ---- magnets: the car falls along its own up axis --------------------------------------------------------------------
// As the game drew the car when the tick before ended: where that tick started. TwinState::magnetPull keeps that up axis
// from one tick to the next (two octahedral coordinates of 15 bits, 1e-4 rad) and whether the pull followed the speed;
// 0: the magnets do not pull yet, the gravity is the setup's.
constexpr std::uint32_t kPullPresent = 1u << 31, kPullStrong = 1u << 30;

TW_HD inline std::uint32_t PackPull(const V3 &up, bool strong) {
    const float size = fabsf_(up.x) + fabsf_(up.y) + fabsf_(up.z);
    float a = up.x / size, b = up.z / size;
    if (up.y < 0.0f) {   // the lower half, folded out over the corners
        const float x = a, z = b;
        a = (1.0f - fabsf_(z)) * (x < 0.0f ? -1.0f : 1.0f);
        b = (1.0f - fabsf_(x)) * (z < 0.0f ? -1.0f : 1.0f);
    }
    const auto bits = [](float v) { return static_cast<std::uint32_t>((v + 1.0f) * 16383.0f + 0.5f) & 0x7fffu; };
    return kPullPresent | (strong ? kPullStrong : 0u) | bits(a) << 15 | bits(b);
}
TW_HD inline V3 UnpackPull(std::uint32_t pull) {
    const auto value = [](std::uint32_t bits) { return static_cast<float>(static_cast<int>(bits & 0x7fffu) - 16383) / 16383.0f; };
    float a = value(pull >> 15), b = value(pull);
    const float y = 1.0f - fabsf_(a) - fabsf_(b);
    if (y < 0.0f) {
        const float x = a, z = b;
        a = (1.0f - fabsf_(z)) * (x < 0.0f ? -1.0f : 1.0f);
        b = (1.0f - fabsf_(x)) * (z < 0.0f ? -1.0f : 1.0f);
    }
    const float size = 1.0f / tw::math::sqrt(a * a + y * y + b * b);
    return v3(a * size, y * size, b * size);
}

// CarTickIn::gravity once the tick's transitions are done, and the pull after this tick. `rot`: the car's rotation.
TW_HD inline void PullByMagnets(const CarForceConsts &k, TwinState &s, const M3 &rot, CarTickIn &in) {
    if ((k.changes & kCarMagnets) == 0u) return;
    GmVec3 g{k.gravity[0], k.gravity[1], k.gravity[2]};
    if (s.magnetPull != 0u) {
        const V3 up = UnpackPull(s.magnetPull);
        GmMat3 car{};
        car.basisY = {up.x, up.y, up.z};
        g = race_clips::MagnetGravity(car, (s.magnetPull & kPullStrong) != 0u, s.localSpeedPrev[2], k.linearSpeedCap, false);
    }
    in.gravity[0] = g.x;
    in.gravity[1] = g.y;
    in.gravity[2] = g.z;
    // (nothing changes the gravity after the finish)
    if (s.raceCompleted == 0u) s.magnetPull = PackPull(rot.c1, (k.changes & kCarStrongMagnets) != 0u);
}

// RaceClipState has no room for RaceClipProgress::distance of its own. On the few maps whose scripts ask for it it stands in the
// upper half of `started` (CompileRaceClipCars checks that the clips do not use that).
TW_HD inline RaceClipProgress ProgressOf(const TwinRaceClips &clips, const RaceClipState &s) {
    RaceClipProgress p;
    p.setup = s.setup;
    p.lastClip = static_cast<std::int32_t>(s.lastClip) - 1;
    p.started = 0u;
    for (int i = 3; i >= 0; --i) p.started = (p.started << 16) | s.started[i];
    p.crossing = s.crossing;
    p.waited = s.waited;
    if (clips.tables.countsDistance) {
        std::memcpy(&p.distance, &s.started[2], sizeof p.distance);
        p.started &= 0xffffffffu;
    }
    return p;
}
TW_HD inline void SetProgress(const TwinRaceClips &clips, RaceClipState &s, const RaceClipProgress &p) {
    s.setup = static_cast<std::uint16_t>(p.setup);
    s.lastClip = static_cast<std::uint16_t>(p.lastClip + 1);
    for (int i = 0; i < 4; ++i) s.started[i] = static_cast<std::uint16_t>(p.started >> (16 * i));
    s.crossing = p.crossing;
    s.waited = static_cast<std::uint8_t>(p.waited);
    if (clips.tables.countsDistance) std::memcpy(&s.started[2], &p.distance, sizeof p.distance);
}

// The body's force scale and linear damping with a car's constants.
TW_HD inline void Feedback(const CarForceConsts &k, bool grounded, float *scale, float *damping) {
    *scale = grounded ? k.fsGrounded : k.fsAirborne;
    *damping = grounded ? 0.0f : k.ldsAirborne;
}
// CarTickIn::oldScale / oldDamping, once the tick's transitions are done.
TW_HD inline void SetOldFeedback(const TwinRaceClips &clips, const TwinState &s, CarTickIn &in) {
    const std::uint32_t prev = s.groundedPrev;
    const std::uint32_t setup = (prev & kOldFeedback) != 0u ? s.raceClips.oldSetup : s.raceClips.setup;
    Feedback(clips.cars[setup], (prev & 1u) != 0u, &in.oldScale, &in.oldDamping);
}

// What is left of a car whose place another one took (RaceClipCar::replaced): ReplayVehicleSimulation::ChangeCar.
TW_HD inline void StartOtherCar(const TwinRaceClips &clips, TwinState &s) {
    const std::uint8_t freewheel = s.freewheel;   // (what the clips made of it)
    race::TwVehicleReset(s, clips.cars[s.raceClips.setup].restAbsorb, clips.raceClockMs);
    s.freewheel = freewheel;
    s.speedBlocked = 0u;
    s.speedBlocked2 = 0u;
    s.brnBaseRadius = 1.0f;
    s.brnTargetRadius = 2.0f;
}

// The controls of a tick, which a car that has just come does not get. Before SetOldFeedback's tick is stepped.
TW_HD inline void MissControls(const TwinState &s, CarTickIn &in) {
    if ((s.groundedPrev & kMissesControls) == 0u) return;
    in.gas = 0.0f;
    in.brake = 0.0f;
    in.steer = 0.0f;
}

// ReplayVehicleSimulation::RunRaceClips for a car whose race is not completed. True: `car` changed (vel, spin, groundedPrev,
// magnetPull, freewheel, and pos if `placed`).
template <bool kOnlySetups = false>
TW_HD inline bool RunRaceClips(const TwinRaceClips &clips, RaceClipState &state, RaceClipCar &car) {
    if (clips.clipCount == 0u && clips.groupCount == 0u) return false;   // (a map whose blocks move)
    if (clips.waitsForStart != 0u && state.raceStarted == 0u) return false;
    const std::uint32_t raceTimeMs =
            state.raceStarted != 0u && car.tickMs > car.raceStartMs ? car.tickMs - car.raceStartMs : 0u;
    const M3 &R = car.rot;
    GmIso4 pose;
    pose.rotation.basisX = {R.c0.x, R.c0.y, R.c0.z};
    pose.rotation.basisY = {R.c1.x, R.c1.y, R.c1.z};
    pose.rotation.basisZ = {R.c2.x, R.c2.y, R.c2.z};
    pose.translation = {car.pos[0], car.pos[1], car.pos[2]};
    RaceClipBody body;
    body.position = pose.translation;
    body.speed = {car.vel[0], car.vel[1], car.vel[2]};
    body.spin = {car.spin[0], car.spin[1], car.spin[2]};
    const float speedKmh = race_clips::Dot(pose.rotation.basisZ, body.speed) * 3.6f;
    const std::uint16_t before = state.setup;
    RaceClipProgress progress = ProgressOf(clips, state);
#if defined(__HIPCC__)
    constexpr bool kCarsChange = true;   // AMD keeps the form its speed was measured with
#else
    constexpr bool kCarsChange = !kOnlySetups;
#endif
    const RaceCarUpdate update = AdvanceRaceClips<!kOnlySetups, kCarsChange>(clips.tables, pose, speedKmh, raceTimeMs, progress, body);
    SetProgress(clips, state, progress);
    car.replaced = false;
    car.placed = !kOnlySetups && (body.position.x != car.pos[0] || body.position.y != car.pos[1] || body.position.z != car.pos[2]);
    car.pos[0] = body.position.x;
    car.pos[1] = body.position.y;
    car.pos[2] = body.position.z;
    if (!kOnlySetups && clips.models != nullptr) {
        // The mod raises the car by the centre of mass of each one that comes.
        std::uint32_t model = clips.models[before];
        float raised = 0.0f;
        for (std::uint32_t i = 0u; i < update.carChangeCount; ++i) {
            if (update.carChanges[i] == model) continue;
            model = update.carChanges[i];
            raised = raised + clips.centreHeights[before * MaximumRaceCars + model];
            car.replaced = true;
        }
        if (car.replaced) {
            car.placed = true;
            car.freewheel = 0u;
            car.pos[0] = car.pos[0] + R.c1.x * raised;
            car.pos[1] = car.pos[1] + R.c1.y * raised;
            car.pos[2] = car.pos[2] + R.c1.z * raised;
            car.contact = false;
        }
    }
    const bool moved = body.speed.x != car.vel[0] || body.speed.y != car.vel[1] || body.speed.z != car.vel[2] ||
                       body.spin.x != car.spin[0] || body.spin.y != car.spin[1] || body.spin.z != car.spin[2];
    car.vel[0] = body.speed.x;
    car.vel[1] = body.speed.y;
    car.vel[2] = body.speed.z;
    car.spin[0] = body.spin.x;
    car.spin[1] = body.spin.y;
    car.spin[2] = body.spin.z;
    const std::uint32_t pull = car.magnetPull;
    if (!kOnlySetups && (clips.cars[state.setup].changes & kCarMagnets) == 0u) car.magnetPull = 0u;
    // Mass, centre, inertia and the engine's limit come with the setup: only CSceneVehicleCar::UpdateBodyFromTuning
    // changes them (CompileRaceClipCars checks it). The pair of force scale and damping follows the wheels' contacts of
    // this moment then, and else stays what it was until the car's next forces.
    const std::uint32_t prev = car.groundedPrev;
    if (update.body != RaceCarUpdate::NoBody) {
        car.groundedPrev = car.contact || update.bodyAsOnGround ? 1u : 0u;
        if (update.body != state.setup) {   // changed again since, which the body has not taken yet
            state.oldSetup = static_cast<std::uint16_t>(update.body);
            car.groundedPrev |= kOldFeedback;
        }
    } else if (state.setup != before && (prev & kOldFeedback) == 0u) {
        const bool grounded = (prev & 1u) != 0u;
        float oldScale, oldDamping, scale, damping;
        Feedback(clips.cars[before], grounded, &oldScale, &oldDamping);
        Feedback(clips.cars[state.setup], grounded, &scale, &damping);
        if (oldScale != scale || oldDamping != damping) {
            state.oldSetup = before;
            car.groundedPrev = prev | kOldFeedback;
        }
    }
    if (!kOnlySetups && update.carChangeCount != 0u) car.groundedPrev |= kMissesControls;
    const std::uint32_t freewheel = car.freewheel;
    if (update.freeWheeling != ERaceCarFreeWheeling::Stays)
        car.freewheel = update.freeWheeling == ERaceCarFreeWheeling::Starts ? 1u : 0u;
    return moved || car.placed || car.groundedPrev != prev || car.magnetPull != pull || car.freewheel != freewheel;
}

// rot: the car's rotation (race::TwBodyRot).
template <bool kOnlySetups = false>
TW_HD inline void RunRaceClips(const TwinRaceClips &clips, TwinState &s, const M3 &rot) {
    if (s.raceCompleted != 0u) return;
    RaceClipCar car;
    for (int i = 0; i < 3; ++i) car.pos[i] = s.pos[i];
    car.rot = rot;
    for (int i = 0; i < 3; ++i) car.vel[i] = s.vel[i];
    for (int i = 0; i < 3; ++i) car.spin[i] = s.angVel[i];
    car.tickMs = s.tickMs;
    car.raceStartMs = s.trbRouletteOriginMs;   // the race-start reset sets it, nothing else does
    car.contact = (s.contact[0] | s.contact[1] | s.contact[2] | s.contact[3]) != 0u;
    car.groundedPrev = s.groundedPrev;
    car.magnetPull = s.magnetPull;
    car.freewheel = s.freewheel;
    if (!RunRaceClips<kOnlySetups>(clips, s.raceClips, car)) return;
    for (int i = 0; i < 3; ++i) s.vel[i] = car.vel[i];
    for (int i = 0; i < 3; ++i) s.angVel[i] = car.spin[i];
    s.groundedPrev = static_cast<std::uint8_t>(car.groundedPrev);
    s.magnetPull = car.magnetPull;
    s.freewheel = static_cast<std::uint8_t>(car.freewheel);
    if (kOnlySetups || !car.placed) return;
    for (int i = 0; i < 3; ++i) s.pos[i] = car.pos[i];
    if (car.replaced) StartOtherCar(clips, s);
}

// The map's blocks after a tick (after RunRaceClips; of a completed race too).
TW_HD inline void MoveBlocks(const TwinRaceClips &clips, RaceClipState &state, std::uint32_t tickMs, std::uint32_t raceStartMs) {
    if (clips.blocks != nullptr)
        state.blockTicks = BlockTicksOf(*clips.blocks, BlockClockAfterTick(*clips.blocks, BlockClockOf(*clips.blocks, state.blockTicks), tickMs,
                                                                           state.raceStarted != 0u, raceStartMs));
}
// The end of a tick, after everything else that looks at the car.
TW_HD inline void EndClipTick(const TwinRaceClips &clips, TwinState &s, const M3 &rot) {
    RunRaceClips(clips, s, rot);
    MoveBlocks(clips, s.raceClips, s.tickMs, s.trbRouletteOriginMs);
}

// The race-start reset is done: triggers act right before the first race step.
template <bool kOnlySetups = false>
TW_HD inline void StartRaceClips(const TwinRaceClips &clips, TwinState &s, const M3 &rot) {
    s.raceClips.raceStarted = 1u;
    if (clips.waitsForStart != 0u) RunRaceClips<kOnlySetups>(clips, s, rot);
}

// ReplayVehicleSimulation::Respawn after the car is placed (race::TwRaceRespawns). Version 2.0 gives the car its own
// setup back before the game resets it, older ones after that: the first step still has the force scale of the car before then.
TW_HD inline void ResetClipsAtRespawn(const TwinRaceClips &clips, TwinState &s) {
    const std::uint16_t before = s.raceClips.setup;
    // (nothing to reset with one setup and no clips; race::TwRaceMap::moreSlots may be there)
    if (clips.clipCount != 0u || clips.groupCount != 0u || clips.carCount > 1u || clips.scriptByteCount != 0u) {
        RaceClipProgress progress = ProgressOf(clips, s.raceClips);
        ResetRaceClips(clips.tables, progress);
        if (clips.afterRespawn != nullptr) progress.setup = clips.afterRespawn[before];
        SetProgress(clips, s.raceClips, progress);
    }
    s.magnetPull = 0u;
    if (clips.resetsBeforeRespawn != 0u) {
        for (int w = 0; w < 4; ++w) s.absorb[w] = clips.cars[s.raceClips.setup].restAbsorb;
        return;
    }
    if (before == 0u) return;
    float oldScale, oldDamping, scale, damping;
    Feedback(clips.cars[before], true, &oldScale, &oldDamping);
    Feedback(clips.cars[0], true, &scale, &damping);
    if (oldScale == scale && oldDamping == damping) return;
    s.raceClips.oldSetup = before;
    s.groundedPrev = static_cast<std::uint8_t>(s.groundedPrev | kOldFeedback);
}
// RaceMap: race::TwRaceMap. kOnlySetups: as for RunRaceClips (without it a graphics card's kernel gets the code for scripts too).
template <class RaceMap, bool kOnlySetups = false>
struct RaceClipsAtRespawn {
    const TwinRaceClips &clips;
    const RaceMap &map;
    TwinState &car;
    TW_HD void operator()() const {
        ResetClipsAtRespawn(clips, car);
        RunRaceClips<kOnlySetups>(clips, car, TwBodyRot(map, car));
    }
};

}  // namespace tw::model

#endif
