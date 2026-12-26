// Twin: the MediaTracker clips and triggers of a TMUnlimiter map, which change the car during the race
// (engine/game/race_clip_steps.h: the same steps as FV's engines). A car that a map can bring into N states ("setups")
// has N CarForceConsts; TwinState::raceClips says which one it has now. A map without clips has none of this
// (TwinRaceClips pointers are null) and one CarForceConsts.
#ifndef TW_RACE_CLIP_CARS_H
#define TW_RACE_CLIP_CARS_H

#include <cstdint>

#include "car_force_consts.h"
#include "engine/game/race_clip_steps.h"
#include "forces_io.h"
#include "moving_blocks.h"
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
    // One a setup when they change the car's size, else null: its collision shapes (the host's, on a device too) and
    // how many times as large it is.
    const collide::CarShapes *shapes = nullptr;
    const float *scales = nullptr;
    const std::uint32_t *afterRespawn = nullptr;   // the setup that a respawn brings each to; null: always the first
    std::uint32_t waitsForStart = 0u;       // triggers: nothing before the race start, and once right before its first step
    const MovingBlocks *blocks = nullptr;   // null: none moves
    std::uint32_t carCount = 0u, clipCount = 0u, boxGroupCount = 0u, groupCount = 0u;   // the arrays' sizes, for a copy
};

// What a clip step reads and changes of a car.
struct RaceClipCar {
    float pos[3], vel[3];
    M3 rot;
    std::uint32_t tickMs, raceStartMs;
    bool contact;                  // any wheel
    std::uint32_t groundedPrev;    // TwinState::groundedPrev
};

TW_HD inline RaceClipProgress ProgressOf(const RaceClipState &s) {
    RaceClipProgress p;
    p.setup = s.setup;
    p.lastClip = static_cast<std::int32_t>(s.lastClip) - 1;
    p.started = 0u;
    for (int i = 3; i >= 0; --i) p.started = (p.started << 16) | s.started[i];
    p.crossing = s.crossing;
    p.waited = s.waited;
    return p;
}
TW_HD inline void SetProgress(RaceClipState &s, const RaceClipProgress &p) {
    s.setup = static_cast<std::uint16_t>(p.setup);
    s.lastClip = static_cast<std::uint16_t>(p.lastClip + 1);
    for (int i = 0; i < 4; ++i) s.started[i] = static_cast<std::uint16_t>(p.started >> (16 * i));
    s.crossing = p.crossing;
    s.waited = static_cast<std::uint8_t>(p.waited);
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

// ReplayVehicleSimulation::RunRaceClips for a car whose race is not completed. True: `car` changed (vel, groundedPrev).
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
    GmVec3 speed{car.vel[0], car.vel[1], car.vel[2]};
    const float speedKmh = race_clips::Dot(pose.rotation.basisZ, speed) * 3.6f;
    const std::uint16_t before = state.setup;
    RaceClipProgress progress = ProgressOf(state);
    const RaceCarUpdate update = AdvanceRaceClips(clips.tables, pose, speedKmh, raceTimeMs, progress, speed);
    SetProgress(state, progress);
    const bool moved = speed.x != car.vel[0] || speed.y != car.vel[1] || speed.z != car.vel[2];
    car.vel[0] = speed.x;
    car.vel[1] = speed.y;
    car.vel[2] = speed.z;
    // Mass, centre, inertia and the engine's limit come with the setup: only CSceneVehicleCar::UpdateBodyFromTuning
    // changes them (CompileRaceClipCars checks it). The pair of force scale and damping follows the wheels' contacts of
    // this moment then, and else stays what it was until the car's next forces.
    const std::uint32_t prev = car.groundedPrev;
    if (update.body != RaceCarUpdate::NoBody) {
        car.groundedPrev = car.contact ? 1u : 0u;
        if (update.body != state.setup) {   // changed again since, which the body has not taken yet
            state.oldSetup = static_cast<std::uint16_t>(update.body);
            car.groundedPrev |= kOldFeedback;
        }
    } else if (state.setup != before && (prev & kOldFeedback) == 0u) {
        float oldScale, oldDamping, scale, damping;
        Feedback(clips.cars[before], prev != 0u, &oldScale, &oldDamping);
        Feedback(clips.cars[state.setup], prev != 0u, &scale, &damping);
        if (oldScale != scale || oldDamping != damping) {
            state.oldSetup = before;
            car.groundedPrev = prev | kOldFeedback;
        }
    }
    return moved || car.groundedPrev != prev;
}

// rot: the car's rotation (race::TwBodyRot).
TW_HD inline void RunRaceClips(const TwinRaceClips &clips, TwinState &s, const M3 &rot) {
    if (s.raceCompleted != 0u) return;
    RaceClipCar car;
    for (int i = 0; i < 3; ++i) car.pos[i] = s.pos[i];
    car.rot = rot;
    for (int i = 0; i < 3; ++i) car.vel[i] = s.vel[i];
    car.tickMs = s.tickMs;
    car.raceStartMs = s.trbRouletteOriginMs;   // the race-start reset sets it, nothing else does
    car.contact = (s.contact[0] | s.contact[1] | s.contact[2] | s.contact[3]) != 0u;
    car.groundedPrev = s.groundedPrev;
    if (!RunRaceClips(clips, s.raceClips, car)) return;
    for (int i = 0; i < 3; ++i) s.vel[i] = car.vel[i];
    s.groundedPrev = static_cast<std::uint8_t>(car.groundedPrev);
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
TW_HD inline void StartRaceClips(const TwinRaceClips &clips, TwinState &s, const M3 &rot) {
    s.raceClips.raceStarted = 1u;
    if (clips.waitsForStart != 0u) RunRaceClips(clips, s, rot);
}

// ReplayVehicleSimulation::Respawn after the car is placed (race::TwRaceRespawns). Triggers give the car its own setup
// back before the game resets it, clips after that: the first step still has the force scale of the car before then.
TW_HD inline void ResetClipsAtRespawn(const TwinRaceClips &clips, TwinState &s) {
    const std::uint16_t before = s.raceClips.setup;
    RaceClipProgress progress = ProgressOf(s.raceClips);
    ResetRaceClips(clips.tables, progress);
    if (clips.afterRespawn != nullptr) progress.setup = clips.afterRespawn[before];
    SetProgress(s.raceClips, progress);
    if (clips.waitsForStart != 0u || before == 0u) return;
    float oldScale, oldDamping, scale, damping;
    Feedback(clips.cars[before], true, &oldScale, &oldDamping);
    Feedback(clips.cars[0], true, &scale, &damping);
    if (oldScale == scale && oldDamping == damping) return;
    s.raceClips.oldSetup = before;
    s.groundedPrev = static_cast<std::uint8_t>(s.groundedPrev | kOldFeedback);
}
// RaceMap: race::TwRaceMap.
template <class RaceMap>
struct RaceClipsAtRespawn {
    const TwinRaceClips &clips;
    const RaceMap &map;
    TwinState &car;
    TW_HD void operator()() const {
        ResetClipsAtRespawn(clips, car);
        RunRaceClips(clips, car, TwBodyRot(map, car));
    }
};

}  // namespace tw::model

#endif
