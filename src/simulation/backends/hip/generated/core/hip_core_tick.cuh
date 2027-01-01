// Generated from src/simulation/backends/cuda/core/cuda_core_tick.cuh by tools/hipify_backend.py. Do not edit.
#include "hip/hip_runtime.h"
// One tick of all cars of a warp: the exact physics with the 32 lanes side by side at every phase. The arithmetic is the present
// step's own (forces, dynamics, response) or the same operations in the same order (near.cuh: the contacts). What is not
// covered here says so in 'why', and the car takes that tick on the present kernel, from a state kept before.
#pragma once
#include "simulation/backends/hip/generated/hip_physics_step.cuh"
#ifndef NEAR_STACK
#define NEAR_STACK 344   // (a warp has 5.3 KB of shared memory then: 16 of them on a multiprocessor of an RTX 40 or 50)
#endif
#if defined(FOREVERVALIDATOR_CORE_SCRIPTED)
#include "simulation/backends/hip/generated/core/hip_core_scripts.cuh"
#endif
#include "simulation/backends/hip/generated/core/near.cuh"
#if defined(FOREVERVALIDATOR_CORE_TABLE)
#include "simulation/backends/hip/generated/core/near_table.cuh"
#endif
#include "simulation/backends/hip/generated/core/respond.cuh"
#include "simulation/backends/hip/generated/core/order.cuh"
#include "simulation/backends/hip/generated/core/move.cuh"

namespace forevervalidator::simulation::hip::core {

namespace nl = ::nearlist;

// What ends a car's way here (0: nothing).
enum : std::uint32_t { NoListHere = 1u, NoRoomHere, UnknownOrder, ResponseLeaves, ForcesLeave, EventHere, TickLeaves, NoBlockYet };   // (EventHere: with the substeps that were left, << 8)

// (no constructor runs: it is copied in member by member, and stays in registers)
union LaneState {
    HipCandidatePhysicsState state;
    __device__ __forceinline__ LaneState() {}
};

struct NearMemory {
    nl::Scene scene;
    nl::Back *back;   // one for each block that runs at once
    const nl::AnyShapes *any = nullptr;   // (of the wide core, as the next: the configuration with all of its tables)
    const HipPackedStaticConfigurationHeader *whole = nullptr;
    const nl::Kind *kinds = nullptr;   // (null: the car has the same shapes in all of its sets of numbers)
    nl::ClipCars clips{};              // (with race clips: the sets of numbers in the constant memory)
#if defined(FOREVERVALIDATOR_CORE_MOVES)
    nl::Moved moved{};                 // (places null: a car near a moving block is not for the core)
#endif
#if defined(FOREVERVALIDATOR_CORE_TABLE)
    const nl::MapTable &map;
#endif
#if defined(FOREVERVALIDATOR_CORE_SCRIPTED)
    // Scripts change the car's size: the cars made so far, and in 'kinds' (so many) the shapes of each of them; behind those one for each car that is driven at once, 32 for a warp, where its car is not among them (Lane::Size).
    HipSizedCar *sizes = nullptr;
    std::uint32_t kindCount = 0u;
#if defined(FOREVERVALIDATOR_CORE_OTHERS)
    static constexpr bool closely = false;   // (those that do have the other kernel)
#else
    bool closely = true;               // scripts look at more of the car than the core keeps (RaceScriptPlan::looksClosely)
#endif
#else
    static constexpr bool closely = false;
#endif
};

struct NoLook {
    static constexpr bool Looks = false;
    __device__ __forceinline__ void operator()(const HipCandidatePhysicsState &) const {}
};

#if defined(FOREVERVALIDATOR_CORE_WIDE) && (!defined(FOREVERVALIDATOR_CORE_OTHERS) || defined(FOREVERVALIDATOR_CORE_SCRIPTED))
// A car whose numbers are worked out from what it has now.
template <typename State>
__device__ __noinline__ bool RespondAnyhow(const HipPackedSceneHeader *scene, const HipPackedStaticConfigurationHeader &numbers, State &state, nl::Touches &touches, HipCarKept &kept, bool closely = true) {
    const nl::Answer its = nl::AnswerOf(numbers, state.body.parameters, exact::Divide(1.0f, state.body.parameters.mass));
    return nl::RespondTogether(scene, its, state, touches, kept, true, closely);
}
#endif

#if defined(FOREVERVALIDATOR_CORE_SCRIPTED)
// Whether one of the car's contacts is a waypoint that it passes now, which asks a script. (OnTriggerContact: what the contacts before that one do cannot make it one.)
template <typename State>
__device__ __forceinline__ bool PassesWaypoint(const HipPackedSceneHeader *scene, const State &state, const nl::Touches &touches) {
    const ReplayRaceProgress &at = state.race.progress;
    bool passes = false;
    for (std::uint32_t index = 0u; index < touches.collisionCount && !passes; ++index) {
        const nl::Touch *const t = touches.Place(index);
        if ((t->what >> 12u & 1u) == 0u) continue;
        const HipSceneActor &actor = collision::detail::SceneSection<HipSceneActor>(scene, scene->actors)[t->actor];
        if (!actor.hasCheckpoint) continue;
        const auto role = static_cast<BlockRaceRole>(actor.checkpointRole);
        const auto &passed = state.race.checkpointSlotsPassed;
        if (role == BlockRaceRole::Checkpoint) passes = !at.raceGivenUp && actor.checkpointSlot < passed.count && at.currentLapCheckpointCount < passed.count && !passed.Get(actor.checkpointSlot);
        else if (role == BlockRaceRole::FinishLine || role == BlockRaceRole::StartFinishLine) passes = !race::IsOver(at) && at.currentLapCheckpointCount >= at.requiredCheckpointCount;
    }
    return passes;
}

// The shapes of the car as a script has scaled them, for this lane and for the launches to come. False: not a car for the core.
__device__ __noinline__ static bool MakeKind(nl::Kind &own, const ScriptRun &run, std::uint32_t x, std::uint32_t y, std::uint32_t z, nl::Kind *kinds) {
    if (!nl::MakeCar(run.car, own.car, &own.any)) return false;
    const std::uint32_t at = KeepSized(run, x, y, z);
    if (at != HipSizedCar::Count) kinds[at] = own;
    return true;
}

// The answer in such a substep: the present kernel's own, for the script looks at all of the car in the middle of it, and may change it.
template <typename State>
__device__ __noinline__ bool RespondWithScripts(const HipPackedSceneHeader *scene, ScriptRun &run, State &state, const nl::Touches &found, HipCarKept &kept) {
    struct Contacts : nl::Touches {
        std::uint32_t replacementOverflowCount = 0u;
        float replacementSumX = 0.0f, replacementSumY = 0.0f, replacementSumZ = 0.0f;
        __device__ __forceinline__ Contacts(const nl::Touches &its) : nl::Touches(its) {}
    } contacts(found);
    if (kept.wheels < 16u) nl::ForgetNormals(state, kept.wheels);   // (else nothing is left out)
    if (collision::Respond<false, true, true, true, true>(scene, run.car, state, contacts, run) != collision::Status::Success) return false;
    dynamics::PostCollision<true>(state.body, contacts);
    if (kept.wheels < 16u) kept.wheels = 15u;
    return true;
}
#endif

template <typename Sums>
struct Lane {
    HipCandidatePhysicsState &state;
    Sums &scratch;
    HipCarKept &kept;
    // (What functions of their own get the address of lies outside: the compiler keeps the rest in registers then, and not all of it in memory.)
    // (With one of them in it the reference to the state is read back from memory too: every load of the state goes through an address of any kind, word by word.)
    race::CoreTriggers &triggers;
#if defined(FOREVERVALIDATOR_CORE_SCRIPTED)
    ScriptRun &scripts;
    ReplayScriptInputs &scriptInputs;   // (the tick's)
    // What its kind in NearMemory::kinds was made of, where scripts change the car's size: its set of numbers and the scripts' scale; and whether the core knows such a car.
    std::uint32_t sizeSetup = 0xffffffffu, sizeX = 0u, sizeY = 0u, sizeZ = 0u, sizeKind = 0u;
    bool sizeKnown = true;
    float listReach = 0.0f, listFlatness = 0.0f;   // (the largest that its list was made for)
#endif
    nl::Mine mine;
#if defined(FOREVERVALIDATOR_CORE_WIDE) && (!defined(FOREVERVALIDATOR_CORE_OTHERS) || defined(FOREVERVALIDATOR_CORE_SCRIPTED))
    // The configuration outside of the constant memory, with race clips the first of the car's sets of numbers; and what the forces
    // need of each (null: there is one set, and it is in the constant memory).
    const HipPackedStaticConfigurationHeader *firstConfiguration = nullptr;
    const nl::Drive *clipDrives = nullptr;
    std::uint32_t clipBodies = 0u;
    const nl::Drive *itsDrive = nullptr;   // (for the tick)
    nl::ClipCar itsClips{};                // (the same if they are in the constant memory: NearMemory::clips)
#endif
    std::uint32_t why = 0u;
    // What every round asks, in one word: apart, each is read from the stack again, and the warp waits for each.
    // (Empty: C++17 has no initializers for bit-fields, and nvcc leaves what braces do not name unwritten.)
    std::uint32_t left : 11;                  // substeps that the car's tick still has
    std::uint32_t first : 1;                  // the next one is the tick's first
    std::uint32_t held : 1;                   // the warp's lists had no room for this car's: it has made its forces and waits for the next round with its contacts
    std::uint32_t has : 1;                    // there is a car
    std::uint32_t goes : 1;                   // it had a substep to make in this round
    std::uint32_t finishes : 1;               // the target is the finish
    std::uint32_t looks : 1;                  // the tick is measured at its contact checks
    std::uint32_t judging : 1;                // and at its end
    std::uint32_t waits : 1;                  // it waits for the present kernel
    std::uint32_t stops : 1;                  // (the same for the warp) no tick begins any more
    std::uint32_t hasNextEvent : 1;
    std::uint32_t evaluatorReported : 1;
    std::uint32_t raceCompleted : 1;
    std::uint32_t targetDone : 1;
    std::uint32_t measures : 1;               // the time of its finish, which is in this tick, is being measured
    std::uint32_t moves = 0u;                 // a block that moves may touch it in this tick: 1 but for triggers, 3 with them (a car that stands does not look for them, MeetMovingTriggers)
    std::uint32_t crowd = 0u, tries = 0u;   // (the same for the warp: at how many cars a time its lists fitted last, 32 >> crowd)
    __device__ __forceinline__ void Empty() { left = first = held = has = goes = finishes = looks = judging = waits = stops = hasNextEvent = evaluatorReported = raceCompleted = targetDone = measures = 0u; }

    // The set of numbers that the car has now ('constant': the one in constant memory).
    __device__ __forceinline__ const HipPackedStaticConfigurationHeader *Own([[maybe_unused]] const HipPackedStaticConfigurationHeader *constant) const {
#if defined(FOREVERVALIDATOR_CORE_SCRIPTED)
        return scripts.sizes != nullptr && looks != 0u ? scripts.car : Numbers(scripts);   // (who looks at it within the tick has the address from its beginning, and a script may change the size on the way)
#elif defined(FOREVERVALIDATOR_CORE_WIDE) && !defined(FOREVERVALIDATOR_CORE_OTHERS)
        return firstConfiguration + state.raceClips.setup;
#else
        return constant;
#endif
    }

    // (scripts look at a car's numbers that nobody else reads)
#if defined(FOREVERVALIDATOR_CORE_SCRIPTED)
    static constexpr bool Seen = true;
#else
    static constexpr bool Seen = false;
#endif
    // (whether race clips may give the car other shapes)
#if defined(FOREVERVALIDATOR_CORE_WIDE) && (!defined(FOREVERVALIDATOR_CORE_OTHERS) || defined(FOREVERVALIDATOR_CORE_SCRIPTED))
    static constexpr bool Kinds = true;
#else
    static constexpr bool Kinds = false;
#endif
    // (whether this core measures the time of a finish: a kernel without that is faster)
#if defined(FOREVERVALIDATOR_CORE_FINISHES) || (defined(FOREVERVALIDATOR_CORE_WIDE) && !defined(FOREVERVALIDATOR_CORE_SCRIPTED))
    static constexpr bool TimesFinishes = true;
#else
    static constexpr bool TimesFinishes = false;
#endif
    static constexpr std::uint32_t Later = nl::NoList - 1u;
    // Which of the car's sets of numbers it has. A lane without a car has the first: its state was perhaps never written, and all 32 threads look at the shapes.
    __device__ __forceinline__ std::uint32_t KindNow() const { return has != 0u ? state.raceClips.setup : 0u; }
#if defined(FOREVERVALIDATOR_CORE_SCRIPTED)
    __device__ __forceinline__ std::uint32_t KindNow(const NearMemory &memory) const { return memory.sizes != nullptr ? sizeKind : KindNow(); }
    // After scripts have run: the car's shapes, if they are not those that the lane had last. (A script may set another size each tick, but the same one for all cars at that tick.)
    __device__ __forceinline__ void Size(const NearMemory &memory) {
        if (memory.sizes == nullptr) return;
        const std::uint32_t *const scale = race_scripts::detail::HostWords(scripts, ::forevervalidator::scripts::host_memory::CarScale);
        const std::uint32_t x = scale[0], y = scale[1], z = scale[2];
        if (scripts.setup == sizeSetup && x == sizeX && y == sizeY && z == sizeZ) return;
        sizeSetup = scripts.setup; sizeX = x; sizeY = y; sizeZ = z;
        nl::Kind *const kinds = const_cast<nl::Kind *>(memory.kinds);
        const HipSizedCar *const one = race_scripts::detail::FindSized(scripts, sizeSetup, x, y, z);
        if (one != nullptr) {
            sizeKind = static_cast<std::uint32_t>(one - memory.sizes);
            sizeKnown = true;
        } else {
            const std::uint32_t own = HipSizedCar::Count + 32u * nl::WarpAt() + nl::WarpLane();
            sizeKnown = own < memory.kindCount && MakeKind(kinds[own], scripts, x, y, z, kinds);
            sizeKind = sizeKnown ? own : 0u;
        }
        // (the rooms in its list are for no larger one)
        if (!sizeKnown || !(kinds[sizeKind].car.reach <= listReach && kinds[sizeKind].car.flatness <= listFlatness)) mine = nl::Mine{};
    }
#else
    __device__ __forceinline__ std::uint32_t KindNow(const NearMemory &) const { return KindNow(); }
#endif
    // The contacts of the cars whose turn it is. Every thread of the warp comes here. Later: next round.
#if defined(FOREVERVALIDATOR_CORE_TABLE)
    __device__ __forceinline__ std::uint32_t Contacts(const HipPackedSceneHeader *scene, const nl::Car &car, const NearMemory &memory, nl::Block &block, nl::Steps &, bool, bool turn) {
        const std::uint32_t thread = nl::WarpLane();
        nl::Back *const back = memory.back + nl::WarpAt();
        const auto &w = state.vehicle.wheels.values;
        const float wheelY[4] = {w[0].currentPose.translation.y, w[1].currentPose.translation.y, w[2].currentPose.translation.y, w[3].currentPose.translation.y};
        const GmIso4 pose = {state.body.current.rotation, state.body.current.position};
        const bool strict = kept.wheels > 31u;   // (else the forces left every wheel without a material: none stands on a turbo)
        nl::TableSearch search{{scene, car, memory.scene, block, back, thread, (1u << thread) - 1u}};
        if constexpr (nl::AnyCar) search.any = memory.any;
        nl::TableSearch::Cells cells;
        bool known = search.LookUp(memory.map, pose, wheelY, turn, cells);
        search.PublishPlace(pose, wheelY);
        search.RunTable(memory.map, pose, turn && known, cells);
#if defined(FOREVERVALIDATOR_CORE_MOVES)
        if (HipCoreAny(0xffffffffu, turn && moves != 0u)) {
            // (at a clock without a row nobody knows where they are but the present kernel)
            const std::uint32_t since = state.raceClips.blockClockMs - memory.moved.firstMs, row = memory.moved.rows != 0u ? since / memory.moved.stepMs : 0u;
            known = known && (moves == 0u || (row < memory.moved.rows && row * memory.moved.stepMs == since));
            search.room = nl::MovedContacts(scene, car, search.any, nullptr, memory.scene, block, back, thread, search.touches, memory.moved, row, turn && known ? moves : 0u) <= nl::MostContacts;
        }
#endif
        const std::uint32_t ordered = nl::OrderAll(scene, block, back, strict);
        const std::uint32_t count = turn && known && search.room ? ordered : nl::NoList;
        if (turn && count == nl::NoList) why = !known ? (cells.waits ? NoBlockYet : NoListHere) : !search.room ? NoRoomHere : UnknownOrder;
        return count;
    }
#else
    __device__ __forceinline__ std::uint32_t Contacts(const HipPackedSceneHeader *scene, const nl::Car &car, const NearMemory &memory, nl::Block &block, nl::Steps &steps, bool alive, bool turn) {
        const std::uint32_t thread = nl::WarpLane();
        nl::Back *const back = memory.back + nl::WarpAt();
        const auto &w = state.vehicle.wheels.values;
        const float wheelY[4] = {w[0].currentPose.translation.y, w[1].currentPose.translation.y, w[2].currentPose.translation.y, w[3].currentPose.translation.y};
        const GmIso4 pose = {state.body.current.rotation, state.body.current.position};
        const bool strict = kept.wheels > 31u;   // (else the forces left every wheel without a material: none stands on a turbo)
        GmVec3 lower, upper;
        const nl::Kind *const itsKinds = Kinds ? memory.kinds : nullptr;
        const std::uint32_t itsKind = Kinds ? KindNow(memory) : 0u;
        if (Kinds && itsKinds != nullptr) {
            GmVec3 its[2]; const GmIso4 where = pose; const float heights[4] = {wheelY[0], wheelY[1], wheelY[2], wheelY[3]};
            nl::KindBox(itsKinds[itsKind], where, heights, its[0], its[1]);
            lower = its[0]; upper = its[1];
        } else {
            nl::CarBox(car, pose, wheelY, lower, upper);
        }
        const bool within = lower.x >= mine.lower.x && lower.y >= mine.lower.y && lower.z >= mine.lower.z && upper.x <= mine.upper.x && upper.y <= mine.upper.y && upper.z <= mine.upper.z;
        bool later = false;
        const auto makeLists = [&] {
            nl::Mine fresh;
            // All cars that are there, a way ahead; if that is too much for the warp's memory only what is next to the cars that
            // need it now; then half as many cars, those first that were held before, and so on.
            const std::uint32_t before = HipCoreBallot(0xffffffffu, turn && held != 0u), others = HipCoreBallot(0xffffffffu, turn && held == 0u), below = (1u << thread) - 1u;
            const std::uint32_t rank = held != 0u ? __popc(before & below) : __popc(before) + __popc(others & below);
            const float ticksMs = static_cast<float>(state.world.schemePeriodMs);
            float reach = car.reach, flatness = car.flatness;   // (of the largest that there is)
#if defined(FOREVERVALIDATOR_CORE_SCRIPTED)
            if (memory.sizes != nullptr) {
                if (has != 0u) { const nl::Car &its = itsKinds[itsKind].car; reach = fmaxf(reach, its.reach); flatness = fmaxf(flatness, its.flatness); }
                for (std::uint32_t k = 1u; k < 32u; k <<= 1u) { reach = fmaxf(reach, HipCoreShuffleXor(0xffffffffu, reach, k)); flatness = fmaxf(flatness, HipCoreShuffleXor(0xffffffffu, flatness, k)); }
                reach *= 1.25f; flatness *= 1.25f;   // (it may grow)
            }
#endif
            std::uint32_t attempt = crowd != 0u ? crowd + 1u : 0u;
            for (;; ++attempt) {
                const std::uint32_t cars = attempt < 2u ? 32u : 32u >> (attempt - 1u);
                const GmVec3 travel = collision::detail::Scale(state.body.current.linearSpeed, ticksMs * (0.001f * (attempt == 0u ? NEAR_AHEAD : 0.0f)));
                float margin = attempt == 0u ? 0.1f : 0.03f;
#if defined(FOREVERVALIDATOR_CORE_SCRIPTED)
                if (memory.sizes != nullptr && attempt == 0u) margin = 0.3f;
#endif
                nl::MakeLists(scene, memory.scene.nodes, memory.scene.root, reach, flatness, (car.plain >> 8u) != 0u, block, back, attempt == 0u ? alive : turn && rank < cars,
                              {lower.x + fminf(travel.x, 0.0f) - margin, lower.y + fminf(travel.y, 0.0f) - margin, lower.z + fminf(travel.z, 0.0f) - margin},
                              {upper.x + fmaxf(travel.x, 0.0f) + margin, upper.y + fmaxf(travel.y, 0.0f) + margin, upper.z + fmaxf(travel.z, 0.0f) + margin}, fresh);
                if (block.failed == 0u || cars == 1u) break;
            }
            crowd = attempt < 2u ? 0u : attempt - 1u;
            if (crowd != 0u && (++tries & 15u) == 0u) --crowd;   // (now and then it tries more again)
            later = turn && attempt >= 2u && rank >= 32u >> (attempt - 1u);
            mine = fresh;
#if defined(FOREVERVALIDATOR_CORE_SCRIPTED)
            listReach = reach; listFlatness = flatness;
#endif
        };
        const bool lists = HipCoreAny(0xffffffffu, turn && !within);
        bool room = true;
        if constexpr (nl::StepWarps != 1u) {
            // In step with the block's other warps: they do not wait for this one's lists, they find their contacts in the meantime. Its cars have theirs in the next round.
            const bool kinds = Kinds && itsKinds != nullptr;
            nl::Search search{scene, car, memory.scene, block, back, thread, (1u << thread) - 1u};
            if constexpr (nl::AnyCar) search.any = memory.any;
            search.Together();
            if (!lists && !kinds) search.Publish(mine, pose, wheelY);
            search.RunTogether(mine, turn, lower, upper, steps, lists || kinds, [&] {
                if (lists) { makeLists(); if (crowd == 0u) return; }
                const nl::Mine list = mine; const GmIso4 where = pose; const float heights[4] = {wheelY[0], wheelY[1], wheelY[2], wheelY[3]}; const GmVec3 its[2] = {lower, upper};
                if (kinds) nl::RunKinds(scene, car, itsKinds, memory.scene, block, back, thread, itsKind, list, turn, where, heights, its[0], its[1]);
                else nl::RunAlone(scene, car, search.any, memory.scene, block, back, thread, list, turn, where, heights, its[0], its[1]);
            });
            if (lists && crowd == 0u) { held = turn ? 1u : 0u; return Later; }
            room = search.room;
        } else if (lists) makeLists();
        bool listed = turn && mine.count != nl::NoList;
#if defined(FOREVERVALIDATOR_CORE_MOVES)
        // (at a clock without a row nobody knows where they are but the present kernel)
        const std::uint32_t since = state.raceClips.blockClockMs - memory.moved.firstMs, row = memory.moved.rows != 0u ? since / memory.moved.stepMs : 0u;
        const bool moving = listed && moves != 0u;
        listed = listed && (moves == 0u || (row < memory.moved.rows && row * memory.moved.stepMs == since));
        const std::uint32_t whichMoved = moving && listed ? moves : 0u;
        const bool someMoved = HipCoreAny(0xffffffffu, whichMoved != 0u);
#endif
        if constexpr (nl::StepWarps == 1u) {
        if (Kinds && itsKinds != nullptr) {
            const nl::Mine list = mine; const GmIso4 where = pose; const float heights[4] = {wheelY[0], wheelY[1], wheelY[2], wheelY[3]}; const GmVec3 its[2] = {lower, upper};
            room = nl::RunKinds(scene, car, itsKinds, memory.scene, block, back, thread, itsKind, list, turn, where, heights, its[0], its[1]
#if defined(FOREVERVALIDATOR_CORE_MOVES)
                                , someMoved ? &memory.moved : nullptr, row, whichMoved
#endif
                                );
        } else {
        nl::Search search{scene, car, memory.scene, block, back, thread, (1u << thread) - 1u};
        if constexpr (nl::AnyCar) search.any = memory.any;
        search.Publish(mine, pose, wheelY);
        nl::SyncWarp();
        search.Run(mine, turn, pose, wheelY, lower, upper);
#if defined(FOREVERVALIDATOR_CORE_MOVES)
        if (someMoved) search.room = nl::MovedContacts(scene, car, memory.any, nullptr, memory.scene, block, back, thread, search.touches, memory.moved, row, whichMoved) <= nl::MostContacts;
#endif
        room = search.room;
        }
        }
        const std::uint32_t ordered = nl::OrderAll(scene, block, back, strict);
        const std::uint32_t count = listed && room ? ordered : nl::NoList;
        held = later ? 1u : 0u;
        if (later) return Later;
        if (turn && count == nl::NoList) why = !listed ? NoListHere : !room ? NoRoomHere : UnknownOrder;
        return count;
    }
#endif

#if defined(FOREVERVALIDATOR_CORE_MOVES)
    // A tick has begun for the cars with 'asks': whether a trigger that moves has the car in it, where the last tick left it. (MeetMovingTriggers: such a tick is the present kernel's.) Every thread of the warp comes here.
    __device__ __forceinline__ bool InMovedTrigger(const HipPackedSceneHeader *scene, const nl::Car &car, const NearMemory &memory, nl::Block &block, bool asks) {
        const std::uint32_t thread = nl::WarpLane();
        nl::Back *const back = memory.back + nl::WarpAt();
        const auto &w = state.vehicle.wheels.values;
        const float wheelY[4] = {w[0].currentPose.translation.y, w[1].currentPose.translation.y, w[2].currentPose.translation.y, w[3].currentPose.translation.y};
        const GmIso4 pose = {state.body.current.rotation, state.body.current.position};
        nl::Search search{scene, car, memory.scene, block, back, thread, (1u << thread) - 1u};
        search.kinds = memory.kinds;
        search.Publish(mine, pose, wheelY, memory.kinds != nullptr ? KindNow() : 0u);
        nl::SyncWarp();
        const std::uint32_t since = state.raceClips.blockClockMs - memory.moved.firstMs, row = since / memory.moved.stepMs;
        const bool known = row < memory.moved.rows && row * memory.moved.stepMs == since;
        nl::MovedContacts(scene, car, memory.any, memory.kinds, memory.scene, block, back, thread, 0u, memory.moved, row, asks && known ? 2u : 0u);
        return asks && (!known || (block.place[thread].touches & 0xffffu) != 0u);
    }
#endif

    // The length of the tick's substeps, and of the last one.
    float split = 0.0f, remaining = 0.0f;

    // A car's tick begins: the car alone.
    __device__ __forceinline__ void Begin(const HipPackedStaticConfigurationHeader *configuration, const HipControlTick &tick, [[maybe_unused]] bool prepared, [[maybe_unused]] bool closely) {   // (prepared: RespawnAtBegin has done it)
        auto &body = state.body;
        state.world.schemePeriodMs = tick.periodMs;
        state.world.tickTimeMs = tick.timeMs;
        triggers.BeginTick();
#if !defined(FOREVERVALIDATOR_CORE_SCRIPTED)
        if (!prepared && !state.firstStep) transition::PrepareStep(state, tick, Own(configuration), kept.bodyConstants);
#endif
        state.vehicle.mobil.absorbContactEnabled = true;
        state.vehicle.mobil.physicsUpdatesEnabled = (tick.actionFlags & HipControlActionSuppressVehicleForceCallbacks) == 0u;
#if defined(FOREVERVALIDATOR_CORE_SCRIPTED)
        BeginTickWithScripts(scripts, state, tick, scriptInputs, closely);
        kept.bodyConstants = false;   // (they may have changed the body)
#endif
        const float dt = __int2float_rn(static_cast<std::int32_t>(state.world.schemePeriodMs)) * 0.001f;
        const GmVec3 &linear = body.current.linearSpeed, &angular = body.current.angularSpeed;
        const float linearLength = exact::Sqrt((linear.y * linear.y + linear.x * linear.x) + linear.z * linear.z);
        const float angularLength = exact::Sqrt((angular.x * angular.x + angular.y * angular.y) + angular.z * angular.z);
        std::uint32_t substeps = exact::TruncateToUint32Modulo(exact::Divide((linearLength + angularLength) * dt, body.parameters.maxStepDistance)) + 1u;
        if (substeps > 1000u) substeps = 1000u;
        split = substeps > 1u ? exact::Divide(dt, exact::FromUnsignedInteger(substeps)) : dt;
        remaining = dt;
        for (std::uint32_t k = 1u; k < substeps; ++k) remaining -= split;
        left = substeps;
        first = 1u;
        held = 0u;
    }

    // One substep of the cars that have one left; each may be in another tick. All 32 threads of the warp call it. 'has' is
    // 0 afterwards if this tick is not one for the core ('why' says why, and the state is worth nothing).
    template <typename Look>
    __device__ __forceinline__ void Pass(const HipPackedSceneHeader *scene, const HipPackedStaticConfigurationHeader *configuration, const nl::Car &itsCar, const nl::Answer &answer, const nl::Drive &drive, const NearMemory &memory, nl::Block &block, nl::Steps &steps, const Look &look) {
#if !defined(FOREVERVALIDATOR_CORE_SCRIPTED)
        const race_scripts::NoRaceScripts scripts{};
#endif
        auto &body = state.body;
        const bool goes = left != 0u && held == 0u;   // (asked within the forces and the response, so that the warp's lanes part at one place there and not at two)
        {
            const float step = left == 1u ? remaining : split;
#if defined(FOREVERVALIDATOR_CORE_SCRIPTED)
            // (by the numbers in the constant memory while they are the car's: no script has written any, and the forces would leave the body as it is)
            const nl::ClipCars &clips = memory.clips;
            const char *const base = reinterpret_cast<const char *>(&drive);
            if (goes && first != 0u) {
                const bool plain = clips.table != 0u && scripts.written == 0u && !scripts.materialsWritten && scripts.setup == state.raceClips.setup && (sizeX | sizeY | sizeZ) == 0u && body.dynamicActive &&
                                   body.parameters.maxStepDistance == body.physicalParameters.physicalResponseCoefB;
                itsClips = plain ? nl::FindClipCar(base, clips, state) : nl::ClipCar{clips.headers, 0u, 0u};
                if (itsClips.answer == 0u) itsClips = nl::ClipCar{clips.headers, 0u, 0u};
            }
            const nl::Drive &its = *reinterpret_cast<const nl::Drive *>(base + itsClips.drive);
            const auto *const numbers = reinterpret_cast<const HipPackedStaticConfigurationHeader *>(base + itsClips.header);
            GmVec3 gravity = its.gravity;
            if (itsClips.drive != 0u && numbers->raceClips.gravityVaries != 0u) gravity = state.raceClips.gravity;
            const bool moved = nl::MoveCar(its, gravity, numbers, state, kept, step, first != 0u, memory.any, Numbers(scripts), goes && sizeKnown, memory.closely) && (sizeKnown || !goes);
#elif defined(FOREVERVALIDATOR_CORE_OTHERS)
            const bool moved = nl::MoveCar(drive, drive.gravity, configuration, state, kept, step, first != 0u, memory.any, memory.whole, goes);
#elif defined(FOREVERVALIDATOR_CORE_WIDE)
#if defined(FOREVERVALIDATOR_CORE_CLIPS)
            const nl::ClipCars &clips = memory.clips;
            constexpr bool there = true;
#else
            const nl::ClipCars &clips = memory.clips;
            const bool there = clips.table != 0u;   // (the sets of numbers are in the constant memory)
#endif
            const char *const base = reinterpret_cast<const char *>(&drive);
            const std::uint32_t usual = static_cast<std::uint32_t>(reinterpret_cast<const char *>(configuration) - base);
            if (there) {
                if (goes && first != 0u) itsClips = nl::FindClipCar(base, clips, state);
            }
            const std::uint32_t at = there ? itsClips.drive : 0u, header = there ? itsClips.header : usual;
            const nl::Drive &its = *reinterpret_cast<const nl::Drive *>(base + at);
            const auto *const numbers = reinterpret_cast<const HipPackedStaticConfigurationHeader *>(base + header);
            GmVec3 gravity = its.gravity;
            if (there && numbers->raceClips.gravityVaries != 0u) gravity = state.raceClips.gravity;
#if defined(FOREVERVALIDATOR_CORE_CLIPS)
            const bool moved = nl::MoveCar(its, gravity, numbers, state, kept, step, first != 0u, memory.any, memory.whole + state.raceClips.setup, goes);
#else
            const bool moved = clipDrives != nullptr ? !goes || [&] {
                HipCarKept itsKept = kept; const nl::Drive *drives = itsDrive;
                const bool does = nl::MoveClipCar(clipDrives, clipBodies, memory.whole, memory.any, state, itsKept, drives, step, first != 0u);
                kept = itsKept; itsDrive = drives;
                return does;
            }()
                                                     : nl::MoveCar(its, gravity, numbers, state, kept, step, first != 0u, memory.any, there ? memory.whole + state.raceClips.setup : memory.whole, goes);
#endif
#else
            const bool moved = nl::MoveCar(drive, drive.gravity, configuration, state, kept, step, first != 0u, nullptr, nullptr, goes);
#endif
            first = goes ? 0u : first;
            if (!moved) {
                left = 0u; has = 0u; why = ForcesLeave;
            } else if constexpr (Look::Looks) {
                if (goes) look(state);
            }
        }
        nl::SyncWarp();
        nl::Steps::All();
        const std::uint32_t found = Contacts(scene, itsCar, memory, block, steps, has != 0u, left != 0u);
        if (left != 0u && found == nl::NoList) { left = 0u; has = 0u; }
        const bool answers = left != 0u && held == 0u;
        const nl::Car *whose = &itsCar;   // (which of its shapes are wheels, and their materials: each of the clips' cars has them in an order of its own)
        if constexpr (Kinds) if (memory.kinds != nullptr) whose = &memory.kinds[KindNow(memory)].car;
        nl::Touches touches{&block, memory.back + nl::WarpAt(), whose, found};
        touches.triggers = &triggers;
        __syncwarp();
#if defined(CORE_CHECK_CONTACTS)
            if (answers) {
                auto its = std::make_unique<collision::HipCollisionScratch>();
                its->collisionCount = 0u;
                auto old = std::make_unique<HipCandidatePhysicsState>(state), now = std::make_unique<HipCandidatePhysicsState>(state);
                collision::detail::DetectByWalk<false, true, true, false>(scene, configuration, state, *its, scripts);
                std::vector<collision::HipCollision> before(its->collisions, its->collisions + its->collisionCount);
                collision::Respond<false, true, false, false, false>(scene, configuration, *old, *its, scripts);
                nl::Touches copy = touches;
                { HipCarKept k = kept; nl::RespondTogether(scene, answer, *now, copy, k); };
                static std::atomic<int> said{0};
                if ((std::memcmp(&old->body.current.linearSpeed, &now->body.current.linearSpeed, 24) != 0 || before.size() != found) && said++ < 4) {
                    std::fprintf(stderr, "CONTACTS differ: tick %u lane %u, %zu before, %u now\n", state.world.tickTimeMs, nl::WarpLane(), before.size(), found);
                    for (std::size_t i = 0; i < before.size(); ++i) { const auto &c = before[i]; std::fprintf(stderr, "  found shape %u mat %u at %.9g %.9g %.9g s %.9g %.9g %.9g\n", c.movingShapeIndex, unsigned(c.materialB), c.contactPoint.x, c.contactPoint.y, c.contactPoint.z, c.separation.x, c.separation.y, c.separation.z); }
                    for (std::uint32_t i = 0; i < found; ++i) { const nl::Touch &t = touches.back->touch[i < nl::ContactsInShared ? touches.b->touch[i][nl::WarpLane()] : touches.back->order[i][nl::WarpLane()]]; const nl::Record &r = touches.back->record[t.record]; std::fprintf(stderr, "  record %u what %x surface %u actor %u:", t.record, t.what, t.surface, t.actor); for (unsigned w = 0; w < sizeof(r) / 4; ++w) std::fprintf(stderr, " %x", reinterpret_cast<const unsigned *>(&r)[w]); std::fprintf(stderr, "\n"); }
                    for (std::size_t i = 0; i < its->collisionCount; ++i) { const auto &c = its->collisions[i]; std::fprintf(stderr, "  old shape %u surface %u actor %u mat %u at %.9g %.9g %.9g n %.9g %.9g %.9g s %.9g %.9g %.9g\n", c.movingShapeIndex, c.staticSurfaceIndex, c.staticActorIndex, unsigned(c.materialB), c.contactPoint.x, c.contactPoint.y, c.contactPoint.z, c.impulseNormal.x, c.impulseNormal.y, c.impulseNormal.z, c.separation.x, c.separation.y, c.separation.z); }
                    for (std::uint32_t i = 0; i < found; ++i) { const auto c = touches.Ordered(i); std::fprintf(stderr, "  new shape %u surface %u actor %u mat %u at %.9g %.9g %.9g n %.9g %.9g %.9g s %.9g %.9g %.9g\n", c.movingShapeIndex, c.staticSurfaceIndex, c.staticActorIndex, unsigned(c.materialB), c.contactPoint.x, c.contactPoint.y, c.contactPoint.z, c.impulseNormal.x, c.impulseNormal.y, c.impulseNormal.z, c.separation.x, c.separation.y, c.separation.z); }
                }
            }
#endif
#if !defined(FOREVERVALIDATOR_CORE_SCRIPTED) && (!defined(FOREVERVALIDATOR_CORE_WIDE) || defined(FOREVERVALIDATOR_CORE_OTHERS))
        if (!nl::RespondTogether(scene, answer, state, touches, kept, answers)) { left = 0u; has = 0u; why = ResponseLeaves; }
        // (a finish: the present kernel keeps what its refinement needs)
        else if (finishes != 0u && answers && triggers.Touched() && triggers.Race().progress.raceCompleted) { why = EventHere | (TimesFinishes ? left << 8u : 0u); left = 0u; has = 0u; }
#else
        if (answers) {
#if defined(FOREVERVALIDATOR_CORE_SCRIPTED)
            if (PassesWaypoint(scene, state, touches)) {
                HipCarKept itsKept = kept;
                const bool answered = RespondWithScripts(scene, scripts, state, touches, itsKept);
                kept = itsKept;
                Size(memory);
                first = 1u;   // (the script may have changed anything: what goes by what the car was is made anew)
                kept.bodyConstants = false;
                if (!answered) { left = 0u; has = 0u; why = ResponseLeaves; }
                else if (finishes != 0u && state.race.progress.raceCompleted) { left = 0u; has = 0u; why = EventHere; }
            } else {
            const nl::Answer &its = *reinterpret_cast<const nl::Answer *>(reinterpret_cast<const char *>(&drive) + itsClips.answer);
            if (itsClips.answer == 0u) {
                nl::Touches itsTouches = touches; HipCarKept itsKept = kept;
                const bool answered = RespondAnyhow(scene, *Numbers(scripts), state, itsTouches, itsKept, memory.closely);
                kept = itsKept;
                if (!answered) { left = 0u; has = 0u; why = ResponseLeaves; }
                else if (finishes != 0u && triggers.Touched() && triggers.Race().progress.raceCompleted) { why = EventHere; left = 0u; has = 0u; }
            } else
#else   // (race clips change the car's numbers: from the car as it is, unless what is at hand is surely that)
            const char *const base = reinterpret_cast<const char *>(&drive);
            const bool clips = clipDrives != nullptr || memory.clips.table != 0u, known = !clips || (memory.clips.table != 0u && itsClips.answer != 0u);
            const nl::Answer &its = *reinterpret_cast<const nl::Answer *>(base + (clips ? static_cast<std::ptrdiff_t>(itsClips.answer) : reinterpret_cast<const char *>(&answer) - base));   // (the answer lies before the drive)
            if (!known) {
                nl::Touches itsTouches = touches; HipCarKept itsKept = kept;
                const bool answered = RespondAnyhow(scene, *Own(configuration), state, itsTouches, itsKept);
                kept = itsKept;
                if (!answered) { left = 0u; has = 0u; why = ResponseLeaves; }
                else if (finishes != 0u && triggers.Touched() && triggers.Race().progress.raceCompleted) { why = EventHere | (TimesFinishes ? left << 8u : 0u); left = 0u; has = 0u; }
            } else
#endif
            if (!nl::RespondTogether(scene, its, state, touches, kept, true, memory.closely)) { left = 0u; has = 0u; why = ResponseLeaves; }
            // (a finish: the present kernel keeps what its refinement needs)
            else if (finishes != 0u && triggers.Touched() && triggers.Race().progress.raceCompleted) { why = EventHere | (TimesFinishes ? left << 8u : 0u); left = 0u; has = 0u; }
#if defined(FOREVERVALIDATOR_CORE_SCRIPTED)
            }
#endif
        }
#endif
        __syncwarp();
        if (answers && left != 0u) {
            --left;
            if (left == 0u) {   // the tick ends
#if defined(FOREVERVALIDATOR_CORE_SCRIPTED)
                if (state.vehicle.mobil.physicsUpdatesEnabled) vehicle::AfterContactsForScripts<Seen>(state, Own(configuration), scripts.packed->frameReads);
#else
                if (state.vehicle.mobil.physicsUpdatesEnabled) vehicle::AfterContactsWithoutSnapshots<Seen>(state, Own(configuration));
#endif
                state.firstStep = false;
            }
        }
    }
};

}  // namespace forevervalidator::simulation::hip::core
