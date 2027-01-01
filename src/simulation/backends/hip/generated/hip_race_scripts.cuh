// Generated from src/simulation/backends/cuda/cuda_race_scripts.cuh by tools/hipify_backend.py. Do not edit.
#include "hip/hip_runtime.h"
#ifndef FOREVERVALIDATOR_HIP_RACE_SCRIPTS_CUH
#define FOREVERVALIDATOR_HIP_RACE_SCRIPTS_CUH

#include "engine/game/race_script_frame.h"
#include "engine/scripts/script_memory.h"
#include "forevervalidator/input_state.h"
#include "simulation/backends/hip/generated/hip_race.cuh"
#include "simulation/backends/hip/generated/hip_race_clips.cuh"
#include "simulation/backends/hip/generated/hip_scene_layout.h"
#include "simulation/control/replay_control_timeline.h"

// The scripts of a TMUnlimiter 2.0 map during a run, as ReplayVehicleScripts
// and ReplayVehicleSimulation follow them. The steps of a map without scripts
// do not know of any of this: they get NoRaceScripts.
namespace forevervalidator::simulation::hip::race_scripts {

using scripts::ScriptMemory;
using scripts::ScriptWaypoint;

// What scripts made of the block that a body of the scene belongs to, for the
// body that they reach through it (ReplayVehicleScripts::PlaceBlock).
struct ScriptBlockPlace {
    bool collides = true;
    bool moved = false;
    GmIso4 location{};
};

// Which waypoint a script made the car pass. The script itself raises the
// event, so this calls none: the compiler has to see that scripts do not run
// inside of each other, or it does not know how much stack a kernel needs.
struct PassedWaypoint {
    static constexpr bool Runs = true;

    ScriptWaypoint waypoint = ScriptWaypoint::Nothing;

    __device__ void PassWaypoint(ScriptWaypoint passed, std::uint32_t) {
        waypoint = passed;
    }
};

// A candidate's scripts. Lives as long as a launch follows the candidate.
template<typename State>
struct RaceScriptRun {
    static constexpr bool Runs = true;
    using BlockPlace = ScriptBlockPlace;

    State *candidate = nullptr;

    // The packed configuration's first header and what it says of the scripts.
    const HipPackedStaticConfigurationHeader *first = nullptr;
    const HipPackedRaceScripts *packed = nullptr;
    const HipPackedSceneHeader *scene = nullptr;
    scripts::ScriptProgram program{};
    RaceClipTables tables{};
    const RaceGroupScripts *groups = nullptr;

    // The candidate's own (HipRaceScriptPlaces).
    HipRaceScriptState *state = nullptr;
    std::uint32_t *memory = nullptr;
    std::uint32_t *kept = nullptr;
    std::uint32_t *stack = nullptr;
    // The configuration of the car with the scripts' numbers, always the
    // current one's: whoever holds the pointer sees each change.
    HipPackedStaticConfigurationHeader *car = nullptr;
    HipTuningCurveKey *keys = nullptr;
    VehicleMaterialDefinition *materials = nullptr;
    HipVehicleCollisionShape *shapes = nullptr;
    std::uint32_t *installed = nullptr;  // HipRaceScriptPlaces::installed
    std::uint32_t setup = 0xffffffffu;  // that `car` is from
    std::uint32_t written = 0u;         // which numbers scripts wrote in it
    bool materialsWritten = false;
    // The search core's, for scripts that change the car's size: the cars that
    // were made for any candidate so far, the number of the launch, and where
    // this car's numbers are as long as nothing but its size is written (null:
    // in 'car', which has them in any case).
    HipSizedCar *sizes = nullptr;
    std::uint32_t launch = 0u;
    const HipPackedStaticConfigurationHeader *shared = nullptr;
    // A curve that has more keys than there is room for, or an event that takes
    // too long.
    bool unsupported = false;

    // Of the step.
    std::uint32_t timeMs = 0u;
    ReplayVehicleControlState controls{};
    std::uint32_t ownRespawns = 0u;
    // The shape of the contact that a script handles.
    std::uint32_t contactSurface = UINT32_MAX;

    // Whether what this candidate did means nothing.
    __device__ bool Failed() const {
        return unsupported || state->outOfMemory != 0u;
    }

    // What the steps tell and ask.
    __device__ void PassWaypoint(ScriptWaypoint waypoint,
                                 std::uint32_t raceBlockId);
    template<typename Contact>
    __device__ bool TakeContact(Contact &contact,
                                std::uint32_t ownMaterial,
                                std::uint32_t actor,
                                std::uint32_t surface);
    __device__ bool FindBlock(std::uint32_t actor, BlockPlace &place) const;

    // The memory as it is, to go back to: at the start of a tick, and of each
    // substep where the finish is looked for.
    __device__ void Keep();
    __device__ void TakeKept();
};

// `words`: the candidate's own, of which HipRaceScriptState and the memory
// hold what its scripts did so far.
template<typename State>
__device__ inline RaceScriptRun<State> Open(
        State &candidate,
        const HipPackedStaticConfigurationHeader *first,
        const HipPackedSceneHeader *scene,
        const HipRaceScriptPlaces &places,
        std::uint32_t *words) {
    using tuning::Section;
    const HipPackedRaceScripts &packed = first->scripts;
    RaceScriptRun<State> run;
    run.candidate = &candidate;
    run.first = first;
    run.packed = &packed;
    run.scene = scene;
    scripts::ScriptProgram &program = run.program;
    program.code = Section<scripts::ScriptOp>(first, packed.code);
    program.functions =
            Section<scripts::ScriptFunction>(first, packed.functions);
    program.lives = Section<scripts::ScriptObjectLife>(first, packed.lives);
    program.guards = Section<scripts::ScriptGuard>(first, packed.guards);
    program.variables = Section<std::int32_t>(first, packed.variables);
    program.types = Section<scripts::ScriptType>(first, packed.types);
    program.classes = Section<scripts::ScriptClassInfo>(first, packed.classes);
    program.members = Section<scripts::ScriptMember>(first, packed.members);
    program.interfaces =
            Section<scripts::ScriptInterface>(first, packed.interfaces);
    program.virtualFunctions =
            Section<std::uint32_t>(first, packed.virtualFunctions);
    program.modules = Section<scripts::ScriptModuleInfo>(first, packed.modules);
    program.initialisers = Section<std::uint32_t>(first, packed.initialisers);
    program.constants = Section<std::uint32_t>(first, packed.constants);
    program.digest = Section<scripts::ScriptDigestOp>(first, packed.digest);
    program.digestStarts = packed.digestStarts.count != 0u ? Section<std::uint32_t>(first, packed.digestStarts) : nullptr;
    program.constantWords = packed.constants.count;
    program.codeSize = packed.code.count;
    program.functionCount = packed.functions.count;
    program.classCount = packed.classes.count;
    program.moduleCount = packed.modules.count;
    program.mainModule = packed.mainModule;
    program.globalWords = packed.globalWords;
    program.memoryWords = places.memoryWords;
    program.stackWords = packed.stackWords;
    program.stackGap = packed.stackWords - places.stackWords;
    program.stackFrames =
            program.stackGap == 0u ? 0u : places.stackWords / 4u;
    program.longestEvent = HipPackedRaceScripts::LongestEvent;
    run.tables = race_clips::Tables(first);
    run.tables.scriptDraws = Section<std::uint16_t>(first, packed.draws);
    run.tables.scriptDrawCount = packed.draws.count;
    run.groups = Section<RaceGroupScripts>(first, packed.groups);
    run.state = reinterpret_cast<HipRaceScriptState *>(words);
    run.memory = words + HipRaceScriptPlaces::Memory;
    run.kept = places.kept != 0u ? words + places.kept : nullptr;
    run.stack = words + places.stack;
    run.car = reinterpret_cast<HipPackedStaticConfigurationHeader *>(
            words + places.car);
    run.keys = reinterpret_cast<HipTuningCurveKey *>(words + places.keys);
    run.materials = reinterpret_cast<VehicleMaterialDefinition *>(
            words + places.materials);
    run.shapes = reinterpret_cast<HipVehicleCollisionShape *>(
            words + places.shapes);
    run.installed = words + places.installed;
    return run;
}

namespace detail {

template<typename State>
__device__ inline std::uint32_t Host(
        const RaceScriptRun<State> &run,
        std::uint32_t offset) {
    return run.memory[(run.packed->facts.hostMemory + offset -
                       scripts::MemoryBase) /
                      4u];
}

// ReplayVehicleScripts::Word
template<typename State>
__device__ inline std::uint32_t Word(
        const RaceScriptRun<State> &run,
        std::uint32_t address) {
    return address < scripts::ConstantBase
            ? run.memory[(address - scripts::MemoryBase) / 4u]
            : run.program.constants[(address - scripts::ConstantBase) / 4u];
}

// Of a race's own words. The host's part is behind the scripts' variables.
template<typename State>
__device__ inline std::uint32_t *HostWords(
        const RaceScriptRun<State> &run,
        std::uint32_t offset) {
    return run.memory + (run.packed->facts.hostMemory + offset -
                         scripts::MemoryBase) /
                                4u;
}

// ReplayVehicleSimulation::CarScaleOfAxes
template<typename State>
__device__ inline GmVec3 CarScale(
        const RaceScriptRun<State> &run,
        std::uint32_t setup,
        bool *given = nullptr) {
    const std::uint32_t *words =
            HostWords(run, scripts::host_memory::CarScale);
    const GmVec3 scale = {scripts::math::FloatOf(words[0]),
                          scripts::math::FloatOf(words[1]),
                          scripts::math::FloatOf(words[2])};
    const bool own = scale.x != 0.0f || scale.y != 0.0f || scale.z != 0.0f;
    if (given != nullptr) *given = own;
    if (own) return scale;
    return run.first[setup].carScale;
}

// The car of a setup with a scale (its words) that an earlier launch has made,
// or null. What this one makes may still be half written.
__device__ inline std::uint32_t TagOfSize(
        std::uint32_t setup, std::uint32_t x, std::uint32_t y,
        std::uint32_t z) {
    std::uint32_t tag = setup + 1u;
    for (const std::uint32_t word : {x, y, z}) {
        tag = (tag ^ word) * 0x9e3779b1u;
        tag ^= tag >> 15u;
    }
    return tag | 0x80000000u;
}
template<typename State>
__device__ inline const HipSizedCar *FindSized(
        const RaceScriptRun<State> &run, std::uint32_t setup, std::uint32_t x,
        std::uint32_t y, std::uint32_t z) {
    const std::uint32_t tag = TagOfSize(setup, x, y, z);
    for (std::uint32_t index = 0u; index < HipSizedCar::Tries; ++index) {
        const HipSizedCar &one =
                run.sizes[(tag + index) % HipSizedCar::Count];
        if (one.tag == 0u) return nullptr;
        if (one.tag == tag && one.madeIn != 0u && one.madeIn != run.launch &&
            one.setup == setup && one.scale[0] == x && one.scale[1] == y &&
            one.scale[2] == z) {
            return &one;
        }
    }
    return nullptr;
}

// ReplayVehicleCollisionModel::SetScale and
// ReplayVehicleSimulation::SetWheelScale in the car's configuration, which has
// the numbers of its setup.
template<typename State>
__device__ __noinline__ void ScaleCar(RaceScriptRun<State> &run) {
    if (run.packed->shapeCount == 0u) return;
    const HipPackedStaticConfigurationHeader *from = run.first + run.setup;
    HipPackedStaticConfigurationHeader &car = *run.car;
    const HipVehicleCollisionShape *made =
            tuning::Section<HipVehicleCollisionShape>(from,
                                                       from->collisionShapes);
    if (run.sizes != nullptr) {
        // (the wheels differ from the setup's in these numbers alone)
        const std::uint32_t *const words =
                HostWords(run, scripts::host_memory::CarScale);
        const HipSizedCar *const one =
                FindSized(run, run.setup, words[0], words[1], words[2]);
        run.shared = one != nullptr ? &one->numbers : nullptr;
        if (one != nullptr) {
            car.carScale = one->numbers.carScale;
            car.collisionShapes.offset =
                    reinterpret_cast<std::uint64_t>(one->shapes) -
                    reinterpret_cast<std::uint64_t>(run.car);
            for (std::uint32_t index = 0u;
                 index < VehicleWheelSetDefinition::OfficialWheelCount;
                 ++index) {
                auto &wheel = const_cast<VehicleWheelDefinition &>(
                        facts::Wheel(run.car, index));
                const VehicleWheelDefinition &its =
                        facts::Wheel(run.shared, index);
                wheel.restSurfacePose.translation =
                        its.restSurfacePose.translation;
                wheel.rollingRadius = its.rollingRadius;
            }
            return;
        }
    }
    car.wheels = from->wheels;
    car.carScale = from->carScale;
    bool given = false;
    const GmVec3 scale = CarScale(run, run.setup, &given);
    if (!given) {
        car.collisionShapes.offset =
                reinterpret_cast<std::uint64_t>(made) -
                reinterpret_cast<std::uint64_t>(run.car);
        return;
    }
    // A sphere stays one, and so does a wheel's radius.
    const float largest = fmaxf(fmaxf(scale.x, scale.y), scale.z);
    car.carScale = scale;
    const std::uint32_t count = from->collisionShapes.count;
    // A shape comes behind the one it hangs on in the archive's order.
    for (std::uint32_t order = 0u; order < count; ++order) {
        for (std::uint32_t index = 0u; index < count; ++index) {
            if (made[index].archiveOrder != order) continue;
            HipVehicleCollisionShape &shape = run.shapes[index];
            shape = made[index];
            const bool sphere =
                    shape.surfaceType ==
                    static_cast<std::uint32_t>(GmSurf::EGmSurfType::Sphere);
            GmVec3 &radii = shape.localBounds.halfExtents;
            radii = sphere ? GmVec3{radii.x * largest, radii.y * largest,
                                    radii.z * largest}
                           : GmVec3{radii.x * scale.x, radii.y * scale.y,
                                    radii.z * scale.z};
            if (shape.wheelIndex == UINT32_MAX) {
                GmVec3 &position = shape.localPose.translation;
                position = {position.x * scale.x, position.y * scale.y,
                            position.z * scale.z};
            }
            shape.bodyPose =
                    shape.parentShapeIndex == UINT32_MAX
                            ? shape.localPose
                            : collision::detail::Compose(
                                      shape.localPose,
                                      run.shapes[shape.parentShapeIndex]
                                              .bodyPose);
        }
    }
    car.collisionShapes.offset =
            reinterpret_cast<std::uint64_t>(run.shapes) -
            reinterpret_cast<std::uint64_t>(run.car);
    for (std::uint32_t index = 0u;
         index < VehicleWheelSetDefinition::OfficialWheelCount; ++index) {
        auto &wheel = const_cast<VehicleWheelDefinition &>(
                facts::Wheel(run.car, index));
        GmVec3 &point = wheel.restSurfacePose.translation;
        point = {point.x * scale.x, point.y * scale.y, point.z * scale.z};
        wheel.rollingRadius *= largest;
    }
}

// ReplayVehicleSimulation::InstallScale
template<typename State>
__device__ inline void InstallScale(RaceScriptRun<State> &run) {
    if (run.packed->shapeCount == 0u) return;
    ScaleCar(run);
    race_clips::detail::InstallSetup(
            *run.candidate, run.shared != nullptr ? run.shared : run.car);
}

// The sections of a copy of 'from': they are counted from the header, in 64
// bits that wrap.
__device__ inline void MoveSections(
        HipPackedStaticConfigurationHeader &car,
        const HipPackedStaticConfigurationHeader *from) {
    const std::uint64_t moved = reinterpret_cast<std::uint64_t>(from) -
                                reinterpret_cast<std::uint64_t>(&car);
    for (HipStaticConfigurationSection *section :
         {&car.curveKeys, &car.transmissionValues, &car.collisionShapes,
          &car.materials, &car.materialIndexByNaturalId,
          &car.fakeContactTextureRgb, &car.forceFields, &car.waterOccupancy,
          &car.waterPlaneIndices, &car.waterPlanes, &car.ticksWithoutFrame}) {
        section->offset += moved;
    }
}

// The setup's own numbers.
template<typename State>
__device__ __noinline__ void TakeSetup(
        RaceScriptRun<State> &run,
        std::uint32_t setup) {
    const HipPackedStaticConfigurationHeader *from = run.first + setup;
    HipPackedStaticConfigurationHeader &car = *run.car;
    const std::uint32_t *source =
            reinterpret_cast<const std::uint32_t *>(from);
    std::uint32_t *target = reinterpret_cast<std::uint32_t *>(run.car);
    for (std::uint32_t word = 0u; word < sizeof(car) / 4u; ++word) {
        target[word] = source[word];
    }
    MoveSections(car, from);
    if (run.packed->writtenCurves != 0u) {
        const HipTuningCurveKey *own =
                tuning::Section<HipTuningCurveKey>(from, from->curveKeys);
        std::uint32_t count = 0u;
        HipTuningCurve *curves = reinterpret_cast<HipTuningCurve *>(
                &car.tuning.curves);
        for (std::uint32_t id = 0u; id < HipTuningCurveCount; ++id) {
            HipTuningCurve &curve = curves[id];
            for (std::uint32_t key = 0u; key < curve.keyCount; ++key) {
                run.keys[count + key] = own[curve.firstKey + key];
            }
            curve.firstKey = count;
            count += curve.keyCount;
        }
        car.curveKeys.offset = reinterpret_cast<std::uint64_t>(run.keys) -
                               reinterpret_cast<std::uint64_t>(run.car);
    }
    if (run.packed->materialCount != 0u) {
        // The materials are the car's, not the setup's: they stay as they are.
        car.materials.offset =
                reinterpret_cast<std::uint64_t>(run.materials) -
                reinterpret_cast<std::uint64_t>(run.car);
    }
    run.setup = setup;
    run.written = 0u;
    ScaleCar(run);
}

// ReplayVehicleMaterials::SetNumbers
template<typename State>
__device__ __noinline__ void InstallMaterials(
        RaceScriptRun<State> &run,
        std::uint32_t setup) {
    const std::uint32_t count = run.first[setup].materials.count;
    const VehicleMaterialDefinition *own =
            tuning::Section<VehicleMaterialDefinition>(
                    run.first + setup, run.first[setup].materials);
    run.materialsWritten =
            Host(run, scripts::host_memory::MaterialsChanged) != 0u;
    for (std::uint32_t index = 0u; index < count; ++index) {
        VehicleMaterialDefinition &material = run.materials[index];
        material = own[index];
        if (!run.materialsWritten) continue;
        float *const numbers[scripts::vehicle_material::Words] = {
                &material.blendableValues.x,
                &material.blendableValues.y,
                &material.blendableValues.z,
                &material.blendableValues.w,
                &material.fakeContactSpeedScale,
                &material.fakeContactDepthMax,
                &material.feedbackSpeedDivisor,
                &material.feedbackScale};
        for (std::uint32_t number = 0u;
             number < scripts::vehicle_material::Words; ++number) {
            *numbers[number] = scripts::math::FloatOf(Word(
                    run, run.packed->facts.materials +
                                 (index * scripts::vehicle_material::Words +
                                  number) * 4u));
        }
    }
}

// ReplayVehicleScripts::Curve, in the place of number `written` of the curves
// that scripts write.
template<typename State>
__device__ __noinline__ void InstallCurve(
        RaceScriptRun<State> &run,
        std::uint32_t id,
        std::uint32_t written,
        std::uint32_t object) {
    HipTuningCurve &curve = reinterpret_cast<HipTuningCurve *>(
            &run.car->tuning.curves)[id];
    curve = {};
    if (object == 0u) return;
    curve.firstKey = run.packed->keysOfSetup +
                     written * HipPackedRaceScripts::MaximumCurveKeys;
    curve.interpolation = static_cast<std::uint32_t>(
            Word(run, object + scripts::curve_object::Interpolation) == 1u
                    ? ReplayTuningCurveInterpolation::Constant
                    : ReplayTuningCurveInterpolation::Linear);
    const std::uint32_t pairs =
            Word(run, object + scripts::curve_object::Pairs);
    const std::uint32_t count = Word(run, pairs);
    if (count > HipPackedRaceScripts::MaximumCurveKeys) {
        run.unsupported = true;
        return;
    }
    curve.keyCount = count;
    const std::uint32_t list = Word(run, pairs + 4u);
    HipTuningCurveKey *keys = run.keys + curve.firstKey;
    bool nondecreasing = true;
    for (std::uint32_t index = 0u; index < count; ++index) {
        keys[index].position =
                scripts::math::FloatOf(Word(run, list + index * 8u));
        keys[index].value =
                scripts::math::FloatOf(Word(run, list + index * 8u + 4u));
        if (!isfinite(keys[index].position) ||
            (index != 0u && keys[index - 1u].position > keys[index].position)) {
            nondecreasing = false;
        }
    }
    if (nondecreasing) curve.reserved = HipTuningCurvePositionsNondecreasing;
}

// ReplayVehicleSimulation::InstallScriptTuning
template<typename State>
__device__ __noinline__ void InstallTuning(
        RaceScriptRun<State> &run,
        std::uint32_t setup) {
    if (run.packed->materialCount != 0u &&
        (run.setup == 0xffffffffu || run.materialsWritten ||
         run.first[setup].car != run.car->car ||
         Host(run, scripts::host_memory::MaterialsChanged) != 0u)) {
        InstallMaterials(run, setup);
    }
    const std::uint32_t changed =
            Host(run, scripts::host_memory::TuningChanged);
    if (run.setup != setup || (run.written & ~changed) != 0u) {
        TakeSetup(run, setup);
    }
    if (changed == 0u) return;
    const scripts::ScriptFacts &facts = run.packed->facts;
    const HipScriptTuning *tunings =
            tuning::Section<HipScriptTuning>(run.first, run.packed->tunings);
    unsigned char *numbers =
            reinterpret_cast<unsigned char *>(&run.car->tuning);
    for (std::uint32_t index = 0u; index < facts.tuningCount; ++index) {
        if ((changed >> index & 1u) == 0u) continue;
        const std::uint32_t value = Word(run, facts.tunings + index * 4u);
        const HipScriptTuning &place = tunings[index];
        switch (place.kind) {
        case HipScriptTuning::Kind::Word:
            *reinterpret_cast<std::uint32_t *>(numbers + place.place) = value;
            break;
        case HipScriptTuning::Kind::Flag:
            *reinterpret_cast<bool *>(numbers + place.place) = value != 0u;
            break;
        case HipScriptTuning::Kind::Curve:
            InstallCurve(run, place.place, index - facts.firstCurve, value);
            break;
        default: break;
        }
    }
    run.written = changed;
}

// VehicleBodyFromTuning with the wheels of a car of the usual size, which
// version 2.0 works it out with.
template<typename State>
__device__ __noinline__ ReplayDynaParameters BodyFromTuning(
        const RaceScriptRun<State> &run) {
    const HipPackedStaticConfigurationHeader *made =
            run.first + run.car->car;
    const ReplayVehicleTuningBodyAirResponse &body =
            run.car->tuning.bodyAirResponse;
    const std::uint32_t wheelCount =
            VehicleWheelSetDefinition::OfficialWheelCount;
    GmVec3 minimum = facts::Wheel(made, 0u).restSurfacePose.translation;
    GmVec3 maximum = minimum;
    float bottomYSum = minimum.y - facts::Wheel(made, 0u).rollingRadius;
    for (std::uint32_t wheel = 1u; wheel < wheelCount; ++wheel) {
        const GmVec3 &point =
                facts::Wheel(made, wheel).restSurfacePose.translation;
        if (point.x < minimum.x) minimum.x = point.x;
        if (point.y < minimum.y) minimum.y = point.y;
        if (point.z < minimum.z) minimum.z = point.z;
        if (maximum.x < point.x) maximum.x = point.x;
        if (maximum.y < point.y) maximum.y = point.y;
        if (maximum.z < point.z) maximum.z = point.z;
        bottomYSum = bottomYSum +
                     (point.y - facts::Wheel(made, wheel).rollingRadius);
    }
    // GmBoxAligned::SetMinMax
    const GmVec3 center = {(minimum.x + maximum.x) * 0.5f,
                           (minimum.y + maximum.y) * 0.5f,
                           (minimum.z + maximum.z) * 0.5f};
    const float halfLength = (maximum.z - minimum.z) * 0.5f;

    ReplayDynaParameters parameters = run.car->dynaParameters;
    parameters.mass = body.solidPhysicalMass;
    parameters.linearDampingScale = 0.0f;
    parameters.angularDampingScale = 0.0f;
    parameters.maxStepDistance = body.solidPhysicalResponseCoefB;
    parameters.forceScale = body.groundedSolidFeedback1;
    parameters.localCenterOfMass = center;
    parameters.localCenterOfMass.y =
            exact::Divide(1.0f, static_cast<float>(wheelCount)) * bottomYSum +
            body.solidCenterYOffset;
    parameters.localCenterOfMass.z =
            center.z + body.solidCenterZHalfExtentScale * halfLength;

    const float width = body.solidInertiaBoxSize.x * 2.0f;
    const float height = body.solidInertiaBoxSize.y * 2.0f;
    const float length = 2.0f * body.solidInertiaBoxSize.z;
    const float inertiaScale =
            exact::Divide(1.0f, body.solidInertiaMass) * 12.0f;
    GmMat3 &inertia = parameters.inverseBodyInertia;
    inertia = {};
    inertia.basisX.x = exact::Divide(
            inertiaScale, height * height + length * length);
    inertia.basisY.y = exact::Divide(
            inertiaScale, length * length + width * width);
    inertia.basisZ.z = exact::Divide(
            inertiaScale, width * width + height * height);
    return parameters;
}

// ReplayVehicleSimulation::UpdateBody
template<typename State>
__device__ inline void UpdateBody(
        RaceScriptRun<State> &run,
        std::uint32_t setup,
        bool asOnGround) {
    State &candidate = *run.candidate;
    const std::uint32_t now = candidate.raceClips.setup;
    if (setup != now) InstallTuning(run, setup);
    run.car->dynaParameters = BodyFromTuning(run);
    race_clips::detail::UpdateBody(candidate, run.car, asOnGround);
    // The setup's own again, for a respawn.
    run.car->dynaParameters = run.first[setup].dynaParameters;
    if (setup != now) InstallTuning(run, now);
}

// ReplayVehicleSimulation::ScriptPlayer
template<typename State>
__device__ inline RaceScriptPlayer Player(
        const RaceScriptRun<State> &run,
        const HipCandidatePhysicsState &candidate,
        std::uint32_t timeMs) {
    const CHmsDyna::CHmsStateDyna &body = candidate.body.current;
    const ReplayRaceProgress &progress = candidate.race.progress;
    RaceScriptPlayer player;
    player.speedKmh =
            ::race_clips::Dot(body.rotation.basisZ, body.linearSpeed) * 3.6f;
    player.raceTimeMs = static_cast<std::int32_t>(
            race_clips::RaceTimeMs(candidate.raceClips, timeMs));
    player.raceState = progress.raceCompleted ? scripts::RaceFinished
                       : candidate.raceClips.raceStarted != 0u
                               ? scripts::RaceRunning
                               : scripts::RaceBeforeStart;
    player.respawnCount = run.state->respawnCount;
    player.lap = progress.completedLapCount;
    player.timeMs = timeMs;
    player.position = body.position;
    return player;
}

// ReplayVehicleSimulation::Respawn. `Respawned` tells the scripts.
template<typename State>
__device__ bool Respawn(RaceScriptRun<State> &run);

// What scripts::ScriptHost asks of a race.
template<typename State>
class Race {
public:
    __device__ explicit Race(RaceScriptRun<State> &run)
        : run_(run), candidate_(*run.candidate) {}

    __device__ scripts::ScriptField Find(
            scripts::HostObject object,
            std::uint32_t offset) {
        switch (object) {
        case scripts::HostObject::Car:
            return scripts::fields::OfCar(
                    candidate_.vehicle,
                    run_.memory + (run_.packed->facts.hostMemory +
                                   scripts::host_memory::CarPlaces -
                                   scripts::MemoryBase) /
                                          4u,
                    offset);
        case scripts::HostObject::Dyna:
            return scripts::fields::OfDyna(
                    candidate_.body.write, candidate_.body.current,
                    candidate_.body.temporary, offset);
        case scripts::HostObject::Wheel: {
            const std::uint32_t number = offset >> scripts::HostIndexShift;
            if (number >= WheelCount()) return {};
            const HipWheelState &wheel =
                    candidate_.vehicle.wheels.values[number];
            return scripts::fields::OfWheel(
                    wheel.realTime, wheel.previousPhysics,
                    wheel.currentPhysics,
                    offset & ((1u << scripts::HostIndexShift) - 1u));
        }
        default: return {};
        }
    }

    __device__ std::uint32_t WheelCount() const {
        return candidate_.vehicle.wheels.count;
    }
    __device__ std::uint32_t Setup() const { return candidate_.raceClips.setup; }

    // ReplayVehicleSimulation::RunAction
    __device__ bool RunAction(std::uint32_t action, std::uint32_t axes) {
        HipRaceClipState &state = candidate_.raceClips;
        const bool hadMagnets = run_.first[state.setup].magnets != 0u;
        RaceClipProgress progress = state.Progress();
        RaceCarUpdate update;
        ::race_clips::Run(run_.tables, action, progress,
                          candidate_.body.current.linearSpeed, update);
        std::uint32_t installed = state.setup;
        for (std::uint32_t index = 0u; index < update.carChangeCount;
             ++index) {
            installed = race_clips::detail::ChangeCar(
                    run_.first, candidate_, installed,
                    update.carChanges[index]);
        }
        state.SetProgress(progress);
        const HipPackedStaticConfigurationHeader *setup =
                run_.first + state.setup;
        if (update.setup) {
            race_clips::detail::InstallSetup(candidate_, setup);
        }
        if (setup->magnets == 0u || !hadMagnets) {
            if ((axes & 1u) != 0u) state.gravity.x = setup->gravity.x;
            if ((axes & 2u) != 0u) state.gravity.y = setup->gravity.y;
            if ((axes & 4u) != 0u) state.gravity.z = setup->gravity.z;
        }
        InstallTuning(run_, state.setup);
        if (update.setup) InstallScale(run_);
        if (update.body != RaceCarUpdate::NoBody) {
            detail::UpdateBody(run_, update.body, update.bodyAsOnGround);
        }
        if (update.freeWheeling != ERaceCarFreeWheeling::Stays) {
            candidate_.vehicle.controls.forcedLowSpeedFriction =
                    update.freeWheeling == ERaceCarFreeWheeling::Starts;
        }
        return update.carChangeCount != 0u;
    }

    __device__ void UpdateBody(bool asOnGround) {
        const std::uint32_t setup = candidate_.raceClips.setup;
        InstallTuning(run_, setup);
        detail::UpdateBody(
                run_, setup,
                asOnGround || run_.first->raceClips.bodyAsOnGround != 0u);
    }

    __device__ scripts::geometry::Vector Gravity() const {
        const GmVec3 &gravity = candidate_.raceClips.gravity;
        return {gravity.x, gravity.y, gravity.z};
    }
    __device__ void SetGravity(const scripts::geometry::Vector &gravity) {
        candidate_.raceClips.gravity = {gravity.x, gravity.y, gravity.z};
    }
    __device__ scripts::geometry::Vector Size() const {
        const GmVec3 scale = CarScale(run_, Setup());
        return {scale.x, scale.y, scale.z};
    }

    __device__ bool Block(bool blocked) {
        candidate_.vehicle.integration.speedBlocked = blocked;
        return true;
    }

    // ReplayVehicleSimulation::PassBlock
    __device__ ScriptWaypoint TriggerWaypoint(std::uint32_t block) {
        PassedWaypoint passed;
        const HipStaticConfigurationSection &placements =
                run_.packed->placementOfNumber;
        if (block >= placements.count) return passed.waypoint;
        const std::uint32_t placement = tuning::Section<std::uint32_t>(
                run_.first, placements)[block];
        if (placement == RaceScriptContact::NoBlock) return passed.waypoint;
        const HipSceneActor *actors =
                collision::detail::SceneSection<HipSceneActor>(
                        run_.scene, run_.scene->actors);
        for (std::uint32_t index = 0u; index < run_.scene->actors.count;
             ++index) {
            if (actors[index].purpose ==
                        static_cast<std::uint32_t>(
                                StaticScenePurpose::CheckpointTrigger) &&
                actors[index].hasCheckpoint &&
                actors[index].raceBlockId == placement + 1u) {
                ::forevervalidator::simulation::hip::race::OnTriggerContact(
                        candidate_, actors[index], passed);
                break;
            }
        }
        return passed.waypoint;
    }

    // ReplayVehicleSimulation::ContactTreeLetter; the car's shapes have no
    // names in the simulation.
    __device__ std::uint32_t TreeName(bool car, std::uint32_t index) const {
        if (car || run_.contactSurface >= run_.scene->surfaceNames.count) {
            return 0u;
        }
        const std::uint32_t name =
                collision::detail::SceneSection<std::uint32_t>(
                        run_.scene,
                        run_.scene->surfaceNames)[run_.contactSurface];
        const std::uint8_t *letters =
                collision::detail::SceneSection<std::uint8_t>(
                        run_.scene, run_.scene->names) +
                name;
        for (std::uint32_t before = 0u; before < index; ++before) {
            if (letters[before] == 0u) return 0u;
        }
        return letters[index];
    }

    // Read from the memory where it matters.
    __device__ void ChangeBlock(std::uint32_t) {}

    // ReplayVehicleSimulation::RespawnByScript
    __device__ bool Respawn() {
        if (candidate_.race.progress.checkpointCount == 0u ||
            !detail::Respawn(run_)) {
            return false;
        }
        // The car already had the keys of the next tick, which are gone.
        transition::ApplyControls(candidate_, {});
        ++run_.ownRespawns;
        return true;
    }
    __device__ bool GiveUp() {
        ReplayRaceProgress &progress = candidate_.race.progress;
        if (!progress.raceCompleted) progress.raceGivenUp = true;
        return true;
    }
    __device__ bool Scale(const scripts::geometry::Vector &scale) {
        if (scale.x == 0.0f && scale.y == 0.0f && scale.z == 0.0f) {
            return false;
        }
        std::uint32_t *words =
                HostWords(run_, scripts::host_memory::CarScale);
        words[0] = scripts::math::BitsOf(scale.x);
        words[1] = scripts::math::BitsOf(scale.y);
        words[2] = scripts::math::BitsOf(scale.z);
        InstallScale(run_);
        return true;
    }
    __device__ bool SetSpawnRotation(
            bool respawn,
            const scripts::geometry::Matrix &rotation) {
        const float *m = rotation.m;
        GmIso4 location = Spawn(respawn);
        location.rotation = {{m[0], m[3], m[6]},
                             {m[1], m[4], m[7]},
                             {m[2], m[5], m[8]}};
        SetSpawn(respawn, location);
        return true;
    }
    __device__ bool SetSpawnPosition(
            bool respawn,
            const scripts::geometry::Vector &position) {
        GmIso4 location = Spawn(respawn);
        location.translation = {position.x, position.y, position.z};
        SetSpawn(respawn, location);
        return true;
    }

private:
    __device__ const GmIso4 &Spawn(bool respawn) const {
        return respawn ? candidate_.race.player.currentSpawnLocation
                       : candidate_.race.player.previousSpawnLocation;
    }
    __device__ void SetSpawn(bool respawn, const GmIso4 &location) {
        HipRacePhysicsState &race = candidate_.race;
        if (!respawn) {
            race.player.previousSpawnLocation = location;
            // ReplayVehicleScripts::KeepSpawn
            *HostWords(run_, scripts::host_memory::SpawnSet) = 1u;
            const std::uint32_t *from =
                    reinterpret_cast<const std::uint32_t *>(&location);
            std::uint32_t *kept =
                    HostWords(run_, scripts::host_memory::Spawn);
            for (std::uint32_t word = 0u;
                 word < scripts::host_memory::SpawnWords; ++word) {
                kept[word] = from[word];
            }
            return;
        }
        race.player.currentSpawnLocation = location;
        race.playerSpawnLocation.present = true;
        race.playerSpawnLocation.value = location;
    }

    RaceScriptRun<State> &run_;
    State &candidate_;
};

// The scripts of a candidate for one call.
template<typename State>
struct CarScripts : RaceScripts<Race<State>> {
    __device__ CarScripts(RaceScriptRun<State> &run, Race<State> &race)
        : RaceScripts<Race<State>>(run.program, run.packed->facts, run.groups,
                                   run.tables, run.memory, run.stack, race) {}
};

// Every call of the scripts, at one place in the program. What a call does not
// need stays as it is.
enum class Call : std::uint32_t {
    Event,
    Frame,
    FrameBeforeStart,
    Input,
    Waypoint,
    Contact,
};

struct CallArguments {
    Call call = Call::Event;
    scripts::ScriptEvent event = scripts::ScriptEvent::Start;
    std::uint32_t block = 0u;
    RaceScriptInput input{};
    RaceScriptContact *contact = nullptr;
    RaceScriptPlayer player{};
};

// Whether a script took it from the game.
template<typename State>
__device__ __noinline__ bool Run(
        RaceScriptRun<State> &run,
        const CallArguments &arguments) {
    const State &candidate = *run.candidate;
    if (run.state->stopped != 0u || run.Failed() ||
        candidate.race.progress.raceGivenUp) {
        return false;
    }
    Race<State> race(run);
    CarScripts<State> called(run, race);
    bool handled = false;
    bool good = true;
    switch (arguments.call) {
    case Call::Event:
        good = called.Event(arguments.event, arguments.player);
        break;
    case Call::Frame: {
        const CHmsDyna::CHmsStateDyna &body = candidate.body.write;
        good = called.Frame({body.rotation, body.position}, arguments.player);
        break;
    }
    case Call::FrameBeforeStart:
        called.FrameBeforeStart(arguments.player);
        break;
    case Call::Input:
        good = called.Input(arguments.input, arguments.player, &handled);
        break;
    case Call::Waypoint:
        good = called.Waypoint(arguments.event, arguments.block,
                                arguments.player);
        break;
    case Call::Contact:
        good = called.Contact(*arguments.contact, arguments.player, &handled);
        break;
    }
    if (!good) {
        run.state->stopped = 1u;
        if (called.TookTooLong()) run.unsupported = true;
    }
    if (called.NeedsStack() ||
        (run.memory[ScriptMemory::Full] != 0u &&
         run.program.memoryWords < run.packed->memoryWords)) {
        run.state->outOfMemory = 1u;
    }
    return handled;
}

template<typename State>
__device__ bool Respawn(RaceScriptRun<State> &run) {
    State &candidate = *run.candidate;
    if (!candidate.race.playerSpawnLocation.present) return false;
    ++run.state->respawnCount;
    Race<State> race(run);
    CarScripts<State>(run, race).Respawned();
    *HostWords(run, scripts::host_memory::TuningChanged) = 0u;
    for (std::uint32_t axis = 0u; axis < 3u; ++axis) {
        HostWords(run, scripts::host_memory::CarScale)[axis] = 0u;
    }
    // Without anything that scripts wrote.
    HipControlTick tick;
    tick.timeMs = run.timeMs;
    tick.controls = run.controls;
    race_clips::Respawn(candidate, run.first, tick, false);
    TakeSetup(run, candidate.raceClips.setup);
    return true;
}

// How many frames the game drew between a tick and the next one.
template<typename State>
__device__ inline std::uint32_t FramesAfter(
        const RaceScriptRun<State> &run,
        std::uint32_t timeMs) {
    // How often a list of ticks has the tick.
    const auto entries = [&](const HipStaticConfigurationSection &section) {
        const std::uint32_t *ticks =
                tuning::Section<std::uint32_t>(run.first, section);
        std::uint32_t begin = 0u;
        std::uint32_t end = section.count;
        while (begin < end) {
            const std::uint32_t middle = begin + (end - begin) / 2u;
            if (ticks[middle] < timeMs) {
                begin = middle + 1u;
            } else {
                end = middle;
            }
        }
        std::uint32_t count = 0u;
        while (begin + count < section.count &&
               ticks[begin + count] == timeMs) {
            ++count;
        }
        return count;
    };
    return entries(run.first->ticksWithoutFrame) != 0u
            ? 0u
            : 1u + entries(run.packed->ticksWithMoreFrames);
}

}  // namespace detail

template<typename State>
__device__ void RaceScriptRun<State>::Keep() {
    if (kept == nullptr) return;
    const std::uint32_t *from = reinterpret_cast<const std::uint32_t *>(state);
    const std::uint32_t used =
            HipRaceScriptPlaces::Memory +
            memory[::forevervalidator::scripts::ScriptMemory::HeapTop];
    for (std::uint32_t word = 0u; word < used; ++word) kept[word] = from[word];
}

template<typename State>
__device__ void RaceScriptRun<State>::TakeKept() {
    std::uint32_t *to = reinterpret_cast<std::uint32_t *>(state);
    const std::uint32_t used =
            HipRaceScriptPlaces::Memory +
            kept[HipRaceScriptPlaces::Memory +
                 ::forevervalidator::scripts::ScriptMemory::HeapTop];
    const std::uint32_t outOfMemory = state->outOfMemory;
    for (std::uint32_t word = 0u; word < used; ++word) to[word] = kept[word];
    state->outOfMemory = outOfMemory;
    ownRespawns = 0u;
    detail::InstallTuning(*this, candidate->raceClips.setup);
    detail::ScaleCar(*this);
}

// ReplayVehicleSimulation::OnWaypoint
template<typename State>
__device__ void RaceScriptRun<State>::PassWaypoint(
        ScriptWaypoint waypoint,
        std::uint32_t raceBlockId) {
    const HipStaticConfigurationSection &numbers = packed->numberOfPlacement;
    if (raceBlockId - 1u >= numbers.count) return;
    const std::uint32_t block =
            tuning::Section<std::uint32_t>(first, numbers)[raceBlockId - 1u];
    if (block == RaceScriptContact::UnlistedBlock) return;
    detail::CallArguments arguments;
    arguments.call = detail::Call::Waypoint;
    arguments.event = waypoint == ScriptWaypoint::Finish
            ? scripts::ScriptEvent::Finish
            : waypoint == ScriptWaypoint::Lap
            ? scripts::ScriptEvent::Lap
            : scripts::ScriptEvent::CheckPoint;
    arguments.block = block;
    arguments.player = detail::Player(*this, *candidate, timeMs);
    detail::Run(*this, arguments);
    detail::InstallTuning(*this, candidate->raceClips.setup);
}

// ReplayVehicleSimulation::TakeContact
template<typename State>
template<typename Contact>
__device__ bool RaceScriptRun<State>::TakeContact(
        Contact &contact,
        std::uint32_t ownMaterial,
        std::uint32_t actor,
        std::uint32_t surface) {
    if (packed->handlesContacts == 0u) return false;
    const std::uint32_t placement =
            collision::detail::SceneSection<HipSceneActorBlock>(
                    scene, scene->actorBlocks)[actor].placement;
    const HipStaticConfigurationSection &numbers = packed->numberOfPlacement;
    RaceScriptContact seen;
    seen.material = ownMaterial;
    seen.normal = contact.localNormal;
    seen.point = contact.localPoint;
    seen.speed = contact.localSpeed;
    seen.replacement = contact.replacement;
    seen.accepted = contact.accepted ? 1u : 0u;
    seen.otherMaterial = contact.peerMaterial;
    seen.block = placement == HipSceneActorBlock::None
            ? RaceScriptContact::NoBlock
            : placement < numbers.count
            ? tuning::Section<std::uint32_t>(first, numbers)[placement]
            : RaceScriptContact::UnlistedBlock;
    seen.part = contact.wheelIndex == UINT32_MAX ? 0u
                                                 : contact.wheelIndex + 1u;
    contactSurface = surface;
    detail::CallArguments arguments;
    arguments.call = detail::Call::Contact;
    arguments.contact = &seen;
    arguments.player = detail::Player(*this, *candidate, timeMs);
    const bool taken = detail::Run(*this, arguments);
    contactSurface = UINT32_MAX;
    detail::InstallTuning(*this, candidate->raceClips.setup);
    contact.localNormal = seen.normal;
    contact.localPoint = seen.point;
    contact.localSpeed = seen.speed;
    contact.replacement = seen.replacement;
    contact.accepted = seen.accepted != 0u;
    contact.peerMaterial = seen.otherMaterial;
    return taken;
}

template<typename State>
__device__ bool RaceScriptRun<State>::FindBlock(
        std::uint32_t actor,
        BlockPlace &place) const {
    if (packed->changesBlocks == 0u) return false;
    const HipSceneActorBlock block =
            collision::detail::SceneSection<HipSceneActorBlock>(
                    scene, scene->actorBlocks)[actor];
    const HipStaticConfigurationSection &numbers = packed->numberOfPlacement;
    if (block.isMainBody == 0u || block.placement >= numbers.count) {
        return false;
    }
    const std::uint32_t number =
            tuning::Section<std::uint32_t>(first, numbers)[block.placement];
    if (number >= packed->placementOfNumber.count) return false;
    const std::uint32_t record =
            packed->facts.blocks + number * scripts::block_record::Bytes;
    const std::uint32_t change =
            detail::Word(*this, record + scripts::block_record::State);
    if (change == 0u) return false;
    const std::uint32_t changed = detail::Word(*this, change);
    place.collides =
            ((detail::Word(*this, record + scripts::block_record::Applied) &
              scripts::BlockHasNoCollision) != 0u) ==
            ((changed & scripts::block_state::CollisionBit) != 0u);
    place.moved = (changed & scripts::block_state::MovedBit) != 0u;
    if (place.moved) {
        float m[12];
        for (std::uint32_t index = 0u; index < 12u; ++index) {
            m[index] = scripts::math::FloatOf(detail::Word(
                    *this,
                    change + scripts::block_state::Location + index * 4u));
        }
        place.location = {{{m[0], m[3], m[6]},
                           {m[1], m[4], m[7]},
                           {m[2], m[5], m[8]}},
                          {m[9], m[10], m[11]}};
    }
    return true;
}

// ReplayVehicleSimulation::RestoreRuntimeClone: before the first step of a
// launch.
template<typename State>
__device__ inline void Restore(RaceScriptRun<State> &run) {
    run.installed[0] = 0u;
    detail::InstallTuning(run, run.candidate->raceClips.setup);
}

namespace detail {

// ReplayVehicleSimulation::PrepareStep
template<typename State>
__device__ inline void PrepareStep(
        RaceScriptRun<State> &run,
        const HipControlTick &tick) {
    State &candidate = *run.candidate;
    transition::PrepareStep(candidate, tick, run.car);
    if ((tick.actionFlags & HipControlActionResetAtRaceStart) == 0u) return;
    candidate.raceClips.raceStarted = 1u;
    candidate.raceClips.raceStartTimeMs = tick.timeMs;
    CallArguments start;
    start.call = Call::Event;
    start.event = scripts::ScriptEvent::Start;
    start.player = Player(run, candidate, tick.timeMs);
    start.player.raceState = scripts::RaceBeforeStart;
    Run(run, start);
    // The game lets the car go after the mod told the scripts.
    candidate.vehicle.integration.speedBlocked = false;
    transition::detail::VehicleReset(candidate, run.car);
    dynamics::RefreshBodyParameters(candidate);
}

// ReplayVehicleSimulation::HearsInputs and RunScriptInput. Returns how often
// the car went back to a checkpoint.
template<typename State>
__device__ inline std::uint32_t HearInputs(
        RaceScriptRun<State> &run,
        const HipControlTick &tick,
        const ReplayScriptInputs &inputs,
        std::uint32_t &respawns) {
    State &candidate = *run.candidate;
    std::uint32_t respawned = 0u;
    if (race::IsOver(candidate.race.progress) ||
        candidate.raceClips.raceStarted == 0u) {
        return respawned;
    }
    const ReplayScriptInput *list =
            reinterpret_cast<const ReplayScriptInput *>(&inputs.inputs);
    for (std::uint32_t index = 0u; index < inputs.count; ++index) {
        const ReplayScriptInput &input = list[index];
        CallArguments heard;
        heard.call = Call::Input;
        heard.input.kind = static_cast<std::uint32_t>(input.kind);
        if (input.kind == ReplayScriptInputKind::Steer ||
            input.kind == ReplayScriptInputKind::Gas) {
            heard.input.analog = exact::Divide(
                    -static_cast<float>(input.value),
                    static_cast<float>(forevervalidator::kAnalogInputScale));
        } else {
            heard.input.enabled = input.value != 0;
        }
        heard.player = Player(run, candidate, tick.timeMs);
        const bool handled = Run(run, heard);
        InstallTuning(run, candidate.raceClips.setup);
        if (input.kind == ReplayScriptInputKind::Respawn &&
            input.value != 0 && respawns != 0u) {
            --respawns;
            if (!handled && Respawn(run)) ++respawned;
        }
    }
    return respawned;
}

// ReplayVehicleSimulation::RunScriptFrames
template<typename State>
__device__ inline void RunFrames(
        RaceScriptRun<State> &run,
        const HipControlTick &tick) {
    State &candidate = *run.candidate;
    if (race::IsOver(candidate.race.progress)) return;
    const std::uint32_t frames = FramesAfter(run, tick.timeMs - tick.periodMs);
    CallArguments drawn;
    if (candidate.raceClips.raceStarted == 0u) {
        if (frames == 0u) return;
        drawn.call = Call::FrameBeforeStart;
        drawn.player = Player(run, candidate, tick.timeMs);
        Run(run, drawn);
        return;
    }
    drawn.call = Call::Frame;
    for (std::uint32_t frame = 0u; frame < frames; ++frame) {
        race_clips::TurnMagnets(run.first, candidate);
        drawn.player = Player(run, candidate, tick.timeMs);
        Run(run, drawn);
        InstallTuning(run, candidate.raceClips.setup);
    }
}

}  // namespace detail

// The candidate's scripts, or nothing for a map without any.
template<bool Scripted, typename State>
__device__ inline auto OpenLaunch(
        State &candidate,
        const void *configuration,
        const void *scene,
        const HipRaceScriptLaunch &launch,
        std::uint32_t slot,
        bool starts = true) {
    if constexpr (Scripted) {
        RaceScriptRun<State> run = Open(
                candidate,
                static_cast<const HipPackedStaticConfigurationHeader *>(
                        configuration),
                static_cast<const HipPackedSceneHeader *>(scene),
                launch.places,
                launch.words +
                        static_cast<std::uint64_t>(slot) * launch.places.words);
        if (starts && launch.start != nullptr) {
            const std::uint32_t used =
                    HipRaceScriptPlaces::Memory +
                    launch.start[HipRaceScriptPlaces::Memory +
                                 ::forevervalidator::scripts::ScriptMemory::
                                         HeapTop];
            std::uint32_t *words = reinterpret_cast<std::uint32_t *>(run.state);
            for (std::uint32_t word = 0u; word < used; ++word) {
                words[word] = launch.start[word];
            }
        }
        Restore(run);
        return run;
    } else {
        return NoRaceScripts{};
    }
}

// AddScriptInput in replay_control_plan.cpp, for an input of a search. `action`
// is a PhysicsSandboxInputAction.
__device__ inline void AddInput(
        ReplayScriptInputs &inputs,
        std::uint32_t action,
        bool active,
        std::int32_t analog) {
    ReplayScriptInput input;
    input.value = active ? 1 : 0;
    switch (action) {
    case 1u: input.kind = ReplayScriptInputKind::Accelerate; break;
    case 2u:
        input = {ReplayScriptInputKind::Gas, analog};
        break;
    case 3u: input.kind = ReplayScriptInputKind::Brake; break;
    case 4u:
        input = {ReplayScriptInputKind::Steer, analog};
        break;
    case 5u: input.kind = ReplayScriptInputKind::SteerLeft; break;
    case 6u: input.kind = ReplayScriptInputKind::SteerRight; break;
    case 9u: input.kind = ReplayScriptInputKind::Respawn; break;
    case 10u: input.kind = ReplayScriptInputKind::Horn; break;
    case 11u: input.kind = ReplayScriptInputKind::TMUnlimiterKey1; break;
    case 12u: input.kind = ReplayScriptInputKind::TMUnlimiterKey2; break;
    default: return;
    }
    ReplayScriptInput *list =
            reinterpret_cast<ReplayScriptInput *>(&inputs.inputs);
    if (inputs.count < ReplayScriptInputs::Capacity) {
        list[inputs.count++] = input;
        return;
    }
    for (std::uint32_t index = ReplayScriptInputs::Capacity; index-- > 0u;) {
        if (list[index].kind != input.kind) continue;
        list[index] = input;
        return;
    }
}

// race_clips::CarConfiguration, with what scripts wrote.
template<typename Scripts>
__device__ inline const HipPackedStaticConfigurationHeader *CarConfiguration(
        const void *first,
        const HipCandidatePhysicsState &candidate,
        const Scripts &scripts) {
    if constexpr (Scripts::Runs) {
        return scripts.car;
    } else {
        return race_clips::CarConfiguration(
                static_cast<const HipPackedStaticConfigurationHeader *>(first),
                candidate);
    }
}

// race_clips::FinishStep. Scripts have had the frame before the physics of the
// tick after it.
template<typename State, typename Scripts>
__device__ inline void FinishStep(
        const void *first,
        State &candidate,
        std::uint32_t timeMs,
        const Scripts &) {
    const auto *configuration =
            static_cast<const HipPackedStaticConfigurationHeader *>(first);
    if constexpr (Scripts::Runs) {
        if (configuration->blockClock != HipBlockClock::Still) {
            race_clips::MoveBlocks(configuration, candidate.raceClips, timeMs);
        }
    } else {
        race_clips::FinishStep(configuration, candidate, timeMs);
    }
}

// Everything of a tick before its physics. Returns how often the car went back
// to a checkpoint.
template<typename State>
__device__ __noinline__ std::uint32_t BeforePhysics(
        RaceScriptRun<State> &run,
        const HipControlTick &tick,
        const ReplayScriptInputs &inputs) {
    State &candidate = *run.candidate;
    run.timeMs = tick.timeMs;
    run.controls = tick.controls;
    if (!candidate.firstStep) detail::PrepareStep(run, tick);
    std::uint32_t respawns = tick.respawnAtCheckpointCount;
    std::uint32_t respawned = detail::HearInputs(run, tick, inputs, respawns);
    for (; respawns != 0u; --respawns) {
        if (detail::Respawn(run)) ++respawned;
    }
    detail::RunFrames(run, tick);
    return respawned;
}

// ReplayVehicleSimulation::SteppedForScripts. Returns how often scripts have
// put the car back since the last call.
template<typename State>
__device__ inline std::uint32_t Stepped(RaceScriptRun<State> &run) {
    detail::Race<State> race(run);
    detail::CarScripts<State>(run, race).Stepped(
            run.candidate->body.write.rotation,
            run.candidate->body.write.position);
    const std::uint32_t respawns = run.ownRespawns;
    run.ownRespawns = 0u;
    return respawns;
}

}  // namespace forevervalidator::simulation::hip::race_scripts

#endif
