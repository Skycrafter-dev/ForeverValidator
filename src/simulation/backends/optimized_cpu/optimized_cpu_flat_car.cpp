#include "simulation/backends/optimized_cpu/optimized_cpu_flat_car.h"

#if FOREVERVALIDATOR_INLINE_X86_BINARY32

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <limits>
#include <utility>

#include "engine/core/binary32_math.h"
#include "engine/core/mw_cmd_buffer_core.h"
#include "engine/physics/collision/hms_collision.h"
#include "engine/physics/dynamics/hms_corpus.h"
#include "engine/physics/dynamics/hms_dyna.h"
#include "engine/physics/dynamics/hms_item.h"
#include "engine/scene/scene_vehicle_car_internal.h"
#include "engine/rendering/plug_bitmap.h"
#include "engine/resources/plug_file_img.h"
#include "engine/scene/scene_vehicle_water_zone.h"
#include "simulation/backends/optimized_cpu/optimized_cpu_body_turn.h"
#include "simulation/backends/optimized_cpu/optimized_cpu_car_step.h"
#include "simulation/backends/optimized_cpu/optimized_cpu_contact_order.h"
#include "simulation/backends/optimized_cpu/optimized_cpu_native_binary32_collision.h"
#include "simulation/backends/optimized_cpu/optimized_cpu_vehicle_force_types.h"
#include "simulation/backends/optimized_cpu/optimized_cpu_vehicle_forces.h"
#include "simulation/backends/optimized_cpu/optimized_cpu_vehicle_math.h"

namespace forevervalidator::simulation {

using namespace SceneVehicleCarDynamics;

namespace {

using Vector = OptimizedCpuVector3;

#if defined(__GNUC__) || defined(__clang__)
#define FV_FLAT_HAS_TARGETS 1
#else
#define FV_FLAT_HAS_TARGETS 0
#endif

GM_INLINE __m128 All(float value) noexcept { return _mm_set1_ps(value); }
GM_INLINE __m128 Pick(__m128 mask, __m128 taken, __m128 other) noexcept {
    return _mm_or_ps(_mm_and_ps(mask, taken), _mm_andnot_ps(mask, other));
}
using Wheels3 = OptimizedCpuWheels3;

GM_INLINE __m128 Add(__m128 a, __m128 b) noexcept { return _mm_add_ps(a, b); }
GM_INLINE __m128 Sub(__m128 a, __m128 b) noexcept { return _mm_sub_ps(a, b); }
GM_INLINE __m128 Mul(__m128 a, __m128 b) noexcept { return _mm_mul_ps(a, b); }

// One lane for each bit.
GM_INLINE __m128 MaskOf(std::uint32_t bits) noexcept {
    const __m128i lanes = _mm_setr_epi32(1, 2, 4, 8);
    return _mm_castsi128_ps(_mm_cmpeq_epi32(
            _mm_and_si128(_mm_set1_epi32(static_cast<int>(bits)), lanes),
            lanes));
}

GM_INLINE void Turned(const Wheels3 &vectors, Vector (&each)[4]) noexcept {
    const __m128 zero = _mm_setzero_ps();
    const __m128 lowXy = _mm_unpacklo_ps(vectors.x, vectors.y);
    const __m128 highXy = _mm_unpackhi_ps(vectors.x, vectors.y);
    const __m128 lowZ = _mm_unpacklo_ps(vectors.z, zero);
    const __m128 highZ = _mm_unpackhi_ps(vectors.z, zero);
    each[0].lanes = _mm_movelh_ps(lowXy, lowZ);
    each[1].lanes = _mm_movehl_ps(lowZ, lowXy);
    each[2].lanes = _mm_movelh_ps(highXy, highZ);
    each[3].lanes = _mm_movehl_ps(highZ, highXy);
}

// The lowest bit set.
GM_INLINE std::size_t FirstOf(std::uint32_t bits) noexcept {
    return (bits & 1u) != 0u ? 0u
            : (bits & 2u) != 0u ? 1u
            : (bits & 4u) != 0u ? 2u
                                : 3u;
}

GM_INLINE std::uint32_t CountOf(std::uint32_t bits) noexcept {
    constexpr std::uint64_t Counts = 0x4332322132212110ull;
    return static_cast<std::uint32_t>(Counts >> (4u * bits)) & 7u;
}

GM_INLINE Vector WithoutLast(__m128 lanes) noexcept {
    return {_mm_and_ps(lanes, _mm_castsi128_ps(_mm_setr_epi32(-1, -1, -1, 0)))};
}

// A root is below the length exactly if the square is below this.
float LeastSquare(float length) noexcept {
    if (!(length > 0.0f)) {
        return 0.0f;
    }
    float square = length * length;
    while (VehicleSqrt(square) < length) {
        square = std::nextafter(square, std::numeric_limits<float>::infinity());
    }
    while (square > 0.0f &&
           !(VehicleSqrt(std::nextafter(square, 0.0f)) < length)) {
        square = std::nextafter(square, 0.0f);
    }
    return square;
}

}  // namespace

// ---------------------------------------------------------------------------
// What the car is made of.

bool OptimizedCpuFlatCar::BuildShape(void) {
    CSceneVehicleCar &car = *car_;
    const CSceneVehicleCarTuning &tuning = *tuning_;
    const OptimizedCpuCompiledVehicleTuning &compiled =
            *context_->compiledTuning_;
    const CSceneVehicleCarGearedDriveTuning &drive = tuning.gearedDrive;
    if (tuning.handlingModel != CSceneVehicleCarHandlingModel_GearedDrive ||
        tuning.wheelForceMode !=
                CSceneVehicleCarWheelForceMode_FollowAbsorbWithImpulse ||
        car.wheels.size() != WheelCount ||
        !(drive.lateralForceScale >= 0.0f) ||
        !context_->collisionBoundsPlan_.IsFor(context_->collisionTree_) ||
        car.MaterialContainer() == nullptr ||
        compiled.airControlZScale.IsEmpty()) {
        return false;
    }

    Shape &shape = shape_;
    hasAvx2_ = OptimizedCpuPacketIsaInUse() == OptimizedCpuPacketIsa::Avx2 ||
               OptimizedCpuPacketIsaInUse() == OptimizedCpuPacketIsa::Avx512;
    shape.restartsAirControl = 0u;
    for (std::size_t index = 0u; index < WheelCount; ++index) {
        const CSceneVehicleCar::SSimulationWheel &wheel = car.wheels[index];
        CPlugTree *const tree = wheel.surfaceHandler.Tree();
        if (tree == nullptr || !tree->HasLocalTransform()) {
            return false;
        }
        shape.restartsAirControl |=
                wheel.killsLateralSpeedOnContact ? 1u << index : 0u;
        const GmIso4 &rest = wheel.surfaceHandler.RestPose();
        shape.rest[index] = rest;
        shape.tree[index] = tree;
        shape.isFront[index] = IsFrontVehicleWheel(wheel.axle);
        shape.restLast[index] =
                _mm_setr_ps(rest.rotation.basisZ.z, rest.translation.x, 0.0f,
                            rest.translation.z);
        shape.restY.each[index] = rest.translation.y;
        shape.pointX.each[index] = wheel.forceApplicationPoint.x;
        shape.pointY.each[index] = wheel.forceApplicationPoint.y;
        shape.pointZ.each[index] = wheel.forceApplicationPoint.z;
        shape.rollingRadius.each[index] = wheel.rollingRadius;
    }
    std::uint32_t fronts = 0u;
    for (std::size_t index = 0u; index < WheelCount; ++index) {
        fronts |= shape.isFront[index] ? 1u << index : 0u;
    }
    shape.front.all = MaskOf(fronts);

    const GmBoxAligned &water = car.WaterState().boxLocal;
    shape.waterReach =
            1.0f + 1.01f * (std::fabs(water.center.x) +
                            std::fabs(water.center.y) +
                            std::fabs(water.center.z) +
                            std::fabs(water.halfExtents.x) +
                            std::fabs(water.halfExtents.y) +
                            std::fabs(water.halfExtents.z));

    const CSceneVehicleCarTransmissionTuning &gears = drive.transmission;
    shape.gearCount = gears.gearSpeedRatio.size();
    for (const std::size_t count :
         {gears.upshiftThreshold.size(), gears.downshiftThreshold.size(),
          std::size_t{MaximumGears}}) {
        shape.gearCount = count < shape.gearCount ? count : shape.gearCount;
    }
    for (std::size_t gear = 0u; gear < shape.gearCount; ++gear) {
        shape.gearRatio[gear] = gears.gearSpeedRatio[gear];
        shape.upshift[gear] = gears.upshiftThreshold[gear];
        shape.downshift[gear] = gears.downshiftThreshold[gear];
    }
    float penalty = 1.0f;
    for (float &slipPenalty : shape.slipPenalty) {
        slipPenalty = penalty;
        penalty *= drive.perSlippingWheelAccelScale;
    }

    const auto empty = [](Curves4 &curves) {
        curves.above.all = All(1.0f);
        curves.upTo.all = _mm_setzero_ps();
        curves.position.all = _mm_setzero_ps();
        curves.span.all = All(1.0f);
        curves.value.all = _mm_setzero_ps();
        curves.nextValue.all = _mm_setzero_ps();
    };
    empty(speedCurves_);
    rollover_ = {&compiled.rolloverLateralFromSpeedRatio,
                 {1.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f}};
    shape.leastPush = LeastSquare(drive.currentForceTorqueMin);
    empty(damperCurves_);
    speedCurves_.source[0] = &compiled.maxSideFriction;
    speedCurves_.source[1] = &compiled.steerDriveTorque;
    speedCurves_.source[2] = &compiled.steerSlowdown;
    speedCurves_.source[3] = &compiled.acceleration;
    for (std::size_t index = 0u; index < WheelCount; ++index) {
        damperCurves_.source[index] = &compiled.damperModulation[index];
    }

    const u32 containerCount = car.MaterialContainer()->MaterialCount();
    for (std::size_t id = 0u; id < MaximumMaterials; ++id) {
        Material &material = materials_[id];
        material = {};
        material.kind = MaterialKind_Unusual;
        if (id >= EPlugSurfaceMaterialId_Count) {
            continue;
        }
        const u32 number = car.MaterialRemapAt(static_cast<u32>(id));
        const CSceneVehicleMaterial *const source =
                number < containerCount
                ? car.MaterialContainer()->MaterialAt(number)
                : nullptr;
        if (source == nullptr) {
            if (id == EPlugSurfaceMaterialId_Concrete) {
                return false;
            }
            continue;
        }
        material.kind = 0u;
        if (id == TurboDurationAContactId || id == TurboDurationBContactId ||
            id == TurboRouletteContactId ||
            id == ForcedLowSpeedFrictionContactId) {
            material.kind |= MaterialKind_Boost;
        }
        if (source->fakeContactBitmap != nullptr) {
            const CPlugFileImg *const image =
                    source->fakeContactBitmap->Image();
            Bumps &bumps = material.bumps;
            if (image == nullptr || image->IsInSystemMemory() == 0 ||
                image->GetPixel(0ul, 0ul) == nullptr ||
                image->Width() > 65536ul || image->Height() > 65536ul ||
                !(source->fakeContactPeriodX > 0.0f) ||
                !(source->fakeContactPeriodZ > 0.0f)) {
                material.kind |= MaterialKind_Unusual;
            } else {
                bumps.pixels = image->GetPixel(0ul, 0ul);
                bumps.width = static_cast<std::uint32_t>(image->Width());
                bumps.height = static_cast<std::uint32_t>(image->Height());
                bumps.toNextX = bumps.width > 1u
                        ? image->GetPixel(1ul, 0ul) - bumps.pixels : 0;
                bumps.toNextY = bumps.height > 1u
                        ? image->GetPixel(0ul, 1ul) - bumps.pixels : 0;
                bumps.periodX = source->fakeContactPeriodX;
                bumps.periodZ = source->fakeContactPeriodZ;
                bumps.speedScale = source->fakeContactSpeedScale;
                bumps.depthMax = source->fakeContactDepthMax;
            }
        }
        if (id != DirtSlideMaterial) {
            material.kind |= MaterialKind_NotDirt;
        }
        if (id != FeedbackRampContactId) {
            material.kind |= MaterialKind_NotRamp;
        }
        const CSceneVehicleMaterial::SBlendableVals &ground =
                source->blendableVals;
        material.grip = ground.w;
        for (std::size_t count = 1u; count <= WheelCount; ++count) {
            CSceneVehicleMaterial::SBlendableVals sum{};
            for (std::size_t index = 0u; index < count; ++index) {
                sum.x += ground.x;
                sum.y += ground.y;
                sum.z += ground.z;
                sum.w += ground.w;
            }
            const float share = 1.0f / static_cast<float>(count);
            material.shared[count] =
                    _mm_setr_ps(sum.x * share, sum.y * share, sum.z * share,
                                sum.w * share);
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// Between the objects and the block.

bool OptimizedCpuFlatCar::Begin(CHmsCorpus &corpus,
                                const Zone &zone,
                                OptimizedCpuVehicleForceContext &context) {
    on_ = false;
    if (context.tickCorpus_ != &corpus || context.scripts_.calls != nullptr ||
        context.lateWheels_.sizeMayChange || !context.carStaysTheSame_ ||
        !context.wheelSurfaceObserverPreservesDynamics_ ||
        shapeState_ == ShapeState::Unusable) {
        return false;
    }
    context_ = &context;
    corpus_ = &corpus;
    dyna_ = corpus.Dynamics();
    car_ = context.car_;
    tuning_ = context.tuning_;
    solid_ = context.tickBody_.solid;
    zone_ = zone;
    if (shapeState_ == ShapeState::Unknown) {
        shapeState_ = BuildShape() ? ShapeState::Usable : ShapeState::Unusable;
        if (shapeState_ == ShapeState::Unusable) {
            return false;
        }
    }

    const CSceneVehicleCar &car = *car_;
    const CHmsItem &item = *corpus.Item();
    const CSceneVehicleCar::SIntegration &parts = car.integration;
    const CHmsDynaParams &body = dyna_->Parameters();
    // The first step of a tick copies the solid's parameters to the body. They
    // are the same already, unless someone changed one of the two.
    if (item.GetProperties().kinematicOnly ||
        dyna_->HasContactCheckObserver() ||
        !(parts.updateWheelVisuals && parts.integrateWheels &&
          parts.integrateEngine) ||
        parts.zeroHorizontalSpeed || parts.speedBlocked ||
        parts.speedBlockedSecondary ||
        car.WaterState().boxLocal.halfExtents.x < 0.0f ||
        car.contactObserver_ != nullptr ||
        !Binary32::HaveSameEncoding(body.mass, solid_->mass) ||
        !Binary32::HaveSameEncoding(body.linearDampingScale,
                                    solid_->linearFluidFriction) ||
        !Binary32::HaveSameEncoding(body.angularDampingScale,
                                    solid_->physicalResponseCoefA) ||
        !Binary32::HaveSameEncoding(body.maxStepDistance,
                                    solid_->physicalResponseCoefB) ||
        !Binary32::HaveSameEncoding(body.forceScale,
                                    solid_->vehicleContactFeedbackScale) ||
        std::memcmp(&body.bodyInertiaLike, &solid_->impulseInertia,
                    sizeof(GmMat3)) != 0 ||
        std::memcmp(&body.localCenterOfMass, &solid_->localCenterOfMass,
                    sizeof(GmVec3)) != 0) {
        return false;
    }
    dynamicType_ = item.DynamicTypeForSolveImpulse();
    tick_ = CMwCmdBufferCore::Current()->Timer().GetTickTime();
    plainAngularScales_ =
            tuning_->contactResponse.pointImpulseAngularScale == 1.0f &&
            tuning_->contactResponse.pointImpulseAngularYScale == 1.0f;
    mass_ = body.mass;
    inverseMass_ = 1.0f / mass_;
    angularDampingScale_ = body.angularDampingScale;
    bodyInertia_ = Columns::Of(body.bodyInertiaLike);
    center_ = Vector::Of(body.localCenterOfMass);
    {
        const GmMat3 &inertia = body.bodyInertiaLike;
        const float others[6] = {inertia.basisX.y, inertia.basisX.z,
                                 inertia.basisY.x, inertia.basisY.z,
                                 inertia.basisZ.x, inertia.basisZ.y};
        inertiaIsDiagonal_ = true;
        for (const float other : others) {
            inertiaIsDiagonal_ = inertiaIsDiagonal_ &&
                                 Binary32::HaveSameEncoding(other, 0.0f);
        }
    }
    // No length is above an absent limit.
    maximumAngular_ = dyna_->AngularSpeedLimit().value_or(
            std::numeric_limits<float>::infinity());
    const CSceneVehicleCarTuningContactResponse &response =
            tuning_->contactResponse;
    const GmMat3 &inertia = body.bodyInertiaLike;
    const float scale = response.pointImpulseAngularScale;
    const float yScale = response.pointImpulseAngularYScale;
    // Zeros of the inertia only decide about the sign of a zero that is added
    // to the inverse mass. Two factors go together when one of them is one.
    plainWheels_ = inertia.basisX.y == 0.0f && inertia.basisX.z == 0.0f &&
                   inertia.basisY.x == 0.0f && inertia.basisY.z == 0.0f &&
                   inertia.basisZ.x == 0.0f && inertia.basisZ.y == 0.0f &&
                   (scale == 1.0f || yScale == 1.0f);
    plainInertia_ = Vector::Of(inertia.basisX.x, inertia.basisY.y,
                               inertia.basisZ.z);
    angularScales_ = Vector::Of(scale, scale * yScale, scale);
    absorbMaximum_ = tuning_->suspension.damperModulationMaxAbsorb;
    if (!(absorbMaximum_ >= -ScalarEpsilon)) {
        absorbMaximum_ = -std::numeric_limits<float>::infinity();
    }
    // As long as no speed is above the most that is expected and none changes
    // by more than this, no square of a speed grows by more than its limit.
    constexpr float FastestExpected = 1000.0f;
    const float growth = response.pointImpulseLinearSpeedGrowthLimitSq;
    linearMost_ = Vector::Repeat(FastestExpected);
    changeMost_ = Vector::Repeat(
            growth > 100.0f
                    ? std::fmin(growth / (6.5f * FastestExpected), 10.0f)
                    : -1.0f);
    // Three squares of this are less than the maximum's.
    angularMost_ = Vector::Repeat(response.pointImpulseAngularSpeedMax * 0.57f);
    Return();
    mayResume_ = true;
    metOther_ = false;
    return true;
}

bool OptimizedCpuFlatCar::Resume(void) {
    if (mayResume_) {
        Return();
    }
    return mayResume_;
}

void OptimizedCpuFlatCar::Return(void) {
    Load();
    ForgetGuesses();
    stepped_ = false;
    on_ = true;
}

void OptimizedCpuFlatCar::Leave(void) {
    if (stepped_) {
        Store();
    }
    on_ = false;
}

void OptimizedCpuFlatCar::EndTick(void) {
    MarkTickEnd(Note::Marks_EndsTick | Note::Marks_HasFrame);
    Sync();
}

void OptimizedCpuFlatCar::Sync(void) {
    if (on_ && stepped_) {
        Store();
        // The wheels' trees are turned now.
        stepped_ = false;
    }
    context_->FinishWheels();
}

// As CSceneVehicleCar::AfterContacts. What the state view reads goes to the
// objects now, everything else when somebody asks for the car.
bool OptimizedCpuFlatCar::KeepTick(void) {
    if (noteCount_ == 0u) {
        return false;
    }
    CSceneVehicleCar &car = *car_;
    CSceneVehicleCar::SVehicleCarState &current =
            car.frameHistory.physicsCurrent;
    if (frameCount_ == 0u) {
        car.frameHistory.physicsPrevious.Set(current);
        for (std::size_t index = 0u; index < WheelCount; ++index) {
            CSceneVehicleCar::SSimulationWheel &wheel = car.wheels[index];
            wheel.previousPhysicsState = wheel.currentPhysicsState;
            wheel.surfaceHandler.SetCurrentPose(shape_.rest[index]);
        }
    }
    Frame &frame = frames_[frameCount_ % 2u];
    frameCount_ = frameCount_ == 3u ? 2u : frameCount_ + 1u;

    StoreBody();
    bodyStored_ = true;
    frame.rotation = rotation_;
    frame.linear = linear_;
    frame.absorb = absorb_;
    frame.wheelY = wheelY_;
    for (std::size_t index = 0u; index < WheelCount; ++index) {
        frame.rejectedPoint[index] = rejectedPoint_[index];
    }
    frame.steering = context_->lateWheels_.steering;
    frame.yawDenominator = context_->lateWheels_.yawDenominator;
    frame.touching = touching_;
    frame.slipping = slipping_;
    frame.rejected = rejected_;
    frame.material = material_;
    frame.engineInputMemory = car.engine.engineInputMemory;
    frame.turboActive = car.turbo.type != CSceneVehicleCar::ETurboType_Inactive;
    frame.turboProgress = car.turbo.progressRatio;
    frame.event = car.VehicleEventValue(CSceneVehicle::EVehicleEvent_None);
    frame.splash =
            car.VehicleEventValue(CSceneVehicle::EVehicleEvent_WaterSplash);
    frame.wheelSpeedOverride = car.gearedDrive.wheelSpeedOverrideActive;
    frame.refreshMemory = refreshMemory_;
    frame.steeringControl = car.controls.steeringControl;
    frame.lowSpeedGateA = car.controls.lowSpeedGateA;
    frame.lowSpeedGateB = car.controls.lowSpeedGateB;
    frame.engineState = static_cast<u32>(car.gearedDrive.engineState);
    frame.shiftDirection = static_cast<u32>(car.gearedDrive.shiftDirection);
    if (FV_UNLIKELY(car.contacts.bodyContactCount != 0u)) {
        car.UpdateBodyContactSnapshot();
    } else {
        current.hasBodyContact = false;
        current.bodyContactVerticalAngle = 0.0f;
        current.bodyContactHorizontalAngle = 0.0f;
    }
    frame.hasBodyContact = current.hasBodyContact;
    frame.bodyVerticalAngle = current.bodyContactVerticalAngle;
    frame.bodyHorizontalAngle = current.bodyContactHorizontalAngle;
    frame.bodyContactZPositive = current.bodyContactZPositive;
    frame.hasWheelContact = car.contacts.wheelContactCount != 0u;
    frame.noGroundFrictionGuard = car.controls.noGroundFrictionGuard;
    car.ResetContactAccumulators();
    car.airControl.refreshMemory = refreshMemory_;

    // For the state view.
    current.forwardSpeed = transposed_.Transform(linear_).Z();
    current.turboActive = frame.turboActive;
    current.engineControlState = car.gearedDrive.engineState;
    for (std::size_t index = 0u; index < WheelCount; ++index) {
        CSceneVehicleCar::SSimulationWheel &wheel = car.wheels[index];
        const std::uint32_t bit = 1u << index;
        const bool touches = (touching_ & bit) != 0u;
        wheel.previousPhysicsState.contactPresent =
                wheel.currentPhysicsState.contactPresent;
        wheel.currentPhysicsState.contactPresent = touches;
        wheel.realTimeState.contactPresent = touches;
        wheel.realTimeState.slipping = (slipping_ & bit) != 0u;
        wheel.realTimeState.contactMaterial =
                static_cast<EPlugSurfaceMaterialId>(material_[index]);
        wheel.surfaceHandler.SetCurrentHeight(wheelY_.each[index]);
    }
    MarkTickEnd(Note::Marks_EndsTick | Note::Marks_HasFrame);
    return true;
}

// The frames that wait become those of the car's objects.
void OptimizedCpuFlatCar::StoreFrames(void) {
    if (frameCount_ >= 2u) {
        StoreFrame(frames_[frameCount_ % 2u], &frames_[(frameCount_ + 1u) % 2u]);
    }
    if (frameCount_ != 0u) {
        StoreFrame(frames_[(frameCount_ + 1u) % 2u], nullptr);
    }
    frameCount_ = 0u;
}

void OptimizedCpuFlatCar::StoreFrame(const Frame &from, const Frame *next) {
    CSceneVehicleCar &car = *car_;
    const bool isCurrent = next == nullptr;
    CSceneVehicleCar::SVehicleCarState &into =
            isCurrent ? car.frameHistory.physicsCurrent
                      : car.frameHistory.physicsPrevious;
    const Vector local = from.rotation.Transposed().Transform(from.linear);
    GmVec3 speed;
    local.Store(speed);
    into.forwardSpeed = speed.z;
    into.sideSpeed = speed.x;
    into.engineInputMemory = from.engineInputMemory;
    into.turboActive = from.turboActive;
    into.turboProgressRatio = from.turboProgress;
    // Where the car's item puts it, which the steps do not change.
    into.corpusIso = corpus_->LocalLocation();
    into.vehicleEvent0Value = from.event;
    into.waterSplashEventCounter = from.splash;
    into.localLinearSpeed = TransformDirection(into.corpusIso, speed);
    into.wheelSpeedOverrideActive = from.wheelSpeedOverride;
    into.airControlRefreshMemory = from.refreshMemory;
    // The keys go to the frame that is there when the player presses them.
    into.steeringControl = isCurrent ? car.controls.steeringControl
                                     : next->steeringControl;
    into.lowSpeedGateA = isCurrent ? car.controls.lowSpeedGateA
                                   : next->lowSpeedGateA;
    into.lowSpeedGateB = isCurrent ? car.controls.lowSpeedGateB
                                   : next->lowSpeedGateB;
    into.engineControlState =
            static_cast<CSceneVehicleCarEngineControlState>(from.engineState);
    into.shiftDirection =
            static_cast<CSceneVehicleCarShiftDirection>(from.shiftDirection);
    into.hasBodyContact = from.hasBodyContact;
    into.bodyContactVerticalAngle = from.bodyVerticalAngle;
    into.bodyContactHorizontalAngle = from.bodyHorizontalAngle;
    into.bodyContactZPositive = from.bodyContactZPositive;
    into.hasWheelContact = from.hasWheelContact;
    into.noGroundFrictionGuard = from.noGroundFrictionGuard;

    std::array<GmMat3, WheelCount> rotations;
    context_->TurnedWheels(from.steering, from.yawDenominator, rotations);
    for (std::size_t index = 0u; index < WheelCount; ++index) {
        CSceneVehicleCar::SSimulationWheel &wheel = car.wheels[index];
        CSceneVehicleCar::SSimulationWheel::SState &state =
                isCurrent ? wheel.currentPhysicsState
                          : wheel.previousPhysicsState;
        const std::uint32_t bit = 1u << index;
        state.damperAbsorb = from.absorb.each[index];
        state.contactMaterial =
                static_cast<EPlugSurfaceMaterialId>(from.material[index]);
        state.contactPresent = (from.touching & bit) != 0u;
        state.slipping = (from.slipping & bit) != 0u;
        state.localSurfacePoint = shape_.rest[index].translation;
        state.localSurfacePoint.y =
                from.wheelY.each[index] - wheel.rollingRadius;
        state.worldSurfacePoint =
                TransformPoint(into.corpusIso, state.localSurfacePoint);
        state.visualRotation = rotations[index];
        state.rejectedNormalContact = (from.rejected & bit) != 0u;
        Vector{from.rejectedPoint[index]}.Store(
                state.rejectedNormalContactPoint);
    }
}

void OptimizedCpuFlatCar::BeginRunTick(bool isSeen) {
    tick_ = CMwCmdBufferCore::Current()->Timer().GetTickTime();
    if (isSeen && stepped_ && !bodyStored_) {
        StoreBody();
    }
}

// What the next tick reads of CSceneVehicleCar::AfterContacts. The rest is the
// frame of this tick, which nobody sees.
void OptimizedCpuFlatCar::EndRunTick(void) {
    CSceneVehicleCar &car = *car_;
    position_.Store(dyna_->CurrentState().position);
    // The frame keeps the side of the last contact of the body.
    if (FV_UNLIKELY(car.contacts.bodyContactCount != 0u)) {
        car.UpdateBodyContactSnapshot();
    }
    car.ResetContactAccumulators();
    car.airControl.refreshMemory = refreshMemory_;
    MarkTickEnd(Note::Marks_EndsTick);
}

GmVec3 OptimizedCpuFlatCar::LinearSpeed(void) const {
    GmVec3 speed;
    linear_.Store(speed);
    return speed;
}

GmVec3 OptimizedCpuFlatCar::AngularSpeed(void) const {
    GmVec3 speed;
    angular_.Store(speed);
    return speed;
}

void OptimizedCpuFlatCar::Load(void) {
    const CHmsDyna::CHmsStateDyna &state = dyna_->CurrentState();
    position_ = Vector::Of(state.position);
    linear_ = Vector::Of(state.linearSpeed);
    angular_ = Vector::Of(state.angularSpeed);
    force_ = Vector::Of(state.force);
    torque_ = Vector::Of(state.torque);
    correction_ = Vector::Of(state.linearCorrectionSpeed);
    rotation_ = Columns::Of(state.rotation);
    transposed_ = rotation_.Transposed();
    inverseInertia_ = Columns::Of(state.inverseInertiaWorld);
    quat_ = _mm_loadu_ps(&state.rotationQuat.w);
    worldCenter_ = rotation_.Transform(center_) + position_;
    forceScale_ = dyna_->Parameters().forceScale;
    linearDampingScale_ = dyna_->Parameters().linearDampingScale;

    CSceneVehicleCar &car = *car_;
    touching_ = 0u;
    slipping_ = 0u;
    rejected_ = 0u;
    for (std::size_t index = 0u; index < WheelCount; ++index) {
        const CSceneVehicleCar::SSimulationWheel &wheel = car.wheels[index];
        const CSceneVehicleCar::SSimulationWheel::SRealTimeState &now =
                wheel.realTimeState;
        absorb_.each[index] = now.damperAbsorb;
        velocity_.each[index] = now.damperVelocity;
        wheelY_.each[index] = wheel.surfaceHandler.CurrentPose().translation.y;
        normal_[index] = _mm_setr_ps(now.accumulatedContactNormal.x,
                                     now.accumulatedContactNormal.y,
                                     now.accumulatedContactNormal.z,
                                     now.maxReplacementY);
        point_[index] = Vector::Of(now.latestContactPoint).lanes;
        rejectedPoint_[index] = Vector::Of(now.rejectedNormalContactPoint).lanes;
        peer_[index] = nullptr;
        sampleCount_[index] = now.contactNormalSampleCount;
        material_[index] = static_cast<std::uint8_t>(now.contactMaterial);
        touching_ |= now.contactPresent ? 1u << index : 0u;
        slipping_ |= now.slipping ? 1u << index : 0u;
        rejected_ |= now.rejectedNormalContact ? 1u << index : 0u;
    }
    refreshMemory_ = car.airControl.refreshMemory;
    scaledForce_ = Vector::Of(car.gearedDrive.scaledCurrentForce);
    feedbackForce_ = Vector::Of(car.forceAccumulators.force);
    lateUpwards_ = false;
    feedbackImpulse_ = Vector::Of(car.forceAccumulators.impulse);
}

void OptimizedCpuFlatCar::Store(void) {
    StoreBody();
    StoreWheels();
}

void OptimizedCpuFlatCar::StoreBody(void) {
    CHmsDyna::CHmsStateDyna &state = dyna_->CurrentState();
    position_.Store(state.position);
    linear_.Store(state.linearSpeed);
    angular_.Store(state.angularSpeed);
    force_.Store(state.force);
    torque_.Store(state.torque);
    correction_.Store(state.linearCorrectionSpeed);
    rotation_.x.Store(state.rotation.basisX);
    rotation_.y.Store(state.rotation.basisY);
    rotation_.z.Store(state.rotation.basisZ);
    inverseInertia_.x.Store(state.inverseInertiaWorld.basisX);
    inverseInertia_.y.Store(state.inverseInertiaWorld.basisY);
    inverseInertia_.z.Store(state.inverseInertiaWorld.basisZ);
    _mm_storeu_ps(&state.rotationQuat.w, quat_);
    dyna_->Parameters().forceScale = forceScale_;
    dyna_->Parameters().linearDampingScale = linearDampingScale_;
    solid_->vehicleContactFeedbackScale = forceScale_;
    solid_->linearFluidFriction = linearDampingScale_;
}

// What a wheel touches.
GM_INLINE void OptimizedCpuFlatCar::StoreContact(std::size_t index) {
    CSceneVehicleCar::SSimulationWheel::SRealTimeState &now =
            car_->wheels[index].realTimeState;
    if (peer_[index] != nullptr) {
        const CHmsCorpus &peer = *peer_[index];
        peerTransposed_[index]
                .Transform(Vector::Of(peer.LocalLocation().rotation.basisZ) *
                           peer.ForwardLength())
                .Store(now.peerZAxisInCarLocal);
        now.peerCorpusId = peer.Id();
        peer_[index] = nullptr;
    }
    now.contactMaterial = static_cast<EPlugSurfaceMaterialId>(material_[index]);
    now.contactPresent = (touching_ & (1u << index)) != 0u;
}

void OptimizedCpuFlatCar::StoreWheels(void) {
    CSceneVehicleCar &car = *car_;
    for (std::size_t index = 0u; index < WheelCount; ++index) {
        CSceneVehicleCar::SSimulationWheel &wheel = car.wheels[index];
        CSceneVehicleCar::SSimulationWheel::SRealTimeState &now =
                wheel.realTimeState;
        const std::uint32_t bit = 1u << index;
        now.damperAbsorb = absorb_.each[index];
        now.damperVelocity = velocity_.each[index];
        GmIso4 pose = shape_.rest[index];
        pose.translation.y = wheelY_.each[index];
        wheel.surfaceHandler.SetCurrentPose(pose);
        Vector{normal_[index]}.Store(now.accumulatedContactNormal);
        now.maxReplacementY = _mm_cvtss_f32(
                _mm_shuffle_ps(normal_[index], normal_[index], 0xff));
        Vector{point_[index]}.Store(now.latestContactPoint);
        Vector{rejectedPoint_[index]}.Store(now.rejectedNormalContactPoint);
        StoreContact(index);
        now.contactNormalSampleCount = sampleCount_[index];
        now.slipping = (slipping_ & bit) != 0u;
        now.rejectedNormalContact = (rejected_ & bit) != 0u;
    }
    car.airControl.refreshMemory = refreshMemory_;
    const Columns startRotation = startTransposed_.Transposed();
    GmIso4 &frame = car.gearedDrive.frameIso;
    startRotation.x.Store(frame.rotation.basisX);
    startRotation.y.Store(frame.rotation.basisY);
    startRotation.z.Store(frame.rotation.basisZ);
    startPosition_.Store(frame.translation);
    scaledForce_.Store(car.gearedDrive.scaledCurrentForce);
    if (lateUpwards_) {
        lateUpwards_ = false;
        float sum = feedbackForce_.Y();
        for (std::size_t index = 0u; index < WheelCount; ++index) {
            sum = (sum + latePressure_.each[index]) + lateSideY_.each[index];
        }
        feedbackForce_ = Vector::Of(feedbackForce_.X(), sum,
                                    feedbackForce_.Z());
    }
    feedbackForce_.Store(car.forceAccumulators.force);
    feedbackImpulse_.Store(car.forceAccumulators.impulse);
}

// ---------------------------------------------------------------------------
// The parts of a step.

GM_INLINE __m128 OptimizedCpuFlatCar::Evaluate(Curves4 &curves,
                                               __m128 input) {
    const __m128 magnitude = _mm_andnot_ps(All(-0.0f), input);
    // Inputs that are subnormal take the original's way.
    const __m128 isOrdinary = _mm_or_ps(
            _mm_cmple_ps(All(std::numeric_limits<float>::min()), magnitude),
            _mm_cmpeq_ps(input, _mm_setzero_ps()));
    const __m128 isHere = _mm_and_ps(
            _mm_and_ps(_mm_cmplt_ps(curves.above.all, input),
                       _mm_cmple_ps(input, curves.upTo.all)),
            isOrdinary);
    if (FV_UNLIKELY(_mm_movemask_ps(isHere) != 15)) {
        return Relocate(curves, input);
    }
    const __m128 blend = _mm_div_ps(Sub(input, curves.position.all),
                                    curves.span.all);
    return Add(Mul(Sub(All(1.0f), blend), curves.value.all),
               Mul(blend, curves.nextValue.all));
}

// As EvaluateSpeed.
GM_INLINE float OptimizedCpuFlatCar::Evaluate(Curve &curve, float speed) {
    const float input =
            OptimizedCpuCompiledTuningCurve::ConvertSpeedToKmh(speed);
    const OptimizedCpuCompiledTuningCurve::Piece &piece = curve.piece;
    if (FV_UNLIKELY(!(input > piece.above && input <= piece.upTo &&
                      (input >= std::numeric_limits<float>::min() ||
                       input == 0.0f)))) {
        return curve.source->Evaluate(input, curve.piece);
    }
    const float blend = (input - piece.position) / piece.span;
    return (1.0f - blend) * piece.value + blend * piece.nextValue;
}

FV_E019_NOINLINE __m128 OptimizedCpuFlatCar::Relocate(Curves4 &curves,
                                                      __m128 input) {
    Lanes inputs;
    Lanes results;
    inputs.all = input;
    for (std::size_t index = 0u; index < 4u; ++index) {
        OptimizedCpuCompiledTuningCurve::Piece piece;
        results.each[index] =
                curves.source[index]->Evaluate(inputs.each[index], piece);
        curves.above.each[index] = piece.above;
        curves.upTo.each[index] = piece.upTo;
        curves.position.each[index] = piece.position;
        curves.span.each[index] = piece.span;
        curves.value.each[index] = piece.value;
        curves.nextValue.each[index] = piece.nextValue;
    }
    return results.all;
}

// CSceneVehicleCar::EngineIntegrate for a car without a burnout. A gear that
// stays needs no more than two comparisons.
GM_INLINE void OptimizedCpuFlatCar::IntegrateEngine(float input,
                                                    float dt,
                                                    bool airborne) {
    CSceneVehicleCar &car = *car_;
    CSceneVehicleCar::SEngine &engine = car.engine;
    CSceneVehicleCar::SGearedDriveState &state = car.gearedDrive;
    CSceneVehicleCarTuning &tuning =
            const_cast<CSceneVehicleCarTuning &>(*tuning_);
    const CSceneVehicleCarEngineInputTuning &rates = tuning.gearedDrive.input;
    const bool active = input > EngineInputActiveThreshold;
    if (0.0f < engine.shiftCooldown) {
        engine.shiftCooldown = engine.shiftCooldown - dt;
    }
    const bool blocked = airborne || 0.0f < engine.shiftCooldown;
    const u32 gear = static_cast<u32>(engine.gearIndex);
    if (blocked ||
        (state.engineState != CSceneVehicleCarEngineControlState_Steady &&
         state.engineState != CSceneVehicleCarEngineControlState_GearShift) ||
        gear >= shape_.gearCount) {
        car.IntegrateGearedEngine(&tuning, dt, active ? 1 : 0,
                                  blocked ? 1 : 0);
        car.ClampEngineInput();
        return;
    }

    const bool slips = car.slipMemory.active;
    float rpmScale = 1.0f;
    if (slips && active) {
        rpmScale = SlipRpmScaleMax;
        if (engine.slipRpmScale < SlipRpmScaleMax) {
            rpmScale = (SlipRpmScaleMax - engine.slipRpmScale) *
                               SlipRpmScaleApproachRate * dt +
                       engine.slipRpmScale;
        }
    }
    engine.slipRpmScale = rpmScale;
    const bool reverse = engine.useLowSpeedGateB;
    const float speedZ = state.localSpeed.z;
    float target = std::fabs(speedZ * rpmScale) * shape_.gearRatio[gear];
    if (reverse ? gear != 0u : gear == 0u) {
        target = 0.0f;
    }
    engine.targetTransmissionInput = target;

    const float memory = engine.engineInputMemory;
    float next;
    if (!(memory < target)) {
        const float fall = !active ? rates.groundInputFall
                : !slips           ? rates.groundInputBrake
                                   : rates.airborneInputFall;
        next = memory - fall * dt;
        if (next < target) {
            state.engineState = CSceneVehicleCarEngineControlState_Steady;
        }
    } else {
        next = rates.groundInputRise * dt + memory;
        if (target < next) {
            state.engineState = CSceneVehicleCarEngineControlState_Steady;
        }
    }
    engine.engineInputMemory = next;

    const bool steady =
            state.engineState == CSceneVehicleCarEngineControlState_Steady;
    bool stays;
    if (!reverse) {
        stays = gear != 0u &&
                !(steady && active &&
                  rates.forwardTransitionSpeedLow < speedZ &&
                  speedZ < rates.forwardTransitionSpeedHigh) &&
                !(shape_.upshift[gear] * engine.engineInputMax < target &&
                  gear < 5u) &&
                !(target < shape_.downshift[gear] * engine.engineInputMax &&
                  gear > 1u);
    } else {
        stays = gear == 0u && !(steady && active &&
                                rates.reverseTransitionSpeedLow < speedZ &&
                                speedZ < rates.reverseTransitionSpeedHigh);
    }
    if (!stays) {
        car.UpdateTransmissionTransitions(&tuning, active ? 1 : 0, 0);
    }
    car.ClampEngineInput();
}

// ---------------------------------------------------------------------------
// What is only looked at.

GM_INLINE OptimizedCpuFlatCar::FrameView OptimizedCpuFlatCar::ViewOf(
        const CSceneVehicleCar &car) {
    const CSceneVehicleCar::SVehicleCarState &frame =
            car.frameHistory.physicsCurrent;
    FrameView view{frame.surfaceFeedbackAccumulator,
                   frame.feedbackSideSpringValue,
                   frame.feedbackForwardSpringValue,
                   frame.feedbackRamp0,
                   frame.feedbackRamp1,
                   frame.materialFeedbackSpeed,
                   frame.materialFeedbackIntensity,
                   {},
                   {}};
    for (std::size_t index = 0u; index < WheelCount; ++index) {
        view.spin[index] = car.wheels[index].currentPhysicsState.wheelSpinAngle;
        view.steer[index] =
                car.wheels[index].currentPhysicsState.currentVisualSteerAngle;
    }
    return view;
}

// The place of the next note, which counts once the step has filled it.
GM_INLINE OptimizedCpuFlatCar::Note &OptimizedCpuFlatCar::NextNote(void) {
    if (FV_UNLIKELY(noteCount_ == noteRoom_)) {
        MakeRoomForNotes();
    }
    if (FV_UNLIKELY(noteCount_ == 0u)) {
        firstView_ = ViewOf(*car_);
    }
    return notes_[noteCount_];
}

FV_E019_NOINLINE void OptimizedCpuFlatCar::MakeRoomForNotes(void) {
    if (noteRoom_ == MaximumNotes) {
        WorkOutNotes();
        return;
    }
    const std::size_t room = noteRoom_ == 0u ? 256u : 4u * noteRoom_;
    std::unique_ptr<Note[]> notes{new Note[room]};
    std::copy_n(notes_.get(), noteCount_, notes.get());
    notes_ = std::move(notes);
    noteRoom_ = room;
}

// The car may have settled within the tick; then CSceneVehicleCar::AfterContacts
// and UpdateMaterialFeedback find everything in its place.
GM_INLINE void OptimizedCpuFlatCar::MarkTickEnd(std::uint32_t marks) {
    CSceneVehicleCar &car = *car_;
    if (FV_UNLIKELY(noteCount_ == 0u)) {
        if ((marks & Note::Marks_HasFrame) == 0u) {
            car.frameHistory.physicsCurrent.forwardSpeed =
                    transposed_.Transform(linear_).Z();
            car.UpdateMaterialFeedback();
        }
        return;
    }
    Note &last = notes_[noteCount_ - 1u];
    last.tickSpeed = transposed_.Transform(linear_).Z();
    last.marks |= marks |
            (refreshMemory_ ? std::uint32_t{Note::Marks_RefreshMemory} : 0u) |
            std::uint32_t{car.contacts.lastWheelContactMaterial}
                    << Note::TickMaterial;
}

// The parts of the general step that nothing but the view follows: from
// UpdateWheelVisuals, UpdateFeedbackTail, UpdateImpactStates and
// UpdateMaterialFeedback.
FV_E019_NOINLINE void OptimizedCpuFlatCar::WorkOutNotes(void) {
    StoreFrames();
    CSceneVehicleCar &car = *car_;
    CSceneVehicleCar::SContacts &contacts = car.contacts;
    CSceneVehicleCar::SVehicleCarState &frame =
            car.frameHistory.physicsCurrent;
    CSceneVehicleCarTuning &tuning =
            const_cast<CSceneVehicleCarTuning &>(*tuning_);
    const OptimizedCpuCompiledVehicleTuning &compiled =
            *context_->compiledTuning_;

    // The functions of the car read these; the steps have moved on.
    const float frontBucket = contacts.frontWheelImpactBucket;
    const float rearBucket = contacts.rearWheelImpactBucket;
    const float bodyBucket = contacts.bodyImpactBucket;
    const EPlugSurfaceMaterialId wheelMaterial =
            contacts.lastWheelContactMaterial;
    const EPlugSurfaceMaterialId bodyMaterial =
            contacts.lastBodyContactMaterial;
    const bool refreshMemory = car.airControl.refreshMemory;
    const float forwardSpeed = frame.forwardSpeed;

    Lanes spinSpeed;
    Lanes spin;
    Lanes steer;
    __m128 target = _mm_setzero_ps();
    for (std::size_t index = 0u; index < WheelCount; ++index) {
        const CSceneVehicleCar::SSimulationWheel::SRealTimeState &now =
                car.wheels[index].realTimeState;
        spinSpeed.each[index] = now.wheelAngularSpeed;
        spin.each[index] = now.wheelSpinAngle;
        steer.each[index] = now.currentVisualSteerAngle;
    }
    FrameView current = firstView_;
    FrameView previous = current;
    bool hasFrame = false;
    frame.materialFeedbackSpeed = current.materialSpeed;
    frame.materialFeedbackIntensity = current.materialIntensity;

    // The springs to the side and forwards, side by side.
    CSceneVehicleCar::SFeedback &springs = car.feedback;
    const auto both = [](float side, float forward) noexcept {
        return _mm_setr_ps(side, forward, 0.0f, 0.0f);
    };
    const __m128 stiffness =
            both(springs.sideSpring.stiffness, springs.forwardSpring.stiffness);
    const __m128 damping =
            both(springs.sideSpring.damping, springs.forwardSpring.damping);
    const __m128 springTarget =
            both(springs.sideSpring.target, springs.forwardSpring.target);
    Lanes springValue;
    Lanes springVelocity;
    springValue.all =
            both(springs.sideSpring.value, springs.forwardSpring.value);
    springVelocity.all =
            both(springs.sideSpring.velocity, springs.forwardSpring.velocity);
    const bool limited = springs.springDriveLimit > 0.0f &&
                         springs.springVelocityLimit > 0.0f &&
                         springs.springValueLimit > 0.0f;
    const __m128 driveLimit = _mm_setr_ps(springs.springDriveLimit,
                                          springs.springDriveLimit, 1.0f, 1.0f);
    const __m128 velocityLimit = All(springs.springVelocityLimit);
    const __m128 valueLimit = All(springs.springValueLimit);
    const auto within = [](__m128 value, __m128 most) noexcept {
        return _mm_min_ps(most,
                          _mm_max_ps(_mm_xor_ps(most, All(-0.0f)), value));
    };
    const float restRate = compiled.feedbackSurface.Evaluate(0.0f) +
                           tuning.feedback.surfaceBaseRate;
    const bool rampsCannotGrow = compiled.feedbackRamp0.IsNeverNegative() &&
                                 compiled.feedbackRamp1.IsNeverNegative();
    const CSceneVehicleCarTuningContactResponse &response =
            tuning.contactResponse;

    const auto materialAt = [](std::uint32_t marks, std::uint32_t place) {
        return static_cast<EPlugSurfaceMaterialId>((marks >> place) & 63u);
    };
    for (std::size_t at = 0u; at < noteCount_; ++at) {
        const Note &note = notes_[at];
        const float dt = note.dt;
        const __m128 step = All(dt);
        const __m128 zero = _mm_setzero_ps();

        // The wheels.
        float maxSteerDegrees = WheelVisualDefaultMaxSteerDegrees;
        if (!compiled.wheelSteerAngle.IsEmpty()) {
            maxSteerDegrees = compiled.wheelSteerAngle.Evaluate(
                    std::fabs(note.forwardSpeed) *
                    SceneVehicleMath::SpeedKilometersPerHourScale);
        }
        const float maxSteerRadians =
                (maxSteerDegrees * SceneVehicleMath::Pi) /
                DegreesToRadiansDivisor;
        target = _mm_and_ps(shape_.front.all,
                            All(-note.steering * maxSteerRadians));
        const std::uint32_t touching = note.marks & Note::Marks_Touching;
        Lanes speeds;
        speeds.all = _mm_div_ps(All(note.forwardSpeed),
                                shape_.rollingRadius.all);
        if (touching != 15u) {
            for (std::size_t index = 0u; index < WheelCount; ++index) {
                if ((touching & (1u << index)) == 0u) {
                    speeds.each[index] =
                            FreeWheelSpeed(spinSpeed.each[index], note);
                }
            }
        }
        spinSpeed = speeds;
        const __m128 period = All(SceneVehicleMath::WheelSpinAnglePeriod);
        spin.all = Add(Mul(speeds.all, step), spin.all);
        if (FV_UNLIKELY(_mm_movemask_ps(_mm_and_ps(
                                _mm_cmplt_ps(zero, spin.all),
                                _mm_cmplt_ps(spin.all, period))) != 15)) {
            for (float &angle : spin.each) {
                if (!(0.0f < angle &&
                      angle < SceneVehicleMath::WheelSpinAnglePeriod)) {
                    angle = GmFunc::Mod(angle, 0.0f,
                                        SceneVehicleMath::WheelSpinAnglePeriod);
                }
            }
        }
        const __m128 raised = Add(steer.all, step);
        const __m128 lowered = Sub(steer.all, step);
        steer.all = Pick(_mm_cmplt_ps(steer.all, target),
                         Pick(_mm_cmplt_ps(target, raised), target, raised),
                         Pick(_mm_cmplt_ps(lowered, target), target, lowered));

        // The springs and ramps.
        const float feedbackRate = note.surfaceFeedback == 0.0f
                ? restRate
                : compiled.feedbackSurface.Evaluate(note.surfaceFeedback) +
                          tuning.feedback.surfaceBaseRate;
        car.feedback.surfaceAccumulator = ClampZeroOne(
                feedbackRate * dt + car.feedback.surfaceAccumulator);
        if (FV_LIKELY(limited)) {
            // The one forwards is pushed the other way.
            const __m128 around = _mm_setr_ps(0.0f, -0.0f, 0.0f, 0.0f);
            const __m128 forces =
                    _mm_xor_ps(both(note.force[0], note.force[1]), around);
            const __m128 impulses =
                    _mm_xor_ps(both(note.impulse[0], note.impulse[1]), around);
            const __m128 push = _mm_div_ps(
                    within(Add(Mul(forces, step), impulses), driveLimit),
                    driveLimit);
            const __m128 pull =
                    Sub(Mul(Sub(springTarget, springValue.all), stiffness),
                        Mul(damping, springVelocity.all));
            const __m128 velocity = Add(Mul(pull, step), springVelocity.all);
            springValue.all = within(
                    Add(Mul(step, velocity), springValue.all), valueLimit);
            springVelocity.all = within(
                    Add(velocity, Mul(push, velocityLimit)), velocityLimit);
        } else {
            car.UpdateFeedbackSpringAxis(springs.sideSpring, dt, note.force[0],
                                         note.impulse[0], 0);
            car.UpdateFeedbackSpringAxis(springs.forwardSpring, dt,
                                         note.force[1], note.impulse[1], 1);
            springValue.all =
                    both(springs.sideSpring.value, springs.forwardSpring.value);
            springVelocity.all = both(springs.sideSpring.velocity,
                                      springs.forwardSpring.velocity);
        }
        const float direction =
                (note.marks & Note::Marks_OnRamp) != 0u ? 1.0f : -1.0f;
        if (!(direction < 0.0f && rampsCannotGrow && springs.ramp0 == 0.0f &&
              springs.ramp1 == 0.0f)) {
            const float curveInput = std::fabs(
                    note.cappedSpeed *
                    SceneVehicleMath::SpeedKilometersPerHourScale);
            springs.ramp0 = ClampZeroOne(
                    springs.ramp0 +
                    compiled.feedbackRamp0.Evaluate(curveInput) * dt *
                            direction);
            springs.ramp1 = ClampZeroOne(
                    springs.ramp1 +
                    compiled.feedbackRamp1.Evaluate(curveInput) * dt *
                            direction);
        } else {
            springs.ramp0 = 0.0f;
            springs.ramp1 = 0.0f;
        }

        // The impacts.
        if (at == 0u ||
            response.wheelImpactFeedbackLowThreshold < note.frontImpact ||
            response.wheelImpactFeedbackLowThreshold < note.rearImpact ||
            response.bodyImpactFeedbackLowThreshold < note.bodyImpact) {
            contacts.frontWheelImpactBucket = note.frontImpact;
            contacts.rearWheelImpactBucket = note.rearImpact;
            contacts.bodyImpactBucket = note.bodyImpact;
            contacts.lastWheelContactMaterial =
                    materialAt(note.marks, Note::WheelMaterial);
            contacts.lastBodyContactMaterial =
                    materialAt(note.marks, Note::BodyMaterial);
            car.UpdateImpactStates(&tuning);
        }

        if ((note.marks & Note::Marks_EndsTick) == 0u) {
            continue;
        }
        const float speedBefore = frame.materialFeedbackSpeed;
        const float intensityBefore = frame.materialFeedbackIntensity;
        frame.forwardSpeed = note.tickSpeed;
        car.airControl.refreshMemory =
                (note.marks & Note::Marks_RefreshMemory) != 0u;
        contacts.lastWheelContactMaterial =
                materialAt(note.marks, Note::TickMaterial);
        car.UpdateMaterialFeedback();
        if ((note.marks & Note::Marks_HasFrame) == 0u) {
            continue;
        }
        // As CSceneVehicleCar::AfterContacts.
        hasFrame = true;
        previous = current;
        previous.materialSpeed = speedBefore;
        previous.materialIntensity = intensityBefore;
        current.surface = car.feedback.surfaceAccumulator;
        current.side = springValue.each[0];
        current.forward = springValue.each[1];
        current.ramp0 = car.feedback.ramp0;
        current.ramp1 = car.feedback.ramp1;
        for (std::size_t index = 0u; index < WheelCount; ++index) {
            current.spin[index] = spin.each[index];
            current.steer[index] = steer.each[index];
        }
    }
    noteCount_ = 0u;
    springs.sideSpring.value = springValue.each[0];
    springs.forwardSpring.value = springValue.each[1];
    springs.sideSpring.velocity = springVelocity.each[0];
    springs.forwardSpring.velocity = springVelocity.each[1];

    Lanes targets;
    targets.all = target;
    for (std::size_t index = 0u; index < WheelCount; ++index) {
        CSceneVehicleCar::SSimulationWheel::SRealTimeState &now =
                car.wheels[index].realTimeState;
        now.wheelAngularSpeed = spinSpeed.each[index];
        now.wheelSpinAngle = spin.each[index];
        now.currentVisualSteerAngle = steer.each[index];
        now.targetVisualSteerAngle = targets.each[index];
    }
    if (hasFrame) {
        const auto show = [](CSceneVehicleCar::SVehicleCarState &into,
                                 const FrameView &view) {
            into.surfaceFeedbackAccumulator = view.surface;
            into.feedbackSideSpringValue = view.side;
            into.feedbackForwardSpringValue = view.forward;
            into.feedbackRamp0 = view.ramp0;
            into.feedbackRamp1 = view.ramp1;
        };
        CSceneVehicleCar::SVehicleCarState &before =
                car.frameHistory.physicsPrevious;
        show(before, previous);
        before.materialFeedbackSpeed = previous.materialSpeed;
        before.materialFeedbackIntensity = previous.materialIntensity;
        show(frame, current);
        for (std::size_t index = 0u; index < WheelCount; ++index) {
            CSceneVehicleCar::SSimulationWheel &wheel = car.wheels[index];
            wheel.previousPhysicsState.wheelSpinAngle = previous.spin[index];
            wheel.previousPhysicsState.currentVisualSteerAngle =
                    previous.steer[index];
            wheel.currentPhysicsState.wheelSpinAngle = current.spin[index];
            wheel.currentPhysicsState.currentVisualSteerAngle =
                    current.steer[index];
        }
    }
    contacts.frontWheelImpactBucket = frontBucket;
    contacts.rearWheelImpactBucket = rearBucket;
    contacts.bodyImpactBucket = bodyBucket;
    contacts.lastWheelContactMaterial = wheelMaterial;
    contacts.lastBodyContactMaterial = bodyMaterial;
    car.airControl.refreshMemory = refreshMemory;
    frame.forwardSpeed = forwardSpeed;
}

// WheelUpdateSpeedFromVehicleSpeed for a wheel in the air.
FV_E019_NOINLINE float OptimizedCpuFlatCar::FreeWheelSpeed(float speed,
                                                           const Note &note) {
    const float dt = note.dt;
    if (note.brake > ScalarEpsilon) {
        float target = 1.0f - note.brake;
        if (target <= 0.0f) {
            target = 0.0f;
        } else if (target >= 1.0f) {
            target = 1.0f;
        }
        const float next = WheelAngularAccelNegative * dt + speed;
        return next < target ? target : next;
    }
    if (note.gas > ScalarEpsilon &&
        (note.marks & (Note::Marks_DriveInhibited | Note::Marks_FreeWheels)) ==
                0u) {
        const float target = Binary32::FromDouble(
                static_cast<double>(note.gas) * WheelLowSpeedGateASpeedScale);
        const float next = WheelAngularAccelPositive * dt + speed;
        return next > target ? target : next;
    }
    return Binary32::FromDouble(static_cast<double>(speed) *
                                WheelNoContactDamping);
}

// Where the search for contacts finds the car and its shapes.
GM_INLINE void OptimizedCpuFlatCar::PublishPose(void) {
    CHmsDyna::CHmsStateDyna &state = dyna_->CurrentState();
    static_assert(offsetof(CHmsDyna::CHmsStateDyna, position) ==
                  offsetof(CHmsDyna::CHmsStateDyna, rotation) +
                          9u * sizeof(float));
    const __m128 x = rotation_.x.lanes;
    const __m128 y = rotation_.y.lanes;
    const __m128 z = rotation_.z.lanes;
    const __m128 place = position_.lanes;
    float *const values = &state.rotation.basisX.x;
    // x.z x.z y.x y.x, and z.z z.z p.x p.x.
    const __m128 xEnd = _mm_shuffle_ps(x, y, _MM_SHUFFLE(0, 0, 2, 2));
    const __m128 zEnd = _mm_shuffle_ps(z, place, _MM_SHUFFLE(0, 0, 2, 2));
    _mm_storeu_ps(values, _mm_shuffle_ps(x, xEnd, _MM_SHUFFLE(2, 0, 1, 0)));
    _mm_storeu_ps(values + 4, _mm_shuffle_ps(y, z, _MM_SHUFFLE(1, 0, 2, 1)));
    _mm_storeu_ps(values + 8,
                  _mm_shuffle_ps(zEnd, place, _MM_SHUFFLE(2, 1, 2, 0)));

    const Shape &shape = shape_;
    const __m128 ys = wheelY_.all;
    const __m128 onlyY = _mm_castsi128_ps(_mm_setr_epi32(0, 0, -1, 0));
    const __m128 repeated[WheelCount] = {
            _mm_shuffle_ps(ys, ys, 0x00), _mm_shuffle_ps(ys, ys, 0x55),
            _mm_shuffle_ps(ys, ys, 0xaa), _mm_shuffle_ps(ys, ys, 0xff)};
    for (std::size_t index = 0u; index < WheelCount; ++index) {
        const __m128 last = _mm_or_ps(shape.restLast[index],
                                      _mm_and_ps(repeated[index], onlyY));
        _mm_storeu_ps(&shape.tree[index]->LocationToMove().rotation.basisZ.z,
                      last);
    }
    context_->collisionBoundsPlan_.RefreshRuntimeCertified();
}

// ---------------------------------------------------------------------------
// A step.

// The torques of the wheels with the zeros that each force has along the axes it
// does not follow.
FV_E019_NOINLINE void OptimizedCpuFlatCar::ExactTorques(
        const Wheels3 &lever,
        __m128 pressure,
        Vector pushForce,
        std::uint32_t touching,
        Vector (&suspensionTorques)[4],
        Vector (&tiltTorques)[4]) const {
    const CSceneVehicleCarGearedDriveTuning &drive = tuning_->gearedDrive;
    const Vector noXz = rotation_.x * 0.0f + rotation_.z * 0.0f;
    const Vector noY = rotation_.y * 0.0f;
    Lanes pressures;
    pressures.all = pressure;
    Vector levers[4];
    Turned(lever, levers);
    for (std::size_t index = 0u; index < WheelCount; ++index) {
        if ((touching & (1u << index)) == 0u) {
            continue;
        }
        suspensionTorques[index] =
                Cross(levers[index],
                      rotation_.y * pressures.each[index] + noXz);
        const Vector around =
                Cross(WithoutLast(point_[index]) - center_, pushForce)
                        .Negated();
        tiltTorques[index] =
                (rotation_.x * (around.X() * drive.currentTorqueXScale) +
                 rotation_.z * (around.Z() * drive.currentTorqueZScale)) +
                noY;
    }
}

// The rotation times the inertia times the transposed rotation, as if by two
// transformations of each column. A diagonal's other numbers only decide about
// the sign of a zero, which is lost in any sum that is not zero itself.
GM_INLINE void OptimizedCpuFlatCar::TurnInertia(void) {
    if (FV_LIKELY(inertiaIsDiagonal_)) {
        const Vector x = rotation_.x * bodyInertia_.x.RepeatX();
        const Vector y = rotation_.y * bodyInertia_.y.RepeatY();
        const Vector z = rotation_.z * bodyInertia_.z.RepeatZ();
        const Columns turned{(rotation_.x * x.RepeatX() +
                              rotation_.y * y.RepeatX()) +
                                     rotation_.z * z.RepeatX(),
                             (rotation_.x * x.RepeatY() +
                              rotation_.y * y.RepeatY()) +
                                     rotation_.z * z.RepeatY(),
                             (rotation_.x * x.RepeatZ() +
                              rotation_.y * y.RepeatZ()) +
                                     rotation_.z * z.RepeatZ()};
        const __m128 zero = _mm_setzero_ps();
        if (FV_LIKELY((_mm_movemask_ps(_mm_or_ps(
                               _mm_or_ps(_mm_cmpeq_ps(turned.x.lanes, zero),
                                         _mm_cmpeq_ps(turned.y.lanes, zero)),
                               _mm_cmpeq_ps(turned.z.lanes, zero))) &
                       7) == 0)) {
            inverseInertia_ = turned;
            return;
        }
    }
    TurnAnyInertia();
}

FV_E019_NOINLINE void OptimizedCpuFlatCar::TurnAnyInertia(void) {
    inverseInertia_ = {
            rotation_.Transform(bodyInertia_.Transform(transposed_.x)),
            rotation_.Transform(bodyInertia_.Transform(transposed_.y)),
            rotation_.Transform(bodyInertia_.Transform(transposed_.z))};
}

// ComputeVisualSteerYaw. Without steering any angle gives the same zero.
GM_INLINE OptimizedCpuVehicleMath::SineCosine SteerOf(
        const CSceneVehicleCarTuning &tuning, float steering, float speedZ) {
    const float denominator = std::fabs(speedZ) * tuning.visual.wheelSpeedScale +
                              tuning.visual.wheelSpeedBase;
    if (steering == 0.0f || denominator < ScalarEpsilon) {
        return {0.0f, 1.0f};
    }
    const float input = 1.0f / denominator;
    const float angle = 1.0f - 1.0e-6f < input
            ? GmFunc::AsinSafe(input)
            : OptimizedCpuVehicleMath::Arcsine(input);
    return OptimizedCpuVehicleMath::SineAndCosine(-steering * angle);
}

GM_INLINE bool OptimizedCpuFlatCar::DoStep(const float dt) {
    CSceneVehicleCar &car = *car_;
    const CSceneVehicleCarTuning &tuning = *tuning_;
    const CSceneVehicleCarGearedDriveTuning &drive = tuning.gearedDrive;
    CSceneVehicleCar::SControls &controls = car.controls;
    const OptimizedCpuCompiledVehicleTuning &compiled =
            *context_->compiledTuning_;
    const std::uint32_t touching = touching_;
    const std::uint32_t touchCount = CountOf(touching);

    // The zone: ComputeCorpusForces.
    Vector force = Vector::Zero();
    if (zone_.hasGravity) {
        force = Vector::Of(zone_.gravity) * (forceScale_ * mass_) + force;
    }
    force = linear_ * (-zone_.linearDamping * linearDampingScale_) + force;
    Vector torque =
            angular_ * (-zone_.angularDamping * angularDampingScale_);

    const Vector lastImpulse = feedbackImpulse_;

    // Whether this is an ordinary step.
    std::uint32_t kinds = 0u;
    for (std::size_t index = 0u; index < WheelCount; ++index) {
        if ((touching & (1u << index)) != 0u) {
            kinds |= material_[index] < MaximumMaterials
                    ? std::uint32_t{materials_[material_[index]].kind}
                    : std::uint32_t{MaterialKind_Unusual};
        }
    }
    const bool restartsAirControl =
            (touching & shape_.restartsAirControl) != 0u;
    if (FV_UNLIKELY(
                (car.gearedDrive.burnoutPhase !=
                 CSceneVehicleCarBurnoutPhase_Inactive) ||
                car.gearedDrive.wheelSpeedOverrideActive ||
                controls.specialContactResponseGate > ScalarEpsilon ||
                (kinds & MaterialKind_Unusual) != 0u ||
                (touchCount != 0u && !refreshMemory_ &&
                 !restartsAirControl)) ||
        FV_UNLIKELY(IsNearWater()) || FV_UNLIKELY(!linear_.IsFinite())) {
        return false;
    }

    Vector speed;
    if (FV_LIKELY(touchCount == 0u ||
                  materials_[material_[FirstOf(touching)]].bumps.pixels ==
                          nullptr)) {
        speed = transposed_.Transform(linear_);
        if (FV_UNLIKELY(touchCount != 0u && !MayDrive(speed.Z()))) {
            return false;
        }
        feedbackImpulse_ = Vector::Zero();
    } else if (!HitBumps()) {
        return false;
    } else {
        speed = transposed_.Transform(linear_);
    }
    const Vector spin = transposed_.Transform(angular_);
    const Vector zoneForce = transposed_.Transform(force);
    const float gas = controls.lowSpeedGateA;
    const float brake = controls.lowSpeedGateB;
    const bool freewheels = controls.forcedLowSpeedFriction;

    // The angle of the front wheels comes first: most forces wait for it.
    const float lastSteering = controls.currentSteering;
    car.UpdateCurrentSteering(const_cast<CSceneVehicleCarTuning *>(&tuning),
                              dt);
    const float steering = controls.currentSteering;
    OptimizedCpuVehicleMath::SineCosine steer{0.0f, 1.0f};
    if (touchCount != 0u) {
        steer = SteerOf(tuning, steering, speed.Z());
    }

    // From here on this is the step.
    bodyStored_ = false;
    if (!stepped_) {
        stepped_ = true;
        for (std::size_t index = 0u; index < WheelCount; ++index) {
            shape_.tree[index]->SetLocation(shape_.rest[index]);
        }
    }
    startTransposed_ = transposed_;
    startPosition_ = position_;
    OptimizedCpuBodyTurn turn;
    _mm_storeu_ps(&turn.from.w, quat_);
    turn.angularSpeed = angular_;
    turn.dt = dt;
    CompleteTurn(turn);

    CSceneVehicleCar::SContacts &contacts = car.contacts;
    Note &note = NextNote();
    note.dt = dt;
    note.forwardSpeed = speed.Z();
    note.steering = lastSteering;
    static_assert(offsetof(Note, impulse) ==
                  offsetof(Note, force) + 2u * sizeof(float));
    _mm_storeu_ps(note.force,
                  _mm_shuffle_ps(feedbackForce_.lanes, lastImpulse.lanes,
                                 _MM_SHUFFLE(2, 0, 2, 0)));
    note.gas = gas;
    note.brake = brake;
    note.frontImpact = contacts.frontWheelImpactBucket;
    note.rearImpact = contacts.rearWheelImpactBucket;
    note.bodyImpact = contacts.bodyImpactBucket;
    note.tickSpeed = 0.0f;
    note.marks = touching |
            (touchCount != 0u && (kinds & MaterialKind_NotRamp) == 0u
                     ? std::uint32_t{Note::Marks_OnRamp}
                     : 0u) |
            (freewheels ? std::uint32_t{Note::Marks_FreeWheels} : 0u) |
            (car.gearedDrive.wheelDriveSpeedInhibited
                     ? std::uint32_t{Note::Marks_DriveInhibited}
                     : 0u) |
            std::uint32_t{contacts.lastWheelContactMaterial}
                    << Note::WheelMaterial |
            std::uint32_t{contacts.lastBodyContactMaterial}
                    << Note::BodyMaterial;

    // The engine and the steering.
    if (FV_LIKELY(!freewheels)) {
        IntegrateEngine(!car.engine.useLowSpeedGateB ? gas : brake, dt,
                        touchCount == 0u);
    } else {
        car.engine.engineInputMemory = 0.0f;
    }

    // The wheels: the direction of the ground and the suspension.
    __m128 normalX = normal_[0];
    __m128 normalY = normal_[1];
    __m128 normalZ = normal_[2];
    __m128 pushed = normal_[3];
    _MM_TRANSPOSE4_PS(normalX, normalY, normalZ, pushed);
    {
        const __m128 one = All(1.0f);
        const __m128 squared =
                Add(Add(Mul(normalY, normalY), Mul(normalX, normalX)),
                    Mul(normalZ, normalZ));
        const __m128 hasNormal =
                _mm_cmplt_ps(All(VectorEpsilonSquared), squared);
        const __m128 scale =
                _mm_div_ps(one, _mm_sqrt_ps(Pick(hasNormal, squared, one)));
        normalX = Pick(hasNormal, Mul(normalX, scale), normalX);
        normalY = Pick(hasNormal, Mul(normalY, scale), normalY);
        // For the frames of the wheels, which the end of the tick turns.
        OptimizedCpuVehicleLateWheels &late = context_->lateWheels_;
        const int touches = _mm_movemask_ps(hasNormal);
        if (FV_LIKELY(touches == 15)) {
            _mm_storeu_ps(late.normalX, normalX);
            _mm_storeu_ps(late.normalY, normalY);
            _mm_storeu_ps(late.normalZ, Mul(normalZ, scale));
            late.touching = 15;
        } else if (touches != 0) {
            const auto keep = [hasNormal](float *kept, __m128 lanes) noexcept {
                _mm_storeu_ps(kept, Pick(hasNormal, lanes, _mm_loadu_ps(kept)));
            };
            keep(late.normalX, normalX);
            keep(late.normalY, normalY);
            keep(late.normalZ, Mul(normalZ, scale));
            late.touching |= touches;
        }
        late.turned = true;
        late.surfacesMoved = true;
        late.steering = note.steering;
        late.yawDenominator =
                std::fabs(note.forwardSpeed) * tuning.visual.wheelSpeedScale +
                tuning.visual.wheelSpeedBase;
    }
    const CSceneVehicleCarTuningSuspension &suspension = tuning.suspension;
    const __m128 step = All(dt);
    const __m128 restAbsorb = All(suspension.wheelRestDamperAbsorb);
    const __m128 base = Sub(absorb_.all, pushed);
    const __m128 absorb =
            Add(Mul(Mul(Sub(restAbsorb, base), step),
                    All(suspension.wheelAbsorbFollowCoef)),
                base);
    const __m128 velocity = _mm_div_ps(Sub(absorb, absorb_.all), step);
    absorb_.all = absorb;
    velocity_.all = velocity;
    wheelY_.all = Sub(shape_.restY.all, absorb);

    // The parameters of the body for the ground the car is on now.
    const CSceneVehicleCarTuningBodyAirResponse &airResponse =
            tuning.bodyAirResponse;
    if (touchCount != 0u) {
        forceScale_ = airResponse.groundedSolidFeedback1;
        linearDampingScale_ = 0.0f;
    } else {
        forceScale_ = airResponse.airborneSolidFeedback1;
        linearDampingScale_ = airResponse.airborneSolidFeedback0;
    }
    car.engine.lowSpeedFeedbackForce = 0.0f;

    // Forces in the car's axes, for the springs of the view.
    Vector feedback = Vector::Zero();
    lateUpwards_ = false;

    // ApplyFrictionForces.
    const bool afloat = controls.noGroundFrictionGuard && touchCount == 0u;
    controls.noGroundFrictionGuard = false;
    if (FV_UNLIKELY((!car.engine.useLowSpeedGateB ? gas : brake) < 1.0e-5f ||
                    freewheels) &&
        !afloat) {
        const float squared = (speed.Y() * speed.Y() + speed.X() * speed.X()) +
                              speed.Z() * speed.Z();
        if (1.0e-10f < squared) {
            Vector friction = speed * (1.0f / VehicleSqrt(squared)) *
                              -tuning.lowSpeedFrictionMagnitude;
            if (!freewheels) {
                friction = speed * -tuning.lowSpeedLinearDamping + friction;
            }
            force = force + rotation_.Transform(friction);
            feedback = feedback + friction;
        }
    }
    if (FV_UNLIKELY(contacts.lateralSlowDownContactActive) && !afloat) {
        contacts.lateralSlowDownLastTick = tick_;
    }
    if (FV_UNLIKELY(contacts.lateralSlowDownLastTick <= tick_ &&
                    tick_ - contacts.lateralSlowDownLastTick <
                            tuning.slipResponse.lateralSlowDownTickWindow) &&
        !afloat) {
        const float length =
                VehicleSqrt((speed.Y() * speed.Y() + speed.X() * speed.X()) +
                            speed.Z() * speed.Z());
        if (1.0e-5f < length) {
            const Vector slowdown =
                    speed * (1.0f / length) *
                    -tuning.M5GetLateralContactSlowDownFromSpeed(length);
            force = force + rotation_.Transform(slowdown);
            feedback = feedback + slowdown;
        }
    }
    {
        const float squared = speed.Z() * speed.Z() +
                              (speed.Y() * speed.Y() + speed.X() * speed.X());
        const float capSquared = car.linearSpeedCap * car.linearSpeedCap;
        if (FV_UNLIKELY(capSquared < squared &&
                        capSquared > VectorEpsilonSquared)) {
            CapSpeed(speed, squared);
            steer = SteerOf(tuning, steering, speed.Z());
        }
    }
    const float speedX = speed.X();
    const float speedZ = speed.Z();
    note.cappedSpeed = speedZ;

    bool zerosCount = false;
    float opposingForce = 0.0f;
    bool slips = false;
    if (touchCount != 0u) {
        const __m128 ground =
                materials_[material_[0]].shared[touchCount];
        const float groundX = _mm_cvtss_f32(ground);
        const float groundY =
                _mm_cvtss_f32(_mm_shuffle_ps(ground, ground, 0x55));
        const float groundZ = _mm_cvtss_f32(_mm_movehl_ps(ground, ground));
        const float groundW =
                _mm_cvtss_f32(_mm_shuffle_ps(ground, ground, 0xff));
        float slopeA = 1.0f;
        float slopeB = 1.0f;
        GetSlopeAdherence(tuning, zoneForce, slopeA, slopeB);

        const float speedKmh =
                OptimizedCpuCompiledTuningCurve::ConvertSpeedToKmh(speedZ);
        Lanes atSpeed;
        atSpeed.all = Evaluate(speedCurves_, All(speedKmh));
        const float maxSideFriction = atSpeed.each[0];

        // The forces of the four wheels, none for those in the air.
        const __m128 onGround = MaskOf(touching);
        const __m128 rotationX = rotation_.x.lanes;
        const __m128 rotationY = rotation_.y.lanes;
        const __m128 rotationZ = rotation_.z.lanes;
        const __m128 xx = _mm_shuffle_ps(rotationX, rotationX, 0x00);
        const __m128 xy = _mm_shuffle_ps(rotationX, rotationX, 0x55);
        const __m128 xz = _mm_shuffle_ps(rotationX, rotationX, 0xaa);
        const __m128 yx = _mm_shuffle_ps(rotationY, rotationY, 0x00);
        const __m128 yy = _mm_shuffle_ps(rotationY, rotationY, 0x55);
        const __m128 yz = _mm_shuffle_ps(rotationY, rotationY, 0xaa);
        const __m128 zx = _mm_shuffle_ps(rotationZ, rotationZ, 0x00);
        const __m128 zy = _mm_shuffle_ps(rotationZ, rotationZ, 0x55);
        const __m128 zz = _mm_shuffle_ps(rotationZ, rotationZ, 0xaa);
        const auto turned = [](__m128 a, __m128 b, __m128 c, __m128 x, __m128 y,
                               __m128 z) noexcept {
            return Add(Add(Mul(a, x), Mul(b, y)), Mul(c, z));
        };

        // AddSuspensionForce.
        const __m128 pressure = _mm_and_ps(
                onGround,
                Sub(Mul(Sub(restAbsorb, absorb),
                        All(suspension.wheelSpringCoef)),
                    Mul(All(suspension.wheelDamperCoef), velocity)));
        const Wheels3 suspensionForce{Mul(yx, pressure), Mul(yy, pressure),
                                      Mul(yz, pressure)};
        const Lanes &pointX = shape_.pointX;
        const Lanes &pointY = shape_.pointY;
        const Lanes &pointZ = shape_.pointZ;
        const Vector center = worldCenter_;
        const Wheels3 lever{
                Sub(Add(turned(xx, yx, zx, pointX.all, pointY.all, pointZ.all),
                        position_.RepeatX().lanes),
                    center.RepeatX().lanes),
                Sub(Add(turned(xy, yy, zy, pointX.all, pointY.all, pointZ.all),
                        position_.RepeatY().lanes),
                    center.RepeatY().lanes),
                Sub(Add(turned(xz, yz, zz, pointX.all, pointY.all, pointZ.all),
                        position_.RepeatZ().lanes),
                    center.RepeatZ().lanes),
        };

        // The direction to the side of each wheel.
        const __m128 one = All(1.0f);
        const __m128 signs = All(-0.0f);
        const __m128 minusNormalX = _mm_xor_ps(normalX, signs);
        const __m128 sideSquared =
                Add(Mul(normalY, normalY), Mul(minusNormalX, minusNormalX));
        const __m128 hasSide =
                _mm_cmplt_ps(All(VectorEpsilonSquared), sideSquared);
        const __m128 sideScale =
                _mm_div_ps(one, _mm_sqrt_ps(Pick(hasSide, sideSquared, one)));
        const __m128 front = shape_.front.all;
        const __m128 cosines = Pick(front, All(steer.cosine), one);
        const __m128 sideX =
                Mul(cosines, Pick(hasSide, Mul(normalY, sideScale), one));
        const __m128 sideY = Mul(
                cosines, _mm_and_ps(hasSide, Mul(minusNormalX, sideScale)));
        const __m128 sideZ =
                _mm_and_ps(front, All(-steer.sine + steer.cosine * 0.0f));

        // How much of the side force the ground takes.
        __m128 damper = _mm_setzero_ps();
        if (FV_LIKELY(suspension.damperModulationMinAbsorb !=
                      suspension.damperModulationMaxAbsorb)) {
            damper = _mm_div_ps(
                    Sub(absorb, All(suspension.damperModulationMinAbsorb)),
                    All(suspension.damperModulationMaxAbsorb -
                        suspension.damperModulationMinAbsorb));
        }
        __m128 grip;
        // Each by itself, as they were just written.
        if (FV_LIKELY(((material_[0] ^ material_[1]) |
                       (material_[0] ^ material_[2]) |
                       (material_[0] ^ material_[3])) == 0)) {
            grip = All(materials_[material_[0] % MaximumMaterials].grip);
        } else {
            grip = _mm_setr_ps(
                    materials_[material_[0] % MaximumMaterials].grip,
                    materials_[material_[1] % MaximumMaterials].grip,
                    materials_[material_[2] % MaximumMaterials].grip,
                    materials_[material_[3] % MaximumMaterials].grip);
        }
        __m128 maxForce = Mul(Mul(grip, All(slopeA)), All(maxSideFriction));
        const std::uint32_t wasSlippingBits = slipping_;
        if (wasSlippingBits != 0u) {
            const __m128 wasSlipping = MaskOf(wasSlippingBits);
            maxForce = Mul(maxForce,
                           Pick(wasSlipping,
                                All(drive.slippingSideFrictionScale), one));
            if (brake > LowSpeedGateThreshold) {
                maxForce = Mul(
                        maxForce,
                        Pick(wasSlipping, All(drive.lowSpeedBSlippingGripScale),
                             one));
            }
        }
        maxForce = Mul(maxForce, Evaluate(damperCurves_, damper));
        const float halfLateral = -drive.lateralForceScale * 0.5f;
        __m128 sideForce =
                Mul(All(halfLateral),
                    turned(sideX, sideY, sideZ, speed.RepeatX().lanes,
                           speed.RepeatY().lanes, speed.RepeatZ().lanes));
        const __m128 nowSlipping = _mm_and_ps(
                onGround, _mm_cmplt_ps(maxForce, _mm_andnot_ps(signs, sideForce)));
        const std::uint32_t nowSlippingBits =
                static_cast<std::uint32_t>(_mm_movemask_ps(nowSlipping));
        if (nowSlippingBits != 0u) {
            const __m128 direction = Pick(
                    _mm_cmplt_ps(_mm_setzero_ps(), sideForce), one, All(-1.0f));
            const __m128 capped =
                    Add(Mul(All(1.0f - drive.sideFrictionSlipBlend),
                            Mul(direction, maxForce)),
                        Mul(All(drive.sideFrictionSlipBlend), sideForce));
            sideForce = Pick(nowSlipping, capped, sideForce);
        }
        sideForce = _mm_and_ps(onGround, sideForce);
        slipping_ = (wasSlippingBits & ~touching) | nowSlippingBits;
        const Wheels3 sideLocal{Mul(sideX, sideForce), Mul(sideY, sideForce),
                                Mul(sideZ, sideForce)};
        Vector suspensionForces[4];
        Vector suspensionTorques[4];
        Vector sideForces[4];
        Turned(suspensionForce, suspensionForces);
        Turned({Sub(Mul(lever.y, suspensionForce.z),
                    Mul(lever.z, suspensionForce.y)),
                Sub(Mul(lever.z, suspensionForce.x),
                    Mul(lever.x, suspensionForce.z)),
                Sub(Mul(lever.x, suspensionForce.y),
                    Mul(lever.y, suspensionForce.x))},
               suspensionTorques);
        Turned({turned(xx, yx, zx, sideLocal.x, sideLocal.y, sideLocal.z),
                turned(xy, yy, zy, sideLocal.x, sideLocal.y, sideLocal.z),
                turned(xz, yz, zz, sideLocal.x, sideLocal.y, sideLocal.z)},
               sideForces);

        // The push of the last step's force on the wheels, if it is a large
        // one, tilts the car.
        Vector pushForce = scaledForce_ * -tuning.feedback.forceDivisor;
        const bool tilts = !(Dot(pushForce, pushForce) < shape_.leastPush);
        Vector tiltTorques[4];
        if (tilts) {
            __m128 contactX = point_[0];
            __m128 contactY = point_[1];
            __m128 contactZ = point_[2];
            __m128 contactRest = point_[3];
            _MM_TRANSPOSE4_PS(contactX, contactY, contactZ, contactRest);
            contactX = Sub(contactX, center_.RepeatX().lanes);
            contactY = Sub(contactY, center_.RepeatY().lanes);
            contactZ = Sub(contactZ, center_.RepeatZ().lanes);
            const __m128 pushX = pushForce.RepeatX().lanes;
            const __m128 pushY = pushForce.RepeatY().lanes;
            const __m128 pushZ = pushForce.RepeatZ().lanes;
            const __m128 tiltX = _mm_and_ps(
                    onGround,
                    Mul(_mm_xor_ps(
                                Sub(Mul(contactY, pushZ), Mul(contactZ, pushY)),
                                signs),
                        All(drive.currentTorqueXScale)));
            const __m128 tiltZ = _mm_and_ps(
                    onGround,
                    Mul(_mm_xor_ps(
                                Sub(Mul(contactX, pushY), Mul(contactY, pushX)),
                                signs),
                        All(drive.currentTorqueZScale)));
            Turned({Add(Mul(xx, tiltX), Mul(zx, tiltZ)),
                    Add(Mul(xy, tiltX), Mul(zy, tiltZ)),
                    Add(Mul(xz, tiltX), Mul(zz, tiltZ))},
                   tiltTorques);
        } else {
            pushForce = Vector::Zero();
            for (Vector &tilt : tiltTorques) {
                tilt = Vector::Zero();
            }
        }

        // No sum is a negative zero unless all its parts are. The force and
        // the feedback begin with another number; a torque may begin with one.
        // Only while it stays a zero the zeros of the axes that a torque does
        // not follow count.
        const Vector firstTorque = torque;
        const int minusZeros = _mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(
                                       _mm_castps_si128(torque.lanes),
                                       _mm_castps_si128(signs)))) &
                               7;
        if (FV_LIKELY(!(touchCount == WheelCount &&
                        (kinds & MaterialKind_NotDirt) == 0u &&
                        speedZ > DirtSlideSpeedGate))) {
            for (std::size_t index = 0u; index < WheelCount; ++index) {
                force = (force + suspensionForces[index]) + sideForces[index];
                torque = torque + suspensionTorques[index];
                if (tilts) {
                    torque = torque + tiltTorques[index];
                }
            }
            if (FV_UNLIKELY((_mm_movemask_ps(_mm_cmpeq_ps(torque.lanes,
                                                          _mm_setzero_ps())) &
                             minusZeros) != 0)) {
                zerosCount = true;
                ExactTorques(lever, pressure, pushForce, touching,
                             suspensionTorques, tiltTorques);
                torque = firstTorque;
                for (std::size_t index = 0u; index < WheelCount; ++index) {
                    if ((touching & (1u << index)) != 0u) {
                        torque = (torque + suspensionTorques[index]) +
                                 tiltTorques[index];
                    }
                }
            }
            // The next step reads the feedback to the side and forwards.
            // Upwards it is summed up when the car gets it.
            const __m128 low = _mm_unpacklo_ps(sideLocal.x, sideLocal.z);
            const __m128 high = _mm_unpackhi_ps(sideLocal.x, sideLocal.z);
            const __m128 before = feedback.lanes;
            __m128 sum = _mm_shuffle_ps(before, before, _MM_SHUFFLE(3, 3, 2, 0));
            sum = Add(sum, low);
            sum = Add(sum, _mm_movehl_ps(low, low));
            sum = Add(sum, high);
            sum = Add(sum, _mm_movehl_ps(high, high));
            feedback.lanes = _mm_unpacklo_ps(
                    sum, _mm_shuffle_ps(before, before, _MM_SHUFFLE(3, 3, 1, 1)));
            lateUpwards_ = true;
            latePressure_.all = pressure;
            lateSideY_.all = sideLocal.y;
        } else {
            // ApplyModel6DirtSlide, which each wheel brings about for all.
            zerosCount = true;
            ExactTorques(lever, pressure, pushForce, touching,
                         suspensionTorques, tiltTorques);
            Vector sideLocals[4];
            Vector pressures[4];
            Turned(sideLocal, sideLocals);
            Turned({_mm_setzero_ps(), pressure, _mm_setzero_ps()}, pressures);
            const bool brakes = brake > LowSpeedGateThreshold;
            const bool slides = !freewheels && gas > LowSpeedGateThreshold &&
                                !brakes;
            const Vector slowdown = speed * -DirtSlideSlowdownScale;
            const Vector worldSlowdown = rotation_.Transform(slowdown);
            Vector slides3[2];
            Vector worldSlides[2];
            Vector levers[4];
            if (slides) {
                GmVec3 linearSpeed;
                speed.Store(linearSpeed);
                const CSceneVehicleCar::DirtSlideForces slideForces =
                        car.BuildDirtSlideForces(
                                &tuning, linearSpeed,
                                SceneVehicleMath::NormalizeOr(
                                        linearSpeed, GmVec3{0.0f, 0.0f, 1.0f},
                                        VectorEpsilonSquared));
                slides3[0] = Vector::Of(slideForces.front);
                slides3[1] = Vector::Of(slideForces.rear);
                worldSlides[0] = rotation_.Transform(slides3[0]);
                worldSlides[1] = rotation_.Transform(slides3[1]);
                Turned(lever, levers);
            }
            for (std::size_t index = 0u; index < WheelCount; ++index) {
                force = force + suspensionForces[index];
                torque = (torque + suspensionTorques[index]) +
                         tiltTorques[index];
                feedback = feedback + pressures[index];
                if (brakes) {
                    force = force + worldSlowdown;
                    feedback = feedback + slowdown;
                }
                if (slides) {
                    // The later wheels still are as in the last step.
                    const std::uint32_t done = (2u << index) - 1u;
                    const std::uint32_t slipping =
                            (nowSlippingBits & done) | (wasSlippingBits & ~done);
                    for (std::size_t other = 0u; other < WheelCount; ++other) {
                        if ((slipping & (1u << other)) != 0u) {
                            const Vector push = worldSlides[other / 2u];
                            force = force + push;
                            torque = torque + Cross(levers[other], push);
                            feedback = feedback + slides3[other / 2u];
                        }
                    }
                }
                force = force + sideForces[index];
                feedback = feedback + sideLocals[index];
            }
        }

        // ApplyModel6GroundForces.
        GmVec3 linearSpeed;
        speed.Store(linearSpeed);
        car.UpdateGearDirection(linearSpeed);
        const bool reverse = car.engine.useLowSpeedGateB;
        const float roll =
                -SignNonNegative(speedX) *
                Evaluate(rollover_, (speedX * speedX) /
                                            (std::fabs(speedZ) + 1.0f));
        Vector ofZeros = Vector::Zero();
        if (FV_LIKELY(!zerosCount)) {
            torque = torque + rotation_.z * roll;
        } else {
            const Vector noX = rotation_.x * 0.0f;
            torque = torque +
                     (noX + rotation_.y * 0.0f + rotation_.z * roll);
            ofZeros = noX + rotation_.z * 0.0f;
        }

        const float sideLimit = maxSideFriction * groundW;
        float assist = 0.0f;
        if (steering != 0.0f) {
            const float length = VehicleSqrt(Dot(speed, speed));
            if (length < 0.7f) {
                assist = 0.0f;
            } else if (length > tuning.steering.assistFullSpeed) {
                assist = 1.0f;
            } else {
                assist = OptimizedCpuVehicleMath::Sine(
                        (length / tuning.steering.assistFullSpeed) *
                        SceneVehicleMath::HalfPi);
            }
        }
        const float steerAssist = assist * steering * atSpeed.each[1];
        const float turningAssist = reverse ? -steerAssist : steerAssist;
        struct Axle {
            float halfTrack;
            float torque;
            float limit;
            float requested;
        };
        const float spinY = spin.Y();
        const auto axleForce = [&](float halfTrack) noexcept {
            Axle axle{halfTrack, 0.0f, 0.0f, 0.0f};
            float side = halfLateral * (speedX + spinY * halfTrack);
            const float requested = std::fabs(side);
            if (requested > sideLimit) {
                axle.limit = sideLimit;
                axle.requested = requested;
                slips = true;
                side = SignOfDriveSideForce(side) *
                       ((1.0f - drive.driveSideFrictionSlipBlend) * sideLimit +
                        drive.driveSideFrictionSlipBlend * requested);
            }
            axle.torque = drive.sideForceToDriveTorqueScale * side;
            return axle;
        };
        const Axle frontAxle =
                axleForce(car.gearedDrive.wheelLongitudinalSpan * 0.5f);
        const Axle rearAxle =
                axleForce(-car.gearedDrive.wheelLongitudinalSpan * 0.5f);
        const float slippingAssist =
                turningAssist * drive.slippingSteerTorqueScale;
        const __m128 yaws =
                Mul(Sub(Pick(front, All(frontAxle.torque), All(rearAxle.torque)),
                        _mm_and_ps(front, Pick(MaskOf(slipping_),
                                               All(slippingAssist),
                                               All(turningAssist)))),
                    Pick(front, All(frontAxle.halfTrack),
                         All(rearAxle.halfTrack)));
        const Vector up = rotation_.y;
        const Vector pulls[4] = {
                up * Vector{_mm_shuffle_ps(yaws, yaws, 0x00)},
                up * Vector{_mm_shuffle_ps(yaws, yaws, 0x55)},
                up * Vector{_mm_shuffle_ps(yaws, yaws, 0xaa)},
                up * Vector{_mm_shuffle_ps(yaws, yaws, 0xff)}};
        if (FV_LIKELY(!zerosCount)) {
            for (const Vector &pull : pulls) {
                torque = torque + pull;
            }
        } else {
            for (const Vector &pull : pulls) {
                torque = torque + (pull + ofZeros);
            }
        }

        float slipAccelMix = 1.0f;
        if (slips) {
            float limitTotal = 0.0f;
            float requestedTotal = 0.0f;
            for (std::size_t index = 0u; index < WheelCount; ++index) {
                const Axle &axle = shape_.isFront[index] ? frontAxle : rearAxle;
                limitTotal += axle.limit;
                requestedTotal += axle.requested;
            }
            car.UpdateSlipMemory(tick_, 1);
            slipAccelMix = car.ComputeSlipAccelerationBlend(
                    &tuning, tick_, limitTotal, requestedTotal);
        }

        // Model6DriveForce.
        const float gearAcceleration = reverse
                ? compiled.rearGearAcceleration.Evaluate(speedKmh)
                : atSpeed.each[3];
        const float turboForce =
                car.turbo.type != CSceneVehicleCar::ETurboType_Inactive
                ? gearAcceleration * car.turbo.impulseScale
                : 0.0f;
        float acceleration = 0.0f;
        if (car.gearedDrive.engineState !=
            CSceneVehicleCarEngineControlState_GearShift) {
            // Without a slip the other curve would be taken zero times.
            acceleration = slipAccelMix == 1.0f && gearAcceleration > 0.0f
                    ? gearAcceleration
                    : (1.0f - slipAccelMix) *
                                      (tuning.slipResponse.slippingAccelScale *
                                       compiled.slippingAcceleration.Evaluate(
                                               speedKmh)) +
                              gearAcceleration * slipAccelMix;
        }
        const float steeringSlowdown = tuning.steering.slowDownScale *
                std::fabs(steering) * atSpeed.each[2] *
                (reverse ? -1.0f : 1.0f);
        const float driveForce = FV_UNLIKELY(freewheels)
                ? turboForce
                : 0.0f +
                1.0f * (turboForce +
                        (gas * groundY +
                         (reverse ? -1.0f : 0.0f) * groundY * brake) *
                                acceleration) -
                steeringSlowdown;

        // ComputeOpposingLongitudinalForce.
        if (speedZ > 0.0f) {
            opposingForce =
                    (drive.forwardAccelBase +
                     drive.forwardAccelSpeedCoef * speedZ) *
                    brake * shape_.slipPenalty[CountOf(slipping_)];
            const float cap = groundZ *
                    (nowSlippingBits != 0u ? drive.forwardAccelCapWhenSlipping
                                           : drive.forwardAccelCap);
            if (cap < opposingForce) {
                opposingForce = cap;
                slipping_ = 15u;
                slips = true;
            }
        }

        float netForce = driveForce - SignNonNegative(speedZ) * opposingForce;
        if (speedZ > tuning.engineSpeedNorm * groundX) {
            netForce = !(netForce < 0.0f) ? -drive.speedLimitForce
                                          : netForce - drive.speedLimitForce;
        }
        if (speedZ < -drive.transmission.reverseSpeedNorm * groundX) {
            netForce = !(netForce > 0.0f) ? drive.speedLimitForce
                                          : netForce + drive.speedLimitForce;
        }
        const float forward = netForce * slopeB;
        const float pulled = (-drive.forceZScale * zoneForce.Z()) /
                             airResponse.groundedSolidFeedback1;
        force = (force + rotation_.z * forward) + rotation_.z * pulled;
        feedback = (feedback + Vector::Of(0.0f, 0.0f, forward)) +
                   Vector::Of(0.0f, 0.0f, pulled);

        car.engine.lowSpeedFeedbackForce =
                -brake * car.engine.lowSpeedFeedbackGateScale -
                tuning.lowSpeedFrictionMagnitude *
                        car.engine.lowSpeedFeedbackFrictionScale;
        spin.Store(car.airControl.memoryAngular);
        if (restartsAirControl) {
            car.airControl.memoryTick = tick_;
        }
    } else {
        // ComputeAirControl.
        Vector against = spin.Negated();
        if (refreshMemory_) {
            spin.Store(car.airControl.memoryAngular);
        } else if (static_cast<u32>(tick_ - car.airControl.memoryTick) <
                   airResponse.airControlMemoryTickWindow) {
            SteerInAir(spin, against);
            turn.angularSpeed = angular_;
            CompleteTurn(turn);
        }
        const float againstX = against.X();
        const float againstY = against.Y();
        const float againstZ = against.Z();
        const float length = VehicleSqrt(
                againstZ * againstZ +
                (againstX * againstX + againstY * againstY));
        if (length >= 1.0e-5f) {
            const Vector unit = against * (1.0f / length);
            const float magnitude =
                    airResponse.airTorqueQuadraticCoef * length * length +
                    length * airResponse.airTorqueLinearCoef;
            torque = torque + rotation_.Transform(unit * magnitude);
        }
    }
    car.slipMemory.active = slips;
    speed.Store(car.gearedDrive.localSpeed);
    car.lastComputeForcesTick = tick_;
    if (FV_UNLIKELY((kinds & MaterialKind_Boost) != 0u)) {
        TakeBoost();
    }
    car.UpdateTurbo(tick_);
    note.surfaceFeedback = opposingForce;
    ++noteCount_;
    car.ResetPerTickContactFeedback();

    scaledForce_ =
            transposed_.Transform(force) * (1.0f / tuning.feedback.forceDivisor);
    feedbackForce_ = feedback;
    force_ = force;
    torque_ = torque;

    // ClearWheelContactScratch and ResetPerTickContactFeedback.
    const __m128 zero = _mm_setzero_ps();
    for (std::size_t index = 0u; index < WheelCount; ++index) {
        normal_[index] = zero;
        point_[index] = zero;
    }
    sampleCount_ = {0u, 0u, 0u, 0u};
    material_ = {0u, 0u, 0u, 0u};
    touching_ = 0u;
    rejected_ = 0u;
    refreshMemory_ = false;

    // DoPreCollisionDynamic.
    const Vector angularAcceleration = inverseInertia_.Transform(torque);
    Vector position = (position_ + linear_ * dt) + correction_ * dt;
    correction_ = Vector::Zero();
    linear_ = linear_ + force * inverseMass_ * dt;
    if (FV_LIKELY(1.0e-10f < Dot(angular_, angular_))) {
        const Vector oldCenter = rotation_.Transform(center_);
        quat_ = _mm_loadu_ps(&turn.quat.w);
        rotation_ = turn.rotation;
        const Vector turnedCenter = rotation_.Transform(center_);
        position = position - (turnedCenter - oldCenter);
        worldCenter_ = turnedCenter + position;
    } else {
        worldCenter_ = rotation_.Transform(center_) + position;
    }
    position_ = position;
    Vector turnedSpeed = angular_ + angularAcceleration * dt;
    const float turnedSquared = Dot(turnedSpeed, turnedSpeed);
    if (FV_UNLIKELY(maximumAngular_ * maximumAngular_ < turnedSquared)) {
        turnedSpeed = turnedSpeed *
                      (maximumAngular_ / VehicleSqrt(turnedSquared));
    }
    angular_ = turnedSpeed;
    transposed_ = rotation_.Transposed();
    TurnInertia();
    PublishPose();
    return true;
}

// The same operations twice: with AVX2 they need fewer moves.
FV_E019_HOT_NOINLINE bool OptimizedCpuFlatCar::StepWithSse2(const float dt) {
    return DoStep(dt);
}
#if FV_FLAT_HAS_TARGETS
__attribute__((hot, noinline, target("avx2"))) bool
OptimizedCpuFlatCar::StepWithAvx2(const float dt) {
    return DoStep(dt);
}
#endif

bool OptimizedCpuFlatCar::Step(const float dt) {
#if FV_FLAT_HAS_TARGETS
    if (FV_LIKELY(hasAvx2_)) {
        return StepWithAvx2(dt);
    }
#endif
    return StepWithSse2(dt);
}

// ComputeAirControl for a car that left the ground not long ago.
FV_E019_NOINLINE void OptimizedCpuFlatCar::SteerInAir(Vector spin,
                                                      Vector &against) {
    const CSceneVehicleCarTuningBodyAirResponse &response =
            tuning_->bodyAirResponse;
    const CSceneVehicleCar::SControls &controls = car_->controls;
    GmVec3 &memory = car_->airControl.memoryAngular;
    const float spinX = spin.X();
    const float spinY = spin.Y();
    const float spinZ = spin.Z();
    const bool left = 1.0e-5f < controls.steeringControl;
    const bool right = controls.steeringControl < -1.0e-5f;
    bool strong;
    if ((left && memory.y < 0.0f) || (right && 0.0f < memory.y)) {
        strong = response.airControlYSwitchThreshold < std::fabs(spinY);
        if (strong) {
            memory.y = spinY;
        }
    } else {
        strong = (left && 0.0f < memory.y) || (right && memory.y < 0.0f);
        memory.y = spinY;
    }
    memory.x = 1.0e-5f < controls.lowSpeedGateB && 0.0f < memory.x ? 0.0f
                                                                   : spinX;
    if (strong) {
        against = against * 3.0f;
    }
    const float scaleZ =
            context_->compiledTuning_->airControlZScale.Evaluate(
                    std::fabs(spinZ));
    against = Vector::Of(against.X(), against.Y(), against.Z() * scaleZ);
    angular_ = rotation_.Transform(Vector::Of(memory.x, memory.y, spinZ));
}

// Most cars are nowhere near the water, however deep it is.
GM_INLINE bool OptimizedCpuFlatCar::IsNearWater(void) const {
    const CSceneVehicleWaterZone *const water = context_->tickBody_.water;
    if (water == nullptr) {
        return false;
    }
    if (FV_LIKELY(water->SurfaceHeight() < position_.Y() - shape_.waterReach)) {
        return false;
    }
    const GmBoxAligned &box = car_->WaterState().boxLocal;
    const GmVec3 up{rotation_.x.Y(), rotation_.y.Y(), rotation_.z.Y()};
    const float centerY = GmMath::Dot(up, box.center) + position_.Y();
    const float halfY = GmMath::Dot(
            {std::fabs(up.x), std::fabs(up.y), std::fabs(up.z)},
            box.halfExtents);
    if (!(water->SurfaceHeight() - (centerY - std::fabs(halfY)) > 0.5f)) {
        return false;
    }
    // Deep enough; but is the water here?
    GmIso4 location;
    rotation_.x.Store(location.rotation.basisX);
    rotation_.y.Store(location.rotation.basisY);
    rotation_.z.Store(location.rotation.basisZ);
    position_.Store(location.translation);
    GmBoxAligned worldBox;
    worldBox.SetMult(box, location);
    const float half = std::fabs(worldBox.halfExtents.y);
    return water->AcceptsRegion({worldBox.center.x, worldBox.center.z},
                                worldBox.center.y - half,
                                worldBox.center.y + half);
}

// Whether a car on the ground stays out of a burnout, going forwards.
GM_INLINE bool OptimizedCpuFlatCar::MayDrive(float speedZ) const {
    const CSceneVehicleCar::SControls &controls = car_->controls;
    if (FV_LIKELY(!(controls.lowSpeedGateA > LowSpeedGateThreshold))) {
        return true;
    }
    const CSceneVehicleCarBurnoutTuning &burnout =
            tuning_->gearedDrive.burnout;
    const float donutSpeed = burnout.donutSpeedLow < burnout.donutSpeedHigh
            ? burnout.donutSpeedHigh
            : burnout.donutSpeedLow;
    return !(speedZ < 0.0f) &&
           (!(controls.lowSpeedGateB > LowSpeedGateThreshold) ||
            controls.forcedLowSpeedFriction || speedZ > donutSpeed);
}

// CSceneVehicleCar::CreateFakeContacts: a bumpy ground hits the wheels. False,
// with nothing changed, when the car may not drive on after it.
FV_E019_NOINLINE bool OptimizedCpuFlatCar::HitBumps(void) {
    const Vector linear = linear_;
    const Vector angular = angular_;
    const Vector impulse = feedbackImpulse_;
    const std::array<std::uint32_t, WheelCount> samples = sampleCount_;
    __m128 normals[WheelCount];
    __m128 points[WheelCount];
    std::memcpy(normals, normal_, sizeof(normals));
    std::memcpy(points, point_, sizeof(points));

    feedbackImpulse_ = Vector::Zero();
    const float speedZ = transposed_.Transform(linear).Z();
    // How far a number is into its period, as fmod tells it: the quotient is
    // small, so the products of two floats and their difference are exact.
    const auto indexOf = [](float coordinate, float period,
                            std::uint32_t count) noexcept {
        const double quotient = static_cast<double>(coordinate) /
                                static_cast<double>(period);
        float wrapped;
        if (FV_LIKELY(std::fabs(quotient) < 1048576.0)) {
            const double whole = static_cast<double>(
                    static_cast<std::int32_t>(quotient));
            wrapped = static_cast<float>(static_cast<double>(coordinate) -
                                         whole * static_cast<double>(period));
        } else {
            wrapped = CIfmod(coordinate, period);
        }
        return static_cast<u32>((std::fabs(wrapped) / period) *
                                static_cast<float>(count));
    };
    for (std::size_t index = 0u; index < WheelCount; ++index) {
        if ((touching_ & (1u << index)) == 0u) {
            continue;
        }
        const Bumps &bumps = materials_[material_[index]].bumps;
        if (bumps.pixels == nullptr) {
            break;
        }
        const Vector point = Vector::Of(shape_.rest[index].translation);
        const Vector place = rotation_.Transform(point) + position_;
        const u32 x = indexOf(place.X(), bumps.periodX, bumps.width);
        const u32 y = indexOf(place.Z(), bumps.periodZ, bumps.height);
        if (x >= bumps.width || y >= bumps.height) {
            continue;
        }
        const std::uint8_t pixel =
                bumps.pixels[static_cast<std::ptrdiff_t>(x) * bumps.toNextX +
                             static_cast<std::ptrdiff_t>(y) * bumps.toNextY];
        if (pixel == 0u) {
            continue;
        }
        float hit = static_cast<float>(static_cast<std::int32_t>(pixel)) /
                    255.0f * speedZ * bumps.speedScale;
        if (bumps.depthMax < hit) {
            hit = bumps.depthMax;
        }
        Contact contact;
        contact.peer = nullptr;
        contact.material =
                static_cast<EPlugSurfaceMaterialId>(material_[index]);
        contact.sideA = true;
        contact.normal = Vector::Of(0.0f, 1.0f, 0.0f);
        contact.point = point;
        contact.speed = Vector::Of(0.0f, -hit, 0.0f);
        contact.worldSpeed = Vector::Zero();
        contact.speedAlongNormal = -hit;
        Vector replacement = Vector::Zero();
        AbsorbWithWheel(index, contact, replacement);
    }
    if (FV_LIKELY(MayDrive(transposed_.Transform(linear_).Z()))) {
        return true;
    }
    linear_ = linear;
    angular_ = angular;
    feedbackImpulse_ = impulse;
    sampleCount_ = samples;
    std::memcpy(normal_, normals, sizeof(normals));
    std::memcpy(point_, points, sizeof(points));
    return false;
}

// CSceneVehicleCar::ClampLinearSpeed.
FV_E019_NOINLINE void OptimizedCpuFlatCar::CapSpeed(Vector &speed,
                                                    float squared) {
    const float scale = Binary32::FromDouble(
            static_cast<double>(car_->linearSpeedCap) /
            static_cast<double>(VehicleSqrt(squared)));
    speed = speed * scale;
    linear_ = rotation_.Transform(speed);
}

// CSceneVehicleCar::ProcessTurboContacts, which reads the wheels.
FV_E019_NOINLINE void OptimizedCpuFlatCar::TakeBoost(void) {
    for (std::size_t index = 0u; index < WheelCount; ++index) {
        StoreContact(index);
    }
    car_->ProcessTurboContacts(
            const_cast<CSceneVehicleCarTuning *>(tuning_), tick_);
}

// CSceneVehicleCar::GetSlopeAdherence.
GM_INLINE void OptimizedCpuFlatCar::GetSlopeAdherence(
        const CSceneVehicleCarTuning &tuning,
        Vector normal,
        float &outFirst,
        float &outSecond) {
    const float x = normal.X();
    const float upward = normal.Y();
    const float z = normal.Z();
    const float upwardSquared = upward * upward;
    const float lengthSquared = (upwardSquared + x * x) + z * z;
    if (!(1.0e-10f < lengthSquared)) {
        return;
    }
    // Mostly the car stands flat enough for both limits. Their squares tell
    // that without a root; close to a limit the exact way decides.
    const CSceneVehicleCarTuningBodyAirResponse &limits =
            tuning.bodyAirResponse;
    const float maximum =
            limits.slopeAdherence1Max > limits.slopeAdherence2Max
            ? limits.slopeAdherence1Max
            : limits.slopeAdherence2Max;
    if (FV_LIKELY(lengthSquared < 1.0e30f && maximum < 2.0f &&
                  0.9999f * upwardSquared >
                          (maximum * maximum + 1.0e-12f) * lengthSquared &&
                  limits.slopeAdherence1Min <= maximum &&
                  limits.slopeAdherence2Min <= maximum)) {
        return;
    }
    const float slope = std::fabs(
            VehicleFromDouble(static_cast<double>(upward) /
                              static_cast<double>(VehicleSqrt(lengthSquared))));
    outFirst = SlopeAdherenceBlend(slope, limits.slopeAdherence1Min,
                                   limits.slopeAdherence1Max);
    outSecond = SlopeAdherenceBlend(slope, limits.slopeAdherence2Min,
                                    limits.slopeAdherence2Max);
}

// ---------------------------------------------------------------------------
// The answer to the contacts: OptimizedCpuCarStep on the block.

GM_INLINE bool OptimizedCpuFlatCar::RespondToStatic(
        const SHmsPhysicalCollision &collision) {
    CHmsCorpus *const a = collision.CorpusA();
    const bool sideA = a == corpus_;
    const CHmsCorpus *const peer = sideA ? collision.CorpusB() : a;
    const CHmsItem::SHmsCollisionGroupPair &pair =
            collision.CollisionGroupPair();
    if (peer != knownPeer_ || &pair != knownPair_ || sideA != knownSideA_) {
        if ((!sideA && collision.CorpusB() != corpus_) || !pair.solveImpulse ||
            peer->Dynamics() != nullptr ||
            peer->WantsAbsorbContactForCollisionResponse() != 0 ||
            peer->Item()->DynamicTypeForSolveImpulse() >= dynamicType_) {
            return false;
        }
        const CHmsCollisionContactSide firstSide =
                pair.ContactSideForCollisionResponse(
                        a->Item()->CollisionGroupForCollisionResponse());
        if (!pair.ContactHandlerEnabledForResponse(
                    sideA ? firstSide
                          : CHmsItem::SHmsCollisionGroupPair::
                                    OppositeContactSideForCollisionResponse(
                                            firstSide))) {
            return false;
        }
        knownPeer_ = peer;
        knownPair_ = &pair;
        knownSideA_ = sideA;
    }

    const Vector worldPoint = Vector::Of(collision.contactPoint);
    const Vector worldSpeed =
            linear_ + Cross(angular_, worldPoint - worldCenter_);
    Vector worldReplacement = Vector::Of(collision.separation);
    if (sideA) {
        worldReplacement = worldReplacement.Negated();
    }
    Contact contact;
    contact.peer = peer;
    contact.material = sideA ? collision.materialB : collision.materialA;
    contact.sideA = sideA;
    contact.normal =
            transposed_.Transform(Vector::Of(collision.impulseNormal));
    contact.point = transposed_.Transform(worldPoint - position_);
    contact.speed = transposed_.Transform(worldSpeed);
    contact.worldSpeed = worldSpeed;
    contact.speedAlongNormal = Dot(contact.normal, contact.speed);
    Vector replacement = transposed_.Transform(worldReplacement);
    Absorb(sideA ? collision.TreeA() : collision.TreeB(), contact, replacement);
    AddReplacement(rotation_.Transform(replacement));
    return true;
}

GM_INLINE void OptimizedCpuFlatCar::Absorb(const CPlugTree *tree,
                                           const Contact &contact,
                                           Vector &replacement) {
    if (contact.material == EPlugSurfaceMaterialId_Water ||
        contact.material == EPlugSurfaceMaterialId_GolfBall) {
        replacement = Vector::Zero();
        return;
    }
    refreshMemory_ = true;
    std::size_t touching = 0u;
    while (touching < WheelCount && shape_.tree[touching] != tree) {
        ++touching;
    }
    CSceneVehicleCar::SContacts &contacts = car_->contacts;
    const float impact = std::fabs(contact.speedAlongNormal);
    if (touching == WheelCount || !(contact.normal.Y() > 0.2f)) {
        contacts.bodyImpactBucket = contacts.bodyImpactBucket + impact;
    } else if (!shape_.isFront[touching]) {
        contacts.rearWheelImpactBucket =
                contacts.rearWheelImpactBucket + impact;
    } else {
        contacts.frontWheelImpactBucket =
                impact + contacts.frontWheelImpactBucket;
    }
    if (touching != WheelCount) {
        contacts.lastWheelContactMaterial = contact.material;
        AbsorbWithWheel(touching, contact, replacement);
        contacts.wheelContactCount++;
        return;
    }
    AbsorbWithBody(contact, replacement);
}

GM_INLINE void OptimizedCpuFlatCar::AbsorbWithWheel(std::size_t index,
                                                    const Contact &contact,
                                                    Vector &replacement) {
    constexpr float SineOfQuarterPi = 0.70710677f;
    const std::uint32_t bit = 1u << index;
    const bool stands = std::fabs(contact.normal.X()) < SineOfQuarterPi;
    __m128 sum = normal_[index];
    if (FV_LIKELY(stands)) {
        touching_ |= bit;
        sampleCount_[index]++;
        sum = Add(sum, WithoutLast(contact.normal.lanes).lanes);
        material_[index] = static_cast<std::uint8_t>(contact.material);
    } else {
        touching_ &= ~bit;
        car_->contacts.lateralSlowDownContactActive = true;
        rejectedPoint_[index] = contact.point.lanes;
        rejected_ |= bit;
    }
    // Only boosters ask how the ground is turned; StoreContact answers.
    if (contact.peer != nullptr) {
        peer_[index] = contact.peer;
        peerTransposed_[index] = startTransposed_;
    }
    point_[index] = contact.point.lanes;

    // ApplyFollowAbsorbReplacement.
    bool replacementClampBlocked = true;
    const float replacementY = replacement.Y();
    if (replacementY > 0.0f) {
        replacementClampBlocked = false;
        float absorbed = replacementY;
        const float damperAbsorbMax =
                tuning_->suspension.damperModulationMaxAbsorb;
        if (damperAbsorbMax >= -ScalarEpsilon) {
            const float clamped = absorb_.each[index] - damperAbsorbMax;
            if (clamped <= replacementY) {
                absorbed = clamped;
                replacementClampBlocked = true;
            }
        }
        // The larger of the last lanes.
        const __m128 last =
                _mm_castsi128_ps(_mm_setr_epi32(0, 0, 0, -1));
        const __m128 larger = _mm_cmplt_ps(sum, All(absorbed));
        sum = Pick(_mm_and_ps(last, larger), All(absorbed), sum);
        replacement = replacement - Vector::Of(0.0f, absorbed, 0.0f);
    }
    normal_[index] = sum;

    if (!(contact.speedAlongNormal < 0.0f)) {
        return;
    }
    const CSceneVehicleCarTuningContactResponse &response =
            tuning_->contactResponse;
    const bool metal = contact.material == EPlugSurfaceMaterialId_Metal;
    float strength = metal ? response.wheelContactImpulseMetal
                           : response.wheelContactImpulseOther;
    float speedAlongNormal = contact.speedAlongNormal;
    Vector point = contact.point;
    if (!stands) {
        strength = metal ? response.bodyContactImpulseMetal
                         : response.bodyContactImpulseOther;
        point = Vector::Of(point.X(), center_.Y(), point.Z());
    } else if (!replacementClampBlocked) {
        // ApplyFollowAbsorbImpulse: the suspension takes the vertical part.
        const float verticalSpeed = contact.normal.Y() * speedAlongNormal;
        if (verticalSpeed < 0.0f) {
            speedAlongNormal =
                    Dot(contact.normal,
                        contact.speed -
                                Vector::Of(0.0f, verticalSpeed, 0.0f));
            if (!(speedAlongNormal < 0.0f)) {
                return;
            }
            const GmVec3 &rest = shape_.rest[index].translation;
            point = Vector::Of(rest.x, wheelY_.each[index], rest.z);
        }
    }
    ApplyImpulse(-strength, speedAlongNormal, contact.normal, point);
}

FV_E019_NOINLINE void OptimizedCpuFlatCar::AbsorbWithBody(
        const Contact &contact, Vector &replacement) {
    if (contact.normal.Y() < -0.75f) {
        replacement = contact.normal * Dot(contact.normal, replacement);
    }
    CSceneVehicleCar::SContacts &contacts = car_->contacts;
    (Vector::Of(contacts.bodyContactPointSum) + contact.point)
            .Store(contacts.bodyContactPointSum);
    (Vector::Of(contacts.bodyContactNormalSum) + contact.normal)
            .Store(contacts.bodyContactNormalSum);
    contacts.bodyContactCount++;
    contacts.bodyContactPresent = true;
    contacts.lastBodyContactMaterial = contact.material;

    // AbsorbBodyContactWithImpulse.
    if (!(contact.speedAlongNormal < 0.0f)) {
        return;
    }
    const CSceneVehicleCarTuningContactResponse &response =
            tuning_->contactResponse;
    const bool metal = contact.material == EPlugSurfaceMaterialId_Metal;
    const float restitution = -(metal ? response.bodyContactImpulseMetal
                                      : response.bodyContactImpulseOther);
    const float tangentLimit = metal ? response.bodyContactTangentLimitMetal
                                     : response.bodyContactTangentLimitOther;
    const Vector speed = contact.sideA
            ? transposed_.Transform(
                      (Vector::Zero() - contact.worldSpeed).Negated())
            : contact.speed;
    const Vector normalSpeed = contact.normal * contact.speedAlongNormal;
    Vector tangentSpeed = speed - normalSpeed;
    const float normalLength = VehicleSqrt(Dot(normalSpeed, normalSpeed));
    const float tangentLength = VehicleSqrt(Dot(tangentSpeed, tangentSpeed));
    const float tangentMaximum = normalLength * tangentLimit;
    if (tangentLength > tangentMaximum) {
        tangentSpeed = tangentSpeed * (tangentMaximum / tangentLength);
    }
    const Vector against = (tangentSpeed + normalSpeed).Negated();
    const float againstLength = VehicleSqrt(Dot(against, against));
    if (ScalarEpsilon < againstLength) {
        const Vector direction = against * (1.0f / againstLength);
        ApplyImpulse(restitution, Dot(speed, direction), direction,
                     contact.point);
    }
}

// CSceneVehicleCar::ComputeAndApplyContactImpulse.
GM_INLINE void OptimizedCpuFlatCar::ApplyImpulse(float restitution,
                                                 float speedAlongNormal,
                                                 Vector normal,
                                                 Vector point) {
    const Vector lever = point - center_;
    const Vector angularUnit = bodyInertia_.Transform(Cross(lever, normal));
    const float effectiveInverseMass =
            inverseMass_ + Dot(normal, Cross(angularUnit, lever));
    const Vector impulse = normal * ((restitution - 1.0f) * speedAlongNormal /
                                     effectiveInverseMass);
    const CSceneVehicleCarTuningContactResponse &response =
            tuning_->contactResponse;
    const Vector worldImpulse = rotation_.Transform(impulse);
    const Vector worldLever =
            (rotation_.Transform(point) + position_) - worldCenter_;

    const Vector before = linear_;
    const Vector after = before + worldImpulse * inverseMass_;
    const float squareBefore = Dot(before, before);
    const float squareAfter = Dot(after, after);
    linear_ = after;
    if (FV_UNLIKELY(squareBefore < squareAfter &&
                    response.pointImpulseLinearSpeedGrowthLimitSq <
                            squareAfter - squareBefore)) {
        linear_ = Vector::Zero();
    }

    Vector angularDelta =
            inverseInertia_.Transform(Cross(worldLever, worldImpulse));
    if (!plainAngularScales_) {
        angularDelta = angularDelta * response.pointImpulseAngularScale *
                       Vector::Of(1.0f, response.pointImpulseAngularYScale,
                                  1.0f);
    }
    angular_ = angular_ + angularDelta;
    const float angularSquare = Dot(angular_, angular_);
    const float maximum = response.pointImpulseAngularSpeedMax;
    if (FV_UNLIKELY(angularSquare > maximum * maximum)) {
        angular_ = angular_ *
                   Binary32::FromDouble(
                           static_cast<double>(maximum) /
                           static_cast<double>(VehicleSqrt(angularSquare)));
    }
    feedbackImpulse_ = impulse + feedbackImpulse_;
}

void OptimizedCpuFlatCar::WritePending(void) {
    dyna_->ClearCollisionReplacements();
    const std::uint32_t count = replacementCount_ < MaximumPending
            ? replacementCount_
            : MaximumPending;
    for (std::uint32_t index = 0u; index < count; ++index) {
        GmVec3 pending;
        pending_[index].Store(pending);
        dyna_->AddReplacement(pending);
    }
}

// ComputeSynthetizedReplacement's sum, one replacement further. Before the
// first it is minus zero, which nothing is changed by.
GM_INLINE OptimizedCpuVector3 OptimizedCpuFlatCar::SumWith(Vector replacement,
                                                           Vector sum) {
    const float projection = Dot(replacement, sum);
    if (projection > 0.0f) {
        const float square = Dot(sum, sum);
        if (VectorEpsilonSquared < square) {
            const float clamped = square < projection ? square : projection;
            sum = sum - sum * (clamped / square);
        }
    }
    return sum + replacement;
}

GM_INLINE void OptimizedCpuFlatCar::AddReplacement(Vector replacement) {
    if (FV_UNLIKELY(replacementCount_ >= MaximumPending ||
                    !replacementsSummed_)) {
        if (replacementsSummed_ && replacementCount_ == MaximumPending) {
            WritePending();
        }
        GmVec3 pending;
        replacement.Store(pending);
        dyna_->AddReplacement(pending);
    } else {
        pending_[replacementCount_] = replacement;
    }
    ++replacementCount_;
    replacementSum_ = SumWith(replacement, replacementSum_);
}

// A handler may do anything and sees the objects. What is only looked at stays
// noted: no handler asks for it, and none gives the car another state while the
// block is in use.
FV_E019_NOINLINE void OptimizedCpuFlatCar::RespondToOther(
        const SHmsPhysicalCollision &collision) {
    metOther_ = true;
    Store();
    CHmsDyna::CHmsStateDyna &start = dyna_->WriteState();
    const Columns startRotation = startTransposed_.Transposed();
    startRotation.x.Store(start.rotation.basisX);
    startRotation.y.Store(start.rotation.basisY);
    startRotation.z.Store(start.rotation.basisZ);
    startPosition_.Store(start.position);
    if (replacementsSummed_ && replacementCount_ <= MaximumPending) {
        WritePending();
    }
    replacementsSummed_ = false;
    OptimizedCpuRespondToCollision(collision);
    Load();
    ForgetGuesses();
}

void OptimizedCpuFlatCar::ForgetGuesses(void) {
    knownPeer_ = nullptr;
    peerCount_ = 0u;
    for (Guess &guess : guesses_) {
        guess.tree = this;
    }
}

// Whether the car may meet the other body in RespondToWheel.
GM_INLINE bool OptimizedCpuFlatCar::IsPlainPeer(
        const SHmsPhysicalCollision &collision) {
    const CHmsCorpus *const other = collision.CorpusB();
    const CHmsItem::SHmsCollisionGroupPair &pair =
            collision.CollisionGroupPair();
    if (collision.CorpusA() != corpus_) {
        return false;
    }
    for (std::uint32_t index = 0u; index < peerCount_; ++index) {
        if (peers_[index].corpus == other && peers_[index].pair == &pair) {
            return true;
        }
    }
    if (!pair.solveImpulse || other->Dynamics() != nullptr ||
        other->WantsAbsorbContactForCollisionResponse() != 0 ||
        other->Item()->DynamicTypeForSolveImpulse() >= dynamicType_ ||
        !pair.ContactHandlerEnabledForResponse(
                pair.ContactSideForCollisionResponse(
                        corpus_->Item()
                                ->CollisionGroupForCollisionResponse()))) {
        return false;
    }
    if (peerCount_ == peers_.size()) {
        peerCount_ = 0u;
    }
    peers_[peerCount_++] = {other, &pair};
    return true;
}

// False when the contact is not one of a wheel with a usual material.
FV_E019_NOINLINE bool OptimizedCpuFlatCar::GuessAgain(
        u32 place, const SHmsPhysicalCollision &collision) {
    Guess &guess = guesses_[place];
    guess.tree = this;
    if (collision.materialB == EPlugSurfaceMaterialId_Water ||
        collision.materialB == EPlugSurfaceMaterialId_GolfBall ||
        !IsPlainPeer(collision)) {
        return false;
    }
    for (std::size_t index = 0u; index < WheelCount; ++index) {
        if (shape_.tree[index] == collision.TreeA()) {
            guess.tree = shape_.tree[index];
            guess.peer = {collision.CorpusB(), &collision.CollisionGroupPair()};
            guess.impact = shape_.isFront[index]
                    ? &car_->contacts.frontWheelImpactBucket
                    : &car_->contacts.rearWheelImpactBucket;
            guess.wheel = static_cast<std::uint32_t>(index);
            guess.material = collision.materialB;
            const CSceneVehicleCarTuningContactResponse &response =
                    tuning_->contactResponse;
            guess.restitution =
                    -(guess.material == EPlugSurfaceMaterialId_Metal
                              ? response.wheelContactImpulseMetal
                              : response.wheelContactImpulseOther) -
                    1.0f;
            return true;
        }
    }
    return false;
}

GM_INLINE OptimizedCpuFlatCar::Moving OptimizedCpuFlatCar::LoadMoving(
        void) const {
    return {linear_.ZXY(),
            angular_,
            replacementSum_,
            feedbackImpulse_,
            {rotation_.x.ZXY(), rotation_.y.ZXY(), rotation_.z.ZXY()},
            Vector::Repeat(inverseMass_),
            nullptr,
            replacementCount_,
            0u};
}

GM_INLINE void OptimizedCpuFlatCar::StoreMoving(const Moving &moving) {
    linear_ = moving.linear.YZX();
    angular_ = moving.angular;
    replacementSum_ = moving.replacementSum;
    feedbackImpulse_ = moving.impulses;
    replacementCount_ = moving.replacementCount;
    if (moving.wheelContacts != 0u) {
        CSceneVehicleCar::SContacts &contacts = car_->contacts;
        contacts.lastWheelContactMaterial = moving.lastWheel->material;
        contacts.wheelContactCount += moving.wheelContacts;
        refreshMemory_ = true;
    }
}

// The limits of an impulse, where the rough bounds do not exclude them.
FV_E019_NOINLINE void OptimizedCpuFlatCar::LimitSpeeds(
        Moving &moving, Vector linear, Vector angular) const {
    const CSceneVehicleCarTuningContactResponse &response =
            tuning_->contactResponse;
    const auto square = [](Vector turned) {
        const Vector products = turned * turned;
        return (products.Y() + products.Z()) + products.X();
    };
    const float squareBefore = square(moving.linear);
    const float squareAfter = square(linear);
    moving.linear = squareBefore < squareAfter &&
                    response.pointImpulseLinearSpeedGrowthLimitSq <
                            squareAfter - squareBefore
            ? Vector::Zero()
            : linear;
    const float angularSquare = Dot(angular, angular);
    const float maximum = response.pointImpulseAngularSpeedMax;
    moving.angular = angularSquare > maximum * maximum
            ? angular * Binary32::FromDouble(
                                static_cast<double>(maximum) /
                                static_cast<double>(VehicleSqrt(angularSquare)))
            : angular;
}

// RespondToStatic for nearly all contacts there are, as
// OptimizedCpuCarStep::RespondToWheel: a wheel that stands on a body. The chain
// from a speed over an impulse to the next speed is what the time goes to. All
// else has to be little and to stand where the chain's waiting hides it. False
// when the contact is another one and nothing happened.
GM_INLINE bool OptimizedCpuFlatCar::RespondToWheel(
        const SHmsPhysicalCollision &collision, u32 place, Moving &moving) {
    constexpr float SineOfQuarterPi = 0.70710677f;
    const Vector normal =
            transposed_.Transform(Vector::Of(collision.impulseNormal));
    Vector replacement =
            transposed_.Transform(Vector::Of(collision.separation).Negated());
    const float replacementY = replacement.Y();
    if (!(std::fabs(normal.X()) < SineOfQuarterPi) || !(replacementY > 0.0f)) {
        return false;
    }
    const Guess &guess = guesses_[place];
    if (FV_UNLIKELY(collision.TreeA() != guess.tree ||
                    collision.CorpusB() != guess.peer.corpus ||
                    &collision.CollisionGroupPair() != guess.peer.pair ||
                    collision.materialB != guess.material) &&
        !GuessAgain(place, collision)) {
        return false;
    }

    const Vector worldPoint = Vector::Of(collision.contactPoint);
    Vector point = transposed_.Transform(worldPoint - position_);

    // The first cross product without its last turn: the lanes are z, x and y.
    const Vector arm = worldPoint - worldCenter_;
    const Vector worldSpeed =
            moving.linear + (moving.angular * arm.YZX() -
                             moving.angular.YZX() * arm);
    Vector speed = (transposed_.x * worldSpeed.RepeatY() +
                    transposed_.y * worldSpeed.RepeatZ()) +
                   transposed_.z * worldSpeed.RepeatX();
    float speedAlongNormal = Dot(normal, speed);

    float &impact = normal.Y() > 0.2f ? *guess.impact
                                      : car_->contacts.bodyImpactBucket;
    impact = impact + std::fabs(speedAlongNormal);
    moving.lastWheel = &guess;
    moving.wheelContacts++;

    const std::size_t index = guess.wheel;
    touching_ |= 1u << index;
    sampleCount_[index]++;
    material_[index] = static_cast<std::uint8_t>(guess.material);
    peer_[index] = guess.peer.corpus;
    peerTransposed_[index] = startTransposed_;
    point_[index] = point.lanes;

    // ApplyFollowAbsorbReplacement.
    const float room = absorb_.each[index] - absorbMaximum_;
    const bool springs = !(room <= replacementY);
    const float absorbed = room < replacementY ? room : replacementY;
    const __m128 sum = Add(normal_[index], WithoutLast(normal.lanes).lanes);
    const __m128 last = _mm_castsi128_ps(_mm_setr_epi32(0, 0, 0, -1));
    const __m128 larger = _mm_cmplt_ps(sum, All(absorbed));
    normal_[index] = Pick(_mm_and_ps(last, larger), All(absorbed), sum);
    replacement = replacement - Vector::Of(0.0f, absorbed, 0.0f);
    replacement = rotation_.Transform(replacement);
    moving.replacementSum = SumWith(replacement, moving.replacementSum);
    pending_[moving.replacementCount++] = replacement;

    if (!(speedAlongNormal < 0.0f)) {
        return true;
    }
    if (springs) {
        // ApplyFollowAbsorbImpulse: the suspension takes the vertical part.
        const float verticalSpeed = normal.Y() * speedAlongNormal;
        if (verticalSpeed < 0.0f) {
            speed = speed - Vector::Of(0.0f, verticalSpeed, 0.0f);
            speedAlongNormal = Dot(normal, speed);
            if (!(speedAlongNormal < 0.0f)) {
                return true;
            }
            const GmVec3 &rest = shape_.rest[index].translation;
            point = Vector::Of(rest.x, wheelY_.each[index], rest.z);
        }
    }

    // ComputeAndApplyContactImpulse.
    const Vector lever = point - center_;
    const Vector angularUnit = Cross(lever, normal) * plainInertia_;
    const float effectiveInverseMass =
            inverseMass_ + Dot(normal, Cross(angularUnit, lever));
    const Vector impulse = normal * (guess.restitution * speedAlongNormal /
                                     effectiveInverseMass);
    moving.impulses = impulse + moving.impulses;
    // The lanes are z, x and y again.
    const Vector worldImpulse =
            (moving.rotationZxy.x * impulse.RepeatX() +
             moving.rotationZxy.y * impulse.RepeatY()) +
            moving.rotationZxy.z * impulse.RepeatZ();
    const Vector worldLever =
            (rotation_.Transform(point) + position_) - worldCenter_;

    const Vector change = worldImpulse * moving.inverseMasses;
    const Vector linear = moving.linear + change;
    const Vector torque = worldLever.YZX() * worldImpulse -
                          worldLever.ZXY() * worldImpulse.ZXY();
    const Vector angular = moving.angular +
                           inverseInertia_.Transform(torque) * angularScales_;
    if (FV_UNLIKELY(!Vector::AreWithin(change, changeMost_, linear, linearMost_,
                                       angular, angularMost_))) {
        LimitSpeeds(moving, linear, angular);
        return true;
    }
    moving.linear = linear;
    moving.angular = angular;
    return true;
}

// The contacts from one on without what RespondToWheel asks for, one by one.
// Null places are the buffer's own order.
FV_E019_NOINLINE void OptimizedCpuFlatCar::RespondToRest(
        CHmsCollisionBuffer &collisions, const unsigned char *places, u32 from,
        u32 count) {
    for (u32 index = from; index < count; index++) {
        const SHmsPhysicalCollision &collision =
                *collisions.PhysicalCollisionAtOrNull(
                        places == nullptr ? index : places[index]);
        if (!RespondToStatic(collision)) {
            RespondToOther(collision);
        }
    }
}

FV_E019_HOT_NOINLINE void OptimizedCpuFlatCar::Respond(
        CHmsCollisionBuffer &collisions, bool stepsFollow) {
    replacementCount_ = 0u;
    replacementSum_ = Vector::Zero().Negated();
    replacementsSummed_ = true;
    const u32 count = collisions.PhysicalCollisionCount();
    if (FV_UNLIKELY(count > MaximumShortSort)) {
        collisions.SortForCollisionResponse();
        RespondToRest(collisions, nullptr, 0u, count);
    } else if (count != 0u) {
        static_assert(MaximumShortSort <=
                      std::tuple_size_v<decltype(guesses_)>);
        const SHmsPhysicalCollision *const first =
                collisions.PhysicalCollisionAtOrNull(0u);
        ShortOrder order;
        const unsigned char *const places =
                ShortSortOrder(first, count, order);
        u32 answered = 0u;
        if (FV_LIKELY(plainWheels_)) {
            Moving moving = LoadMoving();
            while (answered < count &&
                   FV_LIKELY(RespondToWheel(first[places[answered]],
                                            places[answered], moving))) {
                ++answered;
            }
            StoreMoving(moving);
        }
        // Where one contact is another one, most of the step's are.
        if (FV_UNLIKELY(answered != count)) {
            RespondToRest(collisions, places, answered, count);
        }
    }

    // DoPostCollisionDynamic.
    if (FV_UNLIKELY(!replacementsSummed_)) {
        StoreBody();
        dyna_->DoPostCollisionDynamic();
        position_ = Vector::Of(dyna_->CurrentState().position);
        worldCenter_ = rotation_.Transform(center_) + position_;
        return;
    }
    if (!stepsFollow && replacementCount_ <= MaximumPending) {
        WritePending();
    }
    Vector replacement = Vector::Zero();
    if (replacementCount_ != 0u) {
        constexpr float Remaining = 0.01f;
        const float square = Dot(replacementSum_, replacementSum_);
        if (Remaining * Remaining < square) {
            const float inverseLength = 1.0f / VehicleSqrt(square);
            replacement = replacementSum_ -
                          (replacementSum_ * inverseLength) * Remaining;
        }
    }
    position_ = position_ + replacement;
    worldCenter_ = rotation_.Transform(center_) + position_;
}

}  // namespace forevervalidator::simulation

#endif
