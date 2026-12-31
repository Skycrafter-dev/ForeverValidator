#include "simulation/backends/optimized_cpu/optimized_cpu_float_rules.h"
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
#include "simulation/backends/optimized_cpu/optimized_cpu_pass_contacts.h"
#include "simulation/backends/optimized_cpu/optimized_cpu_native_binary32_collision.h"
#include "simulation/backends/optimized_cpu/optimized_cpu_vehicle_force_types.h"
#include "simulation/backends/optimized_cpu/optimized_cpu_vehicle_forces.h"
#include "simulation/backends/optimized_cpu/optimized_cpu_vehicle_math.h"

// AVX-512 comes with FMA, but nothing here may be fused. The build sees to that
// with -ffp-contract=off; this only covers a call without it, not one with
// -ffp-contract=fast.
#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#endif

namespace forevervalidator::simulation {

using namespace SceneVehicleCarDynamics;

namespace {

using Vector = OptimizedCpuVector3;

#if defined(__GNUC__) || defined(__clang__)
#define FV_FLAT_HAS_TARGETS 1
#else
#define FV_FLAT_HAS_TARGETS 0
#endif

// Whether the compiler turns plain arithmetic on 64 bytes into the instructions
// that the function has into which it is inlined. GCC does so too early.
#if FV_FLAT_HAS_TARGETS && defined(__clang__)
#define FV_FLAT_HAS_WIDE 1
#else
#define FV_FLAT_HAS_WIDE 0
#endif
// Whether the answer tells the processor's branch predictor beforehand which
// contacts push.
#if defined(__GNUC__) || defined(__clang__)
#define FV_FLAT_FORETELLS 1
#else
#define FV_FLAT_FORETELLS 0
#endif

GM_INLINE std::uint32_t Encoding(float value) noexcept {
    std::uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    return bits;
}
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

// Four vectors turned at once.
GM_INLINE Wheels3 TurnedBy(const OptimizedCpuColumns3 &turn,
                           const Wheels3 &vectors) noexcept {
    const auto along = [&vectors](Vector x, Vector y, Vector z) noexcept {
        return Add(Add(Mul(x.lanes, vectors.x), Mul(y.lanes, vectors.y)),
                   Mul(z.lanes, vectors.z));
    };
    return {along(turn.x.RepeatX(), turn.y.RepeatX(), turn.z.RepeatX()),
            along(turn.x.RepeatY(), turn.y.RepeatY(), turn.z.RepeatY()),
            along(turn.x.RepeatZ(), turn.y.RepeatZ(), turn.z.RepeatZ())};
}

// Where on a picture that repeats itself two places are, as parts of its size:
// what fmod leaves of them, divided by the period, as indexOf in HitBumps. Close
// are those that the conversion to whole numbers can take.
//
// perPeriods is 1 / period * (1 + 2^-50), and a product with it stands for a
// division twice. Its error is below 1.4 * 2^-50 of the quotient, upwards.
// - The whole part. Place and period have 24 bits and the quotient is below 2^20,
//   so one that is not whole is at least 2^-44 of itself below the next whole
//   number, and one that is whole does not fall below itself. What is left then
//   is exact, and a float.
// - The quotient as a float. The middle between two floats has 25 bits. Times the
//   period it has up to 49 and is never a float, so the quotient is more than
//   2^-49 of itself away from any middle: it is rounded as a division rounds. (Of
//   one that is no normal number only counts that it is on pixel 0.)
GM_INLINE __m128 QuotientsWithin(__m128 two, __m128d periods, __m128d perPeriods,
                                 int &areClose) noexcept {
    const __m128d signs = _mm_set1_pd(-0.0);
    const __m128d values = _mm_cvtps_pd(two);
    const __m128d quotients = _mm_mul_pd(values, perPeriods);
    areClose = _mm_movemask_pd(_mm_cmplt_pd(_mm_andnot_pd(signs, quotients),
                                            _mm_set1_pd(1048576.0)));
    const __m128d wholes = _mm_cvtepi32_pd(_mm_cvttpd_epi32(quotients));
    const __m128d within =
            _mm_andnot_pd(signs, _mm_sub_pd(values, _mm_mul_pd(wholes, periods)));
    return _mm_cvtpd_ps(_mm_mul_pd(within, perPeriods));
}

// Which of count pixels each of four places is on.
GM_INLINE __m128i PixelsAt(__m128 places, float period, double perPeriod,
                           std::uint32_t count, int &isClose) noexcept {
    const __m128d periods = _mm_set1_pd(static_cast<double>(period));
    const __m128d perPeriods = _mm_set1_pd(perPeriod);
    int lowClose = 0;
    int highClose = 0;
    const __m128 low = QuotientsWithin(places, periods, perPeriods, lowClose);
    const __m128 high = QuotientsWithin(_mm_movehl_ps(places, places), periods,
                                        perPeriods, highClose);
    isClose &= lowClose | highClose << 2;
    return _mm_cvttps_epi32(Mul(_mm_movelh_ps(low, high),
                                All(static_cast<float>(count))));
}

// What a pixel is of the brightest.
struct PixelShares {
    float of[256];
    constexpr PixelShares() noexcept : of{} {
        for (int pixel = 0; pixel < 256; ++pixel) {
            of[pixel] = static_cast<float>(pixel) / 255.0f;
        }
    }
};
constexpr PixelShares SharesOfPixels;

// The lowest bit set, the last one if none is.
GM_INLINE std::size_t FirstOf(std::uint32_t bits) noexcept {
    constexpr std::uint64_t Firsts = 0x0102010301020103ull;
    return static_cast<std::size_t>(Firsts >> (4u * bits)) & 3u;
}

// The other way round.
GM_INLINE Wheels3 Across(const Vector (&each)[4]) noexcept {
    __m128 x = each[0].lanes;
    __m128 y = each[1].lanes;
    __m128 z = each[2].lanes;
    __m128 rest = each[3].lanes;
    _MM_TRANSPOSE4_PS(x, y, z, rest);
    return {x, y, z};
}

#if FV_FLAT_FORETELLS
// A number for each pair of a packet, or for half of them.
struct Pairs {
    static constexpr std::size_t Count = FV_FLAT_HAS_WIDE != 0 ? 8u : 4u;
    using Lanes = float __attribute__((vector_size(Count * sizeof(float))));
    Lanes lanes;

    static GM_INLINE Pairs Load(const float *numbers) noexcept {
        Pairs pairs;
        std::memcpy(&pairs.lanes, numbers, sizeof(pairs.lanes));
        return pairs;
    }
    static GM_INLINE Pairs Repeat(float number) noexcept {
        return {number - Lanes{}};
    }
    // The signs as bits, the first pair's in the lowest.
    GM_INLINE std::uint32_t Signs(void) const noexcept {
        __m128 fours[Count / 4u];
        std::memcpy(fours, &lanes, sizeof(fours));
        std::uint32_t signs = 0u;
        for (std::size_t four = 0u; four < Count / 4u; ++four) {
            signs |= static_cast<std::uint32_t>(_mm_movemask_ps(fours[four]))
                    << (4u * four);
        }
        return signs;
    }
    friend GM_INLINE Pairs operator+(Pairs a, Pairs b) noexcept {
        return {a.lanes + b.lanes};
    }
    friend GM_INLINE Pairs operator-(Pairs a, Pairs b) noexcept {
        return {a.lanes - b.lanes};
    }
    friend GM_INLINE Pairs operator*(Pairs a, Pairs b) noexcept {
        return {a.lanes * b.lanes};
    }
};
#endif

#if FV_FLAT_HAS_WIDE
// A vector for each of the four wheels, one after the other.
struct Wide {
    using Lanes = float __attribute__((vector_size(64)));
    Lanes lanes;

    static GM_INLINE Wide Of(const float (&values)[16]) noexcept {
        Wide wide;
        std::memcpy(&wide.lanes, values, sizeof(wide.lanes));
        return wide;
    }
    static GM_INLINE Wide Of(const __m128 (&each)[4]) noexcept {
        Wide wide;
        std::memcpy(&wide.lanes, each, sizeof(wide.lanes));
        return wide;
    }
    // The same vector for each wheel.
    static GM_INLINE Wide InEach(Vector vector) noexcept {
        return {__builtin_shufflevector(vector.lanes, vector.lanes, 0, 1, 2, 3,
                                        0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3)};
    }
    // Each wheel's number, four times.
    static GM_INLINE Wide ByWheel(__m128 numbers) noexcept {
        return {__builtin_shufflevector(numbers, numbers, 0, 0, 0, 0, 1, 1, 1,
                                        1, 2, 2, 2, 2, 3, 3, 3, 3)};
    }
    GM_INLINE Wide Yzx(void) const noexcept {
        return {__builtin_shufflevector(lanes, lanes, 1, 2, 0, 3, 5, 6, 4, 7, 9,
                                        10, 8, 11, 13, 14, 12, 15)};
    }
    GM_INLINE Wide RepeatX(void) const noexcept {
        return {__builtin_shufflevector(lanes, lanes, 0, 0, 0, 0, 4, 4, 4, 4, 8,
                                        8, 8, 8, 12, 12, 12, 12)};
    }
    GM_INLINE Wide RepeatY(void) const noexcept {
        return {__builtin_shufflevector(lanes, lanes, 1, 1, 1, 1, 5, 5, 5, 5, 9,
                                        9, 9, 9, 13, 13, 13, 13)};
    }
    GM_INLINE void Split(Vector (&each)[4]) const noexcept {
        each[0].lanes = __builtin_shufflevector(lanes, lanes, 0, 1, 2, 3);
        each[1].lanes = __builtin_shufflevector(lanes, lanes, 4, 5, 6, 7);
        each[2].lanes = __builtin_shufflevector(lanes, lanes, 8, 9, 10, 11);
        each[3].lanes = __builtin_shufflevector(lanes, lanes, 12, 13, 14, 15);
    }
    GM_INLINE Wide WithBits(__m128 each, bool flip) const noexcept {
        using Bits = std::int32_t __attribute__((vector_size(64)));
        const Bits own = reinterpret_cast<Bits>(lanes);
        const Bits others = reinterpret_cast<Bits>(ByWheel(each).lanes);
        return {reinterpret_cast<Lanes>(flip ? own ^ others : own & others)};
    }
    friend GM_INLINE Wide operator+(const Wide &a, const Wide &b) noexcept {
        return {a.lanes + b.lanes};
    }
    friend GM_INLINE Wide operator-(const Wide &a, const Wide &b) noexcept {
        return {a.lanes - b.lanes};
    }
    friend GM_INLINE Wide operator*(const Wide &a, const Wide &b) noexcept {
        return {a.lanes * b.lanes};
    }
};
#endif

GM_INLINE std::uint32_t CountOf(std::uint32_t bits) noexcept {
    constexpr std::uint64_t Counts = 0x4332322132212110ull;
    return static_cast<std::uint32_t>(Counts >> (4u * bits)) & 7u;
}

GM_INLINE Vector WithoutLast(__m128 lanes) noexcept {
    return {_mm_and_ps(lanes, _mm_castsi128_ps(_mm_setr_epi32(-1, -1, -1, 0)))};
}

// Above this a speed and its product are no subnormal numbers.
constexpr float LeastPlainSpeed = 1.0e-30f;
constexpr float KmhOfSpeed = 3.6f;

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

GM_INLINE void OptimizedCpuFlatCar::ReadWheelSize(std::size_t index) {
    Shape &shape = shape_;
    const CSceneVehicleCar::SSimulationWheel &wheel = car_->wheels[index];
    const GmIso4 &rest = wheel.surfaceHandler.RestPose();
    shape.rest[index] = rest;
    shape.restLast[index] = _mm_setr_ps(rest.rotation.basisZ.z,
                                        rest.translation.x, 0.0f,
                                        rest.translation.z);
    shape.restX.each[index] = rest.translation.x;
    shape.restY.each[index] = rest.translation.y;
    shape.restZ.each[index] = rest.translation.z;
    shape.rollingRadius.each[index] = wheel.rollingRadius;
}

bool OptimizedCpuFlatCar::BuildShape(void) {
    CSceneVehicleCar &car = *car_;
    const CSceneVehicleCarTuning &tuning = *tuning_;
    const OptimizedCpuCompiledVehicleTuning &compiled =
            *context_->compiledTuning_;
    const CSceneVehicleCarGearedDriveTuning &drive = tuning.gearedDrive;
    const bool isLateral =
            tuning.handlingModel == CSceneVehicleCarHandlingModel_Lateral;
    if ((!isLateral &&
         tuning.handlingModel != CSceneVehicleCarHandlingModel_GearedDrive) ||
        tuning.wheelForceMode !=
                CSceneVehicleCarWheelForceMode_FollowAbsorbWithImpulse ||
        car.wheels.size() != WheelCount ||
        !(drive.lateralForceScale >= 0.0f) ||
        !(tuning.steering.assistFullSpeed <=
          std::numeric_limits<float>::max()) ||
        !context_->collisionBoundsPlan_.IsFor(context_->collisionTree_) ||
        car.MaterialContainer() == nullptr ||
        compiled.airControlZScale.IsEmpty()) {
        return false;
    }
    // The lateral model makes constant steps of two curves when it first reads
    // them. After that the curves are compiled again and the shape is new.
    const auto isStepped = [](const OptimizedCpuCompiledTuningCurve &curve,
                              const CSceneVehicleTuningCurve &source) {
        return source.IsBound() &&
               source.Value().Interpolation() == CFuncKeysReal::Constant &&
               curve.IsFor(source.Value());
    };
    if (isLateral &&
        (!(drive.lateralForceScale > 0.0f) ||
         compiled.maxSideFriction.IsEmpty() ||
         compiled.rolloverLateral.IsEmpty() ||
         compiled.rolloverLateralCoef.IsEmpty() ||
         compiled.steerDriveTorque.IsEmpty() ||
         !isStepped(compiled.acceleration,
                    tuning.slipResponse.accelFromSpeedCurve) ||
         !isStepped(compiled.steerSlowdown,
                    tuning.steering.slowDownFromSpeedCurve))) {
        return false;
    }

    Shape &shape = shape_;
    hasAvx512_ = OptimizedCpuPacketIsaInUse() == OptimizedCpuPacketIsa::Avx512;
    hasAvx2_ = hasAvx512_ ||
            OptimizedCpuPacketIsaInUse() == OptimizedCpuPacketIsa::Avx2;
    const bool hasAvx512 =
            FV_FLAT_HAS_WIDE != 0 &&
            OptimizedCpuPacketIsaInUse() == OptimizedCpuPacketIsa::Avx512;
    stepForm_ = isLateral
            ? (hasAvx512  ? StepForm::LateralAvx512
               : hasAvx2_ ? StepForm::LateralAvx2
                          : StepForm::LateralSse2)
            : hasAvx512 ? StepForm::GearedAvx512
            : hasAvx2_  ? StepForm::GearedAvx2
                        : StepForm::GearedSse2;
    shape.restartsAirControl = 0u;
    for (std::size_t index = 0u; index < WheelCount; ++index) {
        const CSceneVehicleCar::SSimulationWheel &wheel = car.wheels[index];
        CPlugTree *const tree = wheel.surfaceHandler.Tree();
        if (tree == nullptr || !tree->HasLocalTransform()) {
            return false;
        }
        shape.restartsAirControl |=
                wheel.killsLateralSpeedOnContact ? 1u << index : 0u;
        ReadWheelSize(index);
        shape.tree[index] = tree;
        shape.isFront[index] = IsFrontVehicleWheel(wheel.axle);
        shape.pointX.each[index] = wheel.forceApplicationPoint.x;
        shape.pointY.each[index] = wheel.forceApplicationPoint.y;
        shape.pointZ.each[index] = wheel.forceApplicationPoint.z;
        for (std::size_t lane = 0u; lane < 4u; ++lane) {
            shape.wideX[4u * index + lane] = wheel.forceApplicationPoint.x;
            shape.wideY[4u * index + lane] = wheel.forceApplicationPoint.y;
            shape.wideZ[4u * index + lane] = wheel.forceApplicationPoint.z;
        }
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
    speedRange_ = {1.0f, 0.0f};
    rollover_ = {isLateral ? &compiled.rolloverLateral
                           : &compiled.rolloverLateralFromSpeedRatio,
                 {1.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f}};
    shape.leastPush = LeastSquare(drive.currentForceTorqueMin);
    shape.inverseForceDivisor = 1.0f / tuning.feedback.forceDivisor;
    // A speed without assistance comes first where both would hold.
    shape.assistLeastSquare = LeastSquare(0.7f);
    shape.assistFullSquare = std::fmax(
            shape.assistLeastSquare,
            LeastSquare(std::nextafter(
                    tuning.steering.assistFullSpeed,
                    std::numeric_limits<float>::infinity())));
    {
        const CSceneVehicleCarTuningBodyAirResponse &limits =
                tuning.bodyAirResponse;
        const float maximum =
                limits.slopeAdherence1Max > limits.slopeAdherence2Max
                ? limits.slopeAdherence1Max
                : limits.slopeAdherence2Max;
        shape.slopeSquare = maximum < 2.0f &&
                        limits.slopeAdherence1Min <= maximum &&
                        limits.slopeAdherence2Min <= maximum
                ? maximum * maximum + 1.0e-12f
                : std::numeric_limits<float>::infinity();
    }
    empty(damperCurves_);
    speedCurves_.source[0] = &compiled.maxSideFriction;
    speedCurves_.source[1] = &compiled.steerDriveTorque;
    speedCurves_.source[2] = &compiled.steerSlowdown;
    speedCurves_.source[3] = &compiled.acceleration;
    for (std::size_t index = 0u; index < WheelCount; ++index) {
        damperCurves_.source[index] = isLateral
                ? &compiled.rolloverLateralCoef
                : &compiled.damperModulation[index];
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
                const auto perPeriod = [](float period) noexcept {
                    return 1.0 / static_cast<double>(period) *
                           (1.0 + 0x1p-50);
                };
                bumps.perPeriodX = perPeriod(bumps.periodX);
                bumps.perPeriodZ = perPeriod(bumps.periodZ);
                const auto isSmall = [](std::ptrdiff_t next) noexcept {
                    return next >= -32768 && next <= 32767;
                };
                bumps.areSmall = bumps.periodX < 1.0e30f &&
                                 bumps.periodZ < 1.0e30f &&
                                 bumps.width <= 32767u &&
                                 bumps.height <= 32767u &&
                                 isSmall(bumps.toNextX) && isSmall(bumps.toNextY);
                if (bumps.areSmall) {
                    bumps.steps = static_cast<std::int32_t>(
                            bumps.toNextY * 65536 + (bumps.toNextX & 0xffff));
                }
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
    const bool mayBePlain = AlwaysPlain();
    materialKind_.fill(MaterialKind_Unusual | MaterialKind_NotPlain);
    materialGrip_.fill(0.0f);
    for (std::size_t id = 0u; id < MaximumMaterials; ++id) {
        const Material &material = materials_[id];
        Lanes ground;
        ground.all = material.shared[WheelCount];
        const bool isPlain =
                mayBePlain && material.bumps.pixels == nullptr &&
                (material.kind & ~MaterialKind_NotRamp) ==
                        MaterialKind_NotDirt &&
                ground.each[0] >= 0.0f && ground.each[0] <= 1.0e6f &&
                ground.each[1] >= 0.0f && ground.each[1] <= 1.0e6f &&
                ground.each[2] >= 0.0f && ground.each[2] <= 1.0e6f;
        materialKind_[id] = static_cast<std::uint8_t>(
                material.kind |
                (isPlain ? 0u : std::uint32_t{MaterialKind_NotPlain}));
        materialGrip_[id] = materials_[id].grip;
    }
    return true;
}

// A clip can give the car another size between two ticks. That moves the places
// where its wheels rest and may change their radius, nothing else of the shape.
// What the steps left with the old size is worked out before.
FV_E019_NOINLINE void OptimizedCpuFlatCar::ReadWheelSizes(void) {
    Shape &shape = shape_;
    for (std::size_t index = 0u; index < WheelCount; ++index) {
        const CSceneVehicleCar::SSimulationWheel &wheel = car_->wheels[index];
        const GmIso4 &rest = wheel.surfaceHandler.RestPose();
        if (std::memcmp(&shape.rest[index], &rest, sizeof(GmIso4)) == 0 &&
            Binary32::HaveSameEncoding(shape.rollingRadius.each[index],
                                       wheel.rollingRadius)) {
            continue;
        }
        Settle();
        ReadWheelSize(index);
    }
}

// ---------------------------------------------------------------------------
// Between the objects and the block.

namespace {

// Four vectors to twelve numbers in a row. Whoever reads one of them in two
// parts waits for one store with each: every vector goes out as a whole, the
// next one over its fourth lane, and the last store is z.z and the fourth.
GM_INLINE void StoreFour(OptimizedCpuVector3 first,
                         OptimizedCpuVector3 second,
                         OptimizedCpuVector3 third,
                         OptimizedCpuVector3 fourth,
                         float *values) {
    const __m128 z = third.lanes;
    const __m128 last = fourth.lanes;
    _mm_storeu_ps(values, first.lanes);
    _mm_storeu_ps(values + 3, second.lanes);
    _mm_storeu_ps(values + 6, z);
    // last.x last.x z.z z.z.
    const __m128 end = _mm_shuffle_ps(last, z, _MM_SHUFFLE(2, 2, 0, 0));
    _mm_storeu_ps(values + 8,
                  _mm_shuffle_ps(end, last, _MM_SHUFFLE(2, 1, 0, 2)));
}

}  // namespace

bool OptimizedCpuFlatCar::Begin(CHmsCorpus &corpus,
                                const Zone &zone,
                                OptimizedCpuVehicleForceContext &context) {
    on_ = false;
    if (context.tickCorpus_ != &corpus || context.scripts_.calls != nullptr ||
        context.lateWheels_.sizeMayChange ||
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
    } else if (FV_UNLIKELY(!context.carStaysTheSame_)) {
        ReadWheelSizes();
    }

    const CSceneVehicleCar &car = *car_;
    const CHmsItem &item = *corpus.Item();
    const CSceneVehicleCar::SIntegration &parts = car.integration;
    const CHmsDynaParams &body = dyna_->Parameters();
    // The first step of a tick copies the solid's parameters to the body. They
    // are the same already, unless someone changed one of the two.
    if (item.GetProperties().kinematicOnly ||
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
    hasBumpMasses_ = false;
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
    growthShare_ = growth >= 100.0f ? growth / 6.5f : -1.0f;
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
    MarkTickEnd(Note::Marks_EndsTick | Note::Marks_HasFrame,
                transposed_.Transform(linear_).Z());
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
        shownTicks_ = 0u;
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
    const float speed = transposed_.Transform(linear_).Z();
    current.forwardSpeed = speed;
    current.turboActive = frame.turboActive;
    current.engineControlState = car.gearedDrive.engineState;
    ShowWheels(car);
    MarkTickEnd(Note::Marks_EndsTick | Note::Marks_HasFrame, speed);
    return true;
}

// Most ticks leave the wheels on the same ground as the two ticks before. Then
// they have all of it already but for their heights.
GM_INLINE void OptimizedCpuFlatCar::ShowWheels(CSceneVehicleCar &car) {
    if (shownTouching_ == touching_ && shownSlipping_ == slipping_ &&
        shownMaterial_ == material_ && shownTicks_ != 0u) {
        if (FV_LIKELY(shownTicks_ == 2u)) {
            for (std::size_t index = 0u; index < WheelCount; ++index) {
                car.wheels[index].surfaceHandler.SetCurrentHeight(
                        wheelY_.each[index]);
            }
            return;
        }
        shownTicks_ = 2u;
    } else {
        shownTicks_ = 1u;
        shownTouching_ = touching_;
        shownSlipping_ = slipping_;
        shownMaterial_ = material_;
    }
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
}

// The frames that wait become those of the car's objects.
void OptimizedCpuFlatCar::StoreFrames(void) {
    shownTicks_ = 0u;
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
    // The frame keeps the side of the last contact of the body, also if it is
    // one that still waits: StoreFrames puts that one over the car's.
    if (FV_UNLIKELY(car.contacts.bodyContactCount != 0u)) {
        car.UpdateBodyContactSnapshot();
        if (frameCount_ != 0u) {
            frames_[(frameCount_ + 1u) % 2u].bodyContactZPositive =
                    car.frameHistory.physicsCurrent.bodyContactZPositive;
        }
    }
    car.ResetContactAccumulators();
    car.airControl.refreshMemory = refreshMemory_;
    MarkTickEnd(Note::Marks_EndsTick, transposed_.Transform(linear_).Z());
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
    shownTicks_ = 0u;
    pendingWaits_ = false;
    poseWaits_ = false;
    shapesStay_ = false;
    shapesStayInSpace_ = false;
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
    turnedCenter_ = rotation_.Transform(center_);
    worldCenter_ = turnedCenter_ + position_;
    forceScale_ = dyna_->Parameters().forceScale;
    linearDampingScale_ = dyna_->Parameters().linearDampingScale;

    CSceneVehicleCar &car = *car_;
    touching_ = 0u;
    slipping_ = 0u;
    rejected_ = 0u;
    hasOddNormals_ = false;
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
        hasOddNormals_ = hasOddNormals_ ||
                         _mm_movemask_epi8(_mm_cmpeq_epi32(
                                 _mm_castps_si128(normal_[index]),
                                 _mm_setzero_si128())) != 0xffff;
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
    PublishPose();
    StoreBody();
    StoreWheels();
    if (pendingWaits_) {
        pendingWaits_ = false;
        WritePending();
    }
}

void OptimizedCpuFlatCar::StoreBody(void) {
    CHmsDyna::CHmsStateDyna &state = dyna_->CurrentState();
    using State = CHmsDyna::CHmsStateDyna;
    static_assert(offsetof(State, position) ==
                          offsetof(State, rotation) + 9u * sizeof(float) &&
                  offsetof(State, linearCorrectionSpeed) ==
                          offsetof(State, linearSpeed) + 3u * sizeof(float) &&
                  offsetof(State, angularSpeed) ==
                          offsetof(State, linearSpeed) + 6u * sizeof(float) &&
                  offsetof(State, force) ==
                          offsetof(State, linearSpeed) + 9u * sizeof(float) &&
                  offsetof(State, inverseInertiaWorld) ==
                          offsetof(State, torque) + 3u * sizeof(float));
    StoreFour(rotation_.x, rotation_.y, rotation_.z, position_,
              &state.rotation.basisX.x);
    StoreFour(linear_, correction_, angular_, force_, &state.linearSpeed.x);
    StoreFour(torque_, inverseInertia_.x, inverseInertia_.y, inverseInertia_.z,
              &state.torque.x);
    _mm_storeu_ps(&state.rotationQuat.w, quat_);
    dyna_->Parameters().forceScale = forceScale_;
    dyna_->Parameters().linearDampingScale = linearDampingScale_;
    solid_->vehicleContactFeedbackScale = forceScale_;
    solid_->linearFluidFriction = linearDampingScale_;
}

// What a wheel touches.
GM_INLINE void OptimizedCpuFlatCar::StoreContact(std::size_t index) {
    shownTicks_ = 0u;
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
    if (stepForm_ == StepForm::GearedAvx512 ||
        stepForm_ == StepForm::GearedAvx2 ||
        stepForm_ == StepForm::GearedSse2) {
        const Columns startRotation = startTransposed_.Transposed();
        GmIso4 &frame = car.gearedDrive.frameIso;
        startRotation.x.Store(frame.rotation.basisX);
        startRotation.y.Store(frame.rotation.basisY);
        startRotation.z.Store(frame.rotation.basisZ);
        startPosition_.Store(frame.translation);
    }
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
    // Inputs that are subnormal take the original's way. The encodings of the
    // others' magnitudes are zero or above all of theirs.
    const __m128i magnitude = _mm_and_si128(_mm_castps_si128(input),
                                            _mm_set1_epi32(0x7fffffff));
    const __m128 isOrdinary = _mm_castsi128_ps(_mm_or_si128(
            _mm_cmpgt_epi32(magnitude, _mm_set1_epi32(0x007fffff)),
            _mm_cmpeq_epi32(magnitude, _mm_setzero_si128())));
    const __m128 isHere = _mm_and_ps(
            _mm_and_ps(_mm_cmplt_ps(curves.above.all, input),
                       _mm_cmple_ps(input, curves.upTo.all)),
            isOrdinary);
    const int here = _mm_movemask_ps(isHere);
    if (FV_UNLIKELY(here != 15)) {
        return Relocate(curves, input, here);
    }
    return Blend(curves, input);
}

GM_INLINE __m128 OptimizedCpuFlatCar::Blend(const Curves4 &curves,
                                            __m128 input) {
    const __m128 blend = _mm_div_ps(Sub(input, curves.position.all),
                                    curves.span.all);
    return Add(Mul(Sub(All(1.0f), blend), curves.value.all),
               Mul(blend, curves.nextValue.all));
}

// The four curves at one speed. ConvertSpeedToKmh rounds the product of two
// floats, which a double holds exactly, to a float: that is the floats' own
// product, unless subnormal numbers or infinity come in. The range excludes
// both, and any NaN.
GM_INLINE __m128 OptimizedCpuFlatCar::EvaluateAtSpeed(float speed,
                                                      float &outSpeedKmh) {
    const float speedKmh = speed * KmhOfSpeed;
    if (FV_UNLIKELY(!(speedKmh > speedRange_.above &&
                      speedKmh <= speedRange_.upTo))) {
        outSpeedKmh = OptimizedCpuCompiledTuningCurve::ConvertSpeedToKmh(speed);
        return RelocateAtSpeed(outSpeedKmh);
    }
    outSpeedKmh = speedKmh;
    return Blend(speedCurves_, All(speedKmh));
}

FV_E019_NOINLINE __m128 OptimizedCpuFlatCar::RelocateAtSpeed(float speedKmh) {
    const __m128 result = Evaluate(speedCurves_, All(speedKmh));
    speedRange_ = {LeastPlainSpeed, std::numeric_limits<float>::max()};
    for (std::size_t index = 0u; index < 4u; ++index) {
        const float above = speedCurves_.above.each[index];
        const float upTo = speedCurves_.upTo.each[index];
        speedRange_.above =
                speedRange_.above < above ? above : speedRange_.above;
        speedRange_.upTo = upTo < speedRange_.upTo ? upTo : speedRange_.upTo;
    }
    return result;
}

// As EvaluateSpeed, with the product of EvaluateAtSpeed.
GM_INLINE float OptimizedCpuFlatCar::Evaluate(Curve &curve, float speed) {
    const float input = speed * KmhOfSpeed;
    const OptimizedCpuCompiledTuningCurve::Piece &piece = curve.piece;
    if (FV_UNLIKELY(!(input > piece.above && input <= piece.upTo &&
                      input >= LeastPlainSpeed))) {
        return curve.source->Evaluate(
                OptimizedCpuCompiledTuningCurve::ConvertSpeedToKmh(speed),
                curve.piece);
    }
    const float blend = (input - piece.position) / piece.span;
    return (1.0f - blend) * piece.value + blend * piece.nextValue;
}

// For the lanes that are not where they were last. A curve gives the same for
// the inputs of one interval, wherever it is asked.
FV_E019_NOINLINE __m128 OptimizedCpuFlatCar::Relocate(Curves4 &curves,
                                                      __m128 input,
                                                      int here) {
    Lanes inputs;
    Lanes results;
    inputs.all = input;
    results.all = Blend(curves, input);
    for (std::size_t index = 0u; index < 4u; ++index) {
        if ((here & (1 << index)) != 0) {
            continue;
        }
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

// The input of an engine that drives no wheel, as IntegrateGearedEngine.
GM_INLINE float RaceEngine(const CSceneVehicleCarEngineInputTuning &rates,
                           float input, float dt, bool active) noexcept {
    return active ? rates.airborneInputRise * dt + input
                  : input - rates.airborneInputFall * dt;
}

// The engine's way to its target for a car on the ground.
GM_INLINE OptimizedCpuFlatCar::EngineStep OptimizedCpuFlatCar::FollowEngine(
        float dt, bool active, u32 gear) const {
    const CSceneVehicleCar &car = *car_;
    const CSceneVehicleCar::SEngine &engine = car.engine;
    const CSceneVehicleCar::SGearedDriveState &state = car.gearedDrive;
    const CSceneVehicleCarEngineInputTuning &rates =
            tuning_->gearedDrive.input;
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
    const bool reverse = engine.useLowSpeedGateB;
    const float speedZ = state.localSpeed.z;
    float target = std::fabs(speedZ * rpmScale) * shape_.gearRatio[gear];
    if (reverse ? gear != 0u : gear == 0u) {
        target = 0.0f;
    }

    // The input swings around its target, up and down in no order that a
    // processor could foresee: so both ways are one. A change downwards is a
    // sum with the negative one.
    const float memory = engine.engineInputMemory;
    const float fall = !active ? rates.groundInputFall
            : !slips           ? rates.groundInputBrake
                               : rates.airborneInputFall;
    const __m128 most = _mm_set_ss(target);
    const __m128 rises = _mm_cmplt_ss(_mm_set_ss(memory), most);
    const __m128 downwards = _mm_andnot_ps(rises, _mm_set_ss(-0.0f));
    const __m128 change = _mm_xor_ps(
            Pick(rises, _mm_set_ss(rates.groundInputRise * dt),
                 _mm_set_ss(fall * dt)),
            downwards);
    const __m128 next = _mm_add_ss(_mm_set_ss(memory), change);
    // Whether it went past the target.
    const __m128 passes = Pick(rises, _mm_cmplt_ss(most, next),
                               _mm_cmplt_ss(next, most));
    // The state is steady or the shift of a gear here, zero or one: it becomes
    // steady when the input passes.
    static_assert(CSceneVehicleCarEngineControlState_Steady == 0 &&
                  CSceneVehicleCarEngineControlState_GearShift == 1);
    const std::uint32_t shifts =
            static_cast<std::uint32_t>(state.engineState) &
            ~static_cast<std::uint32_t>(_mm_movemask_ps(passes));
    const bool steady = shifts == 0u;
    bool stays;
    if (!reverse) {
        stays = gear != 0u &&
                !(steady && active &&
                  rates.forwardTransitionSpeedLow < speedZ &&
                  speedZ < rates.forwardTransitionSpeedHigh) &&
                !(gear < 5u &&
                  shape_.upshift[gear] * engine.engineInputMax < target) &&
                !(gear > 1u &&
                  target < shape_.downshift[gear] * engine.engineInputMax);
    } else {
        stays = gear == 0u && !(steady && active &&
                                rates.reverseTransitionSpeedLow < speedZ &&
                                speedZ < rates.reverseTransitionSpeedHigh);
    }
    return {rpmScale, target, _mm_cvtss_f32(next), shifts, stays};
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
    if (blocked) {
        engine.engineInputMemory =
                RaceEngine(rates, engine.engineInputMemory, dt, active);
        car.ClampEngineInput();
        return;
    }
    const u32 gear = static_cast<u32>(engine.gearIndex);
    if ((state.engineState != CSceneVehicleCarEngineControlState_Steady &&
         state.engineState != CSceneVehicleCarEngineControlState_GearShift) ||
        gear >= shape_.gearCount) {
        car.IntegrateGearedEngine(&tuning, dt, active ? 1 : 0, 0);
        car.ClampEngineInput();
        return;
    }

    const EngineStep next = FollowEngine(dt, active, gear);
    engine.slipRpmScale = next.rpmScale;
    engine.targetTransmissionInput = next.target;
    state.engineState =
            static_cast<CSceneVehicleCarEngineControlState>(next.shifts);
    engine.engineInputMemory = next.memory;
    if (!next.stays) {
        car.UpdateTransmissionTransitions(&tuning, active ? 1 : 0, 0);
    }
    car.ClampEngineInput();
}

// The whole of it.
void OptimizedCpuFlatCar::IntegrateBurnoutEngine(float input,
                                                 float dt,
                                                 bool airborne) {
    CSceneVehicleCar &car = *car_;
    if (car.gearedDrive.burnoutPhase !=
                CSceneVehicleCarBurnoutPhase_TimedSpin &&
        car.gearedDrive.burnoutPhase !=
                CSceneVehicleCarBurnoutPhase_CircularDrift) {
        IntegrateEngine(input, dt, airborne);
        return;
    }
    CSceneVehicleCar::SEngine &engine = car.engine;
    if (0.0f < engine.shiftCooldown) {
        engine.shiftCooldown = engine.shiftCooldown - dt;
    }
    car.IntegrateGearedEngine(
            const_cast<CSceneVehicleCarTuning *>(tuning_), dt,
            input > EngineInputActiveThreshold ? 1 : 0,
            airborne || 0.0f < engine.shiftCooldown ? 1 : 0);
    car.ClampEngineInput();
}

// CSceneVehicleCar::AdvanceBurnoutPhases with the wheels of the block.
bool OptimizedCpuFlatCar::AdvanceBurnout(void) {
    CSceneVehicleCar::SGearedDriveState &state = car_->gearedDrive;
    const CSceneVehicleCarBurnoutTuning &burnout =
            tuning_->gearedDrive.burnout;
    bool slips = false;
    if (state.burnoutPhase == CSceneVehicleCarBurnoutPhase_TimedSpin) {
        if (tick_ < state.burnoutStartTick ||
            tick_ - state.burnoutStartTick >= burnout.durationTicks) {
            state.burnoutExitStartTick = tick_;
            state.burnoutPhase = CSceneVehicleCarBurnoutPhase_ExitFade;
        } else {
            slips = true;
        }
    }
    if (state.burnoutPhase == CSceneVehicleCarBurnoutPhase_ExitFade) {
        if (tick_ < state.burnoutExitStartTick ||
            tick_ - state.burnoutExitStartTick >= burnout.exitDurationTicks) {
            state.burnoutPhase = CSceneVehicleCarBurnoutPhase_Inactive;
            state.wheelSpeedOverrideActive = false;
        } else {
            slipping_ = 15u;
        }
    }
    return slips;
}

// The same for the lateral model: IntegrateLegacyEngine.
GM_INLINE void OptimizedCpuFlatCar::IntegrateLateralEngine(float input,
                                                           float dt,
                                                           bool airborne) {
    CSceneVehicleCar &car = *car_;
    CSceneVehicleCar::SEngine &engine = car.engine;
    const CSceneVehicleCarTuning &tuning = *tuning_;
    if (0.0f < engine.shiftCooldown) {
        engine.shiftCooldown = engine.shiftCooldown - dt;
    }
    const bool blocked = airborne || 0.0f < engine.shiftCooldown;
    const int gear = engine.gearIndex;
    const std::size_t ratio =
            gear < 2 ? 0u : static_cast<std::size_t>(gear) - 1u;
    if (FV_UNLIKELY(ratio >= shape_.gearCount)) {
        car.IntegrateLegacyEngine(
                const_cast<CSceneVehicleCarTuning *>(tuning_), input, dt,
                blocked ? 1 : 0);
        car.ClampEngineInput();
        return;
    }

    float wanted;
    float rate;
    if (!blocked) {
        const GmVec3 &speed = car.gearedDrive.localSpeed;
        const float squared = speed.z * speed.z +
                              LegacyEngineWeightedSpeedXScale * speed.x *
                                      speed.x +
                              LegacyEngineWeightedSpeedYScale * speed.y *
                                      speed.y;
        wanted = (VehicleSqrt(squared) /
                  (tuning.engineSpeedNorm * LegacyEngineSpeedNormScale)) *
                 shape_.gearRatio[ratio];
        rate = LegacyEngineGroundInputRate;
        int next = gear;
        if (engine.useLowSpeedGateB) {
            next = 0;
        } else if (gear == 0) {
            next = 1;
        } else if (shape_.upshift[ratio] < wanted && gear < 5) {
            next = gear + 1;
        } else if (wanted < shape_.downshift[ratio] && gear > 1) {
            next = gear - 1;
        }
        if (FV_UNLIKELY(next != gear)) {
            engine.gearIndex = next;
            engine.shiftCooldown = LegacyEngineGearChangeCooldown;
        }
    } else {
        wanted = std::fabs(input);
        rate = LegacyEngineAirborneInputRate;
        if (!(engine.shiftCooldown < 0.0f) &&
            !(dt + dt < engine.shiftCooldown)) {
            engine.engineInputMemory -=
                    engine.engineInputMax * dt * LegacyEngineCooldownDecayScale;
        }
    }
    engine.engineInputMemory +=
            (engine.engineInputMax * wanted - engine.engineInputMemory) * dt *
            rate;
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
GM_INLINE void OptimizedCpuFlatCar::MarkTickEnd(std::uint32_t marks,
                                                float speed) {
    CSceneVehicleCar &car = *car_;
    if (FV_UNLIKELY(noteCount_ == 0u)) {
        if ((marks & Note::Marks_HasFrame) == 0u) {
            car.frameHistory.physicsCurrent.forwardSpeed = speed;
            car.UpdateMaterialFeedback();
        }
        return;
    }
    Note &last = notes_[noteCount_ - 1u];
    last.tickSpeed = speed;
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
        if (FV_UNLIKELY((note.marks & (Note::Marks_BurnsOut |
                                       Note::Marks_DriveInhibited)) ==
                        Note::Marks_BurnsOut)) {
            speeds.all = All(
                    tuning.gearedDrive.burnout.wheelAngularSpeedOverride);
        }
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

bool OptimizedCpuFlatCar::HasWheelsAt(
        const GmIso4 *const *places) const noexcept {
    for (std::size_t index = 0u; index < WheelCount; ++index) {
        const std::size_t wheel = index < 2u ? index : 5u - index;
        if (places[index] != &shape_.tree[wheel]->LocalIso()) {
            return false;
        }
    }
    return true;
}

int OptimizedCpuFlatCar::HeightOf(const GmIso4 *place) const noexcept {
    for (std::size_t index = 0u; index < WheelCount; ++index) {
        const std::size_t wheel = index < 2u ? index : 5u - index;
        if (place == &shape_.tree[wheel]->LocalIso()) {
            return static_cast<int>(index);
        }
    }
    return -1;
}

// Where the general search for contacts finds the car and its shapes.
void OptimizedCpuFlatCar::PublishPose(void) {
    if (!poseWaits_) {
        return;
    }
    poseWaits_ = false;
    CHmsDyna::CHmsStateDyna &state = dyna_->CurrentState();
    static_assert(offsetof(CHmsDyna::CHmsStateDyna, position) ==
                  offsetof(CHmsDyna::CHmsStateDyna, rotation) +
                          9u * sizeof(float));
    StoreFour(rotation_.x, rotation_.y, rotation_.z, position_,
              &state.rotation.basisX.x);

    MoveWheels(wheelY_.all);
    context_->collisionBoundsPlan_.RefreshRuntimeCertified();
}

bool OptimizedCpuFlatCar::IsWatched(void) const noexcept {
    return dyna_->HasContactCheckObserver();
}

void OptimizedCpuFlatCar::ShowContactCheck(void) {
    PublishPose();
    _mm_storeu_ps(&dyna_->CurrentState().rotationQuat.w, quat_);
    dyna_->NotifyContactCheck();
}

GM_INLINE void OptimizedCpuFlatCar::MoveWheels(__m128 heights) const {
    const Shape &shape = shape_;
    const __m128 ys = heights;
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
}

// Before the suspension moves. A plain step may still turn out to be another
// one, which then comes here again.
FV_E019_NOINLINE void OptimizedCpuFlatCar::KeepWheelsOfStart(void) {
    if (*startsUntil_) {
        return;
    }
    start_.absorb = absorb_.all;
    start_.pushed = _mm_movehl_ps(_mm_unpackhi_ps(normal_[2], normal_[3]),
                                  _mm_unpackhi_ps(normal_[0], normal_[1]));
}

// Once the step is sure and its speeds are those that it moves the car with:
// what limits them or steers in the air has changed them by then.
FV_E019_NOINLINE void OptimizedCpuFlatCar::KeepStart(const float dt) {
    if (*startsUntil_) {
        return;
    }
    start_.isKnown = true;
    start_.dt = dt;
    start_.elapsed = startElapsed_;
    startElapsed_ += static_cast<double>(dt);
    start_.position = position_;
    start_.linear = linear_;
    start_.angular = angular_;
    start_.correction = correction_;
    start_.turnedCenter = turnedCenter_;
    start_.rotation = rotation_;
    start_.quat = quat_;
}

void OptimizedCpuFlatCar::PlaceWheelsAtRest(void) const {
    for (std::size_t index = 0u; index < WheelCount; ++index) {
        shape_.tree[index]->LocationToMove() = shape_.rest[index];
    }
}

// As DoStep and PublishPose do it.
OptimizedCpuFlatCar::Place OptimizedCpuFlatCar::PlaceAfter(
        const float dt) const {
    const StepStart &start = start_;
    Place place;
    OptimizedCpuBodyTurn turn;
    _mm_storeu_ps(&turn.from.w, start.quat);
    turn.angularSpeed = start.angular;
    turn.dt = dt;
    CompleteTurn(turn);
    place.position =
            (start.position + start.linear * dt) + start.correction * dt;
    if (1.0e-10f < Dot(start.angular, start.angular)) {
        const Vector turnedCenter = turn.rotation.Transform(center_);
        place.position = place.position - (turnedCenter - start.turnedCenter);
        place.rotation = turn.rotation;
    } else {
        place.rotation = start.rotation;
    }

    const CSceneVehicleCarTuningSuspension &suspension = tuning_->suspension;
    const __m128 base = Sub(start.absorb, start.pushed);
    const __m128 absorb =
            Add(Mul(Mul(Sub(All(suspension.wheelRestDamperAbsorb), base),
                        All(dt)),
                    All(suspension.wheelAbsorbFollowCoef)),
                base);
    place.wheelHeights = Sub(shape_.restY.all, absorb);
    return place;
}

void OptimizedCpuFlatCar::PutWheels(const Place &place) const {
    MoveWheels(place.wheelHeights);
    context_->collisionBoundsPlan_.RefreshRuntimeCertified();
}

// ---------------------------------------------------------------------------
// A step.

// The torques of the wheels with the zeros that each force has along the axes it
// does not follow. What they come from is copied to get there, so that a step
// without them keeps it out of memory.
GM_INLINE OptimizedCpuFlatCar::ExactTorques::ExactTorques(
        const OptimizedCpuFlatCar &car,
        Wheels3 lever,
        __m128 pressure,
        Vector pushForce,
        std::uint32_t touching) {
    car.WorkOut(lever, pressure, pushForce, touching, *this);
}

FV_E019_NOINLINE void OptimizedCpuFlatCar::WorkOut(
        const Wheels3 &lever,
        __m128 pressure,
        Vector pushForce,
        std::uint32_t touching,
        ExactTorques &out) const {
    const CSceneVehicleCarGearedDriveTuning &drive = tuning_->gearedDrive;
    const Vector noXz = rotation_.x * 0.0f + rotation_.z * 0.0f;
    const Vector noY = rotation_.y * 0.0f;
    Lanes pressures;
    pressures.all = pressure;
    Vector levers[4];
    Turned(lever, levers);
    for (std::size_t index = 0u; index < WheelCount; ++index) {
        out.suspension[index] = Vector::Zero();
        out.tilt[index] = Vector::Zero();
        if ((touching & (1u << index)) == 0u) {
            continue;
        }
        out.suspension[index] =
                Cross(levers[index],
                      rotation_.y * pressures.each[index] + noXz);
        const Vector around =
                Cross(WithoutLast(point_[index]) - center_, pushForce)
                        .Negated();
        out.tilt[index] =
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

// CSceneVehicleCar::UpdateCurrentSteering: how far the steering gets on its way
// to where the player wants it. It arrives there or not without a branch. The
// rate times minus one is the negative rate, and so are its products.
GM_INLINE float SteerTowards(float control, float current, float rate,
                             float dt) noexcept {
    if (FV_UNLIKELY(rate <= 0.0f)) {
        return control;
    }
    const __m128 goal = _mm_set_ss(control);
    const __m128 now = _mm_set_ss(current);
    const __m128 rises =
            _mm_cmplt_ss(_mm_sub_ss(now, goal), _mm_setzero_ps());
    const __m128 change = _mm_xor_ps(
            _mm_set_ss(rate * dt), _mm_andnot_ps(rises, _mm_set_ss(-0.0f)));
    const __m128 next = _mm_add_ss(change, now);
    const __m128 arrives =
            Pick(_mm_cmple_ss(goal, now), _mm_cmplt_ss(next, goal),
                 _mm_cmplt_ss(goal, next));
    return _mm_cvtss_f32(Pick(arrives, goal, next));
}

// ComputeVisualSteerYaw. Without steering any angle gives the same zero.
GM_INLINE float YawDenominator(const CSceneVehicleCarTuning &tuning,
                               float speedZ) {
    return std::fabs(speedZ) * tuning.visual.wheelSpeedScale +
           tuning.visual.wheelSpeedBase;
}
GM_INLINE OptimizedCpuVehicleMath::SineCosine SteerOf(float steering,
                                                      float denominator) {
    if (steering == 0.0f || denominator < ScalarEpsilon) {
        return {0.0f, 1.0f};
    }
    const float input = 1.0f / denominator;
    OptimizedCpuVehicleMath::SineCosine turn;
    if (std::fabs(steering) == 1.0f &&
        FV_LIKELY(OptimizedCpuVehicleMath::TurnOfSmallArcsine(input, turn))) {
        turn.sine = std::copysign(turn.sine, -steering);
        return turn;
    }
    const float angle = 1.0f - 1.0e-6f < input
            ? GmFunc::AsinSafe(input)
            : OptimizedCpuVehicleMath::Arcsine(input);
    return OptimizedCpuVehicleMath::SineAndCosine(-steering * angle);
}

// The steering, the engine and the brakes of the lateral model, as
// OptimizedCpuVehicleHandlingAccess::ApplySteeringTorques and ApplyDriveForces.
// Returns the brakes' force.
GM_INLINE float OptimizedCpuFlatCar::DriveLateral(const LateralGround &ground,
                                                  Vector &force,
                                                  Vector &torque,
                                                  Vector &feedback) {
    CSceneVehicleCar &car = *car_;
    const CSceneVehicleCarTuning &tuning = *tuning_;
    const CSceneVehicleCarGearedDriveTuning &drive = tuning.gearedDrive;
    const CSceneVehicleCar::SControls &controls = car.controls;
    const float gas = controls.lowSpeedGateA;
    const float brake = controls.lowSpeedGateB;
    const bool freewheels = controls.forcedLowSpeedFriction;
    const float steering = controls.currentSteering;
    const float speedX = ground.speed.X();
    const float speedZ = ground.speed.Z();
    const float speed = VehicleSqrt(Dot(ground.speed, ground.speed));
    if (FV_LIKELY(!freewheels)) {
        if (speed < car.reverseGearSpeedThreshold) {
            car.engine.useLowSpeedGateB = LowSpeedGateThreshold < brake;
        } else if (gas > LowSpeedGateThreshold) {
            car.engine.useLowSpeedGateB = false;
        }
    }
    const bool reverse = car.engine.useLowSpeedGateB;

    float ramp = 1.0f;
    if (!(tuning.steering.assistFullSpeed < speed)) {
        ramp = OptimizedCpuVehicleMath::Sine(
                (speed / tuning.steering.assistFullSpeed) *
                SceneVehicleMath::HalfPi);
    }
    const float assist = (!reverse ? 1.0f : -1.0f) * ramp * steering *
                         ground.steerTorque;
    const float groundW = _mm_cvtss_f32(_mm_shuffle_ps(
            ground.material, ground.material, 0xff));
    const float sideLimit = ground.maxSideFriction * groundW;
    const float halfLateral = -drive.lateralForceScale * 0.5f;
    const float spinY = ground.spin.Y();
    const auto axleTorque = [&](float halfTrack) noexcept {
        float side = halfLateral * (speedX + spinY * halfTrack);
        const float requested = std::fabs(side);
        if (sideLimit < requested) {
            side = SignOfDriveSideForce(side) *
                   ((1.0f - drive.driveSideFrictionSlipBlend) * sideLimit +
                    drive.driveSideFrictionSlipBlend * requested);
        }
        return drive.sideForceToDriveTorqueScale * side;
    };
    const float frontHalf = car.gearedDrive.wheelLongitudinalSpan * 0.5f;
    const float rearHalf = -car.gearedDrive.wheelLongitudinalSpan * 0.5f;
    const __m128 front = shape_.front.all;
    Lanes yaws;
    yaws.all = Mul(
            Sub(Pick(front, All(axleTorque(frontHalf)),
                     All(axleTorque(rearHalf))),
                _mm_and_ps(front,
                           Pick(MaskOf(slipping_),
                                All(assist * drive.slippingSteerTorqueScale),
                                All(assist)))),
            Pick(front, All(frontHalf), All(rearHalf)));
    Vector ofZeros = Vector::Zero();
    if (FV_UNLIKELY(ground.zerosCount)) {
        ofZeros = rotation_.x * 0.0f + rotation_.z * 0.0f;
    }
    for (const __m128 yaw :
         {_mm_shuffle_ps(yaws.all, yaws.all, 0x00),
          _mm_shuffle_ps(yaws.all, yaws.all, 0x55),
          _mm_shuffle_ps(yaws.all, yaws.all, 0xaa),
          _mm_shuffle_ps(yaws.all, yaws.all, 0xff)}) {
        const Vector pull = rotation_.y * Vector{yaw};
        torque = torque + (FV_LIKELY(!ground.zerosCount) ? pull
                                                         : pull + ofZeros);
    }

    const float groundX = _mm_cvtss_f32(ground.material);
    const float groundY = _mm_cvtss_f32(_mm_shuffle_ps(
            ground.material, ground.material, 0x55));
    const float groundZ =
            _mm_cvtss_f32(_mm_movehl_ps(ground.material, ground.material));
    const bool hasTurbo =
            car.turbo.type != CSceneVehicleCar::ETurboType_Inactive;
    const float turbo = hasTurbo ? car.turbo.impulseScale : 0.0f;
    float driveForce;
    if (FV_UNLIKELY(freewheels)) {
        driveForce = hasTurbo ? ground.acceleration * turbo : 0.0f;
    } else {
        float sideSlowdown =
                std::fabs(drive.lateralForceScale * 0.5f * speedX);
        if (sideLimit < sideSlowdown) {
            sideSlowdown = sideLimit;
        }
        driveForce = (ground.acceleration -
                      tuning.steering.slowDownScale * sideSlowdown *
                              std::fabs(steering) * ground.steerSlowdown) *
                     (groundY * gas +
                      (reverse ? -1.0f : 0.0f) * groundY * brake + turbo);
    }

    // The brakes, or the engine of a car that rolls backwards by itself.
    float opposingForce = 0.0f;
    const bool rollsBackwards = speedZ < 0.0f && freewheels;
    if (speedZ > 0.0f || rollsBackwards) {
        opposingForce = (drive.forwardAccelBase +
                         drive.forwardAccelSpeedCoef * std::fabs(speedZ)) *
                        (rollsBackwards ? gas : brake);
        const float cap =
                groundZ * (ground.slips ? drive.forwardAccelCapWhenSlipping
                                        : drive.forwardAccelCap);
        if (cap < opposingForce) {
            opposingForce = cap;
            slipping_ = 15u;
        }
        if (rollsBackwards) {
            opposingForce = -opposingForce;
        }
    }
    if (freewheels && std::fabs(speedZ) < 1.0f) {
        opposingForce *= std::fabs(speedZ);
    }

    float netForce = driveForce - opposingForce;
    if (tuning.engineSpeedNorm * groundX < speedZ) {
        netForce = -drive.speedLimitForce;
    }
    if (speedZ < -(drive.transmission.reverseSpeedNorm * groundX)) {
        netForce = drive.speedLimitForce;
    }
    const float forward = netForce * ground.slope;
    const float pitchTorque =
            -forward * tuning.slipResponse.longitudinalTorqueScale;
    const Vector pitch = rotation_.x * pitchTorque;
    torque = torque + (FV_LIKELY(!ground.zerosCount)
                               ? pitch
                               : (pitch + rotation_.y * 0.0f) +
                                         rotation_.z * 0.0f);
    const float pulled = (-drive.forceZScale * ground.zoneForce.Z()) /
                         tuning.bodyAirResponse.groundedSolidFeedback1;
    force = (force + rotation_.z * forward) + rotation_.z * pulled;
    feedback = (feedback + Vector::Of(0.0f, 0.0f, forward)) +
               Vector::Of(0.0f, 0.0f, pulled);
    return opposingForce;
}

// Whether the tuning is one of those a plain step is made for: what it leaves
// out is a zero there.
bool OptimizedCpuFlatCar::AlwaysPlain(void) const {
    const CSceneVehicleCarGearedDriveTuning &drive = tuning_->gearedDrive;
    const auto isPlain = [](float value) noexcept {
        return value >= 0.0f && value <= 1.0e6f;
    };
    bool result = tuning_->handlingModel ==
                          CSceneVehicleCarHandlingModel_GearedDrive &&
                  isPlain(drive.forwardAccelBase) &&
                  isPlain(drive.forwardAccelSpeedCoef) &&
                  isPlain(drive.forwardAccelCap) &&
                  isPlain(drive.forwardAccelCapWhenSlipping) &&
                  isPlain(drive.transmission.reverseSpeedNorm);
    for (const float penalty : shape_.slipPenalty) {
        result = result && isPlain(penalty);
    }
    return result;
}

// Whether nothing but driving goes on in the car: no brake, boost or change of
// gear, and only plain ground under its wheels.
GM_INLINE bool OptimizedCpuFlatCar::IsCalm(std::uint32_t kinds,
                                            bool isInAir) const {
    const CSceneVehicleCar &car = *car_;
    const CSceneVehicleCar::SControls &controls = car.controls;
    static_assert(CSceneVehicleCarBurnoutPhase_Inactive == 0 &&
                  CSceneVehicleCarEngineControlState_Steady == 0 &&
                  CSceneVehicleCar::ETurboType_Inactive == 0);
    const std::uint32_t odd =
            (kinds & MaterialKind_NotPlain) |
            Encoding(controls.lowSpeedGateB) |
            std::uint32_t{controls.forcedLowSpeedFriction} |
            std::uint32_t{car.engine.useLowSpeedGateB} |
            static_cast<std::uint32_t>(car.gearedDrive.burnoutPhase) |
            std::uint32_t{car.gearedDrive.wheelSpeedOverrideActive} |
            static_cast<std::uint32_t>(car.gearedDrive.engineState) |
            static_cast<std::uint32_t>(car.turbo.type);
    return odd == 0u &&
           (isInAir || controls.lowSpeedGateA > LowSpeedGateThreshold);
}

// Whether the coming step can be a plain one, as far as that shows beforehand.
GM_INLINE bool OptimizedCpuFlatCar::MayBePlain(std::uint32_t kinds) const {
    const CSceneVehicleCar &car = *car_;
    const std::uint32_t odd =
            std::uint32_t{car.contacts.lateralSlowDownContactActive} |
            std::uint32_t{!stepped_} | std::uint32_t{noteCount_ == 0u} |
            std::uint32_t{noteCount_ == noteRoom_} |
            std::uint32_t{static_cast<u32>(car.engine.gearIndex) - 1u >=
                          shape_.gearCount - 1u};
    const bool isInAir = touching_ == 0u;
    // On the ground the general way tells what a car without gas does, in the
    // air a car that slows down there.
    return odd == 0u && IsCalm(kinds, isInAir) &&
           (isInAir ? !hasOddNormals_ && rejected_ == 0u &&
                              (car.controls.lowSpeedGateA >= 1.0e-5f ||
                               car.controls.noGroundFrictionGuard)
                    : refreshMemory_) &&
           !(car.controls.specialContactResponseGate > ScalarEpsilon) &&
           !(0.0f < car.engine.shiftCooldown) &&
           !(car.contacts.lateralSlowDownLastTick <= tick_ &&
             tick_ - car.contacts.lateralSlowDownLastTick <
                     tuning_->slipResponse.lateralSlowDownTickWindow) &&
           !IsNearWater() && linear_.IsFinite();
}

// A plain step is the same step with less to ask: a car that drives forwards on
// the ground or flies, with no brake, boost, change of gear, bumps or dirt.
// What it finds out on its way may end it: it then answers false and has
// changed nothing that the ordinary step does not write again before it reads
// it.
template <bool IsLateral, bool IsWide, bool IsPlain, bool MayBurnOut>
GM_INLINE bool OptimizedCpuFlatCar::DoStep(const float dt) {
    static_assert(!MayBurnOut || !(IsLateral || IsPlain),
                  "only cars with gears burn out, in a form of their own");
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
    // Each wheel's material by itself, as they were just written. The wheels
    // change it one after the other, so nothing is decided by them here.
    static constexpr std::uint32_t Bytes[16] = {
            0x00000000u, 0x000000ffu, 0x0000ff00u, 0x0000ffffu,
            0x00ff0000u, 0x00ff00ffu, 0x00ffff00u, 0x00ffffffu,
            0xff000000u, 0xff0000ffu, 0xff00ff00u, 0xff00ffffu,
            0xffff0000u, 0xffff00ffu, 0xffffff00u, 0xffffffffu};
    const std::size_t grounds[WheelCount] = {material_[0], material_[1],
                                             material_[2], material_[3]};
    std::uint32_t kinds = (std::uint32_t{materialKind_[grounds[0]]} |
                           std::uint32_t{materialKind_[grounds[1]]} << 8u |
                           std::uint32_t{materialKind_[grounds[2]]} << 16u |
                           std::uint32_t{materialKind_[grounds[3]]} << 24u) &
                          Bytes[touching];
    kinds |= kinds >> 16u;
    kinds |= kinds >> 8u;
    const bool restartsAirControl =
            (touching & shape_.restartsAirControl) != 0u;
    if constexpr (IsPlain) {
        // The ground's numbers are those of the first wheel's material, even
        // while that wheel is in the air.
        if (FV_UNLIKELY(!MayBePlain(kinds | materialKind_[grounds[0]]))) {
            tryPlain_ = false;
            return false;
        }
    }
    if (!IsPlain && (FV_UNLIKELY(
                (!MayBurnOut &&
                 (car.gearedDrive.burnoutPhase !=
                          CSceneVehicleCarBurnoutPhase_Inactive ||
                  car.gearedDrive.wheelSpeedOverrideActive)) ||
                controls.specialContactResponseGate > ScalarEpsilon ||
                (kinds & MaterialKind_Unusual) != 0u ||
                (touchCount != 0u && !refreshMemory_ &&
                 !restartsAirControl)) ||
        (!IsLateral && FV_UNLIKELY(IsNearWater())) ||
        FV_UNLIKELY(!linear_.IsFinite()))) {
        return false;
    }

    Vector speed;
    EngineStep engineStep{};
    if constexpr (IsPlain) {
        speed = transposed_.Transform(linear_);
        const bool active = controls.lowSpeedGateA > EngineInputActiveThreshold;
        if (touchCount == 0u) {
            engineStep.memory = RaceEngine(tuning.gearedDrive.input,
                                           car.engine.engineInputMemory, dt,
                                           active);
        } else {
            engineStep = FollowEngine(dt, active,
                                      static_cast<u32>(car.engine.gearIndex));
            if (FV_UNLIKELY(!(speed.Z() > 0.0f && speed.Z() < 1.0e6f) ||
                            !engineStep.stays)) {
                return false;
            }
        }
    } else if (FV_LIKELY(touchCount == 0u ||
                  materials_[material_[FirstOf(touching)]].bumps.pixels ==
                          nullptr)) {
        speed = transposed_.Transform(linear_);
        if (!IsLateral &&
            FV_UNLIKELY(!MayBurnOut && touchCount != 0u &&
                        !MayDrive(speed))) {
            return false;
        }
        feedbackImpulse_ = Vector::Zero();
    } else if (MayBurnOut ? !HitBumps(Burnouts::MayBe)
                          : FV_UNLIKELY(!HitBumpsTogether(touching)) &&
                                    !HitBumps(IsLateral
                                                      ? Burnouts::DoNotExist
                                                      : Burnouts::MayNotCome)) {
        return false;
    } else {
        speed = transposed_.Transform(linear_);
    }
    const Vector spin = transposed_.Transform(angular_);
    const Vector zoneForce = transposed_.Transform(force);
    const float gas = controls.lowSpeedGateA;
    const float brake = IsPlain ? 0.0f : controls.lowSpeedGateB;
    const bool freewheels = !IsPlain && controls.forcedLowSpeedFriction;

    // The angle of the front wheels comes first: most forces wait for it.
    const float lastSteering = controls.currentSteering;
    const float steering =
            SteerTowards(controls.steeringControl, lastSteering,
                         tuning.steering.slewRate, dt);
    if constexpr (!IsPlain) {
        controls.currentSteering = steering;
    }
    const float yawDenominator = YawDenominator(tuning, speed.Z());
    OptimizedCpuVehicleMath::SineCosine steer{0.0f, 1.0f};
    if (touchCount != 0u) {
        steer = SteerOf(steering, yawDenominator);
    }

    // From here on this is the step.
    if (FV_UNLIKELY(startsUntil_ != nullptr)) {
        KeepWheelsOfStart();
    }
    bodyStored_ = false;
    if (!IsPlain && !stepped_) {
        stepped_ = true;
        shapesStay_ = false;
        shapesStayInSpace_ = false;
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
    Note &note = IsPlain ? notes_[noteCount_] : NextNote();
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
    if constexpr (MayBurnOut) {
        if (car.gearedDrive.wheelSpeedOverrideActive) {
            note.marks |= Note::Marks_BurnsOut;
        }
    }

    // The engine and the steering.
    if constexpr (IsPlain) {
        // Below, once the step is sure.
    } else if (FV_LIKELY(!freewheels)) {
        const float input = !car.engine.useLowSpeedGateB ? gas : brake;
        if constexpr (IsLateral) {
            IntegrateLateralEngine(input, dt, touchCount == 0u);
        } else if constexpr (MayBurnOut) {
            IntegrateBurnoutEngine(input, dt, touchCount == 0u);
        } else {
            IntegrateEngine(input, dt, touchCount == 0u);
        }
    } else {
        car.engine.engineInputMemory = 0.0f;
    }

    // The wheels: the direction of the ground and the suspension.
    __m128 normalX = normal_[0];
    __m128 normalY = normal_[1];
    __m128 normalZ = normal_[2];
    __m128 pushed = normal_[3];
    _MM_TRANSPOSE4_PS(normalX, normalY, normalZ, pushed);
    OptimizedCpuVehicleLateWheels &late = context_->lateWheels_;
    if (!IsPlain || touchCount != 0u) {
        const __m128 one = All(1.0f);
        const __m128 squared =
                Add(Add(Mul(normalY, normalY), Mul(normalX, normalX)),
                    Mul(normalZ, normalZ));
        const __m128 hasNormal =
                _mm_cmplt_ps(All(VectorEpsilonSquared), squared);
        const __m128 scale =
                _mm_div_ps(one, _mm_sqrt_ps(Pick(hasNormal, squared, one)));
        // Without a direction the scale is one, which changes nothing.
        normalX = Mul(normalX, scale);
        normalY = Mul(normalY, scale);
        normalZ = Mul(normalZ, scale);
        // For the frames of the wheels, which the end of the tick turns.
        const auto keep = [hasNormal](float *kept, __m128 lanes) noexcept {
            _mm_storeu_ps(kept, Pick(hasNormal, lanes, _mm_loadu_ps(kept)));
        };
        keep(late.normalX, normalX);
        keep(late.normalY, normalY);
        keep(late.normalZ, normalZ);
        late.touching |= _mm_movemask_ps(hasNormal);
    }
    late.turned = true;
    late.surfacesMoved = true;
    late.steering = note.steering;
    late.yawDenominator = yawDenominator;
    const CSceneVehicleCarTuningSuspension &suspension = tuning.suspension;
    const __m128 step = All(dt);
    const __m128 restAbsorb = All(suspension.wheelRestDamperAbsorb);
    const __m128 base = Sub(absorb_.all, pushed);
    const __m128 absorb =
            Add(Mul(Mul(Sub(restAbsorb, base), step),
                    All(suspension.wheelAbsorbFollowCoef)),
                base);
    const __m128 velocity = _mm_div_ps(Sub(absorb, absorb_.all), step);
    if constexpr (!IsPlain) {
        absorb_.all = absorb;
        velocity_.all = velocity;
        wheelY_.all = Sub(shape_.restY.all, absorb);
    }

    // The parameters of the body for the ground the car is on now.
    const CSceneVehicleCarTuningBodyAirResponse &airResponse =
            tuning.bodyAirResponse;
    if constexpr (IsPlain) {
        // Below as well.
    } else if (touchCount != 0u) {
        forceScale_ = airResponse.groundedSolidFeedback1;
        linearDampingScale_ = 0.0f;
    } else {
        forceScale_ = airResponse.airborneSolidFeedback1;
        linearDampingScale_ = airResponse.airborneSolidFeedback0;
    }
    car.engine.lowSpeedFeedbackForce = 0.0f;

    // What a plain step reads itself it writes only once it is sure.
    const auto leave = [&]() noexcept {
        feedbackImpulse_ = Vector::Zero();
        controls.currentSteering = steering;
        controls.noGroundFrictionGuard = false;
        if (touchCount != 0u) {
            car.engine.slipRpmScale = engineStep.rpmScale;
            car.engine.targetTransmissionInput = engineStep.target;
            forceScale_ = airResponse.groundedSolidFeedback1;
            linearDampingScale_ = 0.0f;
        } else {
            forceScale_ = airResponse.airborneSolidFeedback1;
            linearDampingScale_ = airResponse.airborneSolidFeedback0;
        }
        car.engine.engineInputMemory = engineStep.memory;
        car.ClampEngineInput();
        absorb_.all = absorb;
        velocity_.all = velocity;
        wheelY_.all = Sub(shape_.restY.all, absorb);
    };

    // Forces in the car's axes, for the springs of the view.
    Vector feedback = Vector::Zero();
    lateUpwards_ = false;

    // ApplyFrictionForces.
    const bool afloat = !IsLateral && controls.noGroundFrictionGuard &&
                        touchCount == 0u;
    if constexpr (!IsLateral && !IsPlain) {
        controls.noGroundFrictionGuard = false;
    }
    if (!IsPlain &&
        FV_UNLIKELY((!car.engine.useLowSpeedGateB ? gas : brake) < 1.0e-5f ||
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
    if (IsLateral && FV_UNLIKELY(contacts.lateralSlowDownContactActive)) {
        const float most = -tuning.GetLateralContactSlowDownFromSpeed(speed.Z());
        const Vector slowdown = speed * most;
        force = force + rotation_.Transform(slowdown);
        feedback = feedback + slowdown;
    }
    if (!IsLateral && !IsPlain &&
        FV_UNLIKELY(contacts.lateralSlowDownContactActive) &&
        !afloat) {
        contacts.lateralSlowDownLastTick = tick_;
    }
    if (!IsLateral && !IsPlain &&
        FV_UNLIKELY(contacts.lateralSlowDownLastTick <= tick_ &&
                    tick_ - contacts.lateralSlowDownLastTick <
                            tuning.slipResponse.lateralSlowDownTickWindow) &&
        !afloat) {
        const float length =
                VehicleSqrt((speed.Y() * speed.Y() + speed.X() * speed.X()) +
                            speed.Z() * speed.Z());
        if (1.0e-5f < length) {
            const Vector slowdown =
                    speed * (1.0f / length) * -ContactSlowdownAt(length);
            force = force + rotation_.Transform(slowdown);
            feedback = feedback + slowdown;
        }
    }
    float speedSquared = Dot(speed, speed);
    {
        const float capSquared = car.linearSpeedCap * car.linearSpeedCap;
        if (FV_UNLIKELY(capSquared < speedSquared &&
                        capSquared > VectorEpsilonSquared)) {
            if constexpr (IsPlain) {
                return false;
            }
            CapSpeed(speed, speedSquared);
            speedSquared = Dot(speed, speed);
            steer = SteerOf(steering, YawDenominator(tuning, speed.Z()));
        }
    }
    const float speedX = speed.X();
    const float speedZ = speed.Z();
    note.cappedSpeed = speedZ;

    // What every step on the ground ends with.
    const auto remember = [&]() noexcept {
        car.engine.lowSpeedFeedbackForce =
                -brake * car.engine.lowSpeedFeedbackGateScale -
                tuning.lowSpeedFrictionMagnitude *
                        car.engine.lowSpeedFeedbackFrictionScale;
        spin.Store(car.airControl.memoryAngular);
        if (restartsAirControl) {
            car.airControl.memoryTick = tick_;
        }
    };
    bool zerosCount = false;
    float opposingForce = 0.0f;
    bool slips = false;
    bool standsFlat = true;
    bool circles = false;
    if constexpr (MayBurnOut) {
        circles = car.gearedDrive.burnoutPhase ==
                  CSceneVehicleCarBurnoutPhase_CircularDrift;
        if (circles) {
            // Instead of all other forces of the ground.
            slips = car.slipMemory.active;
            TurnInCircle(speed, spin, {normalX, normalY, normalZ}, force,
                         torque, feedback);
        } else {
            slips = AdvanceBurnout();
        }
    }
    if (MayBurnOut && circles && touchCount != 0u) {
        remember();
    } else if (touchCount != 0u) {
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
        if (FV_UNLIKELY(!StandsFlat(zoneForce))) {
            if constexpr (IsPlain) {
                return false;
            }
            standsFlat = false;
            // Numbers of their own, so that the others need no memory.
            float first = 1.0f;
            float second = 1.0f;
            WorkOutSlopeAdherence(tuning, zoneForce, first, second);
            slopeA = first;
            slopeB = second;
        }

        float speedKmh;
        Lanes atSpeed;
        atSpeed.all = EvaluateAtSpeed(speedZ, speedKmh);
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
        const Lanes &pointX = shape_.pointX;
        const Lanes &pointY = shape_.pointY;
        const Lanes &pointZ = shape_.pointZ;
        const Vector center = worldCenter_;
        Vector suspensionForces[4];
        Vector suspensionTorques[4];
        // By wheels or by axes.
        Vector levers[4];
        Wheels3 lever;
#if FV_FLAT_HAS_WIDE
        if constexpr (IsWide) {
            const Wide arms = (((Wide::InEach(rotation_.x) *
                                         Wide::Of(shape_.wideX) +
                                 Wide::InEach(rotation_.y) *
                                         Wide::Of(shape_.wideY)) +
                                Wide::InEach(rotation_.z) *
                                        Wide::Of(shape_.wideZ)) +
                               Wide::InEach(position_)) -
                              Wide::InEach(center);
            const Wide forces =
                    Wide::InEach(rotation_.y) * Wide::ByWheel(pressure);
            // The axes come out as z, x, y.
            const Wide torques = arms * forces.Yzx() - arms.Yzx() * forces;
            arms.Split(levers);
            forces.Split(suspensionForces);
            torques.Yzx().Split(suspensionTorques);
        } else
#endif
        {
            const Wheels3 suspensionForce{Mul(yx, pressure), Mul(yy, pressure),
                                          Mul(yz, pressure)};
            lever = {Sub(Add(turned(xx, yx, zx, pointX.all, pointY.all,
                                    pointZ.all),
                             position_.RepeatX().lanes),
                         center.RepeatX().lanes),
                     Sub(Add(turned(xy, yy, zy, pointX.all, pointY.all,
                                    pointZ.all),
                             position_.RepeatY().lanes),
                         center.RepeatY().lanes),
                     Sub(Add(turned(xz, yz, zz, pointX.all, pointY.all,
                                    pointZ.all),
                             position_.RepeatZ().lanes),
                         center.RepeatZ().lanes)};
            Turned(suspensionForce, suspensionForces);
            Turned({Sub(Mul(lever.y, suspensionForce.z),
                        Mul(lever.z, suspensionForce.y)),
                    Sub(Mul(lever.z, suspensionForce.x),
                        Mul(lever.x, suspensionForce.z)),
                    Sub(Mul(lever.x, suspensionForce.y),
                        Mul(lever.y, suspensionForce.x))},
                   suspensionTorques);
        }
        const auto byAxes = [&]() noexcept {
            return IsWide ? Across(levers) : lever;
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
        // The zero stands for the cosine's product with it: a negative one
        // would only count beside a sine of zero, whose cosine is one.
        const __m128 sideZ = _mm_and_ps(front, All(-steer.sine + 0.0f));

        // How much of the side force the ground takes.
        __m128 damper = _mm_setzero_ps();
        if (!IsLateral && FV_LIKELY(suspension.damperModulationMinAbsorb !=
                                    suspension.damperModulationMaxAbsorb)) {
            damper = _mm_div_ps(
                    Sub(absorb, All(suspension.damperModulationMinAbsorb)),
                    All(suspension.damperModulationMaxAbsorb -
                        suspension.damperModulationMinAbsorb));
        }
        const __m128 grip = _mm_setr_ps(
                materialGrip_[grounds[0]], materialGrip_[grounds[1]],
                materialGrip_[grounds[2]], materialGrip_[grounds[3]]);
        __m128 maxForce = Mul(Mul(grip, All(slopeA)), All(maxSideFriction));
        const std::uint32_t wasSlippingBits = slipping_;
        if (wasSlippingBits != 0u) {
            const __m128 wasSlipping = MaskOf(wasSlippingBits);
            maxForce = Mul(maxForce,
                           Pick(wasSlipping,
                                All(drive.slippingSideFrictionScale), one));
            if (!IsLateral && brake > LowSpeedGateThreshold) {
                maxForce = Mul(
                        maxForce,
                        Pick(wasSlipping, All(drive.lowSpeedBSlippingGripScale),
                             one));
            }
        }
        if constexpr (!IsLateral) {
            maxForce = Mul(maxForce, Evaluate(damperCurves_, damper));
        }
        const float halfLateral = -drive.lateralForceScale * 0.5f;
        __m128 sideForce =
                Mul(All(halfLateral),
                    turned(sideX, sideY, sideZ, speed.RepeatX().lanes,
                           speed.RepeatY().lanes, speed.RepeatZ().lanes));
        const bool spins = MayBurnOut &&
                           car.gearedDrive.burnoutPhase ==
                                   CSceneVehicleCarBurnoutPhase_TimedSpin;
        if constexpr (MayBurnOut) {
            if (spins) {
                sideForce = Mul(sideForce,
                                All(car.BurnoutSideForceFade(&tuning, tick_)));
            }
        }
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
        if constexpr (!IsPlain) {
            slipping_ = (wasSlippingBits & ~touching) | nowSlippingBits;
        }
        const Wheels3 sideLocal{Mul(sideX, sideForce), Mul(sideY, sideForce),
                                Mul(sideZ, sideForce)};
        Vector sideForces[4];
#if FV_FLAT_HAS_WIDE
        if constexpr (IsWide) {
            ((Wide::InEach(rotation_.x) * Wide::ByWheel(sideLocal.x) +
              Wide::InEach(rotation_.y) * Wide::ByWheel(sideLocal.y)) +
             Wide::InEach(rotation_.z) * Wide::ByWheel(sideLocal.z))
                    .Split(sideForces);
        } else
#endif
        {
            Turned({turned(xx, yx, zx, sideLocal.x, sideLocal.y, sideLocal.z),
                    turned(xy, yy, zy, sideLocal.x, sideLocal.y, sideLocal.z),
                    turned(xz, yz, zz, sideLocal.x, sideLocal.y, sideLocal.z)},
                   sideForces);
        }

        // The push of the last step's force on the wheels, if it is a large
        // one, tilts the car. In the lateral model the side forces do.
        Vector pushForce = Vector::Zero();
        __m128 tiltX = _mm_setzero_ps();
        __m128 tiltZ = _mm_setzero_ps();
        Vector tiltTorques[4];
        bool tilts = true;
        if constexpr (!IsLateral) {
            pushForce = scaledForce_ * -tuning.feedback.forceDivisor;
            tilts = !(Dot(pushForce, pushForce) < shape_.leastPush);
        }
        if constexpr (IsLateral) {
            const __m128 rollover = Mul(
                    All(-Evaluate(rollover_, speedZ) * slopeA),
                    Evaluate(damperCurves_, _mm_andnot_ps(signs, sideY)));
            tiltX = _mm_and_ps(onGround, Mul(sideLocal.z, rollover));
            tiltZ = _mm_and_ps(onGround,
                               Mul(_mm_xor_ps(rollover, signs), sideLocal.x));
        } else if (IsWide) {
        } else if (tilts) {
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
            tiltX = _mm_and_ps(
                    onGround,
                    Mul(_mm_xor_ps(
                                Sub(Mul(contactY, pushZ), Mul(contactZ, pushY)),
                                signs),
                        All(drive.currentTorqueXScale)));
            tiltZ = _mm_and_ps(
                    onGround,
                    Mul(_mm_xor_ps(
                                Sub(Mul(contactX, pushY), Mul(contactY, pushX)),
                                signs),
                        All(drive.currentTorqueZScale)));
        }
        if (tilts) {
#if FV_FLAT_HAS_WIDE
            if constexpr (IsWide && IsLateral) {
                (Wide::InEach(rotation_.x) * Wide::ByWheel(tiltX) +
                 Wide::InEach(rotation_.z) * Wide::ByWheel(tiltZ))
                        .Split(tiltTorques);
            } else if constexpr (IsWide) {
                const Wide contacts4 = Wide::Of(point_) - Wide::InEach(center_);
                const Wide push = Wide::InEach(pushForce);
                // The axes come out as z, x, y.
                const Wide around =
                        (contacts4 * push.Yzx() - contacts4.Yzx() * push)
                                .WithBits(signs, true);
                const Wide tilt4 =
                        (around * Wide::InEach(Vector::Of(
                                          drive.currentTorqueZScale,
                                          drive.currentTorqueXScale, 0.0f)))
                                .WithBits(onGround, false);
                (Wide::InEach(rotation_.x) * tilt4.RepeatY() +
                 Wide::InEach(rotation_.z) * tilt4.RepeatX())
                        .Split(tiltTorques);
            } else
#endif
            {
                Turned({Add(Mul(xx, tiltX), Mul(zx, tiltZ)),
                        Add(Mul(xy, tiltX), Mul(zy, tiltZ)),
                        Add(Mul(xz, tiltX), Mul(zz, tiltZ))},
                       tiltTorques);
            }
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
        const auto zerosOf = [](Vector sum) noexcept {
            return _mm_movemask_ps(
                           _mm_cmpeq_ps(sum.lanes, _mm_setzero_ps())) &
                   7;
        };
        const auto minusZeros = [&]() noexcept {
            return _mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(
                           _mm_castps_si128(firstTorque.lanes),
                           _mm_castps_si128(signs)))) &
                   7;
        };
        // What each wheel on the ground adds while the car spins.
        Vector pitch = Vector::Zero();
        if constexpr (MayBurnOut) {
            if (spins) {
                pitch = (rotation_.x *
                                 compiled.burnoutRollover.Evaluate(speedKmh) +
                         rotation_.y * 0.0f) +
                        rotation_.z * 0.0f;
            }
        }
        if (IsLateral || IsPlain ||
            FV_LIKELY(!(touchCount == WheelCount &&
                        (kinds & MaterialKind_NotDirt) == 0u &&
                        speedZ > DirtSlideSpeedGate))) {
            for (std::size_t index = 0u; index < WheelCount; ++index) {
                force = (force + suspensionForces[index]) + sideForces[index];
                torque = torque + suspensionTorques[index];
                if (tilts) {
                    torque = torque + tiltTorques[index];
                }
            }
            const int zeros = zerosOf(torque);
            if (MayBurnOut
                        ? spins || (zeros & minusZeros()) != 0
                        : FV_UNLIKELY(zeros != 0) &&
                                  (zeros & minusZeros()) != 0) {
                if constexpr (IsPlain) {
                    return false;
                }
                zerosCount = true;
                ExactTorques exact(*this, byAxes(), pressure, pushForce,
                                   touching);
                if constexpr (IsLateral) {
                    Vector tilt[4];
                    Turned({tiltX, tiltZ, _mm_setzero_ps()}, tilt);
                    for (std::size_t index = 0u; index < WheelCount; ++index) {
                        exact.tilt[index] =
                                (rotation_.x * tilt[index].RepeatX() +
                                 rotation_.y * 0.0f) +
                                rotation_.z * tilt[index].RepeatY();
                    }
                }
                torque = firstTorque;
                for (std::size_t index = 0u; index < WheelCount; ++index) {
                    if ((touching & (1u << index)) != 0u) {
                        torque = (torque + exact.suspension[index]) +
                                 exact.tilt[index];
                        if constexpr (MayBurnOut) {
                            if (spins) {
                                torque = torque + pitch;
                            }
                        }
                    }
                }
            }
            if constexpr (IsPlain) {
                leave();
                slipping_ = (wasSlippingBits & ~touching) | nowSlippingBits;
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
            Vector slideTorques[WheelCount];
            if (slides) {
                GmVec3 linearSpeed;
                speed.Store(linearSpeed);
                const CSceneVehicleCar::DirtSlideForces slideForces =
                        car.BuildDirtSlideForces(
                                &tuning, linearSpeed,
                                SceneVehicleMath::NormalizeOr(
                                        linearSpeed, GmVec3{0.0f, 0.0f, 1.0f},
                                        VectorEpsilonSquared));
                // Neither pushes upwards. Two numbers by themselves, as they were
                // written one by one a moment ago.
                slides3[0] = Vector::Of(slideForces.front.x, 0.0f,
                                        slideForces.front.z);
                slides3[1] = Vector::Of(slideForces.rear.x, 0.0f,
                                        slideForces.rear.z);
                worldSlides[0] = rotation_.Transform(slides3[0]);
                worldSlides[1] = rotation_.Transform(slides3[1]);
                if constexpr (!IsWide) {
                    Turned(lever, levers);
                }
                for (std::size_t index = 0u; index < WheelCount; ++index) {
                    slideTorques[index] =
                            Cross(levers[index], worldSlides[index / 2u]);
                }
            }
            // The later wheels still are as in the last step.
            const auto slippingAt = [&](std::size_t index) noexcept {
                const std::uint32_t done = (2u << index) - 1u;
                return (nowSlippingBits & done) | (wasSlippingBits & ~done);
            };
            const auto sumOf = [&](const Vector (&suspensions)[WheelCount],
                                   const Vector (&tilted)[WheelCount]) noexcept {
                Vector sum = firstTorque;
                for (std::size_t index = 0u; index < WheelCount; ++index) {
                    sum = (sum + suspensions[index]) + tilted[index];
                    if constexpr (MayBurnOut) {
                        if (spins) {
                            sum = sum + pitch;
                        }
                    }
                    if (slides) {
                        const std::uint32_t slipping = slippingAt(index);
                        for (std::size_t other = 0u; other < WheelCount;
                             ++other) {
                            if ((slipping & (1u << other)) != 0u) {
                                sum = sum + slideTorques[other];
                            }
                        }
                    }
                }
                return sum;
            };
            torque = sumOf(suspensionTorques, tiltTorques);
            if (FV_UNLIKELY((MayBurnOut && spins) ||
                            (zerosOf(torque) & minusZeros()) != 0)) {
                zerosCount = true;
                const ExactTorques exact(*this, byAxes(), pressure, pushForce,
                                         touching);
                torque = sumOf(exact.suspension, exact.tilt);
            }
            for (std::size_t index = 0u; index < WheelCount; ++index) {
                force = force + suspensionForces[index];
                feedback = feedback + pressures[index];
                if (brakes) {
                    force = force + worldSlowdown;
                    feedback = feedback + slowdown;
                }
                if (slides) {
                    const std::uint32_t slipping = slippingAt(index);
                    for (std::size_t other = 0u; other < WheelCount; ++other) {
                        if ((slipping & (1u << other)) != 0u) {
                            force = force + worldSlides[other / 2u];
                            feedback = feedback + slides3[other / 2u];
                        }
                    }
                }
                force = force + sideForces[index];
                feedback = feedback + sideLocals[index];
            }
        }

        if constexpr (IsLateral) {
            opposingForce = DriveLateral(
                    {speed, spin, zoneForce, ground, maxSideFriction, slopeB,
                     atSpeed.each[1], atSpeed.each[2], atSpeed.each[3],
                     nowSlippingBits != 0u, zerosCount},
                    force, torque, feedback);
        } else {
        // ApplyModel6GroundForces.
        GmVec3 linearSpeed;
        speed.Store(linearSpeed);
        if constexpr (MayBurnOut) {
            if (!freewheels && brake > LowSpeedGateThreshold) {
                if (gas < LowSpeedGateThreshold && spins) {
                    car.gearedDrive.burnoutExitStartTick = tick_;
                    car.gearedDrive.burnoutPhase =
                            CSceneVehicleCarBurnoutPhase_ExitFade;
                }
                TryEnterForwardBurnout(linearSpeed,
                                       {normalX, normalY, normalZ});
            }
        }
        if constexpr (!IsPlain) {
            car.UpdateGearDirection(linearSpeed);
        }
        const bool reverse = !IsPlain && car.engine.useLowSpeedGateB;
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
            if (speedSquared >= shape_.assistFullSquare) {
                assist = 1.0f;
            } else if (!(speedSquared < shape_.assistLeastSquare)) {
                assist = OptimizedCpuVehicleMath::Sine(
                        (VehicleSqrt(speedSquared) /
                         tuning.steering.assistFullSpeed) *
                        SceneVehicleMath::HalfPi);
            }
        }
        const float steerAssist = assist * steering * atSpeed.each[1];
        const float turningAssist = reverse ? -steerAssist : steerAssist;
        // The two axles, each in the lanes of its wheels.
        const __m128 halfTracks = _mm_xor_ps(
                All(car.gearedDrive.wheelLongitudinalSpan * 0.5f),
                _mm_andnot_ps(front, signs));
        __m128 axleSides =
                Mul(All(halfLateral),
                    Add(All(speedX), Mul(spin.RepeatY().lanes, halfTracks)));
        const __m128 requests = _mm_andnot_ps(signs, axleSides);
        const __m128 sideLimits = All(sideLimit);
        const __m128 axlesSlip = _mm_cmplt_ps(sideLimits, requests);
        if (_mm_movemask_ps(axlesSlip) != 0) {
            slips = true;
            // SignOfDriveSideForce is the sign bit's one or minus one.
            const __m128 capped = _mm_xor_ps(
                    Add(Mul(All(1.0f - drive.driveSideFrictionSlipBlend),
                            sideLimits),
                        Mul(All(drive.driveSideFrictionSlipBlend), requests)),
                    _mm_and_ps(axleSides, signs));
            axleSides = Pick(axlesSlip, capped, axleSides);
        }
        const float slippingAssist =
                turningAssist * drive.slippingSteerTorqueScale;
        const __m128 yaws =
                Mul(Sub(Mul(All(drive.sideForceToDriveTorqueScale), axleSides),
                        _mm_and_ps(front, Pick(MaskOf(slipping_),
                                               All(slippingAssist),
                                               All(turningAssist)))),
                    halfTracks);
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
            Lanes limited;
            Lanes requested;
            limited.all = _mm_and_ps(axlesSlip, sideLimits);
            requested.all = _mm_and_ps(axlesSlip, requests);
            float limitTotal = 0.0f;
            float requestedTotal = 0.0f;
            for (std::size_t index = 0u; index < WheelCount; ++index) {
                limitTotal += limited.each[index];
                requestedTotal += requested.each[index];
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
                !IsPlain && car.turbo.type !=
                                    CSceneVehicleCar::ETurboType_Inactive
                ? gearAcceleration * car.turbo.impulseScale
                : 0.0f;
        float acceleration = 0.0f;
        if (IsPlain || car.gearedDrive.engineState !=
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
        float exitAcceleration = 0.0f;
        float driveFade = 1.0f;
        if constexpr (MayBurnOut) {
            if (car.gearedDrive.burnoutPhase !=
                CSceneVehicleCarBurnoutPhase_Inactive) {
                exitAcceleration = car.BurnoutExitAcceleration(&tuning, tick_);
                driveFade = car.BurnoutDriveFade(&tuning, tick_);
            }
        }
        // Without brake and turbo only zeros are left out. The sum of the gas'
        // share and any of them, and the zero before all, are the same here.
        const float driveForce = IsPlain
                ? 0.0f + gas * groundY * acceleration - steeringSlowdown
                : FV_UNLIKELY(freewheels)
                ? turboForce
                : exitAcceleration +
                driveFade * (turboForce +
                        (gas * groundY +
                         (reverse ? -1.0f : 0.0f) * groundY * brake) *
                                acceleration) -
                steeringSlowdown;

        // ComputeOpposingLongitudinalForce.
        if (!IsPlain && speedZ > 0.0f) {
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
        } else if (MayBurnOut && speedZ < 0.0f &&
                   gas > LowSpeedGateThreshold) {
            car.TryEnterReverseBurnout(&tuning, linearSpeed, driveForce,
                                       rotation_.y.Y(), tick_);
            opposingForce =
                    (drive.forwardAccelBase -
                     drive.forwardAccelSpeedCoef * speedZ) *
                    gas * shape_.slipPenalty[CountOf(slipping_)];
            const float cap = groundZ *
                    (nowSlippingBits != 0u
                             ? drive.forwardAccelCapWhenSlippingReverse
                             : drive.forwardAccelCapReverse);
            if (cap < opposingForce) {
                opposingForce = cap;
                slipping_ = 15u;
                slips = true;
            }
        }

        float netForce = IsPlain ? driveForce
                                 : driveForce - SignNonNegative(speedZ) *
                                                        opposingForce;
        if (speedZ > tuning.engineSpeedNorm * groundX) {
            netForce = !(netForce < 0.0f) ? -drive.speedLimitForce
                                          : netForce - drive.speedLimitForce;
        }
        if (!IsPlain &&
            speedZ < -drive.transmission.reverseSpeedNorm * groundX) {
            netForce = !(netForce > 0.0f) ? drive.speedLimitForce
                                          : netForce + drive.speedLimitForce;
        }
        const float forward = netForce * slopeB;
        const float pulled = (-drive.forceZScale * zoneForce.Z()) /
                             airResponse.groundedSolidFeedback1;
        force = (force + rotation_.z * forward) + rotation_.z * pulled;
        feedback = (feedback + Vector::Of(0.0f, 0.0f, forward)) +
                   Vector::Of(0.0f, 0.0f, pulled);
        }

        remember();
    } else {
        if constexpr (IsPlain) {
            leave();
        }
        // ComputeAirControl.
        Vector against = spin.Negated();
        if (refreshMemory_) {
            spin.Store(car.airControl.memoryAngular);
        } else if (static_cast<u32>(tick_ - car.airControl.memoryTick) <
                   airResponse.airControlMemoryTickWindow) {
            SteerInAir(spin, against, IsLateral);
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
        if constexpr (MayBurnOut) {
            if (!circles && car.gearedDrive.burnoutPhase ==
                                    CSceneVehicleCarBurnoutPhase_TimedSpin) {
                car.gearedDrive.burnoutExitStartTick = tick_;
                car.gearedDrive.burnoutPhase =
                        CSceneVehicleCarBurnoutPhase_ExitFade;
            }
        }
    }
    if constexpr (!IsLateral) {
        car.slipMemory.active = slips;
    }
    speed.Store(car.gearedDrive.localSpeed);
    car.lastComputeForcesTick = tick_;
    if constexpr (IsPlain) {
        car.turbo.progressRatio = 0.0f;
    } else {
        if (FV_UNLIKELY((kinds & MaterialKind_Boost) != 0u)) {
            TakeBoost();
        }
        car.UpdateTurbo(tick_);
    }
    note.surfaceFeedback = opposingForce;
    ++noteCount_;
    car.ResetPerTickContactFeedback();

    scaledForce_ =
            transposed_.Transform(force) * shape_.inverseForceDivisor;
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
    hasOddNormals_ = false;
    refreshMemory_ = false;

    // DoPreCollisionDynamic.
    if (FV_UNLIKELY(startsUntil_ != nullptr)) {
        KeepStart(dt);
    }
    const Vector angularAcceleration = inverseInertia_.Transform(torque);
    Vector position = (position_ + linear_ * dt) + correction_ * dt;
    correction_ = Vector::Zero();
    linear_ = linear_ + force * inverseMass_ * dt;
    if (FV_LIKELY(1.0e-10f < Dot(angular_, angular_))) {
        quat_ = _mm_loadu_ps(&turn.quat.w);
        rotation_ = turn.rotation;
        const Vector turnedCenter = rotation_.Transform(center_);
        position = position - (turnedCenter - turnedCenter_);
        turnedCenter_ = turnedCenter;
    }
    worldCenter_ = turnedCenter_ + position;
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
    poseWaits_ = true;
    if constexpr (!IsPlain && !IsLateral) {
        // On a slope a plain step gives up when it is half done.
        tryPlain_ = standsFlat && IsCalm(kinds, touchCount == 0u);
    }
    if constexpr (IsLateral) {
        // Most of these cars allow a square of a speed to grow by 100 only, so
        // that the bounds have to follow the speed. Along an axis with the new
        // speed a after a change c the square grows by 2 a c - c c, no more
        // than 2 / 6.5 of the limit. Three axes leave 0.07 of it: at least 7,
        // where the roundings of squares up to 3,000,000 make less than 2.
        // The lanes are those of Moving::linear.
        const __m128 most = _mm_min_ps(
                Add(_mm_andnot_ps(All(-0.0f), linear_.ZXY().lanes), All(2.0f)),
                All(1000.0f));
        linearMost_ = Vector{most};
        changeMost_ = Vector{_mm_div_ps(All(growthShare_), most)};
    }
    return true;
}

// The same operations twice: with AVX2 they need fewer moves.
FV_E019_HOT_NOINLINE bool OptimizedCpuFlatCar::StepWithSse2(const float dt) {
    return DoStep<false, false>(dt);
}
FV_E019_HOT_NOINLINE bool OptimizedCpuFlatCar::LateralStepWithSse2(
        const float dt) {
    return DoStep<true, false>(dt);
}
#if FV_FLAT_HAS_TARGETS
__attribute__((hot, noinline, target("avx2,bmi,bmi2,popcnt"))) bool
OptimizedCpuFlatCar::PlainStepWithAvx2(const float dt) {
    return DoStep<false, FV_FLAT_HAS_WIDE != 0, true>(dt);
}
__attribute__((hot, noinline, target("avx2,bmi,bmi2,popcnt"))) bool
OptimizedCpuFlatCar::StepWithAvx2(const float dt) {
    return DoStep<false, FV_FLAT_HAS_WIDE != 0>(dt);
}
#if FV_FLAT_HAS_WIDE
// Tuned so that no register of 64 bytes is used: beside those one of the three
// ports for vectors stands still, and the rest of the step needs all of them.
__attribute__((hot, noinline,
               target("avx512f,avx512vl,avx512dq,bmi,bmi2,popcnt,"
                      "tune=icelake-server"))) bool
OptimizedCpuFlatCar::StepWithAvx512(const float dt) {
    return DoStep<false, true>(dt);
}
__attribute__((hot, noinline,
               target("avx512f,avx512vl,avx512dq,bmi,bmi2,popcnt,"
                      "tune=icelake-server"))) bool
OptimizedCpuFlatCar::PlainStepWithAvx512(const float dt) {
    return DoStep<false, true, true>(dt);
}
#endif
__attribute__((hot, noinline, target("avx2,bmi,bmi2,popcnt"))) bool
OptimizedCpuFlatCar::LateralStepWithAvx2(const float dt) {
    return DoStep<true, FV_FLAT_HAS_WIDE != 0>(dt);
}
#if FV_FLAT_HAS_WIDE
__attribute__((hot, noinline,
               target("avx512f,avx512vl,avx512dq,bmi,bmi2,popcnt,"
                      "tune=icelake-server"))) bool
OptimizedCpuFlatCar::LateralStepWithAvx512(const float dt) {
    return DoStep<true, true>(dt);
}
#endif
#endif

FV_E019_NOINLINE bool OptimizedCpuFlatCar::BurnOutWithSse2(const float dt) {
    return DoStep<false, false, false, true>(dt);
}
#if FV_FLAT_HAS_TARGETS
__attribute__((noinline, target("avx2,bmi,bmi2,popcnt"))) bool
OptimizedCpuFlatCar::BurnOutWithAvx2(const float dt) {
    return DoStep<false, FV_FLAT_HAS_WIDE != 0, false, true>(dt);
}
#endif

FV_E019_NOINLINE bool OptimizedCpuFlatCar::StepOrBurnOut(const float dt) {
    if (stepForm_ != StepForm::GearedAvx512 &&
        stepForm_ != StepForm::GearedAvx2 &&
        stepForm_ != StepForm::GearedSse2) {
        return false;
    }
#if FV_FLAT_HAS_TARGETS
    if (stepForm_ != StepForm::GearedSse2) {
        return BurnOutWithAvx2(dt);
    }
#endif
    return BurnOutWithSse2(dt);
}

FV_E019_NOINLINE bool OptimizedCpuFlatCar::StepAnotherWay(const float dt) {
#if FV_FLAT_HAS_WIDE
    if (stepForm_ == StepForm::LateralAvx512) {
        return LateralStepWithAvx512(dt);
    }
#endif
#if FV_FLAT_HAS_TARGETS
    if (stepForm_ == StepForm::LateralAvx2) {
        return LateralStepWithAvx2(dt);
    }
#endif
    return stepForm_ == StepForm::GearedSse2
            ? StepWithSse2(dt)
            : LateralStepWithSse2(dt);
}

bool OptimizedCpuFlatCar::Step(const float dt) {
#if FV_FLAT_HAS_WIDE
    if (FV_LIKELY(stepForm_ == StepForm::GearedAvx512)) {
        return (tryPlain_ && PlainStepWithAvx512(dt)) ||
               StepWithAvx512(dt);
    }
#endif
#if FV_FLAT_HAS_TARGETS
    if (FV_LIKELY(stepForm_ == StepForm::GearedAvx2)) {
        return (tryPlain_ && PlainStepWithAvx2(dt)) || StepWithAvx2(dt);
    }
#endif
    return StepAnotherWay(dt);
}

// ComputeAirControl for a car that left the ground not long ago.
FV_E019_NOINLINE void OptimizedCpuFlatCar::SteerInAir(
        Vector spin, Vector &against, bool isLateral) {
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
    // The lateral model neither reads nor changes how the car pitched.
    float pitch = spinX;
    if (!isLateral) {
        if (1.0e-5f < controls.lowSpeedGateB && 0.0f < memory.x) {
            pitch = 0.0f;
        }
        memory.x = pitch;
    }
    if (strong) {
        against = against * 3.0f;
    }
    const float scaleZ =
            context_->compiledTuning_->airControlZScale.Evaluate(
                    std::fabs(spinZ));
    against = Vector::Of(against.X(), against.Y(), against.Z() * scaleZ);
    angular_ = rotation_.Transform(Vector::Of(pitch, memory.y, spinZ));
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

// Whether a car on the ground stays out of a burnout, going forwards. This asks
// before the step caps the speed: a car faster than its cap may still slow down
// to a burnout's speed.
GM_INLINE bool OptimizedCpuFlatCar::MayDrive(Vector speed) const {
    const CSceneVehicleCar::SControls &controls = car_->controls;
    if (FV_LIKELY(!(controls.lowSpeedGateA > LowSpeedGateThreshold))) {
        return true;
    }
    const CSceneVehicleCarBurnoutTuning &burnout =
            tuning_->gearedDrive.burnout;
    const float donutSpeed = burnout.donutSpeedLow < burnout.donutSpeedHigh
            ? burnout.donutSpeedHigh
            : burnout.donutSpeedLow;
    const float speedZ = speed.Z();
    return !(speedZ < 0.0f) &&
           (!(controls.lowSpeedGateB > LowSpeedGateThreshold) ||
            controls.forcedLowSpeedFriction ||
            (speedZ > donutSpeed &&
             !(car_->linearSpeedCap * car_->linearSpeedCap <
               Dot(speed, speed))));
}

// Circles are rare: the car's own methods work them out. They get what they ask
// of the objects as the step has it, for as long as this is there; what the view
// and the next step read in the objects stays as it was.
class OptimizedCpuFlatCar::ObjectsOfStep {
public:
    GM_INLINE ObjectsOfStep(OptimizedCpuFlatCar &car,
                            const OptimizedCpuWheels3 &normals)
        : car_(car), frame_(car.car_->gearedDrive.frameIso) {
        CSceneVehicleCar &object = *car.car_;
        Vector ofWheels[WheelCount];
        Turned(normals, ofWheels);
        for (std::size_t index = 0u; index < WheelCount; ++index) {
            CSceneVehicleCar::SSimulationWheel::SRealTimeState &now =
                    object.wheels[index].realTimeState;
            const std::uint32_t bit = 1u << index;
            wheels_[index] = now;
            ofWheels[index].Store(now.accumulatedContactNormal);
            now.contactPresent = (car.touching_ & bit) != 0u;
            now.damperAbsorb = car.absorb_.each[index];
            now.damperVelocity = car.velocity_.each[index];
            now.slipping = (car.slipping_ & bit) != 0u;
        }
        GmIso4 &frame = object.gearedDrive.frameIso;
        car.rotation_.x.Store(frame.rotation.basisX);
        car.rotation_.y.Store(frame.rotation.basisY);
        car.rotation_.z.Store(frame.rotation.basisZ);
        car.position_.Store(frame.translation);
    }
    GM_INLINE ~ObjectsOfStep(void) {
        CSceneVehicleCar &object = *car_.car_;
        for (std::size_t index = 0u; index < WheelCount; ++index) {
            object.wheels[index].realTimeState = wheels_[index];
        }
        object.gearedDrive.frameIso = frame_;
    }
    ObjectsOfStep(const ObjectsOfStep &) = delete;
    ObjectsOfStep &operator=(const ObjectsOfStep &) = delete;

private:
    OptimizedCpuFlatCar &car_;
    const GmIso4 frame_;
    std::array<CSceneVehicleCar::SSimulationWheel::SRealTimeState, WheelCount>
            wheels_;
};

// CSceneVehicleCar::TryEnterForwardBurnout. Only the beginning of a circle asks
// for the wheels and how they are turned.
FV_E019_NOINLINE void OptimizedCpuFlatCar::TryEnterForwardBurnout(
        const GmVec3 &linearSpeed, const OptimizedCpuWheels3 &normals) {
    CSceneVehicleCar &car = *car_;
    const CSceneVehicleCarBurnoutTuning &burnout =
            tuning_->gearedDrive.burnout;
    if (!(linearSpeed.z < burnout.donutSpeedHigh &&
          linearSpeed.z > burnout.donutSpeedLow)) {
        car.TryEnterForwardBurnout(tuning_, linearSpeed, 0.0f, rotation_.y.Y(),
                                   tick_, 1);
        return;
    }
    const ObjectsOfStep objects(*this, normals);
    car.TryEnterForwardBurnout(
            tuning_, linearSpeed,
            car.ComputeVisualSteerYaw(
                    const_cast<CSceneVehicleCarTuning *>(tuning_), linearSpeed),
            rotation_.y.Y(), tick_, 1);
}

// CSceneVehicleCar::HandleModel6CircularBurnout.
FV_E019_NOINLINE void OptimizedCpuFlatCar::TurnInCircle(
        Vector speed, Vector spin, const OptimizedCpuWheels3 &normals,
        Vector &force, Vector &torque, Vector &feedback) {
    CSceneVehicleCar &car = *car_;
    CHmsDyna::CHmsStateDyna &state = dyna_->CurrentState();
    const CHmsDyna::CHmsStateDyna stateBefore = state;
    const GmVec3 feedbackBefore = car.forceAccumulators.force;
    rotation_.x.Store(state.rotation.basisX);
    rotation_.y.Store(state.rotation.basisY);
    rotation_.z.Store(state.rotation.basisZ);
    position_.Store(state.position);
    force.Store(state.force);
    torque.Store(state.torque);
    feedback.Store(car.forceAccumulators.force);
    GmVec3 linearSpeed;
    GmVec3 angularSpeed;
    speed.Store(linearSpeed);
    spin.Store(angularSpeed);
    // Not asked for.
    const GmVec3 currentForce{};
    CSceneVehicleMaterial::SBlendableVals ground{};
    int slips = 0;
    float surfaceFeedback = 0.0f;
    {
        const ObjectsOfStep objects(*this, normals);
        const CSceneVehicleCar::LegacyForceRequest request{
                0.0f, currentForce, 1.0f, 1.0f, linearSpeed, angularSpeed,
                car.ComputeVisualSteerYaw(
                        const_cast<CSceneVehicleCarTuning *>(tuning_),
                        linearSpeed),
                touching_ != 0u, ground, slips, surfaceFeedback};
        CSceneVehicleCar::Model6ForceState ofModel;
        ofModel.tick = tick_;
        car.HandleModel6CircularBurnout(request, *tuning_, ofModel);
        std::uint32_t slipping = 0u;
        for (std::size_t index = 0u; index < WheelCount; ++index) {
            slipping |= (car.wheels[index].realTimeState.slipping ? 1u : 0u)
                    << index;
        }
        slipping_ = slipping;
    }
    force = Vector::Of(state.force);
    torque = Vector::Of(state.torque);
    feedback = Vector::Of(car.forceAccumulators.force);
    state = stateBefore;
    car.forceAccumulators.force = feedbackBefore;
}

// CSceneVehicleCar::CreateFakeContacts: a bumpy ground hits the wheels. False,
// with nothing changed, when the car may not drive on after it.
FV_E019_NOINLINE bool OptimizedCpuFlatCar::HitBumps(
        Burnouts burnouts) {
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
    if (burnouts != Burnouts::MayNotCome ||
        FV_LIKELY(MayDrive(transposed_.Transform(linear_)))) {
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

FV_E019_NOINLINE void OptimizedCpuFlatCar::MeasureBumpMasses(void) {
    const Vector normal = Vector::Of(0.0f, 1.0f, 0.0f);
    for (std::size_t index = 0u; index < WheelCount; ++index) {
        // As ApplyImpulse.
        const Vector lever =
                Vector::Of(shape_.rest[index].translation) - center_;
        const Vector angularUnit = bodyInertia_.Transform(Cross(lever, normal));
        bumpMasses_.each[index] =
                inverseMass_ + Dot(normal, Cross(angularUnit, lever));
    }
    hasBumpMasses_ = true;
}

// HitBumps for wheels that are all on the same bumpy ground, side by side. How
// hard a wheel is hit follows from the car's speed before the first of them, so
// only the last sums go from wheel to wheel. What a wheel without a hit adds is
// minus zero, which changes no number. False, with nothing changed, when
// HitBumps has to tell: for different grounds, a place far out or that is no
// number, a speed near one of an impulse's limits (as in RespondToWheel), and a
// car that may not drive on.
GM_INLINE bool OptimizedCpuFlatCar::HitBumpsTogether(std::uint32_t touching) {
    const std::uint8_t material = material_[FirstOf(touching)];
    bool isOne = plainWheels_;
    for (std::size_t index = 0u; index < WheelCount; ++index) {
        isOne = isOne && ((touching & (1u << index)) == 0u ||
                          material_[index] == material);
    }
    if (FV_UNLIKELY(!isOne)) {
        return false;
    }
    if (FV_UNLIKELY(!hasBumpMasses_)) {
        MeasureBumpMasses();
    }
    const Bumps &bumps = materials_[material].bumps;
    if (FV_UNLIKELY(!bumps.areSmall)) {
        return false;
    }
    Wheels3 place = TurnedBy(rotation_, {shape_.restX.all, shape_.restY.all,
                                         shape_.restZ.all});
    place = {Add(place.x, position_.RepeatX().lanes),
             Add(place.y, position_.RepeatY().lanes),
             Add(place.z, position_.RepeatZ().lanes)};

    // Which pixel.
    const __m128 signs = All(-0.0f);
    int isClose = 15;
    const __m128i xs = PixelsAt(place.x, bumps.periodX, bumps.perPeriodX,
                                bumps.width, isClose);
    const __m128i ys = PixelsAt(place.z, bumps.periodZ, bumps.perPeriodZ,
                                bumps.height, isClose);
    if (FV_UNLIKELY((touching & ~static_cast<std::uint32_t>(isClose)) != 0u)) {
        return false;
    }
    // None is below zero.
    const __m128i isThere = _mm_and_si128(
            _mm_castps_si128(MaskOf(touching)),
            _mm_and_si128(
                    _mm_cmplt_epi32(xs, _mm_set1_epi32(static_cast<int>(
                                                bumps.width))),
                    _mm_cmplt_epi32(ys, _mm_set1_epi32(static_cast<int>(
                                                bumps.height)))));
    // Both numbers of a place fit into 16 bits.
    alignas(16) std::int32_t offsets[WheelCount];
    _mm_store_si128(
            reinterpret_cast<__m128i *>(offsets),
            _mm_madd_epi16(_mm_and_si128(isThere,
                                         _mm_or_si128(xs, _mm_slli_epi32(ys, 16))),
                           _mm_set1_epi32(bumps.steps)));
    const auto shareAt = [&](std::size_t index) noexcept {
        return _mm_load_ss(&SharesOfPixels.of[bumps.pixels[offsets[index]]]);
    };
    const __m128 shares = _mm_and_ps(
            _mm_castsi128_ps(isThere),
            _mm_movelh_ps(_mm_unpacklo_ps(shareAt(0u), shareAt(1u)),
                          _mm_unpacklo_ps(shareAt(2u), shareAt(3u))));
    const __m128i isHit =
            _mm_castps_si128(_mm_cmplt_ps(_mm_setzero_ps(), shares));

    // How hard: a contact with a normal upwards and this speed along it.
    const float speedZ = transposed_.Transform(linear_).Z();
    const __m128 hits = _mm_min_ps(
            All(bumps.depthMax),
            Mul(Mul(shares, All(speedZ)), All(bumps.speedScale)));
    const __m128 speeds = _mm_xor_ps(hits, signs);
    const __m128 zero = _mm_setzero_ps();
    const __m128 isPushed = _mm_and_ps(_mm_castsi128_ps(isHit),
                                       _mm_cmplt_ps(speeds, zero));
    const CSceneVehicleCarTuningContactResponse &response =
            tuning_->contactResponse;
    const float strength = material == EPlugSurfaceMaterialId_Metal
            ? response.wheelContactImpulseMetal
            : response.wheelContactImpulseOther;
    const __m128 impulse =
            _mm_div_ps(Mul(All(-strength - 1.0f), speeds), bumpMasses_.all);

    // ApplyImpulse. What the normal's zeros add only counts beside a zero.
    Wheels3 push{Mul(rotation_.y.RepeatX().lanes, impulse),
                 Mul(rotation_.y.RepeatY().lanes, impulse),
                 Mul(rotation_.y.RepeatZ().lanes, impulse)};
    const __m128 hasZero = _mm_or_ps(_mm_or_ps(_mm_cmpeq_ps(push.x, zero),
                                               _mm_cmpeq_ps(push.y, zero)),
                                     _mm_cmpeq_ps(push.z, zero));
    if (FV_UNLIKELY(_mm_movemask_ps(_mm_and_ps(hasZero, isPushed)) != 0)) {
        const __m128 none = Mul(zero, impulse);
        push = TurnedBy(rotation_, {none, impulse, none});
    }
    const Wheels3 lever{Sub(place.x, worldCenter_.RepeatX().lanes),
                        Sub(place.y, worldCenter_.RepeatY().lanes),
                        Sub(place.z, worldCenter_.RepeatZ().lanes)};
    const Wheels3 spin = TurnedBy(
            inverseInertia_,
            {Sub(Mul(lever.y, push.z), Mul(lever.z, push.y)),
             Sub(Mul(lever.z, push.x), Mul(lever.x, push.z)),
             Sub(Mul(lever.x, push.y), Mul(lever.y, push.x))});
    const auto orNothing = [isPushed, signs](__m128 values) noexcept {
        return Pick(isPushed, values, signs);
    };
    const __m128 share = All(inverseMass_);
    // The fourth lanes sum up the impulses.
    __m128 changes[WheelCount] = {orNothing(Mul(push.x, share)),
                                  orNothing(Mul(push.y, share)),
                                  orNothing(Mul(push.z, share)),
                                  orNothing(impulse)};
    _MM_TRANSPOSE4_PS(changes[0], changes[1], changes[2], changes[3]);
    __m128 turns[WheelCount] = {
            orNothing(Mul(spin.x, angularScales_.RepeatX().lanes)),
            orNothing(Mul(spin.y, angularScales_.RepeatY().lanes)),
            orNothing(Mul(spin.z, angularScales_.RepeatZ().lanes)), signs};
    _MM_TRANSPOSE4_PS(turns[0], turns[1], turns[2], turns[3]);
    __m128 linear = WithoutLast(linear_.lanes).lanes;
    __m128 angular = angular_.lanes;
    // Of these the largest: the last sum is no number if any of them is not.
    __m128 mostLinear = zero;
    __m128 mostAngular = zero;
    __m128 mostChange = zero;
    for (std::size_t index = 0u; index < WheelCount; ++index) {
        linear = Add(linear, changes[index]);
        angular = Add(angular, turns[index]);
        mostChange =
                _mm_max_ps(mostChange, _mm_andnot_ps(signs, changes[index]));
        mostLinear = _mm_max_ps(mostLinear, _mm_andnot_ps(signs, linear));
        mostAngular = _mm_max_ps(mostAngular, _mm_andnot_ps(signs, angular));
    }
    const Vector linearSpeed{linear};
    // As RespondToWheel, which has them in the order z, x, y.
    mostChange =
            _mm_shuffle_ps(mostChange, mostChange, _MM_SHUFFLE(3, 1, 0, 2));
    mostLinear =
            _mm_shuffle_ps(mostLinear, mostLinear, _MM_SHUFFLE(3, 1, 0, 2));
    if (FV_UNLIKELY(!Vector::AreWithin(
                {mostChange}, changeMost_, {mostLinear}, linearMost_,
                {mostAngular}, angularMost_)) ||
        FV_UNLIKELY(!MayDrive(transposed_.Transform(linearSpeed)))) {
        return false;
    }

    linear_ = linearSpeed;
    angular_.lanes = angular;
    feedbackImpulse_.lanes = _mm_and_ps(
            _mm_shuffle_ps(linear, linear, _MM_SHUFFLE(3, 3, 3, 3)),
            _mm_castsi128_ps(_mm_setr_epi32(0, -1, 0, 0)));
    const __m128i samples = _mm_loadu_si128(
            reinterpret_cast<const __m128i *>(sampleCount_.data()));
    _mm_storeu_si128(reinterpret_cast<__m128i *>(sampleCount_.data()),
                     _mm_sub_epi32(samples, isHit));
    const __m128 upwards = _mm_setr_ps(0.0f, 1.0f, 0.0f, 0.0f);
    const __m128 each = _mm_castsi128_ps(isHit);
    const __m128 hit[WheelCount] = {_mm_shuffle_ps(each, each, 0x00),
                                    _mm_shuffle_ps(each, each, 0x55),
                                    _mm_shuffle_ps(each, each, 0xaa),
                                    _mm_shuffle_ps(each, each, 0xff)};
    for (std::size_t index = 0u; index < WheelCount; ++index) {
        normal_[index] =
                Add(normal_[index], Pick(hit[index], upwards, signs));
        point_[index] = Pick(
                hit[index], Vector::Of(shape_.rest[index].translation).lanes,
                point_[index]);
    }
    return true;
}

// CSceneVehicleCarTuning::M5GetLateralContactSlowDownFromSpeed.
FV_E019_NOINLINE float OptimizedCpuFlatCar::ContactSlowdownAt(
        float speed) const {
    const OptimizedCpuCompiledTuningCurve &curve =
            context_->compiledTuning_->contactSlowdown;
    return FV_LIKELY(!curve.IsEmpty())
            ? curve.EvaluateSpeed(speed)
            : tuning_->M5GetLateralContactSlowDownFromSpeed(speed);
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

// Mostly the car stands flat enough for both limits of its adherence. Their
// squares tell that without a root; close to a limit, and for a weight of nearly
// zero, WorkOutSlopeAdherence decides, which gives the same for a flat one.
GM_INLINE bool OptimizedCpuFlatCar::StandsFlat(Vector weight) const {
    const float x = weight.X();
    const float upward = weight.Y();
    const float z = weight.Z();
    const float upwardSquared = upward * upward;
    const float lengthSquared = (upwardSquared + x * x) + z * z;
    return lengthSquared < 1.0e30f &&
           0.9999f * upwardSquared > shape_.slopeSquare * lengthSquared;
}

// CSceneVehicleCar::GetSlopeAdherence.
FV_E019_NOINLINE void OptimizedCpuFlatCar::WorkOutSlopeAdherence(
        const CSceneVehicleCarTuning &tuning,
        Vector normal,
        float &outFirst,
        float &outSecond) {
    const float x = normal.X();
    const float upward = normal.Y();
    const float z = normal.Z();
    const float lengthSquared = (upward * upward + x * x) + z * z;
    if (!(1.0e-10f < lengthSquared)) {
        return;
    }
    const CSceneVehicleCarTuningBodyAirResponse &limits =
            tuning.bodyAirResponse;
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

// What RespondToStatic asks of a contact in a buffer.
struct OptimizedCpuFlatCar::BufferContact {
    const SHmsPhysicalCollision &collision;

    GM_INLINE CHmsCorpus *CorpusA(void) const { return collision.CorpusA(); }
    GM_INLINE CHmsCorpus *CorpusB(void) const { return collision.CorpusB(); }
    GM_INLINE const CHmsItem::SHmsCollisionGroupPair &Pair(void) const {
        return collision.CollisionGroupPair();
    }
    GM_INLINE Vector Point(void) const {
        return Vector::Of(collision.contactPoint);
    }
    GM_INLINE Vector Separation(void) const {
        return Vector::Of(collision.separation);
    }
    GM_INLINE Vector Normal(void) const {
        return Vector::Of(collision.impulseNormal);
    }
    GM_INLINE EPlugSurfaceMaterialId MaterialA(void) const {
        return collision.materialA;
    }
    GM_INLINE EPlugSurfaceMaterialId MaterialB(void) const {
        return collision.materialB;
    }
    GM_INLINE CPlugTree *TreeA(void) const { return collision.TreeA(); }
    GM_INLINE CPlugTree *TreeB(void) const { return collision.TreeB(); }
};

template <typename AnyStatic>
GM_INLINE bool OptimizedCpuFlatCar::RespondToStatic(
        const AnyStatic &collision) {
    CHmsCorpus *const a = collision.CorpusA();
    const bool sideA = a == corpus_;
    const CHmsCorpus *const peer = sideA ? collision.CorpusB() : a;
    const CHmsItem::SHmsCollisionGroupPair &pair = collision.Pair();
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

    const Vector worldPoint = collision.Point();
    const Vector worldSpeed =
            linear_ + Cross(angular_, worldPoint - worldCenter_);
    Vector worldReplacement = collision.Separation();
    if (sideA) {
        worldReplacement = worldReplacement.Negated();
    }
    Contact contact;
    contact.peer = peer;
    contact.material = sideA ? collision.MaterialB() : collision.MaterialA();
    contact.sideA = sideA;
    contact.normal = transposed_.Transform(collision.Normal());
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
    if (contact.normal.Y() < -0.75f &&
        tuning_->handlingModel == CSceneVehicleCarHandlingModel_GearedDrive) {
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

// OptimizedCpuRespondToCollision for a body that only wants to know who meets
// it, as the triggers of the race do once the race took them. Then nobody needs
// the car's state, and nothing of it changes.
bool OptimizedCpuFlatCar::OnlyNote(const SHmsPhysicalCollision &collision) {
    const CHmsItem::SHmsCollisionGroupPair &pair =
            collision.CollisionGroupPair();
    if (pair.solveImpulse) {
        return false;
    }
    CHmsCorpus *const a = collision.CorpusA();
    const bool sideA = a == corpus_;
    CHmsCorpus *const peer = sideA ? collision.CorpusB() : a;
    if (!sideA && collision.CorpusB() != corpus_) {
        return false;
    }
    const CHmsCollisionContactSide firstSide =
            pair.ContactSideForCollisionResponse(
                    a->Item()->CollisionGroupForCollisionResponse());
    const CHmsCollisionContactSide secondSide =
            CHmsItem::SHmsCollisionGroupPair::
                    OppositeContactSideForCollisionResponse(firstSide);
    if (corpus_->WantsAbsorbContactForCollisionResponse() != 0 &&
        pair.ContactHandlerEnabledForResponse(sideA ? firstSide : secondSide)) {
        return false;
    }
    if (peer->WantsAbsorbContactForCollisionResponse() == 0 ||
        !pair.ContactHandlerEnabledForResponse(sideA ? secondSide
                                                     : firstSide)) {
        return true;
    }
    CHmsPhysicalContact contact{
            peer,
            sideA ? collision.TreeB() : collision.TreeA(),
            sideA ? collision.materialB : collision.materialA,
            {0.0f, 0.0f, 0.0f},
            {0.0f, 0.0f, 0.0f},
            {0.0f, 0.0f, 0.0f},
            {0.0f, 0.0f, 0.0f},
            false,
            corpus_,
            sideA ? collision.TreeA() : collision.TreeB(),
            sideA ? collision.materialA : collision.materialB,
    };
    return peer->Item()->OnlyNoteContact(contact);
}

// A handler may do anything and sees the objects. What is only looked at stays
// noted: no handler asks for it, and none gives the car another state while the
// block is in use.
FV_E019_NOINLINE void OptimizedCpuFlatCar::RespondToOther(
        const SHmsPhysicalCollision &collision) {
    if (OnlyNote(collision)) {
        return;
    }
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

GM_INLINE bool OptimizedCpuFlatCar::IsWheel(const CPlugTree *tree) const {
    static_assert(WheelCount == 4u);
    return shape_.tree[0u] == tree || shape_.tree[1u] == tree ||
           shape_.tree[2u] == tree || shape_.tree[3u] == tree;
}

// False when the contact is not one of a wheel with a usual material. Then the
// guess stays: a wheel in a trigger meets the ground again right after it.
FV_E019_NOINLINE bool OptimizedCpuFlatCar::GuessAgain(
        u32 place, const SHmsPhysicalCollision &collision) {
    Guess &guess = guesses_[place];
    if (collision.materialB == EPlugSurfaceMaterialId_Water ||
        collision.materialB == EPlugSurfaceMaterialId_GolfBall ||
        !IsPlainPeer(collision)) {
        return false;
    }
    for (std::size_t index = 0u; index < WheelCount; ++index) {
        if (shape_.tree[index] == collision.TreeA()) {
            guess.tree = shape_.tree[index];
            guess.surface = nullptr;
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

struct OptimizedCpuFlatCar::RecordedContact {
    const SHmsPhysicalCollision &record;
    u32 place;

    GM_INLINE bool Pushes(float speedAlongNormal) const {
        return speedAlongNormal < 0.0f;
    }
    GM_INLINE u32 Place(void) const { return place; }
    // Turned, and the way out of the other body with them.
    GM_INLINE Vector Normal(const Columns &turn) const {
        return turn.Transform(Vector::Of(record.impulseNormal));
    }
    GM_INLINE Vector Replacement(const Columns &turn) const {
        return turn.Transform(Vector::Of(record.separation).Negated());
    }
    GM_INLINE Vector Point(void) const {
        return Vector::Of(record.contactPoint);
    }
    GM_INLINE bool IsAsGuessed(const Guess &guess) const {
        return record.TreeA() == guess.tree &&
               record.CorpusB() == guess.peer.corpus &&
               &record.CollisionGroupPair() == guess.peer.pair &&
               record.materialB == guess.material;
    }
    bool GuessAgain(OptimizedCpuFlatCar &car) const {
        return car.GuessAgain(place, record);
    }
};

#if FOREVERVALIDATOR_OPTIMIZED_CPU_PASS_CONTACTS
struct OptimizedCpuFlatCar::PassContact {
    OptimizedCpuPassContacts::Entry entry;
    const OptimizedCpuPacketContactOwners &owners;
    // PairsPushedAt of its packet, or nothing.
    std::uint32_t pushed = 0u;

    // Whether the contact pushes is known for sure only after all those before
    // it, and a coin toss for the processor. So first a jump asks what is known
    // from the start, and behind each of its two sides stands a test of its own
    // that nearly always goes the same way. The empty instructions keep the
    // compiler from joining the two again.
    GM_INLINE bool Pushes(float speedAlongNormal) const {
#if FV_FLAT_FORETELLS
        if (((pushed >> entry.pair) & 1u) != 0u) {
            __asm__ volatile("" : : "r"(pushed));
            if (FV_LIKELY(speedAlongNormal < 0.0f)) {
                __asm__ volatile("");
                return true;
            }
            return false;
        }
        if (FV_LIKELY(!(speedAlongNormal < 0.0f))) {
            return false;
        }
        __asm__ volatile("" : : "r"(pushed));
        return true;
#else
        return speedAlongNormal < 0.0f;
#endif
    }
    GM_INLINE u32 Place(void) const { return entry.lane; }
    GM_INLINE Vector Repeat(const float (&columns)[3u][8u],
                            std::size_t axis) const {
        return {_mm_load1_ps(&columns[axis][entry.pair])};
    }
    GM_INLINE Vector Normal(const Columns &turn) const {
        const float (&normal)[3u][8u] = entry.packet->impulseNormal;
        return (turn.x * Repeat(normal, 0u) + turn.y * Repeat(normal, 1u)) +
               turn.z * Repeat(normal, 2u);
    }
    // To turn a product's sign is to turn a factor's, and to subtract a number
    // is to add its negative, zeros and all. Only a NaN could get another sign,
    // and there is none: the pass was at a bounded place, so that all is finite
    // and far from where a product overflows.
    GM_INLINE Vector Replacement(const Columns &turn) const {
        const float (&separation)[3u][8u] = entry.packet->separation;
        return ((turn.x * Repeat(separation, 0u)).Negated() -
                turn.y * Repeat(separation, 1u)) -
               turn.z * Repeat(separation, 2u);
    }
    GM_INLINE Vector Point(void) const {
        const float (&point)[3u][8u] = entry.packet->contactPoint;
        return Vector::Of(point[0u][entry.pair], point[1u][entry.pair],
                          point[2u][entry.pair]);
    }
    GM_INLINE bool IsAsGuessed(const Guess &guess) const {
        const OptimizedCpuPassContacts::Packet &packet = *entry.packet;
        return owners.trees[entry.lane] == guess.tree &&
               packet.staticCorpus == guess.peer.corpus &&
               packet.groupPair == guess.peer.pair &&
               packet.staticSurface == guess.surface &&
               packet.localMaterials[entry.pair] >> 16u ==
                       guess.localMaterial;
    }
    FV_TICK_CALL
    FV_E019_NOINLINE bool GuessAgain(OptimizedCpuFlatCar &car) const {
        const u32 place = Place();
        if (!car.IsWheel(owners.trees[place]) ||
            !car.GuessAgain(
                    place, entry.packet->CollisionOf(entry.pair, owners))) {
            return false;
        }
        Guess &guess = car.guesses_[place];
        guess.surface = entry.packet->staticSurface;
        guess.localMaterial = entry.packet->localMaterials[entry.pair] >> 16u;
        return true;
    }
};

// One that lies in the columns or in the rows of its packet.
struct OptimizedCpuFlatCar::PassContactAnywhere {
    OptimizedCpuPassContacts::Entry entry;
    const OptimizedCpuPacketContactOwners &owners;

    GM_INLINE bool Pushes(float speedAlongNormal) const {
        return speedAlongNormal < 0.0f;
    }
    GM_INLINE u32 Place(void) const { return entry.lane; }
    GM_INLINE bool IsInRows(void) const { return entry.packet->isInRows; }
    GM_INLINE const GmCollision &Row(void) const {
        return entry.packet->RowOf(entry.pair);
    }
    // As PassContact does it.
    GM_INLINE Vector Normal(const Columns &turn) const {
        if (FV_UNLIKELY(!IsInRows())) {
            return PassContact{entry, owners}.Normal(turn);
        }
        const GmVec3 &normal = Row().impulseNormal;
        return (turn.x * Vector::Repeat(normal.x) +
                turn.y * Vector::Repeat(normal.y)) +
               turn.z * Vector::Repeat(normal.z);
    }
    GM_INLINE Vector Replacement(const Columns &turn) const {
        if (FV_UNLIKELY(!IsInRows())) {
            return PassContact{entry, owners}.Replacement(turn);
        }
        const GmVec3 &separation = Row().separation;
        return ((turn.x * Vector::Repeat(separation.x)).Negated() -
                turn.y * Vector::Repeat(separation.y)) -
               turn.z * Vector::Repeat(separation.z);
    }
    GM_INLINE Vector Point(void) const {
        return FV_LIKELY(IsInRows()) ? Vector::Of(Row().contactPoint)
                                     : PassContact{entry, owners}.Point();
    }
    GM_INLINE std::uint32_t LocalMaterial(void) const {
        return FV_LIKELY(IsInRows())
                ? Row().localMaterialB.Index()
                : entry.packet->localMaterials[entry.pair] >> 16u;
    }
    GM_INLINE bool IsAsGuessed(const Guess &guess) const {
        const OptimizedCpuPassContacts::Packet &packet = *entry.packet;
        return owners.trees[entry.lane] == guess.tree &&
               packet.staticCorpus == guess.peer.corpus &&
               packet.groupPair == guess.peer.pair &&
               packet.staticSurface == guess.surface &&
               LocalMaterial() == guess.localMaterial;
    }
    FV_TICK_CALL
    FV_E019_NOINLINE bool GuessAgain(OptimizedCpuFlatCar &car) const {
        const u32 place = Place();
        if (!car.IsWheel(owners.trees[place]) ||
            !car.GuessAgain(
                    place, entry.packet->CollisionOf(entry.pair, owners))) {
            return false;
        }
        Guess &guess = car.guesses_[place];
        guess.surface = entry.packet->staticSurface;
        guess.localMaterial = LocalMaterial();
        return true;
    }
};

// The same for what RespondToStatic asks, as CollisionOf would tell it: from
// where it lies, as what has just been written value by value would have to be
// waited for.
struct OptimizedCpuFlatCar::StaticContact {
    OptimizedCpuPassContacts::Entry entry;
    const OptimizedCpuPacketContactOwners &owners;

    GM_INLINE Vector VectorOf(const float (&columns)[3u][8u],
                              const GmVec3 GmCollision::*row) const {
        const OptimizedCpuPassContacts::Packet &packet = *entry.packet;
        return packet.isInRows
                ? Vector::Of(packet.RowOf(entry.pair).*row)
                : Vector::Of(columns[0u][entry.pair], columns[1u][entry.pair],
                             columns[2u][entry.pair]);
    }
    GM_INLINE CHmsCorpus *CorpusA(void) const { return owners.movingCorpus; }
    GM_INLINE CHmsCorpus *CorpusB(void) const {
        return entry.packet->staticCorpus;
    }
    GM_INLINE const CHmsItem::SHmsCollisionGroupPair &Pair(void) const {
        return *entry.packet->groupPair;
    }
    GM_INLINE Vector Point(void) const {
        return VectorOf(entry.packet->contactPoint, &GmCollision::contactPoint);
    }
    GM_INLINE Vector Separation(void) const {
        return VectorOf(entry.packet->separation, &GmCollision::separation);
    }
    GM_INLINE Vector Normal(void) const {
        return VectorOf(entry.packet->impulseNormal,
                        &GmCollision::impulseNormal);
    }
    GM_INLINE EPlugSurfaceMaterialId MaterialA(void) const {
        const OptimizedCpuPassContacts::Packet &packet = *entry.packet;
        return packet.isInRows
                ? packet.RowOf(entry.pair).materialA
                : static_cast<EPlugSurfaceMaterialId>(
                          packet.surfaceMaterials[entry.pair] & 0xffu);
    }
    GM_INLINE EPlugSurfaceMaterialId MaterialB(void) const {
        const OptimizedCpuPassContacts::Packet &packet = *entry.packet;
        return packet.staticSurface->SurfaceMaterialIdFromLocalIndex(
                packet.isInRows ? packet.RowOf(entry.pair).localMaterialB
                                : packet.LocalMaterialBOf(entry.pair));
    }
    GM_INLINE CPlugTree *TreeA(void) const { return owners.trees[entry.lane]; }
    GM_INLINE CPlugTree *TreeB(void) const { return entry.packet->staticTree; }
};
#endif

GM_INLINE OptimizedCpuFlatCar::Moving OptimizedCpuFlatCar::LoadMoving(
        void) {
    linearZxy_ = linear_.ZXY();
    return {angular_,
            replacementSum_,
            feedbackImpulse_,
            {rotation_.x.ZXY(), rotation_.y.ZXY(), rotation_.z.ZXY()},
            Vector::Repeat(inverseMass_),
            {Vector::Zero(), Vector::Zero()},
            nullptr,
            replacementCount_,
            0u};
}

GM_INLINE void OptimizedCpuFlatCar::StoreMoving(const Moving &moving) {
    linear_ = linearZxy_.YZX();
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
        const Vector &before, Speeds &after) const {
    const CSceneVehicleCarTuningContactResponse &response =
            tuning_->contactResponse;
    const auto square = [](Vector turned) {
        const Vector products = turned * turned;
        return (products.Y() + products.Z()) + products.X();
    };
    const float squareBefore = square(before);
    const float squareAfter = square(after.linear);
    if (squareBefore < squareAfter &&
        response.pointImpulseLinearSpeedGrowthLimitSq <
                squareAfter - squareBefore) {
        after.linear = Vector::Zero();
    }
    const float angularSquare = Dot(after.angular, after.angular);
    const float maximum = response.pointImpulseAngularSpeedMax;
    if (angularSquare > maximum * maximum) {
        after.angular = after.angular *
                Binary32::FromDouble(
                        static_cast<double>(maximum) /
                        static_cast<double>(VehicleSqrt(angularSquare)));
    }
}

// RespondToStatic for nearly all contacts there are, as
// OptimizedCpuCarStep::RespondToWheel: a wheel that stands on a body. The chain
// from a speed over an impulse to the next speed is what the time goes to. All
// else has to be little and to stand where the chain's waiting hides it. So the
// numbers on it are in all four lanes where that spares a turn of the lanes.
// It calls nothing, for the angular speed to stay in its register from contact
// to contact.
template <typename AnyContact>
GM_INLINE OptimizedCpuFlatCar::Answer OptimizedCpuFlatCar::RespondToWheel(
        const AnyContact &collision, Moving &moving) {
    constexpr float SineOfQuarterPi = 0.70710677f;
    const Vector normal = collision.Normal(transposed_);
    Vector replacement = collision.Replacement(transposed_);
    const float replacementY = replacement.Y();
    if (!(std::fabs(normal.X()) < SineOfQuarterPi) || !(replacementY > 0.0f)) {
        return Answer::IsOther;
    }
    const Guess &guess = guesses_[collision.Place()];
    if (FV_UNLIKELY(!collision.IsAsGuessed(guess))) {
        return Answer::IsUnknown;
    }

    const Vector worldPoint = collision.Point();
    Vector point = transposed_.Transform(worldPoint - position_);

    // The first cross product without its last turn: the lanes are z, x and y.
    const Vector arm = worldPoint - worldCenter_;
    const Vector worldSpeed =
            linearZxy_ + (moving.angular * arm.YZX() -
                          moving.angular.YZX() * arm);
    const Vector speed = (transposed_.x * worldSpeed.RepeatY() +
                          transposed_.y * worldSpeed.RepeatZ()) +
                         transposed_.z * worldSpeed.RepeatX();
    const Vector products = normal * speed;
    const Vector productsX = products.RepeatX();
    const Vector productsZ = products.RepeatZ();
    Vector speedAlongNormal = (productsX + products.RepeatY()) + productsZ;

    float &impact = normal.Y() > 0.2f ? *guess.impact
                                      : car_->contacts.bodyImpactBucket;
    impact = impact + std::fabs(speedAlongNormal.X());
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

    if (!collision.Pushes(speedAlongNormal.X())) {
        return Answer::IsGiven;
    }
    const Vector normalY = normal.RepeatY();
    if (springs) {
        // ApplyFollowAbsorbImpulse: the suspension takes the vertical part. Of
        // the product with the normal only the second summand is another one.
        const Vector verticalSpeed = normalY * speedAlongNormal;
        if (verticalSpeed.X() < 0.0f) {
            speedAlongNormal =
                    (productsX +
                     normalY * (speed.RepeatY() - verticalSpeed)) +
                    productsZ;
            if (!(speedAlongNormal.X() < 0.0f)) {
                return Answer::IsGiven;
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
    const Vector strength{
            _mm_div_ps((speedAlongNormal * guess.restitution).lanes,
                       All(effectiveInverseMass))};
    moving.impulses = normal * strength + moving.impulses;
    // The lanes are z, x and y again.
    const Vector worldImpulse =
            (moving.rotationZxy.x * (normal.RepeatX() * strength) +
             moving.rotationZxy.y * (normalY * strength)) +
            moving.rotationZxy.z * (normal.RepeatZ() * strength);
    const Vector worldLever =
            (rotation_.Transform(point) + position_) - worldCenter_;

    const Vector change = worldImpulse * moving.inverseMasses;
    const Vector linear = linearZxy_ + change;
    const Vector torque = worldLever.YZX() * worldImpulse -
                          worldLever.ZXY() * worldImpulse.ZXY();
    const Vector angular = moving.angular +
                           inverseInertia_.Transform(torque) * angularScales_;
    if (FV_UNLIKELY(!Vector::AreWithin(change, changeMost_, linear, linearMost_,
                                       angular, angularMost_))) {
        moving.wanted = {linear, angular};
        return Answer::IsPastLimits;
    }
    linearZxy_ = linear;
    moving.angular = angular;
    return Answer::IsGiven;
}

// Of the contacts in this order from one on, as many as are plain ones of
// wheels: the first that is not one, or the count.
template <typename ContactAt>
GM_INLINE u32 OptimizedCpuFlatCar::AnswerWheels(const ContactAt &contactAt,
                                                u32 from, u32 count) {
    // After a handler the replacements are in the objects.
    if (FV_UNLIKELY(!plainWheels_ || !replacementsSummed_)) {
        return from;
    }
    u32 answered = from;
    Moving moving = LoadMoving();
    while (answered < count) {
        const Answer answer = RespondToWheel(contactAt(answered), moving);
        if (FV_LIKELY(answer == Answer::IsGiven)) {
            ++answered;
        } else if (answer == Answer::IsPastLimits) {
            Speeds speeds = moving.wanted;
            LimitSpeeds(linearZxy_, speeds);
            linearZxy_ = speeds.linear;
            moving.angular = speeds.angular;
            ++answered;
        } else if (answer == Answer::IsOther ||
                   !contactAt(answered).GuessAgain(*this)) {
            break;
        }
    }
    StoreMoving(moving);
    return answered;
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
        if (!RespondToStatic(BufferContact{collision})) {
            RespondToOther(collision);
        }
    }
}

GM_INLINE void OptimizedCpuFlatCar::BeginAnswer(void) {
    replacementCount_ = 0u;
    pendingWaits_ = false;
    replacementSum_ = Vector::Zero().Negated();
    replacementsSummed_ = true;
}

FV_E019_HOT_NOINLINE void OptimizedCpuFlatCar::Respond(
        CHmsCollisionBuffer &collisions, bool stepsFollow) {
    BeginAnswer();
    const u32 count = collisions.PhysicalCollisionCount();
    if (FV_UNLIKELY(count > MaximumShortSort)) {
        LongOrder order;
        const unsigned char *const places = LongSortOrder(
                collisions.PhysicalCollisionAtOrNull(0u), count, order);
        if (places == nullptr) {
            collisions.SortForCollisionResponse();
        }
        RespondToRest(collisions, places, 0u, count);
    } else if (count != 0u) {
        static_assert(MaximumShortSort <=
                      std::tuple_size_v<decltype(guesses_)>);
        const SHmsPhysicalCollision *const first =
                collisions.PhysicalCollisionAtOrNull(0u);
        ShortOrder order;
        const unsigned char *const places =
                ShortSortOrder(first, count, order);
        const u32 answered = AnswerWheels(
                [first, places](u32 index) {
                    return RecordedContact{first[places[index]], places[index]};
                },
                0u, count);
        // Where one contact is another one, most of the step's are.
        if (FV_UNLIKELY(answered != count)) {
            RespondToRest(collisions, places, answered, count);
        }
    }
    EndAnswer(stepsFollow);
}

#if FOREVERVALIDATOR_OPTIMIZED_CPU_PASS_CONTACTS
// The contacts from one on that RespondToWheel does not answer, one by one, and
// those of wheels between them.
template <typename AnyContact, typename List>
FV_E019_NOINLINE void OptimizedCpuFlatCar::RespondToRestOfList(
        const List &list, const unsigned char *places, u32 from,
        const OptimizedCpuPacketContactOwners &owners) {
    const u32 count = static_cast<u32>(list.count);
    for (u32 answered = from;;) {
        const OptimizedCpuPassContacts::Entry entry =
                list.At(places[answered]);
        if (!RespondToStatic(StaticContact{entry, owners})) {
            RespondToOther(entry.packet->CollisionOf(entry.pair, owners));
        }
        if (++answered == count) {
            return;
        }
        if (!IsWheel(owners.trees[list.At(places[answered]).lane])) {
            continue;
        }
        answered = AnswerWheels(
                [&list, &owners, places](u32 index) {
                    return AnyContact{list.At(places[index]), owners};
                },
                answered, count);
        if (answered == count) {
            return;
        }
    }
}

template <typename AnyContact, typename List, typename FirstOf>
GM_INLINE bool OptimizedCpuFlatCar::RespondToList(
        const List &list,
        const FirstOf &firstOf,
        const OptimizedCpuPacketContactOwners &owners,
        bool stepsFollow) {
    const u32 count = static_cast<u32>(list.count);
    OptimizedCpuPassContacts::Order order;
    const unsigned char *places = nullptr;
    if (count != 0u) {
        places = count <= 4u ? QuickSortOrder(firstOf, count)
                             : ShortOrderOfDifferent(firstOf, count, order);
        // Where two are the same, the other values tell.
        if (FV_UNLIKELY(places == nullptr)) {
            places = OptimizedCpuPassContacts::OrderOf(list, order);
            if (places == nullptr) {
                return false;
            }
        }
    }
    RespondInOrder<AnyContact>(list, places, 0u, owners, stepsFollow);
    return true;
}

// By pair of a packet, whether the car as it moves before the answer goes
// against the contact's normal. A guess of what RespondToWheel finds after the
// contacts before it, right in 99 of 100: they change the speed, seldom its sign.
template <typename Packet>
GM_INLINE std::uint32_t OptimizedCpuFlatCar::PairsPushedAt(
        const Packet &packet) const {
    std::uint32_t pushed = 0u;
#if FV_FLAT_FORETELLS
    for (std::size_t first = 0u; first < 8u; first += Pairs::Count) {
        const auto at = [first](const float (&columns)[3u][8u],
                                std::size_t axis) {
            return Pairs::Load(&columns[axis][first]);
        };
        const Pairs angularX = Pairs::Repeat(angular_.X());
        const Pairs angularY = Pairs::Repeat(angular_.Y());
        const Pairs angularZ = Pairs::Repeat(angular_.Z());
        const Pairs armX =
                at(packet.contactPoint, 0u) - Pairs::Repeat(worldCenter_.X());
        const Pairs armY =
                at(packet.contactPoint, 1u) - Pairs::Repeat(worldCenter_.Y());
        const Pairs armZ =
                at(packet.contactPoint, 2u) - Pairs::Repeat(worldCenter_.Z());
        const Pairs x = Pairs::Repeat(linear_.X()) +
                        (angularY * armZ - angularZ * armY);
        const Pairs y = Pairs::Repeat(linear_.Y()) +
                        (angularZ * armX - angularX * armZ);
        const Pairs z = Pairs::Repeat(linear_.Z()) +
                        (angularX * armY - angularY * armX);
        const Pairs along = at(packet.impulseNormal, 0u) * x +
                            at(packet.impulseNormal, 1u) * y +
                            at(packet.impulseNormal, 2u) * z;
        pushed |= along.Signs() << first;
    }
#else
    (void)packet;
#endif
    return pushed;
}

template <typename AnyContact, typename List>
GM_INLINE void OptimizedCpuFlatCar::RespondInOrder(
        const List &list, const unsigned char *places, std::uint32_t pushed,
        const OptimizedCpuPacketContactOwners &owners, bool stepsFollow) {
    const u32 count = static_cast<u32>(list.count);
    static_assert(OptimizedCpuPassContacts::MaximumListed <= MaximumPending);
    // A wheel mostly stays on its material, but where it stands in the list
    // changes: here the guesses are by the shape's lane.
    static_assert(std::tuple_size_v<decltype(OptimizedCpuPacketContactOwners::
                                                      trees)> <=
                  std::tuple_size_v<decltype(guesses_)>);
    BeginAnswer();
    const u32 answered =
            count == 0u ? 0u
                        : AnswerWheels(
                                  [&](u32 index) {
                                      if constexpr (std::is_same_v<
                                                            AnyContact,
                                                            PassContact>) {
                                          return AnyContact{
                                                  list.At(places[index]),
                                                  owners, pushed};
                                      } else {
                                          return AnyContact{
                                                  list.At(places[index]),
                                                  owners};
                                      }
                                  },
                                  0u, count);
    if (FV_UNLIKELY(answered != count)) {
        RespondToRestOfList<AnyContact>(list, places, answered, owners);
    }
    EndAnswer(stepsFollow);
}

// The same with contacts of spheres among them.
template <typename List>
GM_INLINE bool OptimizedCpuFlatCar::RespondToListWithRows(
        const List &list,
        const OptimizedCpuPacketContactOwners &owners,
        bool stepsFollow) {
    return RespondToList<PassContactAnywhere>(
            list,
            [&list](u32 index) -> const float & {
                const OptimizedCpuPassContacts::Entry &entry =
                        list.entries[index];
                return entry.packet->isInRows
                        ? entry.packet->RowOf(entry.pair).contactPoint.x
                        : entry.packet->contactPoint[0u][entry.pair];
            },
            owners, stepsFollow);
}
// As RespondToPass: the same operations with what registers there are.
template <typename List>
FV_E019_HOT_NOINLINE bool OptimizedCpuFlatCar::RespondToListWithRowsWithSse2(
        const List &list, const OptimizedCpuPacketContactOwners &owners,
        bool stepsFollow) {
    return RespondToListWithRows(list, owners, stepsFollow);
}
#if FV_FLAT_HAS_TARGETS
template <typename List>
__attribute__((hot, noinline, target("avx2"))) bool
OptimizedCpuFlatCar::RespondToListWithRowsWithAvx2(
        const List &list, const OptimizedCpuPacketContactOwners &owners,
        bool stepsFollow) {
    return RespondToListWithRows(list, owners, stepsFollow);
}
template <typename List>
__attribute__((hot, noinline, target("avx2,avx512vl,avx512dq"))) bool
OptimizedCpuFlatCar::RespondToListWithRowsWithAvx512(
        const List &list, const OptimizedCpuPacketContactOwners &owners,
        bool stepsFollow) {
    return RespondToListWithRows(list, owners, stepsFollow);
}
#endif
#endif

GM_INLINE bool OptimizedCpuFlatCar::DoRespondToPass(
        const OptimizedCpuPassContacts &contacts,
        const OptimizedCpuPacketContactOwners &owners,
        bool stepsFollow) {
#if FOREVERVALIDATOR_OPTIMIZED_CPU_PASS_CONTACTS
    // How many there are and which follows from nothing before: until the
    // answer's own loop ends no jump asks.
    OptimizedCpuPassContacts::ShortList few;
    if (FV_LIKELY(contacts.ListInto(&few))) {
        alignas(16) std::array<float, 12u> first;
        const float *const all = few.packet->contactPoint[0u];
        _mm_store_ps(&first[0u], _mm_load_ps(all));
        _mm_store_ps(&first[4u], _mm_load_ps(all + 4u));
        _mm_store_ps(&first[8u],
                     _mm_set1_ps(-std::numeric_limits<float>::infinity()));
        const auto lane = [&](u32 index) {
            return _mm_load_ss(&first[few.few.pairs[index]]);
        };
        const unsigned char *const places = QuickSortOrderOf(
                _mm_movelh_ps(_mm_unpacklo_ps(lane(0u), lane(1u)),
                              _mm_unpacklo_ps(lane(2u), lane(3u))),
                static_cast<u32>(few.count));
        if (FV_LIKELY(places != nullptr)) {
            RespondInOrder<PassContact>(few, places,
                                        PairsPushedAt(*few.packet), owners,
                                        stepsFollow);
            return true;
        }
    }
    OptimizedCpuPassContacts::List list;
    if (!contacts.ListInto(&list)) {
        return false;
    }
    if (list.hasRows) {
#if FV_FLAT_HAS_TARGETS
        if (FV_LIKELY(hasAvx512_)) {
            return RespondToListWithRowsWithAvx512(list, owners, stepsFollow);
        }
        if (hasAvx2_) {
            return RespondToListWithRowsWithAvx2(list, owners, stepsFollow);
        }
#endif
        return RespondToListWithRowsWithSse2(list, owners, stepsFollow);
    }
    return RespondToList<PassContact>(
            list,
            [&list](u32 index) -> const float & {
                const OptimizedCpuPassContacts::Entry &entry =
                        list.entries[index];
                return entry.packet->contactPoint[0u][entry.pair];
            },
            owners, stepsFollow);
#else
    (void)contacts;
    (void)owners;
    (void)stepsFollow;
    return false;
#endif
}

// The same operations twice: with 32 registers nothing has to be spilled.
FV_E019_HOT_NOINLINE bool OptimizedCpuFlatCar::RespondToPassWithSse2(
        const OptimizedCpuPassContacts &contacts,
        const OptimizedCpuPacketContactOwners &owners, bool stepsFollow) {
    return DoRespondToPass(contacts, owners, stepsFollow);
}
#if FV_FLAT_HAS_TARGETS
__attribute__((hot, noinline, target("avx2,avx512vl,avx512dq"))) bool
OptimizedCpuFlatCar::RespondToPassWithAvx512(
        const OptimizedCpuPassContacts &contacts,
        const OptimizedCpuPacketContactOwners &owners, bool stepsFollow) {
    return DoRespondToPass(contacts, owners, stepsFollow);
}
#endif

bool OptimizedCpuFlatCar::RespondToPass(
        const OptimizedCpuPassContacts &contacts,
        const OptimizedCpuPacketContactOwners &owners, bool stepsFollow) {
#if FV_FLAT_HAS_TARGETS
    if (FV_LIKELY(hasAvx512_)) {
        return RespondToPassWithAvx512(contacts, owners, stepsFollow);
    }
#endif
    return RespondToPassWithSse2(contacts, owners, stepsFollow);
}

// DoPostCollisionDynamic.
GM_INLINE void OptimizedCpuFlatCar::EndAnswer(bool stepsFollow) {
    if (FV_UNLIKELY(!replacementsSummed_)) {
        StoreBody();
        dyna_->DoPostCollisionDynamic();
        position_ = Vector::Of(dyna_->CurrentState().position);
        worldCenter_ = turnedCenter_ + position_;
        return;
    }
    if (!stepsFollow && replacementCount_ <= MaximumPending) {
        KeepPending();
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
    worldCenter_ = turnedCenter_ + position_;
}

}  // namespace forevervalidator::simulation

#endif
