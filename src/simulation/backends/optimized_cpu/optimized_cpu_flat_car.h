#ifndef FOREVERVALIDATOR_OPTIMIZED_CPU_FLAT_CAR_H
#define FOREVERVALIDATOR_OPTIMIZED_CPU_FLAT_CAR_H

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>

#include "engine/core/engine_types.h"
#include "engine/core/gm_types.h"
#include "engine/game/surface_material.h"
#include "simulation/backends/optimized_cpu/optimized_cpu_branch_hints.h"
#include "simulation/backends/optimized_cpu/optimized_cpu_compiled_tuning_curve.h"
#include "simulation/backends/optimized_cpu/optimized_cpu_vector3.h"

class CSceneVehicleCar;
class CSceneVehicleCarTuning;
struct CHmsCollisionBuffer;
struct CHmsCorpus;
struct CHmsDyna;
struct CPlugPhysicalParameters;
struct CPlugSurface;
struct CPlugTree;
struct OptimizedCpuPacketContactOwners;
class OptimizedCpuPassContacts;
struct SHmsPhysicalCollision;

namespace forevervalidator::simulation {

class OptimizedCpuVehicleForceContext;

#if FOREVERVALIDATOR_INLINE_X86_BINARY32
// A vector for each wheel, by its three coordinates.
struct OptimizedCpuWheels3 {
    __m128 x;
    __m128 y;
    __m128 z;
};
#endif

// A Stadium car during one tick, as one block of numbers.
//
// The game keeps the car in many objects, and each part of a step reads some of
// them and writes others. Here the car's place, its speeds and its four wheels
// leave those objects when the tick begins and return when it ends. In between
// a step is one pass over this block: the zone's force, the engine, the wheels,
// the forces, the motion and the places, and after the search for contacts the
// answer to them. Only what the search reads is written to the objects then.
//
// It knows two of the game's handling models: the geared drive of the Stadium,
// Island, Coast and Bay cars, and the lateral one of the Snow, Desert and Rally
// cars, which has no burnouts, no slides on dirt and no water.
//
// It takes the steps of an ordinary car. Step tells before it changes anything
// that a step is another one; the caller then writes the car back with Leave,
// runs the general step and comes back with Return. Every result is the one of
// the general step, operation by operation.
struct OptimizedCpuFlatCar {
#if FOREVERVALIDATOR_INLINE_X86_BINARY32
    using Vector = OptimizedCpuVector3;
    using Columns = OptimizedCpuColumns3;

    // What the zone does to all bodies.
    struct Zone {
        GmVec3 gravity;
        bool hasGravity;
        float linearDamping;
        float angularDamping;
    };

    // Before the steps of a tick. False when the car needs the general ones.
    bool Begin(CHmsCorpus &corpus,
               const Zone &zone,
               OptimizedCpuVehicleForceContext &context);
    bool IsOn(void) const noexcept { return on_; }
    // Up to the search for contacts. False, with nothing changed, when this
    // step is not an ordinary one.
    FV_TICK_CALL bool Step(float dt);
    // The same for a step that Step has just refused, if all that is unusual
    // about it is a burnout.
    FV_TICK_CALL bool StepOrBurnOut(float dt);
    // After it.
    FV_TICK_CALL
    void Respond(CHmsCollisionBuffer &collisions, bool stepsFollow);
    // The same for the contacts of a pass that are still in its packets. False,
    // with nothing done, if they have to be merged into a buffer.
    FV_TICK_CALL
    bool RespondToPass(const OptimizedCpuPassContacts &contacts,
                       const OptimizedCpuPacketContactOwners &owners,
                       bool stepsFollow);
    // The car's place after Step.
    const Columns &Rotation(void) const noexcept { return rotation_; }
    const Vector &Position(void) const noexcept { return position_; }
    // The wheels' heights in the car then, in the order of the trees of
    // Stadium's car: the last two change places.
    __m128 WheelHeights(void) const noexcept {
        return _mm_shuffle_ps(wheelY_.all, wheelY_.all,
                              _MM_SHUFFLE(2, 3, 1, 0));
    }
    // Whether these are where the wheels' trees are, in that order.
    bool HasWheelsAt(const GmIso4 *const *places) const noexcept;
    // The number of the wheel whose tree is there, in that order; none is -1.
    int HeightOf(const GmIso4 *place) const noexcept;
    // Whether nothing but those has changed of the shapes' places since the last
    // search of the same tick said so.
    bool ShapesStay(void) const noexcept { return shapesStay_; }
    void SetShapesStay(void) noexcept { shapesStay_ = true; }
    // The same for the empty space around the car, which needs no search.
    bool ShapesStayInSpace(void) const noexcept { return shapesStayInSpace_; }
    void SetShapesStayInSpace(void) noexcept { shapesStayInSpace_ = true; }
    // Step leaves the car's place and that of the wheels' trees to itself. Who
    // reads them, and all after the last step of a tick, needs this first.
    FV_TICK_CALL void PublishPose(void);
    // Whether somebody asks for the car's place at each search for contacts
    // (CHmsDyna::ContactCheckObserver), and the call for it, after Step.
    bool IsWatched(void) const noexcept;
    void ShowContactCheck(void);
    void Leave(void);
    void Return(void);
    // After the steps of a tick that is seen: the car's objects have it all, and
    // the block goes on from there as long as nobody else changes them.
    void EndTick(void);
    // The same for a tick after which only the state view is read for sure: its
    // frame waits as the notes do, the wheels until Sync. False, with nothing
    // done, when it has to be EndTick.
    bool KeepTick(void);
    // The same between the ticks of a run.
    void Sync(void);
    // After Leave, if since then nothing but the car's frames were changed: like
    // Begin.
    bool Resume(void);
    // Between ticks that only calculate on: the objects stay as they were, but
    // for the body before a tick whose start is seen.
    void BeginRunTick(bool isSeen);
    void EndRunTick(void);
    // After it, for somebody who looks at the car's body alone.
    void ShowBody(void) {
        if (on_ && stepped_) {
            StoreBody();
        }
    }
    // Whether a contact went the general way since Begin.
    bool MetOther(void) const noexcept { return metOther_; }
    // What the car's place after a step comes from. A step's forces only change
    // the speeds, so that a step of another length from the same start takes the
    // car to a place that is known without them.
    struct StepStart {
        // Up to the last step begun before something was done.
        bool isKnown = false;
        float dt;
        // Of the steps before it, since the call of KeepStarts.
        double elapsed;
        Vector position;
        Vector linear;
        Vector angular;
        Vector correction;
        Vector turnedCenter;
        Columns rotation;
        __m128 quat;
        __m128 absorb;
        __m128 pushed;
    };
    // The coming steps keep where they start until this is done. Null ends it.
    void KeepStarts(const bool *isDone) noexcept {
        startsUntil_ = isDone;
        start_.isKnown = false;
        startElapsed_ = 0.0;
    }
    // One of the steps was not this block's.
    void LoseStart(void) noexcept {
        startsUntil_ = nullptr;
        start_.isKnown = false;
    }
    const StepStart &Start(void) const noexcept { return start_; }
    // Where such a step takes the car, for a search.
    struct Place {
        Columns rotation;
        Vector position;
        __m128 wheelHeights;

        // False at worst where it only looks like another one.
        bool IsSame(const Place &other) const noexcept {
            const auto differ = [](__m128 a, __m128 b) {
                return _mm_xor_si128(_mm_castps_si128(a), _mm_castps_si128(b));
            };
            const __m128i turned = _mm_or_si128(
                    _mm_or_si128(
                            differ(rotation.x.lanes, other.rotation.x.lanes),
                            differ(rotation.y.lanes, other.rotation.y.lanes)),
                    differ(rotation.z.lanes, other.rotation.z.lanes));
            const __m128i moved = _mm_or_si128(
                    differ(position.lanes, other.position.lanes),
                    differ(wheelHeights, other.wheelHeights));
            return _mm_movemask_epi8(_mm_cmpeq_epi32(
                           _mm_or_si128(turned, moved),
                           _mm_setzero_si128())) ==
                   0xffff;
        }
    };
    Place PlaceAfter(float dt) const;
    // Puts the wheels' trees there.
    void PutWheels(const Place &place) const;
    // Before the first of these.
    void PlaceWheelsAtRest(void) const;
    GmVec3 LinearSpeed(void) const;
    GmVec3 AngularSpeed(void) const;
    // The car or what it is made of may be another one now.
    void Forget(void) noexcept {
        shapeState_ = ShapeState::Unknown;
        Discard();
    }
    // The tick that Begin was for is over.
    void ForgetTick(void) noexcept {
        on_ = false;
        mayResume_ = false;
    }
    // The springs of the view, the turning wheels and the marks of impacts are
    // only looked at: no step reads them. The steps note what they come from,
    // and Settle works them out before somebody looks or another step writes
    // to them. Discard is for a car that gets another state as a whole.
    void Settle(void) {
        if (noteCount_ != 0u) {
            WorkOutNotes();
        }
    }
    void Discard(void) noexcept {
        noteCount_ = 0u;
        frameCount_ = 0u;
    }
    bool HasNotes(void) const noexcept { return noteCount_ != 0u; }
    // While the car is in another state for a while, its notes wait. The second
    // call brings them back.
    void SwapNotes(void) noexcept {
        std::swap(notes_, waitingNotes_);
        std::swap(noteCount_, waitingNoteCount_);
        std::swap(noteRoom_, waitingNoteRoom_);
        std::swap(firstView_, waitingFirstView_);
        std::swap(frames_, waitingFrames_);
        std::swap(frameCount_, waitingFrameCount_);
    }

private:
    static constexpr std::size_t WheelCount = 4u;
    static constexpr std::size_t MaximumMaterials = 64u;
    static constexpr std::size_t MaximumGears = 8u;
    static constexpr std::size_t MaximumPending = 32u;

    enum class ShapeState : std::uint8_t { Unknown, Usable, Unusable };
    // Which of its forms a step takes.
    enum class StepForm : std::uint8_t {
        GearedAvx512,
        GearedAvx2,
        GearedSse2,
        LateralAvx512,
        LateralAvx2,
        LateralSse2,
    };

    // One number for each wheel.
    union alignas(16) Lanes {
        __m128 all;
        float each[4];
    };

    enum MaterialKind : std::uint8_t {
        MaterialKind_Unusual = 1u,
        MaterialKind_NotDirt = 2u,
        MaterialKind_NotRamp = 4u,
        MaterialKind_Boost = 8u,
        // Not for a plain step.
        MaterialKind_NotPlain = 16u,
    };
    // The picture of a bumpy ground.
    struct Bumps {
        const std::uint8_t *pixels;
        std::ptrdiff_t toNextX;
        std::ptrdiff_t toNextY;
        std::uint32_t width;
        std::uint32_t height;
        float periodX;
        float periodZ;
        float speedScale;
        float depthMax;
        // One over the periods, a trace too large (see QuotientsWithin).
        double perPeriodX;
        double perPeriodZ;
        // toNextX and toNextY in the halves of a number.
        std::int32_t steps;
        // Whether these do for this ground.
        bool areSmall;
    };
    struct Material {
        // The four values of the first wheel's ground, by how many wheels are
        // on any.
        __m128 shared[WheelCount + 1u];
        float grip;
        std::uint8_t kind;
        // No pixels for an even ground.
        Bumps bumps;
    };

    // Four curves, each with the interval it was last read in.
    struct Curves4 {
        Lanes above;
        Lanes upTo;
        Lanes position;
        Lanes span;
        Lanes value;
        Lanes nextValue;
        const OptimizedCpuCompiledTuningCurve *source[4];
    };

    // One curve, the same way.
    struct Curve {
        const OptimizedCpuCompiledTuningCurve *source;
        OptimizedCpuCompiledTuningCurve::Piece piece;
    };
    // The inputs above one number and up to another one.
    struct Range {
        float above;
        float upTo;
    };

    // What does not change while the car stays the same.
    struct Shape {
        Lanes restX;
        Lanes restY;
        Lanes restZ;
        Lanes pointX;
        Lanes pointY;
        Lanes pointZ;
        // The same, each number four times.
        float wideX[4u * WheelCount];
        float wideY[4u * WheelCount];
        float wideZ[4u * WheelCount];
        Lanes rollingRadius;
        Lanes front;
        __m128 restLast[WheelCount];
        std::array<GmIso4, WheelCount> rest;
        std::array<CPlugTree *, WheelCount> tree;
        std::array<bool, WheelCount> isFront;
        // The wheels whose contact restarts the time of the air control.
        std::uint32_t restartsAirControl;
        float waterReach;
        // The square of the least push that tilts the car.
        float leastPush;
        float inverseForceDivisor;
        // The squares of the speeds where the steering's assistance begins and
        // where it is whole.
        float assistLeastSquare;
        float assistFullSquare;
        // A car stands flat if the square of the upward part of its weight is
        // more than this share of the whole's. Infinity if that never helps.
        float slopeSquare;
        std::array<float, MaximumGears> gearRatio;
        std::array<float, MaximumGears> upshift;
        std::array<float, MaximumGears> downshift;
        std::size_t gearCount;
        std::array<float, WheelCount + 1u> slipPenalty;
    };

    // What a step leaves for those who look at the car.
    struct Note {
        enum Marks : std::uint32_t {
            // The first four: the wheels on ground.
            Marks_Touching = 15u,
            Marks_OnRamp = 1u << 4u,
            Marks_DriveInhibited = 1u << 5u,
            Marks_FreeWheels = 1u << 6u,
            // The last step of a tick, and whether the tick has a frame.
            Marks_EndsTick = 1u << 7u,
            Marks_HasFrame = 1u << 8u,
            Marks_RefreshMemory = 1u << 9u,
            // Behind the materials: wheels on ground turn as in a burnout.
            Marks_BurnsOut = 1u << 28u,
        };
        // Each material takes six bits: the last ones of the wheels and of the
        // body before the step, and that of the wheels after the tick.
        static constexpr std::uint32_t WheelMaterial = 10u;
        static constexpr std::uint32_t BodyMaterial = 16u;
        static constexpr std::uint32_t TickMaterial = 22u;

        // The force on the springs, x and z, and the impulse.
        float force[2];
        float impulse[2];
        float dt;
        float forwardSpeed;
        float cappedSpeed;
        float steering;
        float surfaceFeedback;
        float gas;
        float brake;
        float frontImpact;
        float rearImpact;
        float bodyImpact;
        float tickSpeed;
        std::uint32_t marks;
    };
    static_assert(sizeof(Note) == 64u, "a cache line for each step");
    // As many as fill a megabyte.
    static constexpr std::size_t MaximumNotes = 16384u;
    // What a frame holds of all that.
    struct FrameView {
        float surface;
        float side;
        float forward;
        float ramp0;
        float ramp1;
        float materialSpeed;
        float materialIntensity;
        std::array<float, 4> spin;
        std::array<float, 4> steer;
    };

    // What CSceneVehicleCar::AfterContacts reads at the end of a tick, but for
    // what the notes tell.
    struct Frame {
        Columns rotation;
        Vector linear;
        Lanes absorb;
        Lanes wheelY;
        __m128 rejectedPoint[WheelCount];
        // How far the front wheels are turned.
        float steering;
        float yawDenominator;
        std::uint32_t touching;
        std::uint32_t slipping;
        std::uint32_t rejected;
        std::array<std::uint8_t, WheelCount> material;
        float engineInputMemory;
        float turboProgress;
        float steeringControl;
        float lowSpeedGateA;
        float lowSpeedGateB;
        float bodyVerticalAngle;
        float bodyHorizontalAngle;
        u32 event;
        u32 splash;
        u32 engineState;
        u32 shiftDirection;
        bool turboActive;
        bool wheelSpeedOverride;
        bool refreshMemory;
        bool hasWheelContact;
        bool noGroundFrictionGuard;
        bool hasBodyContact;
        bool bodyContactZPositive;
    };

    struct Contact {
        const CHmsCorpus *peer;
        EPlugSurfaceMaterialId material;
        bool sideA;
        Vector normal;
        Vector point;
        Vector speed;
        Vector worldSpeed;
        float speedAlongNormal;
    };

    // What the wheels stand on, for the lateral model's engine and steering.
    struct LateralGround {
        Vector speed;
        Vector spin;
        Vector zoneForce;
        __m128 material;
        float maxSideFriction;
        float slope;
        float steerTorque;
        float steerSlowdown;
        float acceleration;
        // Whether a wheel began to slip or still does.
        bool slips;
        // Whether the zeros decide about a torque's sign.
        bool zerosCount;
    };

    // How far the engine gets in a step, and whether the gear stays.
    struct EngineStep {
        float rpmScale;
        float target;
        float memory;
        std::uint32_t shifts;
        bool stays;
    };
    EngineStep FollowEngine(float dt, bool active, u32 gear) const;
    bool IsCalm(std::uint32_t kinds, bool isInAir) const;
    bool MayBePlain(std::uint32_t kinds) const;
    bool AlwaysPlain(void) const;
    // MayBurnOut is a form of the step beside those of its own cars: it also
    // knows burnouts, those in a circle apart, and driving backwards with gas.
    template <bool IsLateral, bool IsWide, bool IsPlain = false,
              bool MayBurnOut = false>
    bool DoStep(float dt);
    FV_TICK_CALL bool PlainStepWithAvx2(float dt);
    FV_TICK_CALL bool PlainStepWithAvx512(float dt);
    FV_TICK_CALL bool BurnOutWithSse2(float dt);
    FV_TICK_CALL bool BurnOutWithAvx2(float dt);
    FV_TICK_CALL bool StepWithSse2(float dt);
    FV_TICK_CALL bool StepWithAvx2(float dt);
    FV_TICK_CALL bool StepWithAvx512(float dt);
    FV_TICK_CALL bool LateralStepWithSse2(float dt);
    FV_TICK_CALL bool LateralStepWithAvx2(float dt);
    FV_TICK_CALL bool LateralStepWithAvx512(float dt);
    FV_TICK_CALL bool StepAnotherWay(float dt);
    float DriveLateral(const LateralGround &ground, Vector &force,
                       Vector &torque, Vector &feedback);
    struct ExactTorques {
        GM_INLINE ExactTorques(const OptimizedCpuFlatCar &car,
                               OptimizedCpuWheels3 lever, __m128 pressure,
                               Vector pushForce, std::uint32_t touching);
        Vector suspension[WheelCount];
        Vector tilt[WheelCount];
    };
    FV_TICK_CALL
    void WorkOut(const OptimizedCpuWheels3 &lever, __m128 pressure,
                 Vector pushForce, std::uint32_t touching,
                 ExactTorques &out) const;
    bool DoRespondToPass(const OptimizedCpuPassContacts &contacts,
                         const OptimizedCpuPacketContactOwners &owners,
                         bool stepsFollow);
    FV_TICK_CALL
    bool RespondToPassWithSse2(const OptimizedCpuPassContacts &contacts,
                               const OptimizedCpuPacketContactOwners &owners,
                               bool stepsFollow);
    FV_TICK_CALL
    bool RespondToPassWithAvx512(const OptimizedCpuPassContacts &contacts,
                                 const OptimizedCpuPacketContactOwners &owners,
                                 bool stepsFollow);
    void TurnInertia(void);
    FV_TICK_CALL void TurnAnyInertia(void);
    static float Evaluate(Curve &curve, float speed);
    bool BuildShape(void);
    void ReadWheelSizes(void);
    void ReadWheelSize(std::size_t index);
    void Load(void);
    void Store(void);
    void StoreBody(void);
    void StoreWheels(void);
    void StoreContact(std::size_t index);
    void ShowWheels(CSceneVehicleCar &car);
    void KeepWheelsOfStart(void);
    void KeepStart(float dt);
    void MoveWheels(__m128 heights) const;
    bool MayDrive(Vector speed) const;
    class ObjectsOfStep;
    void TryEnterForwardBurnout(const GmVec3 &linearSpeed,
                                const OptimizedCpuWheels3 &normals);
    void TurnInCircle(Vector speed, Vector spin,
                      const OptimizedCpuWheels3 &normals, Vector &force,
                      Vector &torque, Vector &feedback);
    // What a step on a bumpy ground has to know about burnouts.
    enum class Burnouts : std::uint8_t { DoNotExist, MayNotCome, MayBe };
    FV_TICK_CALL bool HitBumps(Burnouts burnouts);
    bool AdvanceBurnout(void);
    FV_TICK_CALL
    void IntegrateBurnoutEngine(float input, float dt, bool airborne);
    bool HitBumpsTogether(std::uint32_t touching);
    FV_TICK_CALL void MeasureBumpMasses(void);
    float ContactSlowdownAt(float speed) const;
    void CapSpeed(Vector &speed, float squared);
    void TakeBoost(void);
    void IntegrateEngine(float input, float dt, bool airborne);
    void IntegrateLateralEngine(float input, float dt, bool airborne);
    static __m128 Evaluate(Curves4 &curves, __m128 input);
    static __m128 Blend(const Curves4 &curves, __m128 input);
    __m128 EvaluateAtSpeed(float speed, float &outSpeedKmh);
    FV_TICK_CALL __m128 RelocateAtSpeed(float speedKmh);
    FV_TICK_CALL
    static __m128 Relocate(Curves4 &curves, __m128 input, int here);
    Note &NextNote(void);
    void MakeRoomForNotes(void);
    void MarkTickEnd(std::uint32_t marks, float speed);
    void WorkOutNotes(void);
    static FrameView ViewOf(const CSceneVehicleCar &car);
    void StoreFrames(void);
    // Of the tick before the last one, with the last one's, or of the last one.
    void StoreFrame(const Frame &from, const Frame *next);
    FV_TICK_CALL void SteerInAir(Vector spin, Vector &against, bool isLateral);
    static float FreeWheelSpeed(float speed, const Note &note);
    bool IsNearWater(void) const;
    bool StandsFlat(Vector weight) const;
    static void WorkOutSlopeAdherence(const CSceneVehicleCarTuning &tuning,
                                      Vector normal,
                                      float &outFirst,
                                      float &outSecond);
    struct BufferContact;
    struct StaticContact;
    template <typename AnyStatic>
    bool RespondToStatic(const AnyStatic &collision);
    bool OnlyNote(const SHmsPhysicalCollision &collision);
    void RespondToOther(const SHmsPhysicalCollision &collision);
    void Absorb(const CPlugTree *tree, const Contact &contact,
                Vector &replacement);
    void AbsorbWithWheel(std::size_t index, const Contact &contact,
                         Vector &replacement);
    void AbsorbWithBody(const Contact &contact, Vector &replacement);
    void ApplyImpulse(float restitution, float speedAlongNormal,
                      Vector normal, Vector point);
    static Vector SumWith(Vector replacement, Vector sum);
    void AddReplacement(Vector replacement);
    void WritePending(void);
    // After the last step of a tick that is seen. Until the next step only those
    // who ask for the car's objects can see the body's list.
    void KeepPending(void) noexcept { pendingWaits_ = true; }

    // A body that does not move and has no handler of its own, while the car is
    // side A.
    struct Peer {
        const CHmsCorpus *corpus;
        const void *pair;
    };
    // What the last contacts were of and with, by their places in the buffer, or
    // by lane for those of a packet: mostly it is the same again.
    struct Guess {
        // The block itself when there is no guess.
        const void *tree;
        Peer peer;
        // Where the impacts of the wheel's axle are summed.
        float *impact;
        std::uint32_t wheel;
        EPlugSurfaceMaterialId material;
        // Minus the strength of an impulse from the material, less one.
        float restitution;
        // Of a contact in a packet, what the peer and the material come from.
        const CPlugSurface *surface;
        std::uint32_t localMaterial;
    };
    struct Speeds {
        Vector linear;
        Vector angular;
    };
    // What goes from contact to contact, but for the linear speed: the next
    // contact waits for the angular one, which has to stay in a register.
    struct Moving {
        Vector angular;
        Vector replacementSum;
        Vector impulses;
        Columns rotationZxy;
        Vector inverseMasses;
        // What the last contact would make of the speeds, if it is past limits.
        Speeds wanted;
        const Guess *lastWheel;
        std::uint32_t replacementCount;
        std::uint32_t wheelContacts;
    };
    enum class Answer : std::uint8_t {
        IsGiven,
        // The impulse is, but for the speeds, which LimitSpeeds sets.
        IsPastLimits,
        // The guess for this place does not fit; nothing happened.
        IsUnknown,
        // Not one of a wheel that stands; nothing happened.
        IsOther,
    };
    void ForgetGuesses(void);
    bool IsPlainPeer(const SHmsPhysicalCollision &collision);
    FV_TICK_CALL
    bool GuessAgain(u32 place, const SHmsPhysicalCollision &collision);
    Moving LoadMoving(void);
    void StoreMoving(const Moving &moving);
    FV_TICK_CALL void LimitSpeeds(const Vector &before, Speeds &after) const;
    // A contact in the buffer, and one in a packet.
    struct RecordedContact;
    struct PassContact;
    struct PassContactAnywhere;
    void BeginAnswer(void);
    void EndAnswer(bool stepsFollow);
    template <typename AnyContact>
    Answer RespondToWheel(const AnyContact &collision, Moving &moving);
    template <typename Packet>
    std::uint32_t PairsPushedAt(const Packet &packet) const;
    // Of wheels' contacts.
    template <typename ContactAt>
    u32 AnswerWheels(const ContactAt &contactAt, u32 from, u32 count);
    template <typename AnyContact, typename List, typename FirstOf>
    bool RespondToList(const List &list, const FirstOf &firstOf,
                       const OptimizedCpuPacketContactOwners &owners,
                       bool stepsFollow);
    template <typename AnyContact, typename List>
    void RespondInOrder(const List &list, const unsigned char *places,
                        std::uint32_t pushed,
                        const OptimizedCpuPacketContactOwners &owners,
                        bool stepsFollow);
    template <typename AnyContact, typename List>
    FV_TICK_CALL
    void RespondToRestOfList(const List &list, const unsigned char *places,
                             u32 from,
                             const OptimizedCpuPacketContactOwners &owners);
    bool IsWheel(const CPlugTree *tree) const;
    template <typename List>
    FV_TICK_CALL
    bool RespondToListWithRows(const List &list,
                               const OptimizedCpuPacketContactOwners &owners,
                               bool stepsFollow);
    template <typename List>
    FV_TICK_CALL bool RespondToListWithRowsWithSse2(
            const List &list, const OptimizedCpuPacketContactOwners &owners,
            bool stepsFollow);
    template <typename List>
    FV_TICK_CALL bool RespondToListWithRowsWithAvx2(
            const List &list, const OptimizedCpuPacketContactOwners &owners,
            bool stepsFollow);
    template <typename List>
    FV_TICK_CALL bool RespondToListWithRowsWithAvx512(
            const List &list, const OptimizedCpuPacketContactOwners &owners,
            bool stepsFollow);
    FV_TICK_CALL
    void RespondToRest(CHmsCollisionBuffer &collisions,
                       const unsigned char *places, u32 from, u32 count);

    // The body.
    Vector position_;
    Vector linear_;
    Vector angular_;
    Vector force_;
    Vector torque_;
    Vector correction_;
    // The center of mass, turned as the car is; and where it is.
    Vector turnedCenter_;
    Vector worldCenter_;
    Vector center_;
    Columns rotation_;
    Columns transposed_;
    Columns inverseInertia_;
    __m128 quat_;
    // Where the step began.
    Columns startTransposed_;
    Vector startPosition_;
    // The parameters of the body and of its solid, which are the same.
    Columns bodyInertia_;
    float mass_;
    float inverseMass_;
    float forceScale_;
    float linearDampingScale_;
    float angularDampingScale_;
    float maximumAngular_;

    // The wheels.
    Lanes absorb_;
    Lanes velocity_;
    Lanes wheelY_;
    // The sum of the contact normals, and in the last lane how far a contact
    // pushed the suspension.
    __m128 normal_[WheelCount];
    __m128 point_[WheelCount];
    __m128 rejectedPoint_[WheelCount];
    std::array<Columns, WheelCount> peerTransposed_;
    std::array<const CHmsCorpus *, WheelCount> peer_;
    std::array<std::uint32_t, WheelCount> sampleCount_;
    std::array<std::uint8_t, WheelCount> material_;
    // What KeepTick wrote to the wheels last, and for how many ticks in a row it
    // was that, up to two: then the wheels have it as their previous contact,
    // too. Zero after anything else wrote there.
    std::uint32_t shownTicks_ = 0u;
    std::uint32_t shownTouching_ = 0u;
    std::uint32_t shownSlipping_ = 0u;
    std::array<std::uint8_t, WheelCount> shownMaterial_{};
    std::uint32_t touching_;
    std::uint32_t slipping_;
    std::uint32_t rejected_;
    bool refreshMemory_;

    Vector scaledForce_;
    Vector feedbackForce_;
    Vector feedbackImpulse_;
    // What feedbackForce_ still lacks upwards, wheel by wheel.
    Lanes latePressure_;
    Lanes lateSideY_;
    bool lateUpwards_ = false;
    bool inertiaIsDiagonal_ = false;
    StepForm stepForm_ = StepForm::GearedSse2;
    bool hasAvx512_ = false;
    bool hasAvx2_ = false;

    const bool *startsUntil_ = nullptr;
    double startElapsed_ = 0.0;
    StepStart start_;

    // The linear speed while the wheels' contacts are answered. The lanes are z,
    // x and y.
    Vector linearZxy_;

    // The replacements of the last contacts.
    Vector replacementSum_;
    std::uint32_t replacementCount_;
    bool replacementsSummed_;
    // Whether the body's list still lacks them.
    bool pendingWaits_ = false;
    std::array<Vector, MaximumPending> pending_;

    const CHmsCorpus *knownPeer_;
    const void *knownPair_;
    bool knownSideA_;
    // The impulse of a wheel's contact needs no more than RespondToWheel does.
    bool plainWheels_ = false;
    // The inverse mass that an impulse upwards at each wheel's rest finds, once
    // a bumpy ground has asked for it.
    bool hasBumpMasses_ = false;
    Lanes bumpMasses_;
    // How far a wheel gives way. Below all numbers when it is without limit.
    float absorbMaximum_;
    // The diagonal of the inertia and the two scales of turned speeds in one.
    Vector plainInertia_;
    Vector angularScales_;
    // Below these an impulse meets none of its limits.
    Vector changeMost_;
    Vector linearMost_;
    Vector angularMost_;
    float growthShare_;
    std::array<Guess, 8u> guesses_;
    std::array<Peer, 8u> peers_;
    std::uint32_t peerCount_ = 0u;

    CHmsCorpus *corpus_ = nullptr;
    CHmsDyna *dyna_ = nullptr;
    CSceneVehicleCar *car_ = nullptr;
    const CSceneVehicleCarTuning *tuning_ = nullptr;
    CPlugPhysicalParameters *solid_ = nullptr;
    OptimizedCpuVehicleForceContext *context_ = nullptr;
    Zone zone_;
    u32 dynamicType_ = 0u;
    u32 tick_ = 0u;
    bool plainAngularScales_ = false;
    bool on_ = false;
    // PublishPose has something to do.
    bool poseWaits_ = false;
    bool shapesStay_ = false;
    bool shapesStayInSpace_ = false;
    bool stepped_ = false;
    // Whether the body's objects have the last step already.
    bool bodyStored_ = false;
    bool mayResume_ = false;
    bool metOther_ = false;
    ShapeState shapeState_ = ShapeState::Unknown;

    std::unique_ptr<Note[]> notes_;
    std::size_t noteCount_ = 0u;
    std::size_t noteRoom_ = 0u;
    // The frame before the first note.
    FrameView firstView_;
    std::unique_ptr<Note[]> waitingNotes_;
    std::size_t waitingNoteCount_ = 0u;
    std::size_t waitingNoteRoom_ = 0u;
    FrameView waitingFirstView_;
    // The frames of the last ticks, of number n at n % 2. With none waiting the
    // car's objects have them; with one they have the frame before it.
    std::array<Frame, 2u> frames_;
    std::uint32_t frameCount_ = 0u;
    std::array<Frame, 2u> waitingFrames_;
    std::uint32_t waitingFrameCount_ = 0u;

    Shape shape_;
    // Whether the last step says that the next may be a plain one.
    bool tryPlain_ = false;
    // Whether a wheel may have got a normal elsewhere than in a pass.
    bool hasOddNormals_ = false;
    Curves4 speedCurves_;
    // Where one look tells that all four may be read.
    Range speedRange_ = {1.0f, 0.0f};
    // The lateral model reads its own two curves here.
    Curve rollover_;
    Curves4 damperCurves_;
    std::array<Material, MaximumMaterials> materials_;
    // The kinds and grips once more, for every number that a wheel may keep.
    std::array<std::uint8_t, 256u> materialKind_;
    std::array<float, 256u> materialGrip_;
#else
    void Forget(void) noexcept {}
    void KeepStarts(const bool *) noexcept {}
    void ForgetTick(void) noexcept {}
    void Settle(void) noexcept {}
    void SwapNotes(void) noexcept {}
    void Discard(void) noexcept {}
    bool HasNotes(void) const noexcept { return false; }
#endif
};

}  // namespace forevervalidator::simulation

#endif
