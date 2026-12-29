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
#include "simulation/backends/optimized_cpu/optimized_cpu_compiled_tuning_curve.h"
#include "simulation/backends/optimized_cpu/optimized_cpu_vector3.h"

class CSceneVehicleCar;
class CSceneVehicleCarTuning;
struct CHmsCollisionBuffer;
struct CHmsCorpus;
struct CHmsDyna;
struct CPlugPhysicalParameters;
struct CPlugTree;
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
    bool Step(float dt);
    // After it.
    void Respond(CHmsCollisionBuffer &collisions, bool stepsFollow);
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
    // Whether a contact went the general way since Begin.
    bool MetOther(void) const noexcept { return metOther_; }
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

    // What does not change while the car stays the same.
    struct Shape {
        Lanes restY;
        Lanes pointX;
        Lanes pointY;
        Lanes pointZ;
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

    bool DoStep(float dt);
    bool StepWithSse2(float dt);
    bool StepWithAvx2(float dt);
    void ExactTorques(const OptimizedCpuWheels3 &lever, __m128 pressure,
                      Vector pushForce, std::uint32_t touching,
                      Vector (&suspensionTorques)[4],
                      Vector (&tiltTorques)[4]) const;
    void TurnInertia(void);
    void TurnAnyInertia(void);
    static float Evaluate(Curve &curve, float speed);
    bool BuildShape(void);
    void Load(void);
    void Store(void);
    void StoreBody(void);
    void StoreWheels(void);
    void StoreContact(std::size_t index);
    void PublishPose(void);
    bool MayDrive(float speedZ) const;
    bool HitBumps(void);
    void CapSpeed(Vector &speed, float squared);
    void TakeBoost(void);
    void IntegrateEngine(float input, float dt, bool airborne);
    static __m128 Evaluate(Curves4 &curves, __m128 input);
    static __m128 Relocate(Curves4 &curves, __m128 input);
    Note &NextNote(void);
    void MakeRoomForNotes(void);
    void MarkTickEnd(std::uint32_t marks);
    void WorkOutNotes(void);
    static FrameView ViewOf(const CSceneVehicleCar &car);
    void StoreFrames(void);
    // Of the tick before the last one, with the last one's, or of the last one.
    void StoreFrame(const Frame &from, const Frame *next);
    void SteerInAir(Vector spin, Vector &against);
    static float FreeWheelSpeed(float speed, const Note &note);
    bool IsNearWater(void) const;
    static void GetSlopeAdherence(const CSceneVehicleCarTuning &tuning,
                                  Vector normal,
                                  float &outFirst,
                                  float &outSecond);
    bool RespondToStatic(const SHmsPhysicalCollision &collision);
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

    // A body that does not move and has no handler of its own, while the car is
    // side A.
    struct Peer {
        const CHmsCorpus *corpus;
        const void *pair;
    };
    // What the last contacts were of and with, by their places in the buffer:
    // mostly it is the same again.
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
    };
    // What goes from contact to contact. The linear speed's lanes are z, x and
    // y.
    struct Moving {
        Vector linear;
        Vector angular;
        Vector replacementSum;
        Vector impulses;
        Columns rotationZxy;
        Vector inverseMasses;
        const Guess *lastWheel;
        std::uint32_t replacementCount;
        std::uint32_t wheelContacts;
    };
    void ForgetGuesses(void);
    bool IsPlainPeer(const SHmsPhysicalCollision &collision);
    bool GuessAgain(u32 place, const SHmsPhysicalCollision &collision);
    Moving LoadMoving(void) const;
    void StoreMoving(const Moving &moving);
    void LimitSpeeds(Moving &moving, Vector linear, Vector angular) const;
    bool RespondToWheel(const SHmsPhysicalCollision &collision, u32 place,
                        Moving &moving);
    void RespondToRest(CHmsCollisionBuffer &collisions,
                       const unsigned char *places, u32 from, u32 count);

    // The body.
    Vector position_;
    Vector linear_;
    Vector angular_;
    Vector force_;
    Vector torque_;
    Vector correction_;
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
    bool hasAvx2_ = false;

    // The replacements of the last contacts.
    Vector replacementSum_;
    std::uint32_t replacementCount_;
    bool replacementsSummed_;
    std::array<Vector, MaximumPending> pending_;

    const CHmsCorpus *knownPeer_;
    const void *knownPair_;
    bool knownSideA_;
    // The impulse of a wheel's contact needs no more than RespondToWheel does.
    bool plainWheels_ = false;
    // How far a wheel gives way. Below all numbers when it is without limit.
    float absorbMaximum_;
    // The diagonal of the inertia and the two scales of turned speeds in one.
    Vector plainInertia_;
    Vector angularScales_;
    // Below these an impulse meets none of its limits.
    Vector changeMost_;
    Vector linearMost_;
    Vector angularMost_;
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
    Curves4 speedCurves_;
    Curve rollover_;
    Curves4 damperCurves_;
    std::array<Material, MaximumMaterials> materials_;
#else
    void Forget(void) noexcept {}
    void ForgetTick(void) noexcept {}
    void Settle(void) noexcept {}
    void SwapNotes(void) noexcept {}
    void Discard(void) noexcept {}
    bool HasNotes(void) const noexcept { return false; }
#endif
};

}  // namespace forevervalidator::simulation

#endif
