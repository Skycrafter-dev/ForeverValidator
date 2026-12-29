#ifndef FOREVERVALIDATOR_OPTIMIZED_CPU_CAR_STEP_H
#define FOREVERVALIDATOR_OPTIMIZED_CPU_CAR_STEP_H

#include <array>
#include <cstddef>

#include "engine/game/surface_material.h"
#include "engine/physics/dynamics/hms_dyna.h"
#include "engine/scene/scene_vehicle_car.h"
#include "simulation/backends/optimized_cpu/optimized_cpu_body_turn.h"
#include "simulation/backends/optimized_cpu/optimized_cpu_branch_hints.h"
#include "simulation/backends/optimized_cpu/optimized_cpu_vector3.h"

struct CHmsCollisionBuffer;
struct CHmsCorpus;
struct CPlugPhysicalParameters;
struct CPlugTree;
struct SHmsPhysicalCollision;

// Answers one collision as the general way does, with what the objects hold.
void OptimizedCpuRespondToCollision(const SHmsPhysicalCollision &collision);

// A body's place and speeds after its integration.
struct OptimizedCpuBodyPose {
    using Vector = forevervalidator::simulation::OptimizedCpuVector3;
    using Columns = forevervalidator::simulation::OptimizedCpuColumns3;

    using Turn = forevervalidator::simulation::OptimizedCpuBodyTurn;

    Turn turn;

    Columns rotation;
    Columns rotationTransposed;
    Columns inverseInertia;
    Vector position;
    Vector worldCenter;
    Vector linear;
    Vector angular;
    float inverseMass;
};

// The substeps of a car whose contacts nobody watches, from the integration
// after the forces to the place after the contacts: what DoPreCollisionDynamic,
// ComputeCollisionResponse and DoPostCollisionDynamic do. A contact with a body
// that does not move changes the car's two speeds only, so all else is
// prepared once per substep.
struct OptimizedCpuCarStep {
    using Vector = forevervalidator::simulation::OptimizedCpuVector3;
    using Columns = forevervalidator::simulation::OptimizedCpuColumns3;

    // Before a tick. False when the body has to take the general way.
    bool Begin(CHmsCorpus &body);
    // False when a contact's handler changed that.
    bool Direct(void) const { return direct; }
    // Whether a contact went the general way since Begin was called for a run
    // of ticks: its handler may have changed more than the car's state.
    bool MetOther(void) const { return metOther; }
    void ForgetOther(void) { metOther = false; }
    // Before the forces of a substep.
    FV_TICK_CALL void TurnEarly(float dt);
    // After them.
    FV_TICK_CALL void Integrate(float dt);
    // After the contacts were found. Whether the replacements stay in the
    // body's list, which only the state after a tick shows.
    FV_TICK_CALL
    void Respond(CHmsCollisionBuffer &collisions, bool keepReplacements);
    void Settle(void);
    // After somebody was called who can change the map or the car's numbers.
    void Forget(void);
    // What the car does after a tick's contacts. An unseen tick leaves what the
    // next one replaces.
    void EndTick(bool isSeen);

    // A car that is held before the race starts loses its speeds and forces in
    // every step, so that it stays where it is with the same contacts. Nothing
    // in such a step depends on the time or on what the steps before it added
    // up, and all that it writes is the same again, but for the count and the
    // sum of the normals of each wheel's contacts. So once a tick of one step
    // has left the body to the last bit as it was, those that follow in the
    // run only have to add these.
    bool IsHeld(void) const {
        return direct && (car->integration.speedBlocked ||
                          car->integration.speedBlockedSecondary);
    }
    // After such a tick, but before EndTick, with the body as it was before.
    void NoteHeldTick(float dt,
                      const CHmsDyna::CHmsStateDyna &before,
                      const CHmsCollisionBuffer &collisions);
    bool RepeatsHeldTick(float dt) const {
        return held.isKnown && IsHeld() && held.dt == dt;
    }
    // All of the tick but EndTick.
    void RepeatHeldTick(bool isSeen);
    // Another tick than one of a held car came.
    void ForgetHeldTick(void) { held.isKnown = false; }

private:
    struct Contact {
        const CHmsCorpus *peer;
        EPlugSurfaceMaterialId material;
        Vector normal;
        Vector point;
        Vector speed;
        Vector worldSpeed;
        float speedAlongNormal;
        bool sideA;
    };

    // A body that does not move and has no handler of its own, while the car is
    // side A.
    struct Peer {
        const CHmsCorpus *corpus = nullptr;
        const void *pair = nullptr;
        // Its forward axis by its length, in the world and to the car as it
        // stood before the step.
        Vector worldForward;
        GmVec3 forward;
        CHmsCorpusId id;
        u32 step = 0u;
    };

    void Load(void);
    void LoadSolid(void);
    const Peer *FindPeer(const SHmsPhysicalCollision &collision);
    const Peer *AddPeer(const SHmsPhysicalCollision &collision);
    const Peer *TurnPeer(Peer &peer);
    bool GuessAgain(u32 place, const SHmsPhysicalCollision &collision);
    // What goes from contact to contact. The linear speed's lanes are z, x and
    // y.
    struct Moving {
        Vector linear;
        Vector angular;
        Vector replacementSum;
        Vector impulses;
    };
    Moving LoadMoving(void) const;
    void StoreMoving(const Moving &moving);
    bool RespondToWheel(const SHmsPhysicalCollision &collision,
                        u32 place,
                        Moving &moving);
    FV_TICK_CALL void RespondToRare(const SHmsPhysicalCollision &collision);
    void ListReplacements(void);
    static Vector SumWith(Vector replacement, Vector sum);
    void StoreSpeeds(void) const;
    bool RespondToStatic(const SHmsPhysicalCollision &collision);
    void RespondToOther(const SHmsPhysicalCollision &collision);
    void Absorb(CPlugTree *tree, const Contact &contact, Vector &replacement);
    void AbsorbWithWheel(CSceneVehicleCar::SSimulationWheel &wheel,
                         const Contact &contact,
                         Vector &replacement);
    void AbsorbWithBody(const Contact &contact, Vector &replacement);
    void ApplyImpulse(float restitution,
                      float speedAlongNormal,
                      Vector normal,
                      Vector point);
    void AddReplacement(Vector replacement);

    static constexpr std::size_t MaximumWheels = 8u;

    CHmsCorpus *corpus = nullptr;
    CHmsDyna *dyna = nullptr;
    CSceneVehicleCar *car = nullptr;
    const CSceneVehicleCarTuning *tuning = nullptr;
    const CPlugPhysicalParameters *solid = nullptr;
    u32 dynamicType = 0u;
    u32 wheelCount = 0u;
    std::array<const CPlugTree *, MaximumWheels> wheelTrees;
    bool direct = false;
    bool metOther = false;
    bool plainAngularScales = false;
    // The impulse of a wheel's contact needs no more than RespondToWheel does.
    bool plainWheels = false;
    bool solidLoaded = false;
    // What the last contacts were with, by their places: mostly it is the same
    // again.
    struct Guess {
        const CPlugTree *tree = nullptr;
        CSceneVehicleCar::SSimulationWheel *wheel = nullptr;
        bool isFront = false;
        EPlugSurfaceMaterialId material = EPlugSurfaceMaterialId_Concrete;
        // Minus the strength of an impulse from the material, less one.
        float restitution = 0.0f;
    };
    std::array<Guess, 8u> guesses;
    std::array<Peer, 8u> peers;
    u32 peerCount = 0u;
    u32 step = 0u;

    OptimizedCpuBodyPose pose;
    Columns impulseInertia;
    Vector solidCenter;
    // The rotation with the lanes z, x and y.
    Columns rotationZxy;
    // The diagonal of the inertia and the two scales of turned speeds in one.
    Vector plainInertia;
    Vector angularScales;
    // How far a wheel gives way. Below all numbers when it is without limit.
    float absorbMaximum;
    float inverseSolidMass;

    // What ComputeSynthetizedReplacement has after the replacements so far,
    // when all of them came from here. Before the first it is the zero that
    // nothing is changed by.
    Vector replacementSum;
    bool replacementsSummed = false;
    bool keepReplacements = false;
    // The last ones, which the body's list does not have yet.
    u32 replacementCount = 0u;
    std::array<Vector, 8u> replacements;

    // Whether all contacts of the last step were RespondToWheel's.
    bool onlyWheels = false;
    // Of its contacts in their order. Their replacements are still above.
    struct Held {
        bool isKnown = false;
        float dt = 0.0f;
        u32 count = 0u;
        std::array<CSceneVehicleCar::SSimulationWheel *, 8u> wheels{};
        std::array<Vector, 8u> normals;
    };
    Held held;
};

#endif
