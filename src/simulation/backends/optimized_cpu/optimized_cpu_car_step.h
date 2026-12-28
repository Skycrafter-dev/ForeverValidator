#ifndef FOREVERVALIDATOR_OPTIMIZED_CPU_CAR_STEP_H
#define FOREVERVALIDATOR_OPTIMIZED_CPU_CAR_STEP_H

#include <array>
#include <cstddef>

#include "engine/game/surface_material.h"
#include "engine/physics/dynamics/hms_dyna.h"
#include "engine/scene/scene_vehicle_car.h"
#include "simulation/backends/optimized_cpu/optimized_cpu_vector3.h"

struct CHmsCollisionBuffer;
struct CHmsCorpus;
struct CPlugPhysicalParameters;
struct CPlugTree;
struct SHmsPhysicalCollision;

// A body's place and speeds after its integration.
struct OptimizedCpuBodyPose {
    using Vector = forevervalidator::simulation::OptimizedCpuVector3;
    using Columns = forevervalidator::simulation::OptimizedCpuColumns3;

    // The rotation the body will have after dt if nothing else turns it.
    // Calculated before the forces are, so that it is there when they are.
    struct Turn {
        GmQuat from;
        Vector angularSpeed;
        float dt;
        GmQuat quat;
        Columns rotation;
    };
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
    // Before the forces of a substep.
    void TurnEarly(float dt);
    // After them.
    void Integrate(float dt);
    // After the contacts were found.
    void Respond(CHmsCollisionBuffer &collisions);
    void Settle(void);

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

    void Load(void);
    void LoadSolid(void);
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
    bool plainAngularScales = false;

    OptimizedCpuBodyPose pose;
    Columns writeRotationTransposed;
    Columns impulseInertia;
    Vector solidCenter;
    float inverseSolidMass;

    // What ComputeSynthetizedReplacement has after the replacements so far,
    // when all of them came from here.
    Vector replacementSum;
    u32 replacementCount = 0u;
    bool replacementsSummed = false;
};

#endif
