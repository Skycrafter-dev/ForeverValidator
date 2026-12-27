// The collision response and the body's integration of OptimizedCpu: the same
// operations in the same order as collision_response.cpp, solve_impulse.cpp and
// dyna_core.cpp, without copies of the collisions and of the body's state.

#include <array>
#include <cmath>
#include <cstddef>
#include <typeinfo>
#include <vector>

#include "engine/core/binary32_math.h"
#include "engine/core/gm_types.h"
#include "engine/physics/collision/hms_collision.h"
#include "engine/physics/dynamics/hms_corpus.h"
#include "engine/physics/dynamics/hms_dyna.h"
#include "engine/physics/dynamics/hms_item.h"
#include "engine/physics/geometry/plug_surface.h"
#include "engine/physics/world/hms_zone.h"
#include "engine/scene/plug_solid.h"
#include "engine/scene/scene_vehicle_car_internal.h"
#include "simulation/backends/optimized_cpu/optimized_cpu_binary32_math.h"
#include "simulation/backends/optimized_cpu/optimized_cpu_vector3.h"

#if defined(_MSC_VER)
#define FV_NOINLINE __declspec(noinline)
#elif defined(__GNUC__) || defined(__clang__)
#define FV_NOINLINE __attribute__((noinline))
#else
#define FV_NOINLINE
#endif

namespace {

// What SHmsPhysicalCollision::CompareForCollisionResponseSort answers.
GM_INLINE int CompareCollisions(const SHmsPhysicalCollision &left,
                                const SHmsPhysicalCollision &right) {
    const auto differs = [](float a, float b, int &result) {
        if (a == b) {
            return false;
        }
        result = b < a ? -1 : 1;
        return true;
    };
    int result = 1;
    if (differs(left.contactPoint.x, right.contactPoint.x, result) ||
        differs(left.contactPoint.y, right.contactPoint.y, result) ||
        differs(left.contactPoint.z, right.contactPoint.z, result) ||
        differs(left.impulseNormal.x, right.impulseNormal.x, result) ||
        differs(left.impulseNormal.y, right.impulseNormal.y, result) ||
        differs(left.impulseNormal.z, right.impulseNormal.z, result) ||
        differs(left.separation.x, right.separation.x, result) ||
        differs(left.separation.y, right.separation.y, result) ||
        differs(left.separation.z, right.separation.z, result)) {
        return result;
    }
    return !left.sphereMergePrimary && right.sphereMergePrimary ? -1 : 1;
}

constexpr std::size_t MaximumShortSort = 8u;

// SortForCollisionResponse's order of up to MaximumShortSort collisions.
GM_INLINE void ShortSortOrder(
        CHmsCollisionBuffer &buffer,
        u32 count,
        std::array<const SHmsPhysicalCollision *, MaximumShortSort> &order) {
    if (count == 1u) {
        order[0] = buffer.PhysicalCollisionAtOrNull(0u);
        return;
    }
    // Nearly always the first coordinates all differ and tell the order.
    // Without a branch, as no two orders follow from each other.
    const SHmsPhysicalCollision *const first =
            buffer.PhysicalCollisionAtOrNull(0u);
    u32 places = 0u;
    for (u32 index = 0u; index < count; index++) {
        const float own = first[index].contactPoint.x;
        u32 place = 0u;
        for (u32 other = 0u; other < count; other++) {
            place += own < first[other].contactPoint.x ? 1u : 0u;
        }
        order[place] = first + index;
        places |= 1u << place;
    }
    if (places == (1u << count) - 1u) {
        return;
    }
    for (u32 index = 0u; index < count; index++) {
        order[index] = buffer.PhysicalCollisionAtOrNull(index);
    }
    for (u32 high = count; high-- > 1u;) {
        u32 selected = 0u;
        for (u32 cursor = 1u; cursor <= high; cursor++) {
            if (CompareCollisions(*order[cursor], *order[selected]) > 0) {
                selected = cursor;
            }
        }
        const SHmsPhysicalCollision *const last = order[selected];
        order[selected] = order[high];
        order[high] = last;
    }
}

GM_INLINE const GmMat3 &RotationOf(const CHmsCorpus &corpus) {
    const CHmsDyna *const dyna = corpus.Dynamics();
    return dyna == nullptr ? corpus.LocalLocation().rotation
                           : dyna->CurrentState().rotation;
}

GM_INLINE const GmVec3 &TranslationOf(const CHmsCorpus &corpus) {
    const CHmsDyna *const dyna = corpus.Dynamics();
    return dyna == nullptr ? corpus.LocalLocation().translation
                           : dyna->CurrentState().position;
}

GM_INLINE CHmsPhysicalContact ContactOf(
        const SHmsPhysicalCollision &collision, bool sideA) {
    CHmsCorpus *const self = sideA ? collision.CorpusA() : collision.CorpusB();
    GmVec3 normal = {0.0f, 0.0f, 0.0f};
    GmVec3 point = {0.0f, 0.0f, 0.0f};
    if (self->Item()->RequestsLocalContactPayloadForCollisionResponse()) {
        const GmMat3 &rotation = RotationOf(*self);
        normal = GmMath::TransformDirectionTranspose(
                rotation, collision.impulseNormal);
        point = GmMath::TransformDirectionTranspose(
                rotation,
                GmMath::Subtract(collision.contactPoint,
                                 TranslationOf(*self)));
    }
    return CHmsPhysicalContact{
            self,
            sideA ? collision.TreeA() : collision.TreeB(),
            sideA ? collision.materialA : collision.materialB,
            normal,
            point,
            {0.0f, 0.0f, 0.0f},
            {0.0f, 0.0f, 0.0f},
            false,
            sideA ? collision.CorpusB() : collision.CorpusA(),
            sideA ? collision.TreeB() : collision.TreeA(),
            sideA ? collision.materialB : collision.materialA,
    };
}

GM_INLINE GmVec3 SpeedAt(const CHmsCorpus &corpus, const GmVec3 &point) {
    GmVec3 speed = {0.0f, 0.0f, 0.0f};
    if (corpus.Dynamics() != nullptr) {
        corpus.Dynamics()->GetSpeed(point, speed);
    }
    return speed;
}

// CHmsCorpus::RunContactHandlerAndApplyReplacementForSolveImpulse.
GM_INLINE void RunContactHandler(CHmsCorpus &corpus,
                                 CHmsPhysicalContact &contact,
                                 GmVec3 &worldReplacement,
                                 GmVec3 &relativeSpeed,
                                 bool sideA) {
    // The handler gets values of the body's own state: its copy is only read
    // after the handler, when the stores are done.
    const GmMat3 &before = RotationOf(corpus);
    const GmMat3 rotation = before;
    contact.accepted = true;
    contact.replacement = GmMath::TransformDirectionTranspose(
            before, worldReplacement);
    contact.localRelativeSpeed = GmMath::TransformDirectionTranspose(
            before, sideA ? relativeSpeed.Negated() : relativeSpeed);

    corpus.RunAbsorbContactForCollisionResponse(&contact);

    worldReplacement =
            GmMath::TransformDirection(rotation, contact.replacement);
    contact.localRelativeSpeed = GmMath::TransformDirection(
            rotation, contact.localRelativeSpeed);
    if (sideA) {
        relativeSpeed = contact.localRelativeSpeed.Negated();
    }
}

// CHmsZoneDynamic::SolveImpulse.
GM_INLINE void SolveImpulseOnce(const SHmsPhysicalCollision &collision,
                                CHmsPhysicalContact *contactA,
                                CHmsPhysicalContact *contactB) {
    CHmsCorpus *const a = collision.CorpusA();
    CHmsCorpus *const b = collision.CorpusB();
    CHmsDyna *const dynaA = a->Dynamics();
    CHmsDyna *const dynaB = b->Dynamics();

    GmVec3 replacementA = {0.0f, 0.0f, 0.0f};
    GmVec3 replacementB = {0.0f, 0.0f, 0.0f};
    const u32 dynamicTypeA = a->Item()->DynamicTypeForSolveImpulse();
    const u32 dynamicTypeB = b->Item()->DynamicTypeForSolveImpulse();
    if (dynamicTypeB < dynamicTypeA) {
        replacementA = collision.separation.Negated();
    } else if (dynamicTypeA < dynamicTypeB) {
        replacementB = collision.separation;
    } else {
        const float massA = a->Item()->Solid()->Physical().Parameters().mass;
        const float massB = b->Item()->Solid()->Physical().Parameters().mass;
        const float invSum = 1.0f / (massB + massA);
        replacementA = GmMath::Scale(collision.separation, -massB * invSum);
        replacementB = GmMath::Scale(collision.separation, massA * invSum);
    }

    const GmVec3 speedA = SpeedAt(*a, collision.contactPoint);
    const GmVec3 speedB = SpeedAt(*b, collision.contactPoint);
    GmVec3 relativeSpeed = GmMath::Subtract(speedB, speedA);

    if (contactA != nullptr) {
        RunContactHandler(*a, *contactA, replacementA, relativeSpeed, true);
    }
    if (dynaA != nullptr) {
        dynaA->AddReplacement(replacementA);
    }
    if (contactB != nullptr) {
        RunContactHandler(*b, *contactB, replacementB, relativeSpeed, false);
    }
    if (dynaB != nullptr) {
        dynaB->AddReplacement(replacementB);
    }

    if ((contactA != nullptr && !contactA->accepted) ||
        (contactB != nullptr && !contactB->accepted) ||
        (dynaA == nullptr && dynaB == nullptr)) {
        return;
    }

    CPlugSurfaceMaterialData materialA =
            CPlugSurfaceMaterialData::ForMaterial(collision.materialA);
    const CPlugSurfaceMaterialData materialB =
            CPlugSurfaceMaterialData::ForMaterial(collision.materialB);
    const float restitution = materialA.GetRestitutionCoefWith(materialB);
    const float frictionProduct =
            materialA.frictionCoef * materialB.frictionCoef;
    SHmsPhysicalCollision state = collision;
    a->ApplyImpulseForSolveImpulse(
            dynaA, &state, speedA, restitution, frictionProduct, 0);
    state.NegateContactGeometryForBodyB();
    b->ApplyImpulseForSolveImpulse(
            dynaB, &state, speedB, restitution, frictionProduct, 1);
}

GM_INLINE void Respond(const SHmsPhysicalCollision &collision,
                       CHmsPhysicalContact *contactA,
                       CHmsPhysicalContact *contactB) {
    CHmsCorpus *const a = collision.CorpusA();
    CHmsCorpus *const b = collision.CorpusB();
    if (collision.CollisionGroupPair().solveImpulse) {
        SolveImpulseOnce(collision, contactA, contactB);
        return;
    }
    if (contactA == nullptr && contactB == nullptr) {
        return;
    }

    const GmVec3 relativeSpeed =
            GmMath::Subtract(SpeedAt(*b, collision.contactPoint),
                             SpeedAt(*a, collision.contactPoint));
    if (contactA != nullptr) {
        if (a->Item()->RequestsLocalContactPayloadForCollisionResponse()) {
            contactA->localRelativeSpeed = GmMath::TransformDirectionTranspose(
                    RotationOf(*a), relativeSpeed.Negated());
        }
        a->RunAbsorbContactForCollisionResponse(contactA);
    }
    if (contactB != nullptr) {
        if (b->Item()->RequestsLocalContactPayloadForCollisionResponse()) {
            contactB->localRelativeSpeed = GmMath::TransformDirectionTranspose(
                    RotationOf(*b), relativeSpeed);
        }
        b->RunAbsorbContactForCollisionResponse(contactB);
    }
}

void RespondWithHandlerB(const SHmsPhysicalCollision &collision,
                         bool handlesA) {
    if (handlesA) {
        CHmsPhysicalContact contactA = ContactOf(collision, true);
        CHmsPhysicalContact contactB = ContactOf(collision, false);
        Respond(collision, &contactA, &contactB);
        return;
    }
    CHmsPhysicalContact contactB = ContactOf(collision, false);
    Respond(collision, nullptr, &contactB);
}

FV_NOINLINE void RespondToCollision(const SHmsPhysicalCollision &collision) {
    CHmsCorpus *const a = collision.CorpusA();
    CHmsCorpus *const b = collision.CorpusB();
    const CHmsItem::SHmsCollisionGroupPair &pair =
            collision.CollisionGroupPair();
    const CHmsCollisionContactSide side = pair.ContactSideForCollisionResponse(
            a->Item()->CollisionGroupForCollisionResponse());
    const CHmsCollisionContactSide otherSide =
            CHmsItem::SHmsCollisionGroupPair::
                    OppositeContactSideForCollisionResponse(side);
    const bool handlesA =
            a->WantsAbsorbContactForCollisionResponse() != 0 &&
            pair.ContactHandlerEnabledForResponse(side);
    if (b->WantsAbsorbContactForCollisionResponse() != 0 &&
        pair.ContactHandlerEnabledForResponse(otherSide)) {
        RespondWithHandlerB(collision, handlesA);
        return;
    }
    if (handlesA) {
        CHmsPhysicalContact contactA = ContactOf(collision, true);
        Respond(collision, &contactA, nullptr);
        return;
    }
    Respond(collision, nullptr, nullptr);
}

}  // namespace

using forevervalidator::simulation::Cross;
using forevervalidator::simulation::Dot;
using forevervalidator::simulation::OptimizedCpuBinary32SqrtX86Sse2;
using forevervalidator::simulation::OptimizedCpuColumns3;
using forevervalidator::simulation::OptimizedCpuInverseSqrt;
using forevervalidator::simulation::OptimizedCpuVector3;
using namespace SceneVehicleCarDynamics;

// A car's answer to contacts with bodies that do not move: what SolveImpulse,
// CSceneVehicleCar::AbsorbContact and the impulse do, in one piece. A contact
// changes the body's two speeds only, so all else is prepared once.
struct OptimizedCpuCarContactAccess {
    CHmsCorpus *corpus;
    CHmsDyna *dyna;
    CSceneVehicleCar *car;
    const CSceneVehicleCarTuning *tuning;
    u32 dynamicType;
    float inverseMass;
    float inverseSolidMass;
    OptimizedCpuColumns3 rotation;
    OptimizedCpuColumns3 rotationTransposed;
    OptimizedCpuColumns3 writeRotationTransposed;
    OptimizedCpuColumns3 inverseInertia;
    OptimizedCpuColumns3 impulseInertia;
    OptimizedCpuVector3 position;
    OptimizedCpuVector3 worldCenter;
    OptimizedCpuVector3 solidCenter;
    // The body's speeds. They stay here from contact to contact.
    OptimizedCpuVector3 linear;
    OptimizedCpuVector3 angular;

    // False when the contacts have to take the general way.
    GM_INLINE bool Prepare(CHmsCorpus &body);
    // False, with nothing changed, for a contact that has to take it.
    GM_INLINE bool Respond(const SHmsPhysicalCollision &collision);
    // Before anyone else sees the body.
    GM_INLINE void StoreSpeeds(void) const {
        linear.Store(dyna->CurrentState().linearSpeed);
        angular.Store(dyna->CurrentState().angularSpeed);
    }

private:
    struct Contact {
        const CHmsCorpus *peer;
        EPlugSurfaceMaterialId material;
        OptimizedCpuVector3 normal;
        OptimizedCpuVector3 point;
        OptimizedCpuVector3 speed;
        OptimizedCpuVector3 worldSpeed;
        float speedAlongNormal;
        bool sideA;
    };

    GM_INLINE void Absorb(CPlugTree *tree,
                          const Contact &contact,
                          OptimizedCpuVector3 &replacement);
    GM_INLINE void AbsorbWithWheel(CSceneVehicleCar::SSimulationWheel &wheel,
                                   const Contact &contact,
                                   OptimizedCpuVector3 &replacement);
    void AbsorbWithBody(const Contact &contact,
                                  OptimizedCpuVector3 &replacement);
    GM_INLINE void ApplyImpulse(float restitution,
                                float speedAlongNormal,
                                OptimizedCpuVector3 normal,
                                OptimizedCpuVector3 point);
};

GM_INLINE bool OptimizedCpuCarContactAccess::Prepare(CHmsCorpus &body) {
    corpus = &body;
    dyna = body.Dynamics();
    CHmsItem *const item = body.Item();
    if (dyna == nullptr || !dyna->UsesFullAngularDynamics() ||
        item == nullptr || item->SceneMobilOwner() == nullptr ||
        item->WantsAbsorbContactCallback() == 0 ||
        !item->RequestsLocalContactPayloadForCollisionResponse() ||
        item->CorpusCount() == 0u || item->CorpusAt(0u) != corpus) {
        return false;
    }
    CSceneMobil &owner = *item->SceneMobilOwner();
    if (typeid(owner) != typeid(CSceneVehicleCar)) {
        return false;
    }
    car = static_cast<CSceneVehicleCar *>(&owner);
    if (car->HmsItem() != item || car->contactObserver_ != nullptr ||
        car->Tunings() == nullptr || item->Solid() == nullptr) {
        return false;
    }
    tuning = car->Tunings()->ActiveTuning();
    if (tuning == nullptr ||
        tuning->wheelForceMode !=
                CSceneVehicleCarWheelForceMode_FollowAbsorbWithImpulse) {
        return false;
    }

    const CPlugPhysicalParameters &solid =
            item->Solid()->Physical().Parameters();
    const CHmsDyna::CHmsStateDyna &state = dyna->CurrentState();
    dynamicType = item->DynamicTypeForSolveImpulse();
    inverseMass = dyna->InverseMass();
    inverseSolidMass = 1.0f / solid.mass;
    rotation = OptimizedCpuColumns3::Of(state.rotation);
    rotationTransposed = rotation.Transposed();
    writeRotationTransposed =
            OptimizedCpuColumns3::Of(dyna->WriteState().rotation).Transposed();
    inverseInertia = OptimizedCpuColumns3::Of(state.inverseInertiaWorld);
    impulseInertia = OptimizedCpuColumns3::Of(solid.impulseInertia);
    position = OptimizedCpuVector3::Of(state.position);
    worldCenter = rotation.Transform(OptimizedCpuVector3::Of(
                          dyna->Parameters().localCenterOfMass)) +
                  position;
    solidCenter = OptimizedCpuVector3::Of(solid.localCenterOfMass);
    linear = OptimizedCpuVector3::Of(state.linearSpeed);
    angular = OptimizedCpuVector3::Of(state.angularSpeed);
    return true;
}

GM_INLINE bool OptimizedCpuCarContactAccess::Respond(
        const SHmsPhysicalCollision &collision) {
    CHmsCorpus *const a = collision.CorpusA();
    const bool sideA = a == corpus;
    const CHmsCorpus *const peer = sideA ? collision.CorpusB() : a;
    const CHmsItem::SHmsCollisionGroupPair &pair =
            collision.CollisionGroupPair();
    if ((!sideA && collision.CorpusB() != corpus) || !pair.solveImpulse ||
        peer->Dynamics() != nullptr ||
        peer->WantsAbsorbContactForCollisionResponse() != 0 ||
        peer->Item()->DynamicTypeForSolveImpulse() >= dynamicType) {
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

    const OptimizedCpuVector3 worldPoint =
            OptimizedCpuVector3::Of(collision.contactPoint);
    const OptimizedCpuVector3 worldSpeed =
            linear + Cross(angular, worldPoint - worldCenter);
    OptimizedCpuVector3 worldReplacement =
            OptimizedCpuVector3::Of(collision.separation);
    if (sideA) {
        worldReplacement = worldReplacement.Negated();
    }

    Contact contact;
    contact.peer = peer;
    contact.material = sideA ? collision.materialB : collision.materialA;
    contact.normal = rotationTransposed.Transform(
            OptimizedCpuVector3::Of(collision.impulseNormal));
    contact.point = rotationTransposed.Transform(worldPoint - position);
    // The original has the other body's speed minus this one, turned around
    // for side A: negative zeros. A wheel only looks at sums below zero, which
    // no sign of a zero changes; the body asks for them.
    contact.speed = rotationTransposed.Transform(worldSpeed);
    contact.worldSpeed = worldSpeed;
    contact.sideA = sideA;
    contact.speedAlongNormal = Dot(contact.normal, contact.speed);
    OptimizedCpuVector3 replacement =
            rotationTransposed.Transform(worldReplacement);

    Absorb(sideA ? collision.TreeA() : collision.TreeB(), contact, replacement);

    GmVec3 pending;
    rotation.Transform(replacement).Store(pending);
    dyna->AddReplacement(pending);
    return true;
}

GM_INLINE void OptimizedCpuCarContactAccess::Absorb(
        CPlugTree *tree,
        const Contact &contact,
        OptimizedCpuVector3 &replacement) {
    if (contact.material == EPlugSurfaceMaterialId_Water ||
        contact.material == EPlugSurfaceMaterialId_GolfBall) {
        replacement = OptimizedCpuVector3::Zero();
        return;
    }

    car->airControl.refreshMemory = true;
    CSceneVehicleCar::SSimulationWheel *touching = nullptr;
    for (CSceneVehicleCar::SSimulationWheel &wheel : car->wheels) {
        if (wheel.surfaceHandler.Tree() == tree) {
            touching = &wheel;
            break;
        }
    }

    CSceneVehicleCar::SContacts &contacts = car->contacts;
    const float impact = std::fabs(contact.speedAlongNormal);
    if (touching == nullptr || !(contact.normal.Y() > 0.2f)) {
        contacts.bodyImpactBucket = contacts.bodyImpactBucket + impact;
    } else if (!IsFrontVehicleWheel(touching->axle)) {
        contacts.rearWheelImpactBucket =
                contacts.rearWheelImpactBucket + impact;
    } else {
        contacts.frontWheelImpactBucket =
                impact + contacts.frontWheelImpactBucket;
    }

    if (touching != nullptr) {
        contacts.lastWheelContactMaterial = contact.material;
        AbsorbWithWheel(*touching, contact, replacement);
        contacts.wheelContactCount++;
        return;
    }
    AbsorbWithBody(contact, replacement);
}

GM_INLINE void OptimizedCpuCarContactAccess::AbsorbWithWheel(
        CSceneVehicleCar::SSimulationWheel &wheel,
        const Contact &contact,
        OptimizedCpuVector3 &replacement) {
    constexpr float SineOfQuarterPi = 0.70710677f;
    CSceneVehicleCar::SSimulationWheel::SRealTimeState &state =
            wheel.realTimeState;
    const bool stands = std::fabs(contact.normal.X()) < SineOfQuarterPi;
    state.contactPresent = stands;
    if (stands) {
        state.contactNormalSampleCount++;
        (OptimizedCpuVector3::Of(state.accumulatedContactNormal) +
         contact.normal)
                .Store(state.accumulatedContactNormal);
        state.contactMaterial = contact.material;
    } else {
        car->contacts.lateralSlowDownContactActive = true;
        contact.point.Store(state.rejectedNormalContactPoint);
        state.rejectedNormalContact = true;
    }

    writeRotationTransposed
            .Transform(OptimizedCpuVector3::Of(
                               contact.peer->LocalLocation().rotation.basisZ) *
                       contact.peer->ForwardLength())
            .Store(state.peerZAxisInCarLocal);
    state.peerCorpusId = contact.peer->Id();
    contact.point.Store(state.latestContactPoint);

    // ApplyFollowAbsorbReplacement.
    bool replacementClampBlocked = true;
    const float replacementY = replacement.Y();
    if (replacementY > 0.0f) {
        replacementClampBlocked = false;
        float absorbed = replacementY;
        const float damperAbsorbMax =
                tuning->suspension.damperModulationMaxAbsorb;
        if (damperAbsorbMax >= -ScalarEpsilon) {
            const float clamped = state.damperAbsorb - damperAbsorbMax;
            if (clamped <= replacementY) {
                absorbed = clamped;
                replacementClampBlocked = true;
            }
        }
        if (absorbed > state.maxReplacementY) {
            state.maxReplacementY = absorbed;
        }
        replacement =
                replacement - OptimizedCpuVector3::Of(0.0f, absorbed, 0.0f);
    }

    if (!(contact.speedAlongNormal < 0.0f)) {
        return;
    }
    const CSceneVehicleCarTuningContactResponse &response =
            tuning->contactResponse;
    const bool metal = contact.material == EPlugSurfaceMaterialId_Metal;
    float strength = metal ? response.wheelContactImpulseMetal
                           : response.wheelContactImpulseOther;
    float speedAlongNormal = contact.speedAlongNormal;
    OptimizedCpuVector3 point = contact.point;
    if (!stands) {
        strength = metal ? response.bodyContactImpulseMetal
                         : response.bodyContactImpulseOther;
        point = OptimizedCpuVector3::Of(point.X(), solidCenter.Y(), point.Z());
    } else if (!replacementClampBlocked) {
        // ApplyFollowAbsorbImpulse: the suspension takes the vertical part.
        const float verticalSpeed = contact.normal.Y() * speedAlongNormal;
        if (verticalSpeed < 0.0f) {
            speedAlongNormal = Dot(
                    contact.normal,
                    contact.speed - OptimizedCpuVector3::Of(
                                            0.0f, verticalSpeed, 0.0f));
            if (!(speedAlongNormal < 0.0f)) {
                return;
            }
            point = OptimizedCpuVector3::Of(
                    wheel.surfaceHandler.CurrentPose().translation);
        }
    }
    ApplyImpulse(-strength, speedAlongNormal, contact.normal, point);
}

FV_NOINLINE void OptimizedCpuCarContactAccess::AbsorbWithBody(
        const Contact &contact,
        OptimizedCpuVector3 &replacement) {
    if (contact.normal.Y() < -0.75f &&
        tuning->handlingModel == CSceneVehicleCarHandlingModel_GearedDrive) {
        replacement = contact.normal * Dot(contact.normal, replacement);
    }

    CSceneVehicleCar::SContacts &contacts = car->contacts;
    (OptimizedCpuVector3::Of(contacts.bodyContactPointSum) + contact.point)
            .Store(contacts.bodyContactPointSum);
    (OptimizedCpuVector3::Of(contacts.bodyContactNormalSum) + contact.normal)
            .Store(contacts.bodyContactNormalSum);
    contacts.bodyContactCount++;
    contacts.bodyContactPresent = true;
    contacts.lastBodyContactMaterial = contact.material;

    // AbsorbBodyContactWithImpulse.
    if (!(contact.speedAlongNormal < 0.0f)) {
        return;
    }
    const CSceneVehicleCarTuningContactResponse &response =
            tuning->contactResponse;
    const bool metal = contact.material == EPlugSurfaceMaterialId_Metal;
    const float restitution = -(metal ? response.bodyContactImpulseMetal
                                      : response.bodyContactImpulseOther);
    const float tangentLimit = metal ? response.bodyContactTangentLimitMetal
                                     : response.bodyContactTangentLimitOther;
    const OptimizedCpuVector3 speed = contact.sideA
            ? rotationTransposed.Transform(
                      (OptimizedCpuVector3::Zero() - contact.worldSpeed)
                              .Negated())
            : contact.speed;
    const OptimizedCpuVector3 normalSpeed =
            contact.normal * contact.speedAlongNormal;
    OptimizedCpuVector3 tangentSpeed = speed - normalSpeed;
    const float normalLength =
            OptimizedCpuBinary32SqrtX86Sse2(Dot(normalSpeed, normalSpeed));
    const float tangentLength =
            OptimizedCpuBinary32SqrtX86Sse2(Dot(tangentSpeed, tangentSpeed));
    const float tangentMaximum = normalLength * tangentLimit;
    if (tangentLength > tangentMaximum) {
        tangentSpeed = tangentSpeed * (tangentMaximum / tangentLength);
    }
    const OptimizedCpuVector3 against = (tangentSpeed + normalSpeed).Negated();
    const float againstLength =
            OptimizedCpuBinary32SqrtX86Sse2(Dot(against, against));
    if (ScalarEpsilon < againstLength) {
        const OptimizedCpuVector3 direction = against * (1.0f / againstLength);
        ApplyImpulse(restitution, Dot(speed, direction), direction,
                     contact.point);
    }
}

// CSceneVehicleCar::ComputeAndApplyContactImpulse.
GM_INLINE void OptimizedCpuCarContactAccess::ApplyImpulse(
        float restitution,
        float speedAlongNormal,
        OptimizedCpuVector3 normal,
        OptimizedCpuVector3 point) {
    const OptimizedCpuVector3 lever = point - solidCenter;
    const OptimizedCpuVector3 angularUnit =
            impulseInertia.Transform(Cross(lever, normal));
    const float effectiveInverseMass =
            inverseSolidMass + Dot(normal, Cross(angularUnit, lever));
    const OptimizedCpuVector3 impulse =
            normal * ((restitution - 1.0f) * speedAlongNormal /
                      effectiveInverseMass);

    const CSceneVehicleCarTuningContactResponse &response =
            tuning->contactResponse;
    const OptimizedCpuVector3 worldImpulse = rotation.Transform(impulse);
    const OptimizedCpuVector3 worldLever =
            (rotation.Transform(point) + position) - worldCenter;

    const float squareBefore = Dot(linear, linear);
    linear = linear + worldImpulse * inverseMass;
    const float squareAfter = Dot(linear, linear);
    if (squareBefore < squareAfter &&
        response.pointImpulseLinearSpeedGrowthLimitSq <
                squareAfter - squareBefore) {
        linear = OptimizedCpuVector3::Zero();
    }

    const float angularScale = response.pointImpulseAngularScale;
    const OptimizedCpuVector3 angularDelta =
            inverseInertia.Transform(Cross(worldLever, worldImpulse)) *
            angularScale *
            OptimizedCpuVector3::Of(1.0f, response.pointImpulseAngularYScale,
                                    1.0f);
    angular = angular + angularDelta;
    const float angularSquare = Dot(angular, angular);
    const float maximum = response.pointImpulseAngularSpeedMax;
    if (angularSquare > maximum * maximum) {
        angular = angular *
                  Binary32::FromDouble(
                          static_cast<double>(maximum) /
                          static_cast<double>(OptimizedCpuBinary32SqrtX86Sse2(
                                  angularSquare)));
    }

    GmVec3 &sum = car->forceAccumulators.impulse;
    (impulse + OptimizedCpuVector3::Of(sum)).Store(sum);
}

namespace {

// A handler may do anything, so what was prepared does not outlive the general
// way.
void RespondToCollisions(
        const SHmsPhysicalCollision *const *order, u32 count) {
    OptimizedCpuCarContactAccess car;
    bool prepared = false;
    for (u32 index = 0u; index < count; index++) {
        const SHmsPhysicalCollision &collision = *order[index];
        if (!prepared) {
            CHmsCorpus *const a = collision.CorpusA();
            prepared = car.Prepare(a->Dynamics() != nullptr
                                           ? *a
                                           : *collision.CorpusB());
        }
        if (!prepared || !car.Respond(collision)) {
            if (prepared) {
                car.StoreSpeeds();
            }
            RespondToCollision(collision);
            prepared = false;
        }
    }
    if (prepared) {
        car.StoreSpeeds();
    }
}

}  // namespace

void CHmsZoneDynamic::ComputeCollisionResponseOptimizedCpu() {
    const u32 count = collisionBuffer_.PhysicalCollisionCount();
    if (count == 0u) {
        return;
    }
    if (count <= MaximumShortSort) {
        std::array<const SHmsPhysicalCollision *, MaximumShortSort> order;
        ShortSortOrder(collisionBuffer_, count, order);
        RespondToCollisions(order.data(), count);
        return;
    }
    collisionBuffer_.SortForCollisionResponse();
    for (u32 index = 0u; index < count; index++) {
        RespondToCollision(*collisionBuffer_.PhysicalCollisionAtOrNull(index));
    }
}

namespace {

struct TurnedPose {
    GmQuat quat;
    OptimizedCpuColumns3 rotation;
};

#if FOREVERVALIDATOR_INLINE_X86_BINARY32
#define FV_PICK(vector, a, b, c, d) \
    _mm_shuffle_ps(vector, vector, _MM_SHUFFLE(d, c, b, a))

// The rotation after dt: the quaternion's lanes are w, x, y and z.
GM_INLINE TurnedPose TurnedBy(const GmQuat &from,
                              OptimizedCpuVector3 angularSpeed,
                              float dt) {
    const __m128 quat = _mm_loadu_ps(&from.w);
    const __m128 speed = angularSpeed.lanes;
    const __m128 first = _mm_xor_ps(
            _mm_mul_ps(FV_PICK(quat, 1, 0, 0, 2), FV_PICK(speed, 0, 0, 1, 0)),
            _mm_setr_ps(-0.0f, 0.0f, 0.0f, 0.0f));
    const __m128 second = _mm_xor_ps(
            _mm_mul_ps(FV_PICK(quat, 2, 3, 3, 1), FV_PICK(speed, 1, 1, 0, 1)),
            _mm_setr_ps(-0.0f, 0.0f, -0.0f, -0.0f));
    const __m128 third = _mm_xor_ps(
            _mm_mul_ps(FV_PICK(quat, 3, 2, 1, 0), FV_PICK(speed, 2, 2, 2, 2)),
            _mm_setr_ps(-0.0f, -0.0f, 0.0f, 0.0f));
    const __m128 derivative =
            _mm_mul_ps(_mm_add_ps(_mm_add_ps(first, second), third),
                       _mm_set1_ps(0.5f));
    const __m128 turned =
            _mm_add_ps(_mm_mul_ps(derivative, _mm_set1_ps(dt)), quat);
    const __m128 squares = _mm_mul_ps(turned, turned);
    const float lengthSquared = _mm_cvtss_f32(_mm_add_ss(
            _mm_add_ss(_mm_add_ss(squares, FV_PICK(squares, 1, 1, 1, 1)),
                       _mm_movehl_ps(squares, squares)),
            FV_PICK(squares, 3, 3, 3, 3)));
    const __m128 unit = _mm_mul_ps(
            turned, _mm_set1_ps(OptimizedCpuInverseSqrt(lengthSquared)));

    // GmMat3::Set. The lanes of xyz are x, y, z and w.
    const __m128 xyz = FV_PICK(unit, 1, 2, 3, 0);
    const __m128 twice = _mm_mul_ps(xyz, _mm_set1_ps(2.0f));
    const __m128 squared = _mm_mul_ps(xyz, twice);
    const __m128 mixed =
            _mm_mul_ps(FV_PICK(xyz, 1, 0, 0, 3), FV_PICK(twice, 2, 2, 1, 3));
    const __m128 withW = _mm_mul_ps(FV_PICK(unit, 0, 0, 0, 0), twice);
    const __m128 diagonal = _mm_sub_ps(
            _mm_sub_ps(_mm_set1_ps(1.0f), FV_PICK(squared, 1, 0, 0, 3)),
            FV_PICK(squared, 2, 2, 1, 3));
    const __m128 sum = _mm_add_ps(mixed, withW);
    const __m128 difference = _mm_sub_ps(mixed, withW);
    TurnedPose result;
    _mm_storeu_ps(&result.quat.w, unit);
    result.rotation.x.lanes = _mm_shuffle_ps(
            _mm_shuffle_ps(diagonal, sum, _MM_SHUFFLE(2, 2, 0, 0)), difference,
            _MM_SHUFFLE(1, 1, 2, 0));
    result.rotation.y.lanes = _mm_shuffle_ps(
            _mm_shuffle_ps(difference, diagonal, _MM_SHUFFLE(1, 1, 2, 2)), sum,
            _MM_SHUFFLE(0, 0, 2, 0));
    result.rotation.z.lanes = _mm_shuffle_ps(
            _mm_shuffle_ps(sum, difference, _MM_SHUFFLE(0, 0, 1, 1)), diagonal,
            _MM_SHUFFLE(2, 2, 2, 0));
    return result;
}

#undef FV_PICK
#else
GM_INLINE TurnedPose TurnedBy(const GmQuat &quat,
                              OptimizedCpuVector3 angularSpeed,
                              float dt) {
    const float speedX = angularSpeed.X();
    const float speedY = angularSpeed.Y();
    const float speedZ = angularSpeed.Z();
    const float half = 0.5f;
    const float derivativeW =
            ((-speedX * quat.x - speedY * quat.y) - quat.z * speedZ) * half;
    const float derivativeX =
            ((quat.w * speedX + speedY * quat.z) - quat.y * speedZ) * half;
    const float derivativeY =
            ((speedY * quat.w - quat.z * speedX) + speedZ * quat.x) * half;
    const float derivativeZ =
            ((quat.y * speedX - speedY * quat.x) + quat.w * speedZ) * half;
    const GmQuat turned = {
            derivativeW * dt + quat.w,
            derivativeX * dt + quat.x,
            derivativeY * dt + quat.y,
            derivativeZ * dt + quat.z,
    };
    const float lengthSquared =
            ((turned.x * turned.x + turned.w * turned.w) +
             turned.y * turned.y) +
            turned.z * turned.z;
    const float inverseLength = OptimizedCpuInverseSqrt(lengthSquared);
    TurnedPose result;
    result.quat = {turned.w * inverseLength, turned.x * inverseLength,
                   turned.y * inverseLength, turned.z * inverseLength};
    GmMat3 rotation;
    rotation.Set(result.quat);
    result.rotation = {OptimizedCpuVector3::Of(rotation.basisX.x, rotation.basisX.y,
                                    rotation.basisX.z),
            OptimizedCpuVector3::Of(rotation.basisY.x, rotation.basisY.y,
                                    rotation.basisY.z),
            OptimizedCpuVector3::Of(rotation.basisZ.x, rotation.basisZ.y,
                                    rotation.basisZ.z)};
    return result;
}
#endif

}  // namespace

// DoPreCollisionDynamic, in place: what a value needs of the state before the
// step is read before it is replaced.
void CHmsDyna::DoPreCollisionDynamicOptimizedCpu(float dt) {
    if (!UsesFullAngularDynamics()) {
        DoPreCollisionDynamic(dt);
        return;
    }
    using Vector = OptimizedCpuVector3;
    CHmsStateDyna &state = currentState;
    // Single floats wrote the force and the torque a moment ago.
    const Vector acceleration =
            Vector::Of(state.force.x, state.force.y, state.force.z) *
            InverseMass();
    const Vector linearSpeed = Vector::Of(state.linearSpeed);
    const Vector angularSpeed = Vector::Of(state.angularSpeed);
    const Vector angularAcceleration =
            OptimizedCpuColumns3::Of(state.inverseInertiaWorld)
                    .Transform(Vector::Of(state.torque.x, state.torque.y,
                                          state.torque.z));
    Vector position = (Vector::Of(state.position) + linearSpeed * dt) +
                      Vector::Of(state.linearCorrectionSpeed) * dt;
    Vector::Zero().Store(state.linearCorrectionSpeed);
    (linearSpeed + acceleration * dt).Store(state.linearSpeed);

    OptimizedCpuColumns3 rotation = OptimizedCpuColumns3::Of(state.rotation);
    if (1.0e-10f < Dot(angularSpeed, angularSpeed)) {
        const TurnedPose turned =
                TurnedBy(state.rotationQuat, angularSpeed, dt);
        state.rotationQuat = turned.quat;
        const Vector center = Vector::Of(dynaParams.localCenterOfMass);
        const Vector oldCenter = rotation.Transform(center);
        rotation = turned.rotation;
        rotation.x.Store(state.rotation.basisX);
        rotation.y.Store(state.rotation.basisY);
        rotation.z.Store(state.rotation.basisZ);
        position = position - (rotation.Transform(center) - oldCenter);
    }
    position.Store(state.position);

    Vector turnedSpeed = angularSpeed + angularAcceleration * dt;
    if (maxAngularSpeed.has_value()) {
        const float lengthSquared = Dot(turnedSpeed, turnedSpeed);
        const float maximum = *maxAngularSpeed;
        if (maximum * maximum < lengthSquared) {
            turnedSpeed = turnedSpeed *
                          (maximum /
                           OptimizedCpuBinary32SqrtX86Sse2(lengthSquared));
        }
    }
    turnedSpeed.Store(state.angularSpeed);

    // The transposed rotation, times the inertia, times the rotation.
    const OptimizedCpuColumns3 transposed = rotation.Transposed();
    const OptimizedCpuColumns3 inertia =
            OptimizedCpuColumns3::Of(dynaParams.bodyInertiaLike);
    rotation.Transform(inertia.Transform(transposed.x))
            .Store(state.inverseInertiaWorld.basisX);
    rotation.Transform(inertia.Transform(transposed.y))
            .Store(state.inverseInertiaWorld.basisY);
    rotation.Transform(inertia.Transform(transposed.z))
            .Store(state.inverseInertiaWorld.basisZ);

    ClearCollisionReplacements();
    if (contactCheckObserver_ != nullptr) {
        contactCheckObserver_->OnContactCheck();
    }
}

#undef FV_NOINLINE
