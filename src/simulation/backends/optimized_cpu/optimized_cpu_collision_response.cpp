#include "simulation/backends/optimized_cpu/optimized_cpu_float_rules.h"
// The collision response and the body's integration of OptimizedCpu: the same
// operations in the same order as collision_response.cpp, solve_impulse.cpp and
// dyna_core.cpp, without copies of the collisions and of the body's state.

#include <array>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <limits>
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
#include "simulation/backends/optimized_cpu/optimized_cpu_body_turn.h"
#include "simulation/backends/optimized_cpu/optimized_cpu_car_step.h"
#include "simulation/backends/optimized_cpu/optimized_cpu_contact_order.h"
#include "simulation/backends/optimized_cpu/optimized_cpu_vector3.h"

#if defined(_MSC_VER)
#define FV_NOINLINE __declspec(noinline)
#elif defined(__GNUC__) || defined(__clang__)
#define FV_NOINLINE __attribute__((noinline))
#else
#define FV_NOINLINE
#endif

using forevervalidator::simulation::CompleteTurn;
using forevervalidator::simulation::MaximumShortSort;
using forevervalidator::simulation::ShortOrder;
using forevervalidator::simulation::ShortSortOrder;

namespace {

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

void OptimizedCpuRespondToCollision(const SHmsPhysicalCollision &collision) {
    RespondToCollision(collision);
}

using forevervalidator::simulation::Cross;
using forevervalidator::simulation::Dot;
using forevervalidator::simulation::OptimizedCpuBinary32SqrtX86Sse2;
using forevervalidator::simulation::OptimizedCpuColumns3;
using forevervalidator::simulation::OptimizedCpuInverseSqrt;
using forevervalidator::simulation::OptimizedCpuVector3;
using namespace SceneVehicleCarDynamics;

GM_INLINE bool OptimizedCpuCarStep::RespondToStatic(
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
            pose.linear + Cross(pose.angular, worldPoint - pose.worldCenter);
    OptimizedCpuVector3 worldReplacement =
            OptimizedCpuVector3::Of(collision.separation);
    if (sideA) {
        worldReplacement = worldReplacement.Negated();
    }

    Contact contact;
    contact.peer = peer;
    contact.material = sideA ? collision.materialB : collision.materialA;
    contact.normal = pose.rotationTransposed.Transform(
            OptimizedCpuVector3::Of(collision.impulseNormal));
    contact.point =
            pose.rotationTransposed.Transform(worldPoint - pose.position);
    // The original has the other body's speed minus this one, turned around
    // for side A: negative zeros. A wheel only looks at sums below zero, which
    // no sign of a zero changes; the body asks for them.
    contact.speed = pose.rotationTransposed.Transform(worldSpeed);
    contact.worldSpeed = worldSpeed;
    contact.sideA = sideA;
    contact.speedAlongNormal = Dot(contact.normal, contact.speed);
    OptimizedCpuVector3 replacement =
            pose.rotationTransposed.Transform(worldReplacement);

    Absorb(sideA ? collision.TreeA() : collision.TreeB(), contact, replacement);

    AddReplacement(pose.rotation.Transform(replacement));
    return true;
}

GM_INLINE void OptimizedCpuCarStep::Absorb(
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
    for (u32 index = 0u; index < wheelCount; index++) {
        if (wheelTrees[index] == tree) {
            touching = &car->wheels[index];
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

GM_INLINE void OptimizedCpuCarStep::AbsorbWithWheel(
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

    OptimizedCpuColumns3::Of(dyna->WriteState().rotation)
            .Transposed()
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

FV_NOINLINE void OptimizedCpuCarStep::AbsorbWithBody(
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
            ? pose.rotationTransposed.Transform(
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
GM_INLINE void OptimizedCpuCarStep::ApplyImpulse(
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
    const OptimizedCpuVector3 worldImpulse =
            pose.rotation.Transform(impulse);
    const OptimizedCpuVector3 worldLever =
            (pose.rotation.Transform(point) + pose.position) -
            pose.worldCenter;

    const float squareBefore = Dot(pose.linear, pose.linear);
    pose.linear = pose.linear + worldImpulse * pose.inverseMass;
    const float squareAfter = Dot(pose.linear, pose.linear);
    if (squareBefore < squareAfter &&
        response.pointImpulseLinearSpeedGrowthLimitSq <
                squareAfter - squareBefore) {
        pose.linear = OptimizedCpuVector3::Zero();
    }

    OptimizedCpuVector3 angularDelta =
            pose.inverseInertia.Transform(Cross(worldLever, worldImpulse));
    if (!plainAngularScales) {
        angularDelta =
                angularDelta * response.pointImpulseAngularScale *
                OptimizedCpuVector3::Of(
                        1.0f, response.pointImpulseAngularYScale, 1.0f);
    }
    pose.angular = pose.angular + angularDelta;
    const float angularSquare = Dot(pose.angular, pose.angular);
    const float maximum = response.pointImpulseAngularSpeedMax;
    if (angularSquare > maximum * maximum) {
        pose.angular =
                pose.angular *
                  Binary32::FromDouble(
                          static_cast<double>(maximum) /
                          static_cast<double>(OptimizedCpuBinary32SqrtX86Sse2(
                                  angularSquare)));
    }

    GmVec3 &sum = car->forceAccumulators.impulse;
    (impulse + OptimizedCpuVector3::Of(sum)).Store(sum);
}

GM_INLINE void OptimizedCpuCarStep::StoreSpeeds(void) const {
    pose.linear.Store(dyna->CurrentState().linearSpeed);
    pose.angular.Store(dyna->CurrentState().angularSpeed);
}

// ComputeSynthetizedReplacement's sum, one replacement further. Without a
// branch but for the first: there is a division either way, and which contact
// lies deeper does not follow from anything.
GM_INLINE OptimizedCpuVector3 OptimizedCpuCarStep::SumWith(Vector replacement,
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

GM_INLINE void OptimizedCpuCarStep::AddReplacement(Vector replacement) {
    GmVec3 pending;
    replacement.Store(pending);
    dyna->AddReplacement(pending);
    replacementSum = SumWith(replacement, replacementSum);
}

void OptimizedCpuCarStep::ListReplacements(void) {
    for (u32 index = 0u; index < replacementCount; index++) {
        GmVec3 pending;
        replacements[index].Store(pending);
        dyna->AddReplacement(pending);
    }
    replacementCount = 0u;
}

bool OptimizedCpuCarStep::Begin(CHmsCorpus &body) {
    direct = false;
    held.isKnown = false;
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
        car->Tunings() == nullptr || item->Solid() == nullptr ||
        car->wheels.size() > MaximumWheels) {
        return false;
    }
    tuning = car->Tunings()->ActiveTuning();
    if (tuning == nullptr ||
        tuning->wheelForceMode !=
                CSceneVehicleCarWheelForceMode_FollowAbsorbWithImpulse) {
        return false;
    }
    plainAngularScales =
            tuning->contactResponse.pointImpulseAngularScale == 1.0f &&
            tuning->contactResponse.pointImpulseAngularYScale == 1.0f;
    solid = &item->Solid()->Physical().Parameters();
    dynamicType = item->DynamicTypeForSolveImpulse();
    wheelCount = static_cast<u32>(car->wheels.size());
    for (u32 index = 0u; index < wheelCount; index++) {
        wheelTrees[index] = car->wheels[index].surfaceHandler.Tree();
    }
    Forget();
    direct = true;
    return true;
}

void OptimizedCpuCarStep::EndTick(bool isSeen) {
    if (isSeen) {
        car->AfterContacts();
    } else {
        car->AfterUnseenContacts();
    }
}

void OptimizedCpuCarStep::Forget(void) {
    peerCount = 0u;
    solidLoaded = false;
    for (Guess &guess : guesses) {
        guess.wheel = nullptr;
    }
}

GM_INLINE void OptimizedCpuCarStep::LoadSolid(void) {
    inverseSolidMass = 1.0f / solid->mass;
    impulseInertia = OptimizedCpuColumns3::Of(solid->impulseInertia);
    solidCenter = OptimizedCpuVector3::Of(solid->localCenterOfMass);
    const GmMat3 &inertia = solid->impulseInertia;
    const CSceneVehicleCarTuningContactResponse &response =
            tuning->contactResponse;
    const float scale = response.pointImpulseAngularScale;
    const float yScale = response.pointImpulseAngularYScale;
    // Zeros of the inertia only decide about the sign of a zero that is added
    // to the inverse mass. Two factors go together when one of them is one.
    plainWheels = inertia.basisX.y == 0.0f && inertia.basisX.z == 0.0f &&
                  inertia.basisY.x == 0.0f && inertia.basisY.z == 0.0f &&
                  inertia.basisZ.x == 0.0f && inertia.basisZ.y == 0.0f &&
                  (scale == 1.0f || yScale == 1.0f);
    plainInertia = OptimizedCpuVector3::Of(
            inertia.basisX.x, inertia.basisY.y, inertia.basisZ.z);
    angularScales = OptimizedCpuVector3::Of(scale, scale * yScale, scale);
    absorbMaximum = tuning->suspension.damperModulationMaxAbsorb;
    if (!(absorbMaximum >= -ScalarEpsilon)) {
        absorbMaximum = -std::numeric_limits<float>::infinity();
    }
    solidLoaded = true;
}

GM_INLINE void OptimizedCpuCarStep::Load(void) {
    const CHmsDyna::CHmsStateDyna &state = dyna->CurrentState();
    pose.inverseMass = dyna->InverseMass();
    pose.rotation = OptimizedCpuColumns3::Of(state.rotation);
    pose.rotationTransposed = pose.rotation.Transposed();
    pose.inverseInertia = OptimizedCpuColumns3::Of(state.inverseInertiaWorld);
    pose.position = OptimizedCpuVector3::Of(state.position);
    pose.worldCenter = pose.rotation.Transform(OptimizedCpuVector3::Of(
                               dyna->Parameters().localCenterOfMass)) +
                       pose.position;
    pose.linear = OptimizedCpuVector3::Of(state.linearSpeed);
    pose.angular = OptimizedCpuVector3::Of(state.angularSpeed);
}

// A handler may do anything, so what was prepared does not outlive the general
// way.
FV_NOINLINE void OptimizedCpuCarStep::RespondToOther(
        const SHmsPhysicalCollision &collision) {
    metOther = true;
    if (direct) {
        StoreSpeeds();
    }
    replacementsSummed = false;
    RespondToCollision(collision);
    if (direct && Begin(*corpus)) {
        Load();
        LoadSolid();
    }
}

GM_INLINE const OptimizedCpuCarStep::Peer *OptimizedCpuCarStep::TurnPeer(
        Peer &peer) {
    if (peer.step != step) {
        peer.step = step;
        OptimizedCpuColumns3::Of(dyna->WriteState().rotation)
                .Transposed()
                .Transform(peer.worldForward)
                .Store(peer.forward);
    }
    return &peer;
}

GM_INLINE const OptimizedCpuCarStep::Peer *OptimizedCpuCarStep::FindPeer(
        const SHmsPhysicalCollision &collision) {
    const CHmsCorpus *const other = collision.CorpusB();
    const CHmsItem::SHmsCollisionGroupPair &pair =
            collision.CollisionGroupPair();
    if (collision.CorpusA() != corpus) {
        return nullptr;
    }
    for (u32 index = 0u; index < peerCount; index++) {
        if (peers[index].corpus == other && peers[index].pair == &pair) {
            return TurnPeer(peers[index]);
        }
    }
    return AddPeer(collision);
}

FV_NOINLINE const OptimizedCpuCarStep::Peer *OptimizedCpuCarStep::AddPeer(
        const SHmsPhysicalCollision &collision) {
    const CHmsCorpus *const other = collision.CorpusB();
    const CHmsItem::SHmsCollisionGroupPair &pair =
            collision.CollisionGroupPair();
    if (!pair.solveImpulse || other->Dynamics() != nullptr ||
        other->WantsAbsorbContactForCollisionResponse() != 0 ||
        other->Item()->DynamicTypeForSolveImpulse() >= dynamicType ||
        !pair.ContactHandlerEnabledForResponse(
                pair.ContactSideForCollisionResponse(
                        corpus->Item()
                                ->CollisionGroupForCollisionResponse()))) {
        return nullptr;
    }
    if (peerCount == peers.size()) {
        peerCount = 0u;
    }
    Peer &peer = peers[peerCount++];
    peer.corpus = other;
    peer.pair = &pair;
    peer.worldForward = OptimizedCpuVector3::Of(
                                other->LocalLocation().rotation.basisZ) *
                        other->ForwardLength();
    peer.id = other->Id();
    peer.step = step - 1u;
    return TurnPeer(peer);
}

// False when the contact is not one of a wheel with a usual material.
FV_NOINLINE bool OptimizedCpuCarStep::GuessAgain(
        u32 place, const SHmsPhysicalCollision &collision) {
    Guess &guess = guesses[place];
    guess.wheel = nullptr;
    if (collision.materialB == EPlugSurfaceMaterialId_Water ||
        collision.materialB == EPlugSurfaceMaterialId_GolfBall) {
        return false;
    }
    for (u32 index = 0u; index < wheelCount; index++) {
        if (wheelTrees[index] == collision.TreeA()) {
            CSceneVehicleCar::SSimulationWheel &wheel = car->wheels[index];
            guess.tree = wheelTrees[index];
            guess.wheel = &wheel;
            guess.isFront = IsFrontVehicleWheel(wheel.axle);
            guess.material = collision.materialB;
            const CSceneVehicleCarTuningContactResponse &response =
                    tuning->contactResponse;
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

GM_INLINE OptimizedCpuCarStep::Moving OptimizedCpuCarStep::LoadMoving(
        void) const {
    return {pose.linear.ZXY(), pose.angular, replacementSum,
            Vector::Of(car->forceAccumulators.impulse)};
}

GM_INLINE void OptimizedCpuCarStep::StoreMoving(const Moving &moving) {
    pose.linear = moving.linear.YZX();
    pose.angular = moving.angular;
    replacementSum = moving.replacementSum;
    moving.impulses.Store(car->forceAccumulators.impulse);
}

// RespondToStatic for nearly all contacts there are: a wheel that stands on a
// body. The chain from a speed over an impulse to the next speed is what the
// time goes to. All else has to be little and to stand where the chain's
// waiting hides it. False when the contact is another one and nothing happened.
GM_INLINE bool OptimizedCpuCarStep::RespondToWheel(
        const SHmsPhysicalCollision &collision, u32 place, Moving &moving) {
    constexpr float SineOfQuarterPi = 0.70710677f;
    place &= static_cast<u32>(guesses.size()) - 1u;
    Guess &guess = guesses[place];
    if ((collision.TreeA() != guess.tree || guess.wheel == nullptr ||
         collision.materialB != guess.material) &&
        !GuessAgain(place, collision)) {
        return false;
    }
    const Peer *const peer = FindPeer(collision);
    if (peer == nullptr || !plainWheels) {
        return false;
    }

    const Vector normal = pose.rotationTransposed.Transform(
            Vector::Of(collision.impulseNormal));
    Vector replacement = pose.rotationTransposed.Transform(
            Vector::Of(collision.separation).Negated());
    const float replacementY = replacement.Y();
    if (!(std::fabs(normal.X()) < SineOfQuarterPi) || !(replacementY > 0.0f)) {
        return false;
    }
    const Vector worldPoint = Vector::Of(collision.contactPoint);
    Vector point =
            pose.rotationTransposed.Transform(worldPoint - pose.position);

    // The first cross product without its last turn: the lanes are z, x and y.
    const Vector arm = worldPoint - pose.worldCenter;
    const Vector worldSpeed =
            moving.linear + (moving.angular * arm.YZX() -
                             moving.angular.YZX() * arm);
    Vector speed = (pose.rotationTransposed.x * worldSpeed.RepeatY() +
                    pose.rotationTransposed.y * worldSpeed.RepeatZ()) +
                   pose.rotationTransposed.z * worldSpeed.RepeatX();
    float speedAlongNormal = Dot(normal, speed);

    CSceneVehicleCar::SContacts &contacts = car->contacts;
    float &impact = !(normal.Y() > 0.2f) ? contacts.bodyImpactBucket
            : guess.isFront             ? contacts.frontWheelImpactBucket
                                        : contacts.rearWheelImpactBucket;
    impact = impact + std::fabs(speedAlongNormal);
    contacts.lastWheelContactMaterial = guess.material;
    car->airControl.refreshMemory = true;
    contacts.wheelContactCount++;

    CSceneVehicleCar::SSimulationWheel &wheel = *guess.wheel;
    CSceneVehicleCar::SSimulationWheel::SRealTimeState &state =
            wheel.realTimeState;
    state.contactPresent = true;
    state.contactNormalSampleCount++;
    (Vector::Of(state.accumulatedContactNormal) + normal)
            .Store(state.accumulatedContactNormal);
    state.contactMaterial = guess.material;
    state.peerZAxisInCarLocal = peer->forward;
    state.peerCorpusId = peer->id;
    point.Store(state.latestContactPoint);

    // ApplyFollowAbsorbReplacement.
    const float room = state.damperAbsorb - absorbMaximum;
    const bool springs = !(room <= replacementY);
    const float absorbed = room < replacementY ? room : replacementY;
    state.maxReplacementY = absorbed > state.maxReplacementY
            ? absorbed
            : state.maxReplacementY;
    replacement = replacement - Vector::Of(0.0f, absorbed, 0.0f);
    replacement = pose.rotation.Transform(replacement);
    moving.replacementSum = SumWith(replacement, moving.replacementSum);
    if (FV_UNLIKELY(replacementCount == replacements.size())) {
        ListReplacements();
    }
    replacements[replacementCount++] = replacement;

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
            point = Vector::Of(wheel.surfaceHandler.CurrentPose().translation);
        }
    }

    // ComputeAndApplyContactImpulse.
    const Vector lever = point - solidCenter;
    const Vector angularUnit = Cross(lever, normal) * plainInertia;
    const float effectiveInverseMass =
            inverseSolidMass + Dot(normal, Cross(angularUnit, lever));
    const Vector impulse =
            normal * (guess.restitution * speedAlongNormal /
                      effectiveInverseMass);
    moving.impulses = impulse + moving.impulses;
    // The lanes are z, x and y again.
    const Vector worldImpulse = (rotationZxy.x * impulse.RepeatX() +
                                 rotationZxy.y * impulse.RepeatY()) +
                                rotationZxy.z * impulse.RepeatZ();
    const Vector worldLever =
            (pose.rotation.Transform(point) + pose.position) -
            pose.worldCenter;

    const CSceneVehicleCarTuningContactResponse &response =
            tuning->contactResponse;
    const Vector linearBefore = moving.linear;
    moving.linear =
            linearBefore + worldImpulse * Vector::Repeat(pose.inverseMass);
    const auto square = [](Vector turned) {
        const Vector products = turned * turned;
        return (products.Y() + products.Z()) + products.X();
    };
    const float squareBefore = square(linearBefore);
    const float squareAfter = square(moving.linear);
    if (FV_UNLIKELY(response.pointImpulseLinearSpeedGrowthLimitSq <
                    squareAfter - squareBefore) &&
        squareBefore < squareAfter) {
        moving.linear = Vector::Zero();
    }

    const Vector torque = worldLever.YZX() * worldImpulse -
                          worldLever.ZXY() * worldImpulse.ZXY();
    moving.angular = moving.angular +
                     pose.inverseInertia.Transform(torque) * angularScales;
    const float angularSquare = Dot(moving.angular, moving.angular);
    const float maximum = response.pointImpulseAngularSpeedMax;
    if (FV_UNLIKELY(angularSquare > maximum * maximum)) {
        moving.angular =
                moving.angular *
                Binary32::FromDouble(
                        static_cast<double>(maximum) /
                        static_cast<double>(OptimizedCpuBinary32SqrtX86Sse2(
                                angularSquare)));
    }
    return true;
}

FV_NOINLINE void OptimizedCpuCarStep::RespondToRare(
        const SHmsPhysicalCollision &collision) {
    onlyWheels = false;
    ListReplacements();
    if (!direct || !RespondToStatic(collision)) {
        RespondToOther(collision);
    }
}

void OptimizedCpuCarStep::Respond(CHmsCollisionBuffer &collisions,
                                  bool keep) {
    replacementSum = Vector::Zero().Negated();
    replacementCount = 0u;
    replacementsSummed = true;
    keepReplacements = keep;
    onlyWheels = true;
    const u32 count = collisions.PhysicalCollisionCount();
    if (count == 0u) {
        return;
    }
    if (!solidLoaded) {
        LoadSolid();
    }
    step++;
    ShortOrder order;
    const unsigned char *places = nullptr;
    if (count <= MaximumShortSort) {
        places = ShortSortOrder(collisions.PhysicalCollisionAtOrNull(0u), count,
                                order);
    } else {
        collisions.SortForCollisionResponse();
    }
    rotationZxy = {pose.rotation.x.ZXY(), pose.rotation.y.ZXY(),
                   pose.rotation.z.ZXY()};
    Moving moving = LoadMoving();
    for (u32 index = 0u; index < count; index++) {
        const SHmsPhysicalCollision &collision =
                *collisions.PhysicalCollisionAtOrNull(
                        places == nullptr ? index : places[index]);
        if (FV_UNLIKELY(!direct || !RespondToWheel(collision, index, moving))) {
            if (direct) {
                StoreMoving(moving);
            }
            RespondToRare(collision);
            if (direct) {
                moving = LoadMoving();
            }
        }
    }
    if (direct) {
        StoreMoving(moving);
        StoreSpeeds();
    }
}

// DoPostCollisionDynamic.
void OptimizedCpuCarStep::Settle(void) {
    if (keepReplacements || !replacementsSummed) {
        ListReplacements();
    }
    if (!replacementsSummed) {
        dyna->DoPostCollisionDynamic();
        return;
    }
    constexpr float Remaining = 0.01f;
    Vector replacement = Vector::Zero();
    const float square = Dot(replacementSum, replacementSum);
    if (Remaining * Remaining < square) {
        const float inverseLength =
                1.0f / OptimizedCpuBinary32SqrtX86Sse2(square);
        replacement = replacementSum -
                      (replacementSum * inverseLength) * Remaining;
    }
    (pose.position + replacement).Store(dyna->CurrentState().position);
}

void OptimizedCpuCarStep::NoteHeldTick(
        float dt,
        const CHmsDyna::CHmsStateDyna &before,
        const CHmsCollisionBuffer &collisions) {
    // Up to there it is floats, without gaps.
    constexpr std::size_t PlaceAndSpeeds =
            offsetof(CHmsDyna::CHmsStateDyna, tweakedLinearSpeedValid);
    static_assert(PlaceAndSpeeds == 40u * sizeof(float));
    held.isKnown = false;
    const u32 count = collisions.PhysicalCollisionCount();
    const CSceneVehicleCar::SContacts &contacts = car->contacts;
    // An impact that is no number says that the speed of a contact was none, and
    // a contact without speed gives no impulse.
    if (!direct || metOther || !onlyWheels || count > held.wheels.size() ||
        count > MaximumShortSort ||
        !std::isfinite(contacts.bodyImpactBucket) ||
        !std::isfinite(contacts.frontWheelImpactBucket) ||
        !std::isfinite(contacts.rearWheelImpactBucket) ||
        std::memcmp(&before, &dyna->CurrentState(), PlaceAndSpeeds) != 0) {
        return;
    }
    ShortOrder order;
    const unsigned char *places = nullptr;
    if (count != 0u) {
        places = ShortSortOrder(collisions.PhysicalCollisionAtOrNull(0u), count,
                                order);
    }
    for (u32 index = 0u; index < count; index++) {
        const SHmsPhysicalCollision &collision =
                *collisions.PhysicalCollisionAtOrNull(places[index]);
        held.wheels[index] = nullptr;
        for (u32 wheel = 0u; wheel < wheelCount; wheel++) {
            if (wheelTrees[wheel] == collision.TreeA()) {
                held.wheels[index] = &car->wheels[wheel];
                break;
            }
        }
        if (held.wheels[index] == nullptr) {
            return;
        }
        held.normals[index] = pose.rotationTransposed.Transform(
                Vector::Of(collision.impulseNormal));
    }
    held.count = count;
    held.dt = dt;
    held.isKnown = true;
}

void OptimizedCpuCarStep::RepeatHeldTick(bool isSeen) {
    if (isSeen) {
        dyna->CopyStateToTemp();
    }
    dyna->ClearCollisionReplacements();
    for (u32 index = 0u; index < held.count; index++) {
        CSceneVehicleCar::SSimulationWheel::SRealTimeState &state =
                held.wheels[index]->realTimeState;
        state.contactNormalSampleCount++;
        (Vector::Of(state.accumulatedContactNormal) + held.normals[index])
                .Store(state.accumulatedContactNormal);
    }
    car->contacts.wheelContactCount += held.count;
    if (isSeen) {
        replacementCount = held.count;
        ListReplacements();
        dyna->CopyTempToState();
    }
}

void CHmsZoneDynamic::ComputeCollisionResponseOptimizedCpu() {
    const u32 count = collisionBuffer_.PhysicalCollisionCount();
    if (count <= MaximumShortSort) {
        if (count != 0u) {
            const SHmsPhysicalCollision *const first =
                    collisionBuffer_.PhysicalCollisionAtOrNull(0u);
            ShortOrder order;
            const unsigned char *const places =
                    ShortSortOrder(first, count, order);
            for (u32 index = 0u; index < count; index++) {
                RespondToCollision(first[places[index]]);
            }
        }
        return;
    }
    collisionBuffer_.SortForCollisionResponse();
    for (u32 index = 0u; index < count; index++) {
        RespondToCollision(*collisionBuffer_.PhysicalCollisionAtOrNull(index));
    }
}

namespace {

GM_INLINE bool IsSame(const GmQuat &left, const GmQuat &right) {
#if FOREVERVALIDATOR_INLINE_X86_BINARY32
    const __m128i equal =
            _mm_cmpeq_epi32(_mm_castps_si128(_mm_loadu_ps(&left.w)),
                            _mm_castps_si128(_mm_loadu_ps(&right.w)));
    return _mm_movemask_ps(_mm_castsi128_ps(equal)) == 15;
#else
    return Binary32::HaveSameEncoding(left.w, right.w) &&
           Binary32::HaveSameEncoding(left.x, right.x) &&
           Binary32::HaveSameEncoding(left.y, right.y) &&
           Binary32::HaveSameEncoding(left.z, right.z);
#endif
}

}  // namespace

void OptimizedCpuCarStep::TurnEarly(float dt) {
    const CHmsDyna::CHmsStateDyna &state = dyna->CurrentState();
    pose.turn.from = state.rotationQuat;
    pose.turn.angularSpeed = Vector::Of(state.angularSpeed);
    pose.turn.dt = dt;
    CompleteTurn(pose.turn);
}

void OptimizedCpuCarStep::Integrate(float dt) {
    dyna->DoPreCollisionDynamicOptimizedCpu(dt, pose, true);
}

// DoPreCollisionDynamic, in place: what a value needs of the state before the
// step is read before it is replaced.
void CHmsDyna::DoPreCollisionDynamicOptimizedCpu(
        float dt, OptimizedCpuBodyPose &pose, bool turnedEarly) {
    using Vector = OptimizedCpuVector3;
    CHmsStateDyna &state = currentState;
    const float inverseMass = InverseMass();
    pose.inverseMass = inverseMass;
    // Single floats wrote the force and the torque a moment ago.
    const Vector acceleration =
            Vector::Of(state.force.x, state.force.y, state.force.z) *
            inverseMass;
    const Vector linearSpeed = Vector::Of(state.linearSpeed);
    const Vector angularSpeed = Vector::Of(state.angularSpeed);
    const Vector angularAcceleration =
            OptimizedCpuColumns3::Of(state.inverseInertiaWorld)
                    .Transform(Vector::Of(state.torque.x, state.torque.y,
                                          state.torque.z));
    Vector position = (Vector::Of(state.position) + linearSpeed * dt) +
                      Vector::Of(state.linearCorrectionSpeed) * dt;
    Vector::Zero().Store(state.linearCorrectionSpeed);
    const Vector linear = linearSpeed + acceleration * dt;
    linear.Store(state.linearSpeed);
    pose.linear = linear;

    const Vector center = Vector::Of(dynaParams.localCenterOfMass);
    OptimizedCpuColumns3 rotation = OptimizedCpuColumns3::Of(state.rotation);
    Vector turnedCenter = rotation.Transform(center);
    if (1.0e-10f < Dot(angularSpeed, angularSpeed)) {
        if (!turnedEarly ||
            !Binary32::HaveSameEncoding(pose.turn.dt, dt) ||
            !pose.turn.angularSpeed.IsSame(angularSpeed) ||
            !IsSame(pose.turn.from, state.rotationQuat)) {
            pose.turn.from = state.rotationQuat;
            pose.turn.angularSpeed = angularSpeed;
            pose.turn.dt = dt;
            CompleteTurn(pose.turn);
        }
        state.rotationQuat = pose.turn.quat;
        const Vector oldCenter = turnedCenter;
        rotation = pose.turn.rotation;
        rotation.x.Store(state.rotation.basisX);
        rotation.y.Store(state.rotation.basisY);
        rotation.z.Store(state.rotation.basisZ);
        turnedCenter = rotation.Transform(center);
        position = position - (turnedCenter - oldCenter);
    }
    position.Store(state.position);
    pose.rotation = rotation;
    pose.position = position;
    pose.worldCenter = turnedCenter + position;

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
    pose.angular = turnedSpeed;

    // The transposed rotation, times the inertia, times the rotation.
    const OptimizedCpuColumns3 transposed = rotation.Transposed();
    const OptimizedCpuColumns3 inertia =
            OptimizedCpuColumns3::Of(dynaParams.bodyInertiaLike);
    const OptimizedCpuColumns3 inverseInertia = {
            rotation.Transform(inertia.Transform(transposed.x)),
            rotation.Transform(inertia.Transform(transposed.y)),
            rotation.Transform(inertia.Transform(transposed.z))};
    inverseInertia.x.Store(state.inverseInertiaWorld.basisX);
    inverseInertia.y.Store(state.inverseInertiaWorld.basisY);
    inverseInertia.z.Store(state.inverseInertiaWorld.basisZ);
    pose.rotationTransposed = transposed;
    pose.inverseInertia = inverseInertia;

    ClearCollisionReplacements();
    if (contactCheckObserver_ != nullptr) {
        contactCheckObserver_->OnContactCheck();
    }
}

void CHmsDyna::DoPreCollisionDynamicOptimizedCpu(float dt) {
    if (!UsesFullAngularDynamics()) {
        DoPreCollisionDynamic(dt);
        return;
    }
    OptimizedCpuBodyPose pose;
    DoPreCollisionDynamicOptimizedCpu(dt, pose, false);
}

#undef FV_NOINLINE
