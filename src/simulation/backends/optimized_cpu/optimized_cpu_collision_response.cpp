// The collision response and the body's integration of OptimizedCpu: the same
// operations in the same order as collision_response.cpp, solve_impulse.cpp and
// dyna_core.cpp, without copies of the collisions and of the body's state.

#include <array>
#include <cstddef>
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

GM_INLINE void RespondToCollision(const SHmsPhysicalCollision &collision) {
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

void CHmsZoneDynamic::ComputeCollisionResponseOptimizedCpu() {
    const u32 count = collisionBuffer_.PhysicalCollisionCount();
    if (count == 0u) {
        return;
    }
    if (count <= MaximumShortSort) {
        std::array<const SHmsPhysicalCollision *, MaximumShortSort> order;
        ShortSortOrder(collisionBuffer_, count, order);
        for (u32 index = 0u; index < count; index++) {
            RespondToCollision(*order[index]);
        }
        return;
    }
    collisionBuffer_.SortForCollisionResponse();
    for (u32 index = 0u; index < count; index++) {
        RespondToCollision(*collisionBuffer_.PhysicalCollisionAtOrNull(index));
    }
}

// DoPreCollisionDynamic, in place: what a value needs of the state before the
// step is read before it is replaced.
void CHmsDyna::DoPreCollisionDynamicOptimizedCpu(float dt) {
    if (!UsesFullAngularDynamics()) {
        DoPreCollisionDynamic(dt);
        return;
    }
    CHmsStateDyna &state = currentState;
    const float inverseMass = InverseMass();
    const GmVec3 acceleration = GmMath::Scale(state.force, inverseMass);
    GmVec3 position = GmMath::Add(
            state.position, GmMath::Scale(state.linearSpeed, dt));
    position = GmMath::Add(
            position, GmMath::Scale(state.linearCorrectionSpeed, dt));
    state.linearCorrectionSpeed = {0.0f, 0.0f, 0.0f};
    state.linearSpeed = GmMath::Add(
            state.linearSpeed, GmMath::Scale(acceleration, dt));
    const GmVec3 angularAcceleration = GmMath::TransformDirection(
            state.inverseInertiaWorld, state.torque);

    const GmVec3 angularSpeed = state.angularSpeed;
    if (1.0e-10f < angularSpeed.LengthSquaredYXZ()) {
        const GmQuat quat = state.rotationQuat;
        const float half = 0.5f;
        const float derivativeW =
                ((-angularSpeed.x * quat.x - angularSpeed.y * quat.y) -
                 quat.z * angularSpeed.z) * half;
        const float derivativeX =
                ((quat.w * angularSpeed.x + angularSpeed.y * quat.z) -
                 quat.y * angularSpeed.z) * half;
        const float derivativeY =
                ((angularSpeed.y * quat.w - quat.z * angularSpeed.x) +
                 angularSpeed.z * quat.x) * half;
        const float derivativeZ =
                ((quat.y * angularSpeed.x - angularSpeed.y * quat.x) +
                 quat.w * angularSpeed.z) * half;
        GmQuat turned = {
                derivativeW * dt + quat.w,
                derivativeX * dt + quat.x,
                derivativeY * dt + quat.y,
                derivativeZ * dt + quat.z,
        };
        turned.Normalize();
        state.rotationQuat = turned;
        const GmVec3 oldCenter = GmMath::TransformDirection(
                state.rotation, dynaParams.localCenterOfMass);
        state.rotation.Set(turned);
        const GmVec3 newCenter = GmMath::TransformDirection(
                state.rotation, dynaParams.localCenterOfMass);
        position = GmMath::Subtract(
                position, GmMath::Subtract(newCenter, oldCenter));
    }
    state.position = position;

    GmVec3 turnedSpeed = GmMath::Add(
            angularSpeed, GmMath::Scale(angularAcceleration, dt));
    if (maxAngularSpeed.has_value()) {
        const float lengthSquared = turnedSpeed.LengthSquaredYXZ();
        const float maximum = *maxAngularSpeed;
        if (maximum * maximum < lengthSquared) {
            turnedSpeed = GmMath::Scale(
                    turnedSpeed, maximum / CIsqrt(lengthSquared));
        }
    }
    state.angularSpeed = turnedSpeed;

    state.inverseInertiaWorld.SetTranspose(state.rotation);
    state.inverseInertiaWorld.Mult(dynaParams.bodyInertiaLike);
    state.inverseInertiaWorld.Mult(state.rotation);

    ClearCollisionReplacements();
    if (contactCheckObserver_ != nullptr) {
        contactCheckObserver_->OnContactCheck();
    }
}
