// Generated from src/simulation/backends/cuda/core/respond.cuh by tools/hipify_backend.py. Do not edit.
#include "hip/hip_runtime.h"
// The car's answer to its contacts in the search core: collision::Respond<.., Seen = false> for a car of the core (it absorbs its
// contacts, the wheels follow with impulses, no scripts), the same operations in the same order. Contacts of wheels and of the body
// go one way here: what they differ in is chosen, and the impulse is worked out at one place, where all cars of the warp meet.
#pragma once
#include <type_traits>
#include "simulation/backends/hip/generated/hip_collision_response.cuh"
#include "simulation/backends/hip/generated/core/quick.cuh"
namespace nearlist {
namespace cresp = forevervalidator::simulation::hip::collision::response_detail;
namespace cfacts = forevervalidator::simulation::hip::facts;

__device__ __forceinline__ GmVec3 Either(bool first, const GmVec3 &a, const GmVec3 &b) { return {first ? a.x : b.x, first ? a.y : b.y, first ? a.z : b.z}; }
__device__ __forceinline__ float AlongNormal(const GmVec3 &normal, const GmVec3 &speed) { return normal.y * speed.y + normal.x * speed.x + normal.z * speed.z; }
// ('odd': too short for the short square root, but not zero)
__device__ __forceinline__ float Length(const GmVec3 &v, bool &odd) {
    const float squared = (v.y * v.y + v.x * v.x) + v.z * v.z;
    const bool faint = !(squared > 1.0e-26f && squared < 1.0e26f);
    odd = odd || (faint && squared != 0.0f);
    return faint ? 0.0f : quick::Root(squared);
}

// What of the car and its configuration the answer needs: the same for all cars of a search, in constant memory.
struct Answer {
    float inverseMass, mostAbsorbed;
    GmVec3 massCenter, inertia;              // (inertia: its diagonal, there is nothing else)
    float ofWheel[2], ofBody[2], slide[2];   // [1]: on metal
    float growth, turnScale, turnScaleY, turnMost;
    GmVec3 rest[4];                          // the wheels' places before their springs give way
    std::uint32_t geared, covered;           // covered 0: such a car is not answered here
};
template <typename Parameters>
__host__ __device__ __forceinline__ Answer AnswerOf(const HipPackedStaticConfigurationHeader &h, const Parameters &p, float inverseMass) {
    const auto &t = h.tuning.contactResponse;
    Answer a;
    a.inverseMass = inverseMass; a.massCenter = p.localCenterOfMass; a.inertia = {p.bodyInertiaLike.basisX.x, p.bodyInertiaLike.basisY.y, p.bodyInertiaLike.basisZ.z}; a.mostAbsorbed = h.tuning.suspension.damperModulationMaxAbsorb;
    a.ofWheel[0] = t.wheelContactImpulseOther; a.ofWheel[1] = t.wheelContactImpulseMetal; a.ofBody[0] = t.bodyContactImpulseOther; a.ofBody[1] = t.bodyContactImpulseMetal;
    a.slide[0] = t.bodyContactTangentLimitOther; a.slide[1] = t.bodyContactTangentLimitMetal;
    a.growth = t.pointImpulseLinearSpeedGrowthLimitSq; a.turnScale = t.pointImpulseAngularScale; a.turnScaleY = t.pointImpulseAngularYScale; a.turnMost = t.pointImpulseAngularSpeedMax;
    for (int i = 0; i < 4; ++i) a.rest[i] = h.wheels.wheels[i].restSurfacePose.translation;
    a.geared = h.tuning.handlingModel == static_cast<std::uint32_t>(CSceneVehicleCarHandlingModel_GearedDrive);
    const GmMat3 &m = p.bodyInertiaLike;
    a.covered = h.tuning.wheelForceMode == static_cast<std::uint32_t>(CSceneVehicleCarWheelForceMode_FollowAbsorbWithImpulse) && m.basisX.y == 0.0f && m.basisX.z == 0.0f && m.basisY.x == 0.0f && m.basisY.z == 0.0f && m.basisZ.x == 0.0f && m.basisZ.y == 0.0f;   // (SetDiagonal made it)
    return a;
}
inline Answer MakeAnswer(const void *configuration, const HipCandidatePhysicsState &start) {
    const auto &p = start.body.parameters;
    return AnswerOf(*static_cast<const HipPackedStaticConfigurationHeader *>(configuration), p, 1.0f / p.mass);
}

// The body while its contacts are worked through.
struct Moving {
    GmVec3 linear, angular;
    __device__ __forceinline__ GmVec3 At(const GmVec3 &r) const {   // (SpeedAtPoint)
        return {linear.x + (r.z * angular.y - angular.z * r.y), linear.y + (angular.z * r.x - r.z * angular.x), linear.z + (r.y * angular.x - r.x * angular.y)};
    }
};

// ComputeAndApplyContactImpulse and AddPointImpulse; nothing changes where 'hit' is false.
__device__ __forceinline__ void Impulse(Moving &moving, const GmMat3 &rotation, const GmVec3 &position, const GmMat3 &inverseInertia, const Answer &car, const GmVec3 &worldCenter, bool hit, bool &odd, float restitution,
                                        const GmVec3 &speed, const GmVec3 &normal, const GmVec3 &point) {
    const float inverseMass = car.inverseMass;
    GmVec3 impulse;
    {
        const GmVec3 lever = {point.x - car.massCenter.x, point.y - car.massCenter.y, point.z - car.massCenter.z};
        // (the inertia has only its diagonal, else such a car is not covered; the zeros' signs end in a sum with the mass)
        const GmVec3 unit = {(normal.z * lever.y - normal.y * lever.z) * car.inertia.x, (normal.x * lever.z - lever.x * normal.z) * car.inertia.y, (normal.y * lever.x - normal.x * lever.y) * car.inertia.z};
        const GmVec3 there = {lever.z * unit.y - unit.z * lever.y, lever.x * unit.z - lever.z * unit.x, unit.x * lever.y - lever.x * unit.y};
        const float numerator = (restitution - 1.0f) * AlongNormal(normal, speed);
        const float angularMass = normal.x * there.x + normal.y * there.y + normal.z * there.z;
        const float denominator = inverseMass + angularMass;
        const bool divides = hit && !(fabsf(denominator) < cresp::ScalarEpsilon);
        const float scale = quick::Divide(numerator, divides ? denominator : 1.0f);
        odd = odd || (divides && !(denominator > 0.0f && denominator < 1.0e9f && fabsf(numerator) > 1.0e-20f && fabsf(numerator) < 1.0e20f));
        impulse = Either(divides, {normal.x * scale, normal.y * scale, scale * normal.z}, {0.0f, 0.0f, 0.0f});
    }
    const GmVec3 world = cd::TransformDirection(rotation, impulse);
    GmVec3 linear = {moving.linear.x + world.x * inverseMass, moving.linear.y + world.y * inverseMass, moving.linear.z + world.z * inverseMass};
    const float before = (moving.linear.y * moving.linear.y + moving.linear.x * moving.linear.x) + moving.linear.z * moving.linear.z;
    const float after = (linear.y * linear.y + linear.x * linear.x) + linear.z * linear.z;
    linear = Either(before < after && car.growth < after - before, {0.0f, 0.0f, 0.0f}, linear);
    const GmVec3 worldPoint = cd::TransformPoint({rotation, position}, point);
    const GmVec3 lever = {worldPoint.x - worldCenter.x, worldPoint.y - worldCenter.y, worldPoint.z - worldCenter.z};
    const GmVec3 turn = cd::TransformDirection(inverseInertia, {lever.y * world.z - lever.z * world.y, lever.z * world.x - world.z * lever.x, world.y * lever.x - lever.y * world.x});
    const float scale = car.turnScale;
    GmVec3 angular = {moving.angular.x + scale * turn.x, moving.angular.y + car.turnScaleY * (scale * turn.y), moving.angular.z + scale * turn.z};
    const float most = car.turnMost, squared = (angular.y * angular.y + angular.x * angular.x) + angular.z * angular.z;
    if (hit && squared > most * most) {
        odd = odd || !(squared > 1.0e-10f && squared < 1.0e20f && most > 1.0e-9f);
        const float clamp = quick::Divide(most, quick::Root(squared));
        angular = {angular.x * clamp, angular.y * clamp, angular.z * clamp};
    }
    moving.linear = Either(hit, linear, moving.linear);
    moving.angular = Either(hit, angular, moving.angular);
}

// (the wheels' normals that the car's last contacts left, and these ones did not begin anew)
template <typename State>
__device__ __forceinline__ void ForgetNormals(State &state, std::uint32_t which) {
#pragma unroll
    for (std::uint32_t i = 0u; i < 4u; ++i) if ((which >> i & 1u) != 0u) state.vehicle.wheels.values[i].realTime.accumulatedContactNormal = {};
}

// The car's contacts one after another. false: the present kernel makes this tick (none of its changes counts then).
template <typename State, typename Its>
__device__ __forceinline__ bool RespondTogether(const HipPackedSceneHeader *scene, const Answer &car, State &state, Its &its, HipCarKept &kept, bool goes = true, [[maybe_unused]] bool closely = true) {   // (goes: as MoveCar's)
#if defined(FOREVERVALIDATOR_CORE_SCRIPTED)   // (scripts may look at what the wheels met: RaceScriptPlan::looksClosely)
    const bool Seen = closely;
#else
    constexpr bool Seen = false;
#endif
    const std::uint32_t count = goes ? its.collisionCount : 0u, old = kept.wheels;
    if (count == 0u) { if (goes && old != 0u && old < 16u) { ForgetNormals(state, old); kept.wheels = 0u; } return true; }
    if (count > HipCollisionReplacementCapacity || car.covered == 0u) return false;
    auto &wheels = state.vehicle.wheels.values;
    const GmMat3 rotation = state.body.current.rotation, inverseInertia = state.body.current.inverseInertiaWorld;
    const GmVec3 position = state.body.current.position; GmVec3 center = cd::TransformPoint({rotation, position}, car.massCenter);
    Keep(center.x); Keep(center.y); Keep(center.z);
    Moving moving{state.body.current.linearSpeed, state.body.current.angularSpeed};
    GmVec3 sum{0.0f, 0.0f, 0.0f};
    // The forces left every wheel without a contact, a material and a replacement (or MoveAnyCar says that they did not): so nothing is
    // asked of the memory at a wheel's first contact, nor while it is the same wheel's turn.
    const bool left = old > 15u;
    // One word for all that is remembered: a bit for each wheel with a normal, with any contact at all, on a turbo, with a normal of before;
    // whether there was any contact; one for the body, one that is answered, one from the side; the last wheel.
    constexpr std::uint32_t Moved = 4u, Turbos = 8u, Old = 12u, Any = 1u << 16u, Body = 1u << 17u, Answered = 1u << 18u, Sideways = 1u << 19u, Whose = 20u, Left = 1u << 24u;
    std::uint32_t notes = (left ? 0xffu | (old >> 5u) << Turbos | Left : 0u) | (old & 15u) << Old | 4u << Whose;
    GmVec3 atNormal{0.0f, 0.0f, 0.0f}; float atMost = 0.0f;   // (what the last wheel has now)
    bool odd = false;   // (odd: numbers that the short divisions and roots are not made for)
    Touch next = ReadBack(its.Place(0u));
    for (std::uint32_t index = 0u; index < count; ++index) {
        const Touch t = next;
        next = ReadBack(its.Place(index + 1u < count ? index + 1u : index));   // (asked for while this one is worked through; the last one again, without a branch)
        const std::uint32_t material = t.what & 0xffu, wheel = its.car->shape[t.what >> 9u & 7u].wheel;
        const bool onWheel = wheel < 4u, absorbs = material != static_cast<std::uint32_t>(EPlugSurfaceMaterialId_Water) && material != static_cast<std::uint32_t>(EPlugSurfaceMaterialId_GolfBall);
        const bool turbo = cresp::TurnsOnTurbo(material);
        if (((t.what >> 12u & 1u) != 0u) | (onWheel & (Seen | turbo | ((notes >> Turbos >> (wheel & 3u) & 1u) != 0u)))) {   // (rare, both at one branch)
            const HipSceneActor &actor = cd::SceneSection<HipSceneActor>(scene, scene->actors)[t.actor];
            if ((t.what >> 12u & 1u) != 0u) {   // a trigger
#if defined(FOREVERVALIDATOR_CORE_SCRIPTED)
            forevervalidator::simulation::hip::core::AsksScripts scripts;
            forevervalidator::simulation::hip::race::OnTriggerContact(state, cd::SceneSection<HipSceneActor>(scene, scene->actors)[t.actor], scripts);
            if (scripts.asked) return false;
#elif defined(FOREVERVALIDATOR_HIP_CORE_KERNEL)
            if (its.triggers->Touch(cd::SceneSection<HipSceneActor>(scene, scene->actors) + t.actor, state.world.tickTimeMs)) state.vehicle.controls.forcedLowSpeedFriction = false;
#else
            forevervalidator::simulation::hip::race::OnTriggerContact(state, cd::SceneSection<HipSceneActor>(scene, scene->actors)[t.actor]);
#endif
                continue;
            }
            if (absorbs) {   // a turbo's direction; only read of a wheel that stands on one
                auto &real = wheels[wheel].realTime;
                real.peerZAxisInCarLocal = cresp::TransposeDirection(state.body.write.rotation, cd::Moves(scene, t.surface) ? cd::MovedBoostAxis(scene, t.surface, state.raceClips.blockClockMs) : actor.boostAxis);
                real.peerCorpusId = CHmsCorpusId::FromValue(actor.installationOrder + 1u);
            }
        }
        const float absorbed = wheels[wheel & 3u].realTime.damperAbsorb;   // (asked for early)
        const GmVec3 normal = cresp::TransposeDirection(rotation, t.normal);
        const GmVec3 point = cresp::TransposeDirection(rotation, {t.point.x - position.x, t.point.y - position.y, t.point.z - position.z});
        const GmVec3 speed = cresp::TransposeDirection(rotation, moving.At({t.point.x - center.x, t.point.y - center.y, t.point.z - center.z}));
        GmVec3 back = cresp::TransposeDirection(rotation, cd::Negate(t.separation));
        // AbsorbVehicle
        const bool any = (notes & Any) != 0u;
        const bool metal = material == static_cast<std::uint32_t>(EPlugSurfaceMaterialId_Metal);
        const float along = AlongNormal(normal, speed);
        const std::uint32_t kind = metal ? 1u : 0u;
        bool hit = along < 0.0f;
        float restitution; GmVec3 hitNormal = normal, hitSpeed, hitPoint;
        // AbsorbWheel. Nearly every contact is a wheel's that stands on something: its way is written out with that known, the others part from it at one place.
        const auto onAWheel = [&](auto stands) __attribute__((always_inline)) {
            constexpr bool present = decltype(stands)::value;
            auto &real = wheels[wheel].realTime;
            const std::uint32_t bit = 1u << wheel;
            const bool same = (notes >> Whose & 7u) == wheel;
            // ApplyWheelReplacement
            const bool out = back.y > 0.0f;
            const float held = absorbed - car.mostAbsorbed;
            const bool holds = (car.mostAbsorbed >= -cresp::ScalarEpsilon) & (held <= back.y);
            const float taken = holds ? held : back.y;
            const bool blocked = !out | holds;
            real.contactPresent = present;
            real.latestContactPoint = point;
            float most = same ? atMost : 0.0f;
            atNormal = Either(same, atNormal, {0.0f, 0.0f, 0.0f});
            if (!same && (notes >> Moved & bit) != 0u) { most = real.maxReplacementY; if ((notes & bit) != 0u) atNormal = real.accumulatedContactNormal; }
            const std::uint32_t kept = notes & ~(7u << Whose) & ~(present ? bit << Turbos : 0u);
            notes = kept | wheel << Whose | (bit << Moved | (present ? bit : 0u)) | (present && turbo ? bit << Turbos : 0u) | (Any | Answered | (present ? 0u : Sideways));
            if (present) atNormal = {normal.x + atNormal.x, normal.y + atNormal.y, normal.z + atNormal.z};
            real.accumulatedContactNormal = atNormal;   // (where there is none yet: the zero that it would be set to in the end)
            if (present) real.contactMaterial = static_cast<EPlugSurfaceMaterialId>(material);
            atMost = out & (taken > most) ? taken : most;
            if (atMost != 0.0f) real.maxReplacementY = atMost;
            if (Seen) {
                if (present) ++real.contactNormalSampleCount;
                else { real.rejectedNormalContactPoint = point; real.rejectedNormalContact = true; }
            }
            back.y = out ? back.y - taken : back.y;   // (the other two less a zero, whose sign ends in the car's place, which is never -0)
            // ApplyWheelImpulse
            if (present) {
                const float down = normal.y * along;
                const bool whole = blocked | !(down < 0.0f);
                const GmVec3 without = {speed.x, speed.y - down, speed.z};   // (less a zero: its sign counts only for a push of nothing, which is 'odd')
                hit = hit & (whole | (AlongNormal(normal, without) < 0.0f));
                restitution = -car.ofWheel[kind];
                hitSpeed = Either(whole, speed, without);
                hitPoint = Either(whole, point, {car.rest[wheel].x, car.rest[wheel].y + -absorbed, car.rest[wheel].z});
            } else {
                restitution = -car.ofBody[kind]; hitSpeed = speed; hitPoint = {point.x, car.massCenter.y, point.z};
            }
        };
        const bool wheels4 = absorbs & onWheel;
        if (wheels4 & (fabsf(normal.x) < 0.70710677f)) onAWheel(std::true_type{});
        else {
            if (wheels4) onAWheel(std::false_type{});
            else {
                notes |= Any | (absorbs ? Answered | Body : 0u); hit = hit & absorbs; restitution = -car.ofBody[kind]; hitSpeed = speed; hitPoint = point;
                back = Either(absorbs, back, {0.0f, 0.0f, 0.0f});
            }
        if (!onWheel & absorbs) {   // the body
            if (normal.y < -0.75f && car.geared != 0u) {
                const float of = AlongNormal(normal, back);
                back = {normal.x * of, normal.y * of, normal.z * of};
            }
#if (defined(FOREVERVALIDATOR_CORE_WIDE) && !defined(FOREVERVALIDATOR_CORE_OTHERS) && !defined(FOREVERVALIDATOR_CORE_CLIPS)) || defined(FOREVERVALIDATOR_CORE_JUDGED)   // (for the stunts: how it touches in the tick)
            auto &normals = state.vehicle.contacts.bodyContactNormalSum;
            normals = {normal.x + normals.x, normal.y + normals.y, normal.z + normals.z};
            ++state.vehicle.contacts.bodyContactCount;
#endif
            if (hit) {   // ApplyBodyContactImpulse
                const GmVec3 straight = {normal.x * along, normal.y * along, along * normal.z};
                GmVec3 beside = {speed.x - straight.x, speed.y - straight.y, speed.z - straight.z};
                const float length = Length(beside, odd), most = Length(straight, odd) * car.slide[kind];
                const bool slides = length > most;
                const float scale = quick::Divide(most, slides ? length : 1.0f);
                odd = odd || (slides && most < 1.0e-20f && most != 0.0f);
                beside = Either(slides, {scale * beside.x, beside.y * scale, scale * beside.z}, beside);
                const GmVec3 against = {-(beside.x + straight.x), -(beside.y + straight.y), -(beside.z + straight.z)};
                const float size = Length(against, odd);
                hit = cresp::ScalarEpsilon < size;
                const float inverse = quick::Inverse(hit ? size : 1.0f);
                hitNormal = {inverse * against.x, against.y * inverse, inverse * against.z};
            }
        }
        }
        Impulse(moving, rotation, position, inverseInertia, car, center, hit, odd, restitution, hitSpeed, hitNormal, hitPoint);
        // AddReplacement
        const GmVec3 next = cresp::LocalToWorldSideA(rotation, back);
        const float projection = (next.x * sum.x + sum.y * next.y) + sum.z * next.z, squared = sum.z * sum.z + (sum.y * sum.y + sum.x * sum.x);
        const bool shares = any && projection > 0.0f && 1.0e-10f < squared;
        const float share = quick::Divide(squared < projection ? squared : projection, shares ? squared : 1.0f);
        odd = odd || (shares && !(projection > 1.0e-20f && squared < 1.0e15f));
        const GmVec3 rest = Either(shares, {sum.x - share * sum.x, sum.y - share * sum.y, sum.z - share * sum.z}, sum);
        sum = Either(any, {rest.x + next.x, rest.y + next.y, rest.z + next.z}, next);
    }
    if (odd) return false;
    const bool any = (notes & Any) != 0u;
    if ((notes >> Old & 15u & ~notes) != 0u) ForgetNormals(state, notes >> Old & 15u & ~notes);
    if ((notes & Left) == 0u && (notes >> Old & 15u) != (notes & 15u)) kept.wheels = notes & 15u;
    // dynamics::PostCollision, while the place is at hand: adding nothing changes nothing, for the forces leave no place at a minus zero.
    if (const float squared = sum.z * sum.z + (sum.y * sum.y + sum.x * sum.x); any && 0.01f * 0.01f < squared) {
        if (!(squared < 1.0e20f)) return false;
        const float inverse = quick::InverseRoot(squared);
        state.body.current.position = {position.x + (sum.x - 0.01f * (inverse * sum.x)), (sum.y - 0.01f * (inverse * sum.y)) + position.y, position.z + (sum.z - 0.01f * (inverse * sum.z))};
    }
    state.body.current.linearSpeed = moving.linear;
    state.body.current.angularSpeed = moving.angular;
    if (any) state.body.dynamicActive = true;
    if ((notes & Answered) != 0u) state.vehicle.airControl.refreshMemory = true;
    if ((notes & Sideways) != 0u) state.vehicle.contacts.lateralSlowDownContactActive = true;
    if ((notes & Body) != 0u) state.vehicle.contacts.bodyContactPresent = true;
#if (defined(FOREVERVALIDATOR_CORE_WIDE) && !defined(FOREVERVALIDATOR_CORE_OTHERS) && !defined(FOREVERVALIDATOR_CORE_CLIPS)) || defined(FOREVERVALIDATOR_CORE_JUDGED)   // (for the stunts: whether there were any in the tick)
    if ((notes >> Moved & 15u) != 0u) state.vehicle.contacts.wheelContactCount = 1u;
#endif
    return true;
}
}  // namespace nearlist
