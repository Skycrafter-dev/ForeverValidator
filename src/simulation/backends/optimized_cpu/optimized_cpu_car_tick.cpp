#include "simulation/backends/optimized_cpu/optimized_cpu_car_tick.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iterator>
#include <limits>

#include "engine/physics/dynamics/hms_corpus.h"
#include "engine/physics/dynamics/hms_dyna.h"
#include "engine/physics/geometry/physics_tolerances.h"
#include "engine/rendering/plug_tree.h"
#include "simulation/backends/optimized_cpu/optimized_cpu_static_surface_transform_cache.h"
#include "simulation/backends/optimized_cpu/optimized_cpu_vehicle_collision_bounds_plan.h"

#if defined(__SSE2__)
#include <emmintrin.h>
#endif

bool OptimizedCpuCarRest::HasContactsOf(
        const OptimizedCpuMovingEllipsoidPacketPlan &plan) const noexcept {
    if (!hasContacts_ || plan.NodeCount() != placeCount_) {
        return false;
    }
    for (std::size_t index = 0u; index < placeCount_; ++index) {
        if (std::memcmp(&plan.NodeData()[index].tree->LocalIso(),
                        &places_[index], sizeof(GmIso4)) != 0) {
            return false;
        }
    }
    return true;
}

void OptimizedCpuCarRest::Keep(
        const OptimizedCpuMovingEllipsoidPacketPlan &plan,
        const CHmsCollisionBuffer &contacts) {
    if (plan.NodeCount() > places_.size()) {
        return;
    }
    placeCount_ = plan.NodeCount();
    contacts_.clear();
    for (u32 index = 0u; index < contacts.PhysicalCollisionCount(); ++index) {
        contacts_.push_back(*contacts.PhysicalCollisionAtOrNull(index));
    }
    for (std::size_t index = 0u; index < placeCount_; ++index) {
        places_[index] = plan.NodeData()[index].tree->LocalIso();
    }
    hasContacts_ = true;
}

void OptimizedCpuCarTick::Begin(const Bounds *bounds) noexcept {
    bounds_ = bounds;
    if (bounds_ != nullptr) {
        bounds_->LetWait(true);
    }
}

void OptimizedCpuCarTick::End(void) noexcept {
    if (bounds_ != nullptr) {
        bounds_->LetWait(false);
        bounds_ = nullptr;
    }
    isPlanned_ = false;
}

void OptimizedCpuCarTick::Forget(void) noexcept {
    isCollected_ = false;
    isPlanned_ = false;
    shapesAreFilled = false;
    rest.Clear();
    ForgetSurroundings();
}

void OptimizedCpuCarTick::MakeBoxes(void) const noexcept {
    if (bounds_ != nullptr) {
        bounds_->MakeIfWaiting();
    }
}

bool OptimizedCpuCarTick::Plan(
        CHmsCollisionManagerSZone &zone,
        CHmsCorpus &car,
        const OptimizedCpuStaticSurfaceTransformCache &transforms,
        float squaredSpeed,
        bool sizesMayChange) {
    // A setup of another size comes with another plan of the bounds.
    if (sizesMayChange || sizesChanged_ ||
        boundsRevision_ != bounds_->Revision()) {
        shapesAreFilled = false;
        rest.Clear();
        clearWay_ = -1.0f;
        ForgetSurroundings();
    }
    sizesChanged_ = sizesMayChange;
    boundsRevision_ = bounds_->Revision();
    if (!isCollected_ || zone_ != &zone || car_ != &car ||
        carTree_ != car.CollisionTree() ||
        bodiesRevision_ != zone.BodiesRevision()) {
        MakeBoxes();
        isAvailable_ = Collect(zone, car, transforms);
        isCollected_ = true;
        zone_ = &zone;
        car_ = &car;
        carTree_ = car.CollisionTree();
        bodiesRevision_ = zone.BodiesRevision();
        shapesAreFilled = false;
        rest.Clear();
        clearWay_ = -1.0f;
        ForgetSurroundings();
        passesToWait_ = 0u;
        if (isAvailable_) {
            // Of the other bodies, whose pairs stay as they are now.
            zone.PrepareCollisions();
        }
    }
    isPlanned_ = isAvailable_ && std::isfinite(squaredSpeed);
    if (isPlanned_) {
        // As ComputeIsToPerformCollisions: the others stand still.
        const bool isFaster =
                squaredSpeed > PhysicsTolerance::CollisionSpeedSquared;
        for (Other &other : others_) {
            other.enabled = other.always || isFaster;
        }
    }
    return isPlanned_;
}

bool OptimizedCpuCarTick::Collect(
        CHmsCollisionManagerSZone &zone,
        CHmsCorpus &car,
        const OptimizedCpuStaticSurfaceTransformCache &transforms) {
    againsts_.clear();
    others_.clear();
    for (const CHmsCollisionManagerSGroup &group : zone.groups) {
        for (const auto &state : group.movingCorpuses) {
            if (state.corpus != &car && state.corpus->Dynamics() != nullptr) {
                return false;
            }
        }
    }
    const u32 groupIndex = car.Item()->CollisionGroup();
    if (car.Dynamics() == nullptr || groupIndex == 0u ||
        groupIndex > CHmsCollisionManager_GroupCount) {
        return false;
    }
    CHmsCollisionManagerSGroup &group = zone.groups[groupIndex - 1u];
    if (group.disabled) {
        return false;
    }
    // An advance is certified for the car that it begins with.
    shapesPlan_ = transforms.MakeMovingShapesPlanFor(*car.CollisionTree());
    for (const CHmsCollisionManagerSAgainstGroup &against :
         group.againstGroups) {
        CHmsCollisionManagerSGroup &target = *against.targetGroup;
        Against entry{};
        entry.target = &target;
        entry.groupPair = against.collisionGroupPair;
        entry.firstOther = others_.size();
        for (std::size_t index = 0u; index < target.movingCorpuses.size();
             ++index) {
            CHmsCorpus *const other = target.movingCorpuses[index].corpus;
            // It never looks for itself.
            if (other == &car ||
                !against.collisionSchedule.Includes(car, *other)) {
                continue;
            }
            const bool isSameGroup = group.groupIndex == target.groupIndex;
            others_.push_back({
                other,
                target.disabled || isSameGroup ||
                        group.groupIndex < target.groupIndex,
                false,
            });
        }
        entry.endOther = others_.size();
        if (target.StaticTreeCount() > 1u) {
            entry.transforms = transforms.GroupFor(target);
            if (entry.transforms == nullptr) {
                return false;
            }
            entry.arithmeticIsBounded =
                    entry.transforms->BroadPhaseArithmeticIsBoundedFor(
                            *car.CollisionTree());
        }
        againsts_.push_back(entry);
    }
    return true;
}

namespace {

// How far a box is from a place on the axis where it is farthest.
double WayToBox(const GmBoxAligned &box, const GmVec3 &place) {
    const double x = std::fabs(static_cast<double>(box.center.x) - place.x) -
            box.halfExtents.x;
    const double y = std::fabs(static_cast<double>(box.center.y) - place.y) -
            box.halfExtents.y;
    const double z = std::fabs(static_cast<double>(box.center.z) - place.z) -
            box.halfExtents.z;
    // What is not a number is near.
    if (!(x == x && y == y && z == z)) {
        return -std::numeric_limits<double>::infinity();
    }
    return std::max({x, y, z});
}

// The smallest such way to what a car can touch of a body.
double WayToBody(const CHmsCorpus &body, const GmVec3 &place) {
    const CPlugTree &tree = *body.CollisionTree();
    if (!tree.HasWorldBox()) {
        return std::numeric_limits<double>::infinity();
    }
    const GmIso4 &location = *body.LocationIso();
    GmBoxAligned box;
    double nearest = std::numeric_limits<double>::infinity();
    if (tree.Surface() != nullptr) {
        tree.GetTransformedCollisionBox(location, box);
        nearest = WayToBox(box, place);
    }
    // The corpus of all triggers of a map has a child for each.
    GmIso4 iso;
    tree.ComposeCollisionIso(location, iso);
    const u32 childCount = tree.GetChildCount();
    for (u32 index = 0u; index < childCount; ++index) {
        const CPlugTree &child = *tree.GetChild(index);
        if (child.HasWorldBox()) {
            child.GetTransformedCollisionBox(iso, box);
            nearest = std::min(nearest, WayToBox(box, place));
        }
    }
    return nearest;
}

}  // namespace

bool OptimizedCpuCarTick::OthersAreFar(
        const OptimizedCpuCarShapes &shapesNow) noexcept {
    const GmVec3 &minimum = shapesNow.lanes.minimumOfAll;
    const GmVec3 &maximum = shapesNow.lanes.maximumOfAll;
    const auto isWithin = [&] {
        return minimum.x >= measuredAt_.x - clearWay_ &&
               minimum.y >= measuredAt_.y - clearWay_ &&
               minimum.z >= measuredAt_.z - clearWay_ &&
               maximum.x <= measuredAt_.x + clearWay_ &&
               maximum.y <= measuredAt_.y + clearWay_ &&
               maximum.z <= measuredAt_.z + clearWay_ &&
               shapesNow.largestHalfDiagonal <= halfDiagonal_;
    };
    if (isWithin()) {
        return true;
    }
    if (passesToWait_ != 0u) {
        --passesToWait_;
        return false;
    }
    MeasureOthers(shapesNow);
    if (isWithin()) {
        return true;
    }
    // Near one it stays there for some passes.
    passesToWait_ = 3u;
    return false;
}

// A shape of the car, whose tree has none at its root, meets a body only if its
// box meets that of the body's tree, if that has a surface, or that of one of
// the trees right below. On each axis of the car's space the box reaches no
// farther from the shape's center than the half diagonal of the box that the
// shape's own rotation turned, and on each of the world's no farther than
// sqrt(3) times that. A shape below another one has to go through the box of
// that one, too, whose half diagonal counts as the shape's own does.
void OptimizedCpuCarTick::MeasureOthers(
        const OptimizedCpuCarShapes &shapesNow) noexcept {
    constexpr double SquareRootOf3 = 1.7320508075688772;
    const GmVec3 &place = shapesNow.rootLocation.translation;
    measuredAt_ = place;
    clearWay_ = -1.0f;
    const double farthest = std::max({std::fabs(place.x), std::fabs(place.y),
                                      std::fabs(place.z)});
    if (!(farthest < 1.0e6)) {
        return;
    }
    halfDiagonal_ = shapesNow.largestHalfDiagonal;
    double nearest = 1.0e6;
    for (const Other &other : others_) {
        nearest = std::min(nearest, WayToBody(*other.corpus, place));
    }
    // The boxes are off by a few roundings of the places, the car's by those
    // of a rotation that is not quite one, and so are the ends of the way.
    const double rounding = 0.05 + (farthest + std::fabs(nearest)) * 1.0e-5;
    clearWay_ = static_cast<float>(
            nearest - SquareRootOf3 * shapesNow.largestHalfDiagonal -
            rounding);
}

// The groups' sets go on by themselves from there.
void OptimizedCpuCarTick::LeaveSurroundings(void) noexcept {
    surroundings_.isKnown = false;
    const float *const last = surroundings_.lastMinimum;
    for (const Against &against : againsts_) {
        if (against.transforms != nullptr) {
            against.transforms->SetLastPacketCorner(
                    {last[0u], last[1u], last[2u]});
        }
    }
}

void OptimizedCpuCarTick::LearnSurroundings(
        const OptimizedCpuNearLanes &lanes) noexcept {
    Surroundings &known = surroundings_;
    constexpr float Endless = std::numeric_limits<float>::infinity();
    const float clearWay = others_.empty() ? Endless : clearWay_;
    float reach = Endless;
    GmVec3 minimum = {measuredAt_.x - clearWay, measuredAt_.y - clearWay,
                      measuredAt_.z - clearWay};
    GmVec3 maximum = {measuredAt_.x + clearWay, measuredAt_.y + clearWay,
                      measuredAt_.z + clearWay};
    known.setCount = 0u;
    for (Against &against : againsts_) {
        against.hasNearTriangles = false;
        if (against.transforms == nullptr) {
            continue;
        }
        const OptimizedCpuNearTriangleSet &set = against.transforms->NearSet();
        if (known.setCount == known.sets.size() ||
            !set.Covers(lanes.minimumOfAll, lanes.maximumOfAll)) {
            return;
        }
        against.hasNearTriangles = set.Size() != 0u;
        known.sets[known.setCount] = &set;
        known.revisions[known.setCount] = set.Revision();
        ++known.setCount;
        reach = std::min(reach, against.transforms->NearBoxReach());
        minimum = {std::max(minimum.x, set.Minimum().x),
                   std::max(minimum.y, set.Minimum().y),
                   std::max(minimum.z, set.Minimum().z)};
        maximum = {std::min(maximum.x, set.Maximum().x),
                   std::min(maximum.y, set.Maximum().y),
                   std::min(maximum.z, set.Maximum().z)};
    }
    const float lowest[4u] = {minimum.x, minimum.y, minimum.z, -Endless};
    const float highest[4u] = {maximum.x, maximum.y, maximum.z, reach};
    std::copy(std::begin(lowest), std::end(lowest), known.minimum);
    std::copy(std::begin(highest), std::end(highest), known.maximum);
    known.lastMinimum[0u] = lanes.minimumOfAll.x;
    known.lastMinimum[1u] = lanes.minimumOfAll.y;
    known.lastMinimum[2u] = lanes.minimumOfAll.z;
    known.isKnown = true;
}
