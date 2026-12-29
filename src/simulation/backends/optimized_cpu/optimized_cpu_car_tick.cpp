#include "simulation/backends/optimized_cpu/optimized_cpu_float_rules.h"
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
#include "simulation/backends/optimized_cpu/optimized_cpu_branch_hints.h"
#include "simulation/backends/optimized_cpu/optimized_cpu_flat_car.h"
#include "simulation/backends/optimized_cpu/optimized_cpu_static_surface_transform_cache.h"
#include "simulation/backends/optimized_cpu/optimized_cpu_vehicle_collision_bounds_plan.h"

#if defined(__SSE2__)
#include <emmintrin.h>
#endif

#if defined(__GNUC__) || defined(__clang__)
#define FV_CAR_TICK_NOINLINE __attribute__((noinline))
#else
#define FV_CAR_TICK_NOINLINE __declspec(noinline)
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
        bool sizesMayChange,
        forevervalidator::simulation::OptimizedCpuFlatCar *flat) {
    if (FV_UNLIKELY(sizesMayChange || sizesChanged_ || !isCollected_ ||
                    boundsRevision_ != bounds_->Revision() ||
                    zone_ != &zone || car_ != &car ||
                    carTree_ != car.CollisionTree() ||
                    bodiesRevision_ != zone.BodiesRevision())) {
#if FOREVERVALIDATOR_INLINE_X86_BINARY32
        // It looks at the car's objects, for which a run may still be on.
        if (flat != nullptr) {
            flat->PublishPose();
        }
#endif
        PlanAnew(zone, car, transforms, sizesMayChange);
    }
    isPlanned_ = isAvailable_ && std::isfinite(squaredSpeed);
    // As ComputeIsToPerformCollisions: the others stand still.
    isFaster_ = squaredSpeed > PhysicsTolerance::CollisionSpeedSquared;
    return isPlanned_;
}

// Finds out again what has changed of all that a plan is made of.
FV_CAR_TICK_NOINLINE void OptimizedCpuCarTick::PlanAnew(
        CHmsCollisionManagerSZone &zone,
        CHmsCorpus &car,
        const OptimizedCpuStaticSurfaceTransformCache &transforms,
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
}

bool OptimizedCpuCarTick::Collect(
        CHmsCollisionManagerSZone &zone,
        CHmsCorpus &car,
        const OptimizedCpuStaticSurfaceTransformCache &transforms) {
    againsts_.clear();
    others_.clear();
    areBodiesKnown_ = false;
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

#if defined(__SSE2__)
namespace {

// How far a wheel may be from where it was, upwards or downwards.
constexpr float WheelRoom = 0.12f;
// Of the empty space on each side: more than all roundings of places nearer
// than FarthestPlace, which are a few of their last places (0.002).
constexpr float SpaceRoom = 0.02f;
constexpr float FarthestPlace = 16384.0f;
// The lanes of the wheels.
constexpr std::size_t FirstWheel = 4u;

__m128 WithoutSign(__m128 values) noexcept {
    return _mm_andnot_ps(_mm_set1_ps(-0.0f), values);
}

// As the search demands it of the car's place: another place goes by the exact
// collision with every triangle, which is not known to keep to the box.
bool IsTurnOnly(const OptimizedCpuCarRest::Columns &rotation) noexcept {
    __m128 rows[4u] = {rotation.x.lanes, rotation.y.lanes, rotation.z.lanes,
                       _mm_setzero_ps()};
    _MM_TRANSPOSE4_PS(rows[0u], rows[1u], rows[2u], rows[3u]);
    __m128 lengths = _mm_setzero_ps();
    __m128 angles = _mm_setzero_ps();
    for (std::size_t axis = 0u; axis < 3u; ++axis) {
        const __m128 row = rows[axis];
        lengths = _mm_add_ps(lengths, _mm_mul_ps(row, row));
        angles = _mm_add_ps(
                angles,
                _mm_mul_ps(row, _mm_shuffle_ps(row, row, _MM_SHUFFLE(3, 0, 2, 1))));
    }
    const __m128 tolerance = _mm_set1_ps(0.4e-5f);
    const __m128 isFine = _mm_and_ps(
            _mm_cmplt_ps(WithoutSign(_mm_sub_ps(lengths, _mm_set1_ps(1.0f))),
                         tolerance),
            _mm_cmplt_ps(WithoutSign(angles), tolerance));
    return (_mm_movemask_ps(isFine) & 7) == 7;
}

// The box around two boxes that are turned and moved. For any matrix it holds all
// that they do: on each axis a point of one is off its middle by a sum of the
// matrix' values times no more than half the box.
void BoxInWorld(const OptimizedCpuCarRest::Columns &rotation,
                const OptimizedCpuCarRest::Vector &position,
                const float (&middles)[2u][4u],
                const float (&halves)[2u][4u],
                __m128 *lowest,
                __m128 *highest) noexcept {
    const __m128 x = rotation.x.lanes;
    const __m128 y = rotation.y.lanes;
    const __m128 z = rotation.z.lanes;
    __m128 low[2u];
    __m128 high[2u];
    for (std::size_t box = 0u; box < 2u; ++box) {
        const float (&middle)[4u] = middles[box];
        const float (&half)[4u] = halves[box];
        const __m128 center = _mm_add_ps(
                _mm_add_ps(_mm_mul_ps(x, _mm_set1_ps(middle[0u])),
                           _mm_mul_ps(y, _mm_set1_ps(middle[1u]))),
                _mm_mul_ps(z, _mm_set1_ps(middle[2u])));
        const __m128 reach = _mm_add_ps(
                _mm_add_ps(
                        _mm_mul_ps(WithoutSign(x), _mm_set1_ps(half[0u])),
                        _mm_mul_ps(WithoutSign(y), _mm_set1_ps(half[1u]))),
                _mm_mul_ps(WithoutSign(z), _mm_set1_ps(half[2u])));
        low[box] = _mm_sub_ps(center, reach);
        high[box] = _mm_add_ps(center, reach);
    }
    // Where a place is no number, both boxes' ends are none.
    *lowest = _mm_add_ps(_mm_min_ps(low[0u], low[1u]), position.lanes);
    *highest = _mm_add_ps(_mm_max_ps(high[0u], high[1u]), position.lanes);
}

}  // namespace

// But for the heights of the wheels.
bool OptimizedCpuCarTick::ShapesAreAsInEmptySpace(
        const forevervalidator::simulation::OptimizedCpuFlatCar &flat)
        const noexcept {
    if (!flat.HasWheelsAt(shapes.star.places.data() + FirstWheel)) {
        return false;
    }
    __m128 isOff = _mm_setzero_ps();
    __m128 isLastOff[2u] = {_mm_setzero_ps(), _mm_setzero_ps()};
    for (std::size_t lane = 0u; lane < 8u; ++lane) {
        const float *const now = &shapes.star.places[lane]->rotation.basisX.x;
        const float (&then)[3u][4u] = space_.places[lane];
        isOff = _mm_or_ps(
                isOff,
                _mm_or_ps(_mm_cmpneq_ps(_mm_loadu_ps(now), _mm_load_ps(then[0u])),
                          _mm_cmpneq_ps(_mm_loadu_ps(now + 4u),
                                        _mm_load_ps(then[1u]))));
        __m128 &isRowOff = isLastOff[lane / FirstWheel];
        isRowOff = _mm_or_ps(
                isRowOff,
                _mm_cmpneq_ps(_mm_loadu_ps(now + 8u), _mm_load_ps(then[2u])));
    }
    constexpr int AllButHeight = 0xb;
    return (_mm_movemask_ps(_mm_or_ps(isOff, isLastOff[0u])) |
            (_mm_movemask_ps(isLastOff[1u]) & AllButHeight)) == 0;
}

// Every comparison here fails for what is no number.
bool OptimizedCpuCarTick::IsWithinEmptySpace(
        const OptimizedCpuCarRest::Columns &rotation,
        const OptimizedCpuCarRest::Vector &position,
        forevervalidator::simulation::OptimizedCpuFlatCar &flat) noexcept {
    EmptySpace &space = space_;
    __m128 lowest;
    __m128 highest;
    BoxInWorld(rotation, position, space.middles, space.halves, &lowest,
               &highest);
    const __m128 isInside = _mm_and_ps(
            _mm_cmple_ps(_mm_load_ps(space.minimum), lowest),
            _mm_cmple_ps(highest, _mm_load_ps(space.maximum)));
    const __m128 isOff = _mm_cmpnle_ps(
            WithoutSign(_mm_sub_ps(flat.WheelHeights(),
                                   _mm_load_ps(space.heights))),
            _mm_set1_ps(WheelRoom));
    // The heights are the only ones that a step changes; the wheels' trees need
    // not have them yet.
    if (!flat.ShapesStayInSpace()) {
        if (!ShapesAreAsInEmptySpace(flat)) {
            space.isKnown = false;
            space.passesToWait = 0u;
            return false;
        }
        flat.SetShapesStayInSpace();
    }
    if ((_mm_movemask_ps(isInside) & 7) != 7 || _mm_movemask_ps(isOff) != 0 ||
        !IsTurnOnly(rotation)) {
        space.isKnown = false;
        // One that lasts hardly longer than it takes to make is not worth it.
        space.passesToWait = space.uses < 3u ? 4u : 0u;
        return false;
    }
    ++space.uses;
    _mm_store_ps(surroundings_.lastMinimum,
                 _mm_add_ps(position.lanes, _mm_load_ps(space.toCorner)));
    return true;
}

// The box of each triangle, with all that the exact collision may be off by,
// is on the far side of one of the space's six sides. So the search finds none
// of them for a shape whose box is in the space, whichever set they are in.
void OptimizedCpuCarTick::MakeEmptySpace(
        const OptimizedCpuCarRest::Columns &rotation,
        const OptimizedCpuCarRest::Vector &position,
        forevervalidator::simulation::OptimizedCpuFlatCar &flat) noexcept {
    EmptySpace &space = space_;
    space.isKnown = false;
    if (space.passesToWait != 0u) {
        --space.passesToWait;
        return;
    }
    space.passesToWait = 2u;
    if (!surroundings_.isKnown ||
        !flat.HasWheelsAt(shapes.star.places.data() + FirstWheel)) {
        return;
    }
    _mm_store_ps(space.heights, flat.WheelHeights());
    // The shapes' boxes along the axes of the car.
    constexpr float Endless = std::numeric_limits<float>::infinity();
    float lows[2u][3u] = {{Endless, Endless, Endless}, {Endless, Endless, Endless}};
    float highs[2u][3u] = {{-Endless, -Endless, -Endless},
                           {-Endless, -Endless, -Endless}};
    const OptimizedCpuPreparedEllipsoidMeshPacket &prepared = shapes.prepared;
    for (std::size_t lane = 0u; lane < 8u; ++lane) {
        // Of a shape where the root is, this is not its place, but never changes.
        GmIso4 place = *shapes.star.places[lane];
        std::memcpy(space.places[lane], &place, sizeof(place));
        if ((shapes.star.atRoot >> lane & 1u) != 0u) {
            place = GmIso4{};
            place.rotation.basisX.x = 1.0f;
            place.rotation.basisY.y = 1.0f;
            place.rotation.basisZ.z = 1.0f;
        }
        if (lane >= FirstWheel) {
            place.translation.y = space.heights[lane - FirstWheel];
        }
        static_assert(sizeof(place) == sizeof(space.places[lane]));
        float (&low)[3u] = lows[lane / 4u];
        float (&high)[3u] = highs[lane / 4u];
        const GmVec3 *const axes = &place.rotation.basisX;
        const float radii[3u] = {prepared.radiiX.values[lane],
                                 prepared.radiiY.values[lane],
                                 prepared.radiiZ.values[lane]};
        const float centers[3u] = {place.translation.x, place.translation.y,
                                   place.translation.z};
        const float turned[3u][3u] = {{axes[0u].x, axes[1u].x, axes[2u].x},
                                      {axes[0u].y, axes[1u].y, axes[2u].y},
                                      {axes[0u].z, axes[1u].z, axes[2u].z}};
        for (std::size_t axis = 0u; axis < 3u; ++axis) {
            const float x = turned[axis][0u] * radii[0u];
            const float y = turned[axis][1u] * radii[1u];
            const float z = turned[axis][2u] * radii[2u];
            const float reach = std::sqrt((x * x + y * y) + z * z) * 1.001f +
                    (axis == 1u && lane >= FirstWheel ? WheelRoom : 0.0f);
            low[axis] = std::min(low[axis], centers[axis] - reach);
            high[axis] = std::max(high[axis], centers[axis] + reach);
        }
    }
    for (std::size_t box = 0u; box < 2u; ++box) {
        for (std::size_t axis = 0u; axis < 3u; ++axis) {
            const float low = lows[box][axis];
            const float high = highs[box][axis];
            space.middles[box][axis] = (low + high) * 0.5f;
            space.halves[box][axis] = (high - low) * 0.5f;
        }
        space.middles[box][3u] = 0.0f;
        space.halves[box][3u] = 0.0f;
    }
    alignas(16) float lowest[4u];
    alignas(16) float highest[4u];
    {
        __m128 lowestNow;
        __m128 highestNow;
        BoxInWorld(rotation, position, space.middles, space.halves, &lowestNow,
                   &highestNow);
        _mm_store_ps(lowest, lowestNow);
        _mm_store_ps(highest, highestNow);
    }
    for (std::size_t axis = 0u; axis < 3u; ++axis) {
        space.minimum[axis] =
                std::max(surroundings_.minimum[axis], -FarthestPlace) + SpaceRoom;
        space.maximum[axis] =
                std::min(surroundings_.maximum[axis], FarthestPlace) - SpaceRoom;
        // Also where one of them is no number.
        if (!(space.minimum[axis] <= lowest[axis] &&
              highest[axis] <= space.maximum[axis])) {
            return;
        }
    }
    space.minimum[3u] = 0.0f;
    space.maximum[3u] = 0.0f;
    for (std::size_t plain = 0u; plain < surroundings_.plainCount; ++plain) {
        const OptimizedCpuNearFaces &set =
                surroundings_.plainAgainsts[plain]->transforms->NearSet().Faces();
        // The upper end of each axis and the lower one's negative, in steps, of
        // the car and of the space.
        std::int32_t own[6u];
        std::int32_t ends[6u];
        for (std::size_t axis = 0u; axis < 3u; ++axis) {
            // The car is within the set's region, so these are small.
            own[2u * axis] = static_cast<std::int32_t>(
                    (highest[axis] - set.middle[axis]) * set.steps[axis]);
            own[2u * axis + 1u] = static_cast<std::int32_t>(
                    (set.middle[axis] - lowest[axis]) * set.steps[axis]);
            ends[2u * axis] = 32767;
            ends[2u * axis + 1u] = 32767;
        }
        for (std::size_t index = 0u; index < set.size; ++index) {
            const OptimizedCpuNearFace &face = set.faces[index];
            std::int32_t best = 0;
            std::size_t side = 6u;
            bool isApart = false;
            for (std::size_t axis = 0u; axis < 3u; ++axis) {
                const std::int32_t pair = face.ends[axis];
                const std::int32_t of[2u] = {
                    static_cast<std::int16_t>(static_cast<std::uint32_t>(pair) &
                                              0xffffu),
                    static_cast<std::int16_t>(
                            static_cast<std::uint32_t>(pair) >> 16u)};
                for (std::size_t end = 0u; end < 2u; ++end) {
                    const std::size_t at = 2u * axis + end;
                    isApart = isApart || ends[at] < of[end];
                    if (of[end] - own[at] > best) {
                        best = of[end] - own[at];
                        side = at;
                    }
                }
            }
            if (isApart) {
                continue;
            }
            if (side == 6u) {
                return;
            }
            ends[side] = own[side] + best - 1;
        }
        for (std::size_t axis = 0u; axis < 3u; ++axis) {
            const auto wayOf = [&](std::size_t at) {
                return static_cast<float>(ends[at]) / set.steps[axis] - SpaceRoom;
            };
            space.maximum[axis] = std::min(
                    space.maximum[axis], set.middle[axis] + wayOf(2u * axis));
            space.minimum[axis] = std::max(
                    space.minimum[axis],
                    set.middle[axis] - wayOf(2u * axis + 1u));
            if (!(space.minimum[axis] <= lowest[axis] &&
                  highest[axis] <= space.maximum[axis])) {
                return;
            }
        }
    }
    _mm_store_ps(space.toCorner,
                 _mm_sub_ps(_mm_load_ps(&shapes.lanes.minimumOfAll.x),
                            position.lanes));
    space.uses = 0u;
    space.passesToWait = 0u;
    space.isKnown = true;
}
#else
bool OptimizedCpuCarTick::IsWithinEmptySpace(
        const OptimizedCpuCarRest::Columns &,
        const OptimizedCpuCarRest::Vector &,
        forevervalidator::simulation::OptimizedCpuFlatCar &) noexcept {
    return false;
}

void OptimizedCpuCarTick::MakeEmptySpace(
        const OptimizedCpuCarRest::Columns &,
        const OptimizedCpuCarRest::Vector &,
        forevervalidator::simulation::OptimizedCpuFlatCar &) noexcept {}

bool OptimizedCpuCarTick::ShapesAreAsInEmptySpace(
        const forevervalidator::simulation::OptimizedCpuFlatCar &)
        const noexcept {
    return false;
}
#endif

// The groups' sets go on by themselves from there.
void OptimizedCpuCarTick::LeaveSurroundings(void) noexcept {
    surroundings_.isKnown = false;
    space_.isKnown = false;
    const float *const last = surroundings_.lastMinimum;
    for (const Against &against : againsts_) {
        if (against.transforms != nullptr) {
            against.transforms->SetLastPacketCorner(
                    {last[0u], last[1u], last[2u]}, isInTheAir_);
        }
    }
}

bool OptimizedCpuCarTick::LookAround(void) noexcept {
    if (!others_.empty() && !OthersAreFar(shapes)) {
        return false;
    }
    for (const Against &against : againsts_) {
        if (against.transforms != nullptr &&
            (!against.arithmeticIsBounded ||
             !against.transforms->HasNearTrianglesFor(shapes.lanes))) {
            return false;
        }
    }
    LearnSurroundings(shapes.lanes);
    return surroundings_.isPlain && IsWithinSurroundings(shapes.lanes);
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
    known.isStar = shapesPlan_ != nullptr && shapesPlan_->IsDirectLaneStar() &&
            shapesPlan_->LaneCount() ==
                    OptimizedCpuMovingEllipsoidPacketPlan::MaxLaneCount;
    known.isPlain = (known.isStar || (shapesPlan_ != nullptr &&
                                      shapesPlan_->IsBodyAndLeaves())) &&
            OptimizedCpuEllipsoidMeshPacketAvailable();
    known.plainCount = 0u;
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
        if (against.hasNearTriangles) {
            // What the packets make tells the groups apart by their pairs.
            if (known.plainCount == known.plainAgainsts.size() ||
                (known.plainCount != 0u &&
                 known.plainAgainsts[0u]->groupPair == against.groupPair)) {
                known.isPlain = false;
            } else {
                known.plainAgainsts[known.plainCount++] = &against;
            }
        }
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

#undef FV_CAR_TICK_NOINLINE
