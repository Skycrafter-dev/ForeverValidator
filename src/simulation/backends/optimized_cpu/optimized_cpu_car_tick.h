#ifndef FOREVERVALIDATOR_OPTIMIZED_CPU_CAR_TICK_H
#define FOREVERVALIDATOR_OPTIMIZED_CPU_CAR_TICK_H

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "engine/physics/collision/hms_collision.h"

#include "engine/physics/collision/hms_collision_manager.h"
#include "engine/physics/dynamics/hms_item.h"
#include "simulation/backends/optimized_cpu/optimized_cpu_ellipsoid_mesh_packet.h"
#include "simulation/backends/optimized_cpu/optimized_cpu_near_triangles.h"
#include "simulation/backends/optimized_cpu/optimized_cpu_vector3.h"

#if defined(__SSE2__)
#include <emmintrin.h>
#endif

struct CHmsCorpus;
struct CPlugTree;
class OptimizedCpuMovingEllipsoidPacketPlan;
class OptimizedCpuStaticSurfaceTransformCache;
class OptimizedCpuStaticSurfaceTransformGroup;

namespace forevervalidator::simulation {
class OptimizedCpuVehicleCollisionBoundsPlan;
}

// How the shapes of a car hang together that is not Stadium's: some at its body,
// the others at the root.
struct OptimizedCpuCarLayout {
    // All bits of a lane whose shape hangs below the body, none of another's.
    alignas(32) std::array<std::int32_t, 8u> belowBody;
    // Where each shape is in its parent's space, and the body in the root's.
    // The lanes left over are the first one again.
    std::array<const GmIso4 *, 8u> places;
    const GmIso4 *body;
    // The places when boxReach was measured, by value. It holds while no shape
    // is turned and those of the body are not moved either.
    std::array<OptimizedCpuPacketFloatLanes, 12u> measured;
    // OptimizedCpuNearLanes::boxReach.
    float boxReach;
    // The boxes of the shapes' trees, as they are while the measure holds: the
    // centers without the shape's own translation, and the half extents. Not
    // all trees have such.
    bool hasBoxes;
    std::array<OptimizedCpuPacketFloatLanes, 3u> turnedCenters;
    std::array<OptimizedCpuPacketFloatLanes, 3u> halfExtents;
    std::uint32_t lanesInUse;
    std::uint32_t sphereLanes;
    // Zero for the others.
    OptimizedCpuPacketFloatLanes sphereRadii;
    // How much farther than its shape the search takes a lane to reach. Not
    // zero for a sphere that touches the end of an edge from farther away than
    // its radius, and for a stretched lane.
    bool hasLooseLanes;
    std::array<float, 8u> looseness;
    // The lanes whose axes are not quite turned ones: the search takes a
    // slightly larger shape, whose turn in the root's space this is.
    std::uint32_t stretchedLanes;
    std::array<GmMat3, 8u> turns;
};

// The rotation's columns and the translation of the root and of the body in the
// world, each in a register's place.
struct alignas(16) OptimizedCpuCarParents {
    float root[4u][4u];
    float body[4u][4u];
};

// The shapes of a car. Their sizes, materials and buffers stay from pass to
// pass, only their places are new in each.
struct OptimizedCpuCarShapes {
    OptimizedCpuPreparedEllipsoidMeshPacket prepared;
    OptimizedCpuNearLanes lanes;
    OptimizedCpuNearStar star;
    // Its static members and the group pair are those of the last contact.
    OptimizedCpuPacketContactOwners owners;
    OptimizedCpuPassContacts contacts;
    GmIso4 rootLocation;
    // The largest half diagonal of their boxes.
    float largestHalfDiagonal;
    // Only of a car that is not Stadium's.
    OptimizedCpuCarLayout layout;
    // What the search takes for the lanes if some are stretched.
    OptimizedCpuPreparedEllipsoidMeshPacket searched;
    bool isAvailable;
};

// The contacts of a car that stands still, at the same place to the last bit:
// kept when a second pass finds it there, for those that follow.
class OptimizedCpuCarRest {
public:
    using Vector = forevervalidator::simulation::OptimizedCpuVector3;
    using Columns = forevervalidator::simulation::OptimizedCpuColumns3;

    void Clear(void) noexcept {
        hasPlace_ = false;
        hasContacts_ = false;
    }
    bool IsAt(const Columns &rotation, const Vector &position) const noexcept {
        return hasPlace_ && position_.IsSame(position) &&
               rotation_.x.IsSame(rotation.x) &&
               rotation_.y.IsSame(rotation.y) && rotation_.z.IsSame(rotation.z);
    }
    void SetPlace(const Columns &rotation, const Vector &position) noexcept {
        rotation_ = rotation;
        position_ = position;
        hasPlace_ = true;
        hasContacts_ = false;
    }
    // Whether the shapes too are where they were when they were kept.
    bool HasContactsOf(
            const OptimizedCpuMovingEllipsoidPacketPlan &plan) const noexcept;
    const std::vector<SHmsPhysicalCollision> &Contacts(void) const noexcept {
        return contacts_;
    }
    void Keep(const OptimizedCpuMovingEllipsoidPacketPlan &plan,
              const CHmsCollisionBuffer &contacts);

private:
    Columns rotation_;
    Vector position_;
    bool hasPlace_ = false;
    bool hasContacts_ = false;
    std::array<GmIso4, 9u> places_{};
    std::size_t placeCount_ = 0u;
    std::vector<SHmsPhysicalCollision> contacts_;
};

// What the passes of one tick have in common when nothing but the car itself
// changes between them: it is found out once and not in every pass. It outlives
// the tick as far as the zone's bodies stay the same.
//
// The boxes of the car's tree wait meanwhile until something asks for them. In
// a pass that the triangles near the car settle, nothing does.
class OptimizedCpuCarTick {
public:
    using Bounds = forevervalidator::simulation::
            OptimizedCpuVehicleCollisionBoundsPlan;

    // From here on the boxes of the tree can wait.
    void Begin(const Bounds *bounds) noexcept;
    // After Begin and before the first pass, instead of the zone's
    // PrepareCollisions. False,
    // and everything goes the general way, if the car is not the only body that
    // has speeds or its group is not as expected.
    bool Plan(CHmsCollisionManagerSZone &zone,
              CHmsCorpus &car,
              const OptimizedCpuStaticSurfaceTransformCache &transforms,
              float squaredSpeed,
              bool sizesMayChange);
    void End(void) noexcept;
    // Between Begin and End.
    bool IsOpen(void) const noexcept { return bounds_ != nullptr; }
    // Of the plan and the shapes, whatever they were for.
    void Forget(void) noexcept;

    bool IsFor(const CHmsCorpus &corpus) const noexcept {
        return isPlanned_ && car_ == &corpus;
    }
    // The boxes of the car's tree are up to date afterwards.
    void MakeBoxes(void) const noexcept;

    // Another body of a group that the car's is against.
    struct Other {
        CHmsCorpus *corpus;
        // Without it, only a car that is faster looks for it.
        bool always;
        bool enabled;
    };
    struct Against {
        CHmsCollisionManagerSGroup *target;
        const CHmsItem::SHmsCollisionGroupPair *groupPair;
        // Null if it has no static surfaces.
        const OptimizedCpuStaticSurfaceTransformGroup *transforms;
        bool arithmeticIsBounded;
        std::size_t firstOther;
        std::size_t endOther;
        // Within the surroundings.
        bool hasNearTriangles;
    };
    const std::vector<Against> &Againsts(void) const noexcept {
        return againsts_;
    }
    const std::vector<Other> &Others(void) const noexcept { return others_; }
    const OptimizedCpuMovingEllipsoidPacketPlan *ShapesPlan(
            void) const noexcept {
        return shapesPlan_;
    }

    // Whether no other body's box can meet one of the car's, whose shapes are
    // these. It mostly takes a look at how far the car has come since the
    // distance to all of them was measured.
    bool OthersAreFar(const OptimizedCpuCarShapes &shapes) noexcept;

    // Whether the shapes are in a part of the world where no other body is and
    // the groups' near triangles are known. Then a pass only has to search those
    // of the groups with HasNearTriangles.
    bool IsWithinSurroundings(const OptimizedCpuNearLanes &lanes) noexcept {
#if defined(__SSE2__)
        if (!surroundings_.isKnown) {
            return false;
        }
        const __m128 minimum = _mm_load_ps(&lanes.minimumOfAll.x);
        const __m128 isOutside = _mm_or_ps(
                _mm_cmpnge_ps(minimum, _mm_load_ps(surroundings_.minimum)),
                _mm_cmpnle_ps(_mm_load_ps(&lanes.maximumOfAll.x),
                              _mm_load_ps(surroundings_.maximum)));
        bool isWithin = _mm_movemask_ps(isOutside) == 0;
        for (std::size_t index = 0u; index < surroundings_.setCount; ++index) {
            isWithin &= surroundings_.sets[index]->Revision() ==
                        surroundings_.revisions[index];
        }
        if (isWithin) {
            _mm_store_ps(surroundings_.lastMinimum, minimum);
            return true;
        }
        LeaveSurroundings();
#else
        (void)lanes;
#endif
        return false;
    }
    bool HasNearTriangles(const Against &against) const noexcept {
        return against.hasNearTriangles;
    }
    // After a pass that has asked OthersAreFar and found them so, and searched
    // the near triangles of all groups.
    void LearnSurroundings(const OptimizedCpuNearLanes &lanes) noexcept;
    // What the shapes are like has changed.
    void ForgetSurroundings(void) noexcept { surroundings_.isKnown = false; }

    OptimizedCpuCarShapes shapes;
    bool shapesAreFilled = false;
    OptimizedCpuCarRest rest;

private:
    bool Collect(CHmsCollisionManagerSZone &zone,
                 CHmsCorpus &car,
                 const OptimizedCpuStaticSurfaceTransformCache &transforms);
    void MeasureOthers(const OptimizedCpuCarShapes &shapes) noexcept;
    void LeaveSurroundings(void) noexcept;

    const Bounds *bounds_ = nullptr;
    bool isPlanned_ = false;
    CHmsCorpus *car_ = nullptr;
    // A map can give the same corpus another car, in the middle of an advance.
    const CPlugTree *carTree_ = nullptr;

    // What the collection below is for.
    const CHmsCollisionManagerSZone *zone_ = nullptr;
    u32 bodiesRevision_ = 0u;
    // What the shapes are for.
    u32 boundsRevision_ = 0u;
    bool isCollected_ = false;
    bool isAvailable_ = false;
    bool sizesChanged_ = false;
    const OptimizedCpuMovingEllipsoidPacketPlan *shapesPlan_ = nullptr;
    std::vector<Against> againsts_;
    std::vector<Other> others_;

    // Every shape is no farther than clearWay_ from measuredAt_ on any axis:
    // then no body is met.
    GmVec3 measuredAt_{};
    float clearWay_ = -1.0f;
    float halfDiagonal_ = 0.0f;
    unsigned int passesToWait_ = 0u;

    // As minimumOfAll and maximumOfAll with what follows them.
    struct alignas(16) Surroundings {
        float minimum[4u];
        float maximum[4u];
        // Of the last lanes that were within.
        float lastMinimum[4u];
        // Of all groups that have static surfaces.
        std::array<const OptimizedCpuNearTriangleSet *,
                   CHmsCollisionManager_GroupCount> sets;
        std::array<u32, CHmsCollisionManager_GroupCount> revisions;
        std::size_t setCount;
        bool isKnown = false;
    };
    Surroundings surroundings_;
};

#endif
