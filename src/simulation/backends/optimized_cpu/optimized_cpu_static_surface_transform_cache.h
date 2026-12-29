#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <unordered_map>
#include <vector>

#include "engine/core/cmw_nod.h"
#include "engine/physics/collision/hms_collision_manager.h"
#include "engine/physics/geometry/plug_surface.h"
#include "simulation/backends/optimized_cpu/optimized_cpu_car_tick.h"
#include "simulation/backends/optimized_cpu/optimized_cpu_ellipsoid_mesh_packet.h"
#include "simulation/backends/optimized_cpu/optimized_cpu_near_scene.h"
#include "simulation/backends/optimized_cpu/optimized_cpu_near_triangles.h"
#include "simulation/backends/optimized_cpu/optimized_cpu_static_bvh.h"
#include "simulation/backends/optimized_cpu/optimized_cpu_static_scene_fingerprint.h"

struct CPlugTree;

class OptimizedCpuMovingEllipsoidPacketPlan {
public:
    static constexpr std::size_t MaxNodeCount = 32u;
    static constexpr std::size_t MaxLaneCount = 8u;
    static constexpr std::uint8_t NoParent = 0xffu;

    struct Node {
        const CPlugTree *tree = nullptr;
        std::uint8_t parentNodeIndex = NoParent;
        bool usesLocalTransform = false;
    };

    struct Lane {
        CPlugTree *tree = nullptr;
        CPlugSurface *surface = nullptr;
        std::uint8_t nodeIndex = 0u;
        u32 temporalSlotOrdinal = 0u;
        bool isSphere = false;
    };

    bool TryBuild(const CPlugTree &root) noexcept;
    void Clear(void) noexcept;
    bool IsFor(const CPlugTree &root) const noexcept;

    const Node *NodeData(void) const noexcept {
        return nodes_.data();
    }

    const Lane *LaneData(void) const noexcept {
        return lanes_.data();
    }

    std::size_t NodeCount(void) const noexcept {
        return nodeCount_;
    }

    std::size_t LaneCount(void) const noexcept {
        return laneCount_;
    }

    // One bit for each lane that is a sphere and not an ellipsoid.
    std::uint32_t SphereLanes(void) const noexcept {
        return sphereLanes_;
    }

    bool IsDirectLaneStar(void) const noexcept {
        return directLaneStar_;
    }

    // Whether every shape hangs below the root or below one that does, the
    // body: so are all cars but Stadium's, whose shapes all hang below the
    // root. The root itself has none, and each of the others has a place.
    bool IsBodyAndLeaves(void) const noexcept { return bodyAndLeaves_; }
    // The node of the body, or the root if nothing hangs below another shape.
    std::size_t BodyNodeIndex(void) const noexcept { return bodyNode_; }

private:
    bool TryAppendTree(const CPlugTree &tree,
                       std::uint8_t parentNodeIndex,
                       u32 *nextTemporalSlotOrdinal) noexcept;
    bool HasDirectLaneStarTopology(void) const noexcept;
    void FindBodyAndLeaves(void) noexcept;

    const CPlugTree *sourceRoot_ = nullptr;
    std::array<Node, MaxNodeCount> nodes_{};
    std::array<Lane, MaxLaneCount> lanes_{};
    std::size_t nodeCount_ = 0u;
    std::size_t laneCount_ = 0u;
    std::uint32_t sphereLanes_ = 0u;
    bool directLaneStar_ = false;
    bool bodyAndLeaves_ = false;
    std::uint8_t bodyNode_ = 0u;
};

class OptimizedCpuStaticSurfaceTransformGroup {
public:
    struct TemporalCandidateSpan {
        const u32 *data = nullptr;
        std::size_t size = 0u;
    };

    const CHmsCollisionManagerSColOctreeCell *RecordData(void) const noexcept {
        return sourceRecords_;
    }

    const GmIso4 *InverseData(void) const noexcept {
        return inverses_.data();
    }

    const GmIso4 &InverseAt(u32 staticTreeIndex) const noexcept {
        return inverses_[staticTreeIndex];
    }

    const OptimizedCpuStaticMeshTriangleSidecar *const
            *TriangleSidecarData(void) const noexcept {
        return triangleSidecars_.data();
    }

    const OptimizedCpuStaticMeshTriangleSidecar *TriangleSidecarAt(
            u32 staticTreeIndex) const noexcept {
        return triangleSidecars_[staticTreeIndex];
    }

    const OptimizedCpuCertifiedStaticMeshPacket *CertifiedMeshPacketAt(
            u32 staticTreeIndex) const noexcept {
        const OptimizedCpuCertifiedStaticMeshPacket &packet =
                certifiedMeshPackets_[staticTreeIndex];
        return packet.IsAvailable() ? &packet : nullptr;
    }

    // Of a record with near triangles: only such are collected.
    const OptimizedCpuCertifiedStaticMeshPacket &NearMeshPacketAt(
            u32 staticTreeIndex) const noexcept {
        return certifiedMeshPackets_[staticTreeIndex];
    }

    // The game walks down a hierarchy of boxes to a record's, so a box that
    // only just meets the record's own may miss one of those around it by a
    // rounding. One that meets these smaller bounds meets all of them.
    const GmBoxAligned &SureBoundsAt(u32 recordIndex) const noexcept {
        return recordParents_[recordIndex].sureBounds;
    }
    // The innermost record around this one that a box may miss though it meets
    // this one's: the box is not well inside of it. Itself if there is none.
    u32 ParentToAskOf(u32 recordIndex) const noexcept {
        return recordParents_[recordIndex].parentToAsk;
    }
    // Whether it has a surface and that collides: a block without collision is
    // among the records, too.
    bool CollidesAt(u32 recordIndex) const noexcept {
        return collides_[recordIndex] != 0u;
    }
    // For a box that meets the record's own.
    bool IsReachedBy(const GmBoxAligned &movingBounds,
                     u32 recordIndex) const noexcept;

    FV_TICK_CALL_APART bool TemporalCandidateSpanFor(
            const CPlugTree &movingTree,
            u32 temporalSlotOrdinal,
            const GmBoxAligned &movingBounds,
            TemporalCandidateSpan *result) const noexcept;
    // The triangles of all static surfaces that a lane of the packet can touch,
    // by record and cell; valid until the next call.
    struct NearContacts {
        const OptimizedCpuPacketTriangle *data = nullptr;
        std::size_t size = 0u;
    };
    // Whether the near triangles are those of a region around the lanes; collects
    // them where they are not. False if the lanes are too far out.
    FV_TICK_CALL_APART bool HasNearTrianglesFor(
            const OptimizedCpuNearLanes &lanes) const noexcept;
    FV_TICK_CALL bool NearContactsFor(
            const OptimizedCpuPreparedEllipsoidMeshPacket &prepared,
            const OptimizedCpuNearLanes &lanes,
            NearContacts *result) const noexcept;
    // The set that it searches, and the same for lanes that are known to be in
    // its region. Those leave no trace of where they were; before the next call
    // of NearContactsFor it wants to hear of the last ones.
    const OptimizedCpuNearTriangleSet &NearSet(void) const noexcept {
        return nearRegions_[nearRegionInUse_].triangles;
    }
    // Of the lanes in the region.
    float NearBoxReach(void) const noexcept {
        return nearRegions_[nearRegionInUse_].boxReach;
    }
    FV_TICK_CALL void NearContactsWithin(
            const OptimizedCpuPreparedEllipsoidMeshPacket &prepared,
            const OptimizedCpuNearLanes &lanes,
            NearContacts *result) const noexcept;
    void SetLastPacketCorner(const GmVec3 &corner,
                             bool isInTheAir) const noexcept {
        lastPacketCorner_ = corner;
        lastPacketWasInTheAir_ = isInTheAir;
    }
    // The part of it that does not depend on the place.
    bool BroadPhaseArithmeticIsBoundedFor(
            const CPlugTree &movingTree) const noexcept;
    bool BroadPhaseArithmeticIsBoundedFor(
            const CPlugTree &movingTree,
            const GmIso4 &movingIso) const noexcept;
    void ClearTemporalCandidates(void) const noexcept;

private:
    friend class OptimizedCpuStaticSurfaceTransformCache;

    struct TemporalCandidateEntry {
        const CPlugTree *movingTree = nullptr;
        GmBoxAligned validityBounds{};
        std::vector<u32> candidateRecordIndices;
    };

    TemporalCandidateEntry *TemporalCandidateFallbackFor(
            const CPlugTree &movingTree,
            bool *entryTagMatches) const noexcept;

    struct RecordParent {
        GmBoxAligned sureBounds{};
        u32 parentToAsk = 0u;
    };

    void CollectRecordParents(void);
    FV_TICK_CALL_APART void CollectSurfaceRecords(
            const GmBoxAligned &bounds, std::vector<u32> *recordIndices) const;
    // The triangles of a region of the scene, and the largest
    // OptimizedCpuNearLanes::boxReach that they are for.
    struct NearRegion {
        OptimizedCpuNearTriangleSet triangles;
        float boxReach = 0.0f;

        bool IsFor(const OptimizedCpuNearLanes &lanes) const noexcept {
            return triangles.Covers(lanes.minimumOfAll, lanes.maximumOfAll) &&
                   lanes.boxReach <= boxReach;
        }
    };

    // Goes on to a kept region that is for the lanes, if there is one.
    bool TryKeptNearRegion(const OptimizedCpuNearLanes &lanes) const noexcept;
    // Goes on to the one that is to be collected next.
    NearRegion &TakeNextNearRegion(void) const noexcept;
    void ForgetNearRegions(void) const noexcept;
    void CollectNearTriangles(
            const GmVec3 &packetMinimum,
            const GmVec3 &packetMaximum,
            NearRegion *result) const;

    const CHmsCollisionManagerSGroup *sourceGroup_ = nullptr;
    const CHmsCollisionManagerSColOctreeCell *sourceRecords_ = nullptr;
    std::size_t sourceRecordCount_ = 0u;
    std::vector<RecordParent> recordParents_;
    std::vector<unsigned char> collides_;
    std::vector<GmIso4> inverses_;
    std::vector<const OptimizedCpuStaticMeshTriangleSidecar *>
            triangleSidecars_;
    std::vector<OptimizedCpuCertifiedStaticMeshPacket>
            certifiedMeshPackets_;
    OptimizedCpuStaticBvh surfaceBvh_;
    mutable OptimizedCpuStaticBvh::Scratch surfaceScratch_;
    OptimizedCpuNearScene nearScene_;
    bool staticBroadPhaseArithmeticIsBounded_ = false;
    mutable std::array<const CPlugTree *, 8u> boundedMovingTrees_{};
    mutable std::size_t boundedMovingTreeCount_ = 0u;
    mutable std::array<TemporalCandidateEntry, 64u>
            ordinalTemporalCandidates_{};
    mutable std::vector<TemporalCandidateEntry> temporalCandidates_;
    mutable bool hasTemporalCandidates_ = false;
    // The triangles around the car and on its way: every pass searches those of
    // one region. They depend on the scene alone and stay right for as long as
    // it is there. A search returns to the same few states time and again, so
    // the first regions after a return are kept. All others have the one last
    // place, which so stays in the nearest cache.
    static constexpr std::size_t RegionsAfterReturn = 2u;
    static constexpr std::size_t FirstNearRegions = 2u * RegionsAfterReturn;
    static constexpr std::size_t NearRegions = FirstNearRegions + 1u;
    mutable std::array<NearRegion, NearRegions> nearRegions_;
    mutable std::size_t nearRegionInUse_ = 0u;
    mutable std::size_t nextFirstNearRegion_ = 0u;
    mutable std::size_t regionsSinceReturn_ = 0u;
    mutable GmVec3 lastPacketCorner_{};
    mutable bool lastPacketWasInTheAir_ = false;
    mutable std::vector<u32> nearRecords_;
    mutable std::vector<OptimizedCpuPacketTriangle> nearContacts_;
};

// The triangle grids of a map's meshes. They depend on the mesh alone and take
// long on maps with large ones, so every run in the same map uses them again.
class OptimizedCpuMeshSidecars {
public:
    std::shared_ptr<const OptimizedCpuStaticMeshTriangleSidecar> Find(
            const GmSurfMesh &mesh) const;
    void Keep(CPlugSurface &surface,
              const GmSurfMesh &mesh,
              std::shared_ptr<const OptimizedCpuStaticMeshTriangleSidecar>
                      sidecar);
    void Clear(void) noexcept;

private:
    struct Entry {
        // Keeps the mesh alive, so that no other one gets its address.
        CMwNodRef<CPlugSurface> surface;
        std::shared_ptr<const OptimizedCpuStaticMeshTriangleSidecar> sidecar;
    };
    std::unordered_map<const GmSurfMesh *, Entry> entries_;
};

class OptimizedCpuStaticSurfaceTransformCache {
public:
    OptimizedCpuStaticSurfaceTransformCache(void) = default;
    OptimizedCpuStaticSurfaceTransformCache(
            OptimizedCpuStaticSurfaceTransformCache &&) = default;
    OptimizedCpuStaticSurfaceTransformCache &operator=(
            OptimizedCpuStaticSurfaceTransformCache &&) = default;
    ~OptimizedCpuStaticSurfaceTransformCache(void);

    OptimizedCpuStaticSurfaceTransformCache(
            const OptimizedCpuStaticSurfaceTransformCache &) = delete;
    OptimizedCpuStaticSurfaceTransformCache &operator=(
            const OptimizedCpuStaticSurfaceTransformCache &) = delete;

    bool TryRebuild(
            const CHmsCollisionManagerSZone &zone,
            OptimizedCpuMeshSidecars *kept = nullptr) noexcept;
    void Clear(void) noexcept;
    void ClearTemporalCandidates(void) noexcept;
    bool CertifyForAdvance(
            const CHmsCollisionManagerSZone &zone,
            const CPlugTree *movingTree = nullptr) noexcept;
    bool CertifyForRuntimeAdvance(
            const CHmsCollisionManagerSZone &zone,
            const CPlugTree *movingTree) noexcept;
    void ClearRuntimeTemporalCandidates(
            const CHmsCollisionManagerSZone &zone,
            const CPlugTree *movingTree) noexcept;
    bool IsFor(const CHmsCollisionManagerSZone &zone) const noexcept;
    bool IsCertifiedFor(
            const CHmsCollisionManagerSZone &zone) const noexcept;
    const OptimizedCpuStaticSurfaceTransformGroup *GroupFor(
            const CHmsCollisionManagerSGroup &group) const noexcept;
    std::optional<OptimizedCpuStaticSceneFingerprint>
            CaptureSourceFingerprintForTesting(void) const noexcept;
    // One to eight ellipsoids and spheres.
    const OptimizedCpuMovingEllipsoidPacketPlan *MovingShapesPlanFor(
            const CPlugTree &movingTree) const noexcept;
    // The same, made anew if the last one was for another tree, whose plan is
    // gone then. The boxes of the tree are up to date.
    const OptimizedCpuMovingEllipsoidPacketPlan *MakeMovingShapesPlanFor(
            const CPlugTree &movingTree) const noexcept;
    OptimizedCpuCarTick &CarTick(void) const noexcept { return carTick_; }

private:
    const CHmsCollisionManagerSZone *sourceZone_ = nullptr;
    const CHmsCollisionManagerSZone *certifiedZone_ = nullptr;
    const CPlugTree *certifiedMovingTree_ = nullptr;
    std::array<OptimizedCpuStaticSurfaceTransformGroup,
               CHmsCollisionManager_GroupCount> groups_{};
    OptimizedCpuMeshSidecars triangleSidecars_;
    std::vector<const GmSurfMesh *> unavailableTriangleSidecarMeshes_;
    mutable OptimizedCpuMovingEllipsoidPacketPlan movingEllipsoidPacketPlan_;
    mutable OptimizedCpuCarTick carTick_;
};
