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
#include "simulation/backends/optimized_cpu/optimized_cpu_near_triangles.h"
#include "simulation/backends/optimized_cpu/optimized_cpu_static_bvh.h"
#include "simulation/backends/optimized_cpu/optimized_cpu_static_scene_fingerprint.h"

struct CPlugTree;

class OptimizedCpuMovingEllipsoidPacketPlan {
public:
    static constexpr std::size_t MaxNodeCount = 32u;
    static constexpr std::size_t MaxLaneCount = 8u;
    static constexpr std::size_t MaxOperationCount =
            MaxNodeCount + MaxLaneCount;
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

    enum class OperationKind : std::uint8_t {
        ComposeNode,
        EmitLane,
    };

    struct Operation {
        OperationKind kind = OperationKind::ComposeNode;
        std::uint8_t index = 0u;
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

    const Operation *OperationData(void) const noexcept {
        return operations_.data();
    }

    std::size_t NodeCount(void) const noexcept {
        return nodeCount_;
    }

    std::size_t LaneCount(void) const noexcept {
        return laneCount_;
    }

    std::size_t OperationCount(void) const noexcept {
        return operationCount_;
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
    std::array<Operation, MaxOperationCount> operations_{};
    std::size_t nodeCount_ = 0u;
    std::size_t laneCount_ = 0u;
    std::size_t operationCount_ = 0u;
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
    // For a box that meets the record's own.
    bool IsReachedBy(const GmBoxAligned &movingBounds,
                     u32 recordIndex) const noexcept;

    bool TemporalCandidateSpanFor(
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
    bool NearContactsFor(
            const OptimizedCpuPreparedEllipsoidMeshPacket &prepared,
            const OptimizedCpuNearLanes &lanes,
            NearContacts *result) const noexcept;
    bool WholeTreeBoundsOverlapAnySurface(
            const GmBoxAligned &movingBounds) const noexcept;
    // The part of it that does not depend on the place.
    bool BroadPhaseArithmeticIsBoundedFor(
            const CPlugTree &movingTree) const noexcept;
    bool BroadPhaseArithmeticIsBoundedFor(
            const CPlugTree &movingTree,
            const GmIso4 &movingIso) const noexcept;
    bool ShouldRefreshWholePassPrediction(
            const CPlugTree &movingTree) const noexcept;
    void ObserveWholePassResult(
            const CPlugTree &movingTree,
            bool empty) const noexcept;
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
    void CollectSurfaceRecords(
            const GmBoxAligned &bounds, std::vector<u32> *recordIndices) const;
    void CollectNearTriangles(
            const GmVec3 &packetMinimum,
            const GmVec3 &packetMaximum,
            float boxReach) const;

    const CHmsCollisionManagerSGroup *sourceGroup_ = nullptr;
    const CHmsCollisionManagerSColOctreeCell *sourceRecords_ = nullptr;
    std::size_t sourceRecordCount_ = 0u;
    std::vector<RecordParent> recordParents_;
    std::vector<GmIso4> inverses_;
    std::vector<const OptimizedCpuStaticMeshTriangleSidecar *>
            triangleSidecars_;
    std::vector<OptimizedCpuCertifiedStaticMeshPacket>
            certifiedMeshPackets_;
    OptimizedCpuStaticBvh surfaceBvh_;
    bool staticBroadPhaseArithmeticIsBounded_ = false;
    mutable std::array<const CPlugTree *, 8u> boundedMovingTrees_{};
    mutable std::size_t boundedMovingTreeCount_ = 0u;
    struct WholePassPredictionEntry {
        const CPlugTree *movingTree = nullptr;
        std::uint8_t passesUntilRefresh = 0u;
        bool predictedEmpty = true;
    };
    mutable std::array<WholePassPredictionEntry, 8u>
            wholePassPredictions_{};
    mutable std::array<TemporalCandidateEntry, 64u>
            ordinalTemporalCandidates_{};
    mutable std::vector<TemporalCandidateEntry> temporalCandidates_;
    // The triangles around the car and on its way, which every pass searches.
    mutable OptimizedCpuNearTriangleSet nearTriangles_;
    // The largest OptimizedCpuNearLanes::boxReach that they are for.
    mutable float nearBoxReach_ = 0.0f;
    mutable GmVec3 lastPacketCorner_{};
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
    // For the collision packets: two ellipsoids or more and nothing else.
    const OptimizedCpuMovingEllipsoidPacketPlan *MovingEllipsoidPacketPlanFor(
            const CPlugTree &movingTree) const noexcept;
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

// Focused differential hook for the fixed-width direct-star collector. This
// invokes the same production lane path and exposes only its transformed
// bounds, allowing exact arithmetic and floating-status comparison against
// eight scalar GmBoxAligned::SetMult calls.
bool OptimizedCpuCollectDirectLaneStarBoundsForDifferential(
        const GmIso4 &movingIso,
        const OptimizedCpuMovingEllipsoidPacketPlan &movingPlan,
        bool boundsArithmeticIsBounded,
        std::array<GmBoxAligned,
                   OptimizedCpuMovingEllipsoidPacketPlan::MaxLaneCount>
                *bounds) noexcept;
