#include "simulation/backends/optimized_cpu/optimized_cpu_static_surface_transform_cache.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <new>
#include <typeinfo>
#include <utility>

#include "engine/rendering/plug_tree.h"
#include "simulation/backends/optimized_cpu/optimized_cpu_bounded_broad_phase.h"
#include "simulation/backends/optimized_cpu/optimized_cpu_static_bounds_overlap.h"

namespace {

bool IsFiniteTransform(const GmIso4 &transform) noexcept {
    const float *values = reinterpret_cast<const float *>(&transform);
    for (std::size_t index = 0u;
         index < sizeof(transform) / sizeof(float);
         ++index) {
        if (!std::isfinite(values[index])) {
            return false;
        }
    }
    return true;
}

bool ContainsMesh(const std::vector<const GmSurfMesh *> &meshes,
                  const GmSurfMesh &mesh) {
    for (const GmSurfMesh *candidate : meshes) {
        if (candidate == &mesh) {
            return true;
        }
    }
    return false;
}

bool IsBoundedMovingTree(const CPlugTree &tree) noexcept {
    if (!OptimizedCpuIsBoundedBroadPhaseVector(tree.Box().center) ||
        !OptimizedCpuIsBoundedBroadPhaseVector(tree.Box().halfExtents) ||
        (tree.HasLocalTransform() &&
         !OptimizedCpuIsBoundedBroadPhaseIso(tree.LocalIso()))) {
        return false;
    }
    for (u32 childIndex = 0u; childIndex < tree.GetChildCount(); ++childIndex) {
        if (!IsBoundedMovingTree(*tree.GetChild(childIndex))) {
            return false;
        }
    }
    return true;
}

}  // namespace

bool OptimizedCpuMovingEllipsoidPacketPlan::TryBuild(
        const CPlugTree &root) noexcept {
    OptimizedCpuMovingEllipsoidPacketPlan candidate;
    candidate.sourceRoot_ = &root;
    u32 nextTemporalSlotOrdinal = 0u;
    if (!candidate.TryAppendTree(
                root, NoParent, &nextTemporalSlotOrdinal) ||
        candidate.laneCount_ == 0u) {
        Clear();
        return false;
    }
    candidate.directLaneStar_ = candidate.HasDirectLaneStarTopology();
    candidate.FindBodyAndLeaves();
    *this = candidate;
    return true;
}

bool OptimizedCpuMovingEllipsoidPacketPlan::
HasDirectLaneStarTopology(void) const noexcept {
    if (sourceRoot_ == nullptr || laneCount_ < 2u || sphereLanes_ != 0u ||
        nodeCount_ != laneCount_ + 1u ||
        operationCount_ != laneCount_ * 2u + 1u ||
        nodes_[0u].tree != sourceRoot_ ||
        nodes_[0u].parentNodeIndex != NoParent ||
        operations_[0u].kind != OperationKind::ComposeNode ||
        operations_[0u].index != 0u) {
        return false;
    }
    for (std::size_t laneIndex = 0u;
         laneIndex < laneCount_;
         ++laneIndex) {
        const std::uint8_t nodeIndex = static_cast<std::uint8_t>(
                laneIndex + 1u);
        const Node &node = nodes_[nodeIndex];
        const Lane &lane = lanes_[laneIndex];
        const Operation &compose = operations_[laneIndex * 2u + 1u];
        const Operation &emit = operations_[laneIndex * 2u + 2u];
        if (node.parentNodeIndex != 0u ||
            lane.nodeIndex != nodeIndex ||
            lane.tree != node.tree ||
            compose.kind != OperationKind::ComposeNode ||
            compose.index != nodeIndex ||
            emit.kind != OperationKind::EmitLane ||
            emit.index != laneIndex) {
            return false;
        }
    }
    return true;
}

void OptimizedCpuMovingEllipsoidPacketPlan::FindBodyAndLeaves(void) noexcept {
    bodyAndLeaves_ = false;
    bodyNode_ = 0u;
    // Each node but the root is that of one lane.
    if (nodeCount_ != laneCount_ + 1u) {
        return;
    }
    for (std::size_t lane = 0u; lane < laneCount_; ++lane) {
        const std::uint8_t nodeIndex = lanes_[lane].nodeIndex;
        const std::uint8_t parent = nodes_[nodeIndex].parentNodeIndex;
        if (nodeIndex == 0u || !nodes_[nodeIndex].usesLocalTransform) {
            return;
        }
        if (parent != 0u) {
            if ((bodyNode_ != 0u && bodyNode_ != parent) ||
                nodes_[parent].parentNodeIndex != 0u) {
                return;
            }
            bodyNode_ = parent;
        }
    }
    bodyAndLeaves_ = true;
}

bool OptimizedCpuMovingEllipsoidPacketPlan::TryAppendTree(
        const CPlugTree &tree,
        std::uint8_t parentNodeIndex,
        u32 *nextTemporalSlotOrdinal) noexcept {
    const u32 temporalSlotOrdinal = (*nextTemporalSlotOrdinal)++;
    if (!tree.HasWorldBox()) {
        return true;
    }
    if (nodeCount_ >= nodes_.size() ||
        operationCount_ >= operations_.size()) {
        return false;
    }

    const std::uint8_t nodeIndex =
            static_cast<std::uint8_t>(nodeCount_++);
    nodes_[nodeIndex] = {
        &tree,
        parentNodeIndex,
        tree.HasLocalTransform() != 0,
    };
    operations_[operationCount_++] = {
        OperationKind::ComposeNode,
        nodeIndex,
    };

    const u32 childCount = tree.GetChildCount();
    for (u32 childIndex = 0u; childIndex < childCount; ++childIndex) {
        CPlugTree *child = tree.GetChild(childIndex);
        if (child == nullptr ||
            !TryAppendTree(
                    *child,
                    nodeIndex,
                    nextTemporalSlotOrdinal)) {
            return false;
        }
    }

    CPlugSurface *surface = tree.Surface();
    if (surface == nullptr) {
        return true;
    }
    const GmSurf *geometry = surface->Geometry();
    if (geometry == nullptr ||
        !surface->UsesSphereContactBuffer() ||
        laneCount_ >= lanes_.size() ||
        operationCount_ >= operations_.size()) {
        return false;
    }
    const bool isSphere = typeid(*geometry) == typeid(GmSurfSphere);
    if (!isSphere) {
        if (typeid(*geometry) != typeid(GmSurfEllipsoid)) {
            return false;
        }
        const GmVec3 radii =
                static_cast<const GmSurfEllipsoid &>(*geometry).radii;
        if (!(0.0f < radii.x && 0.0f < radii.y && 0.0f < radii.z) ||
            !std::isfinite(radii.x) || !std::isfinite(radii.y) ||
            !std::isfinite(radii.z)) {
            return false;
        }
    }

    const std::uint8_t laneIndex =
            static_cast<std::uint8_t>(laneCount_++);
    lanes_[laneIndex] = {
        const_cast<CPlugTree *>(&tree),
        surface,
        nodeIndex,
        temporalSlotOrdinal,
        isSphere,
    };
    sphereLanes_ |= (isSphere ? 1u : 0u) << laneIndex;
    operations_[operationCount_++] = {
        OperationKind::EmitLane,
        laneIndex,
    };
    return true;
}

void OptimizedCpuMovingEllipsoidPacketPlan::Clear(void) noexcept {
    sourceRoot_ = nullptr;
    nodeCount_ = 0u;
    laneCount_ = 0u;
    operationCount_ = 0u;
    sphereLanes_ = 0u;
    directLaneStar_ = false;
    bodyAndLeaves_ = false;
    bodyNode_ = 0u;
}

bool OptimizedCpuMovingEllipsoidPacketPlan::IsFor(
        const CPlugTree &root) const noexcept {
    return sourceRoot_ == &root && laneCount_ != 0u;
}

bool OptimizedCpuStaticSurfaceTransformGroup::
WholeTreeBoundsOverlapAnySurface(
        const GmBoxAligned &movingBounds) const noexcept {
    if (sourceRecords_ == nullptr || sourceRecordCount_ == 0u) {
        return true;
    }

    if (surfaceBvh_.IsAvailable()) {
        return surfaceBvh_.OverlapsAny(movingBounds);
    }

    u32 sourceIndex = 0u;
    while (sourceIndex < sourceRecordCount_) {
        const CHmsCollisionManagerSColOctreeCell &record =
                sourceRecords_[sourceIndex];
        if (!forevervalidator::simulation::OptimizedCpuStaticBoundsOverlap(
                    movingBounds, record.Bounds())) {
            sourceIndex += record.SubtreeEntryCount();
            continue;
        }
        if (record.ContainsSurface()) {
            return true;
        }
        ++sourceIndex;
    }
    return false;
}

bool OptimizedCpuStaticSurfaceTransformGroup::
BroadPhaseArithmeticIsBoundedFor(
        const CPlugTree &movingTree,
        const GmIso4 &movingIso) const noexcept {
    return staticBroadPhaseArithmeticIsBounded_ &&
           OptimizedCpuIsBoundedBroadPhaseIso(movingIso) &&
           BroadPhaseArithmeticIsBoundedFor(movingTree);
}

bool OptimizedCpuStaticSurfaceTransformGroup::
BroadPhaseArithmeticIsBoundedFor(
        const CPlugTree &movingTree) const noexcept {
    if (!staticBroadPhaseArithmeticIsBounded_) {
        return false;
    }
    for (std::size_t index = 0u;
         index < boundedMovingTreeCount_;
         ++index) {
        if (boundedMovingTrees_[index] == &movingTree) {
            return true;
        }
    }
    if (!IsBoundedMovingTree(movingTree) ||
        boundedMovingTreeCount_ == boundedMovingTrees_.size()) {
        return false;
    }
    boundedMovingTrees_[boundedMovingTreeCount_++] = &movingTree;
    return true;
}

bool OptimizedCpuStaticSurfaceTransformGroup::
ShouldRefreshWholePassPrediction(
        const CPlugTree &movingTree) const noexcept {
    WholePassPredictionEntry *freeEntry = nullptr;
    for (WholePassPredictionEntry &entry : wholePassPredictions_) {
        if (entry.movingTree == &movingTree) {
            if (entry.predictedEmpty || entry.passesUntilRefresh == 0u) {
                return true;
            }
            --entry.passesUntilRefresh;
            return false;
        }
        if (entry.movingTree == nullptr && freeEntry == nullptr) {
            freeEntry = &entry;
        }
    }
    if (freeEntry == nullptr) {
        return false;
    }
    freeEntry->movingTree = &movingTree;
    return true;
}

void OptimizedCpuStaticSurfaceTransformGroup::ObserveWholePassResult(
        const CPlugTree &movingTree,
        bool empty) const noexcept {
    for (WholePassPredictionEntry &entry : wholePassPredictions_) {
        if (entry.movingTree != &movingTree) {
            continue;
        }
        entry.predictedEmpty = empty;
        entry.passesUntilRefresh = empty ? 0u : 7u;
        return;
    }
}

void OptimizedCpuStaticSurfaceTransformGroup::CollectRecordParents(void) {
    recordParents_.assign(sourceRecordCount_, {});
    struct Box {
        std::array<double, 3u> center;
        std::array<double, 3u> half;
        // Room for a few roundings of its coordinates in a test, by axis. A
        // query that comes near takes only the size of the car from the other
        // axes, when it is turned: where the car is comes in on each axis
        // alone. Roads lie flat and the wheels press into them by less than
        // what the roundings of the far larger ways along them are.
        std::array<double, 3u> rounding;
        // Its values are numbers and far from the largest ones.
        bool isUsable;
    };
    const auto boxOf = [](const GmBoxAligned &bounds) {
        Box box = {{bounds.center.x, bounds.center.y, bounds.center.z},
                   {bounds.halfExtents.x, bounds.halfExtents.y,
                    bounds.halfExtents.z},
                   {},
                   true};
        constexpr double Roundings = 32.0;
        constexpr double QueryReach = 64.0;
        constexpr double Largest = 1.0e18;
        for (std::size_t axis = 0u; axis < 3u; ++axis) {
            const double reach = std::fabs(box.center[axis]) + box.half[axis];
            box.isUsable = box.isUsable && reach <= Largest &&
                    std::fabs(box.half[axis]) <= Largest;
            box.rounding[axis] = (reach + QueryReach) * Roundings *
                    std::numeric_limits<float>::epsilon();
        }
        return box;
    };
    // What a box has in common with all those around it that it does not lie
    // well inside of, each without its rounding: a query that meets this meets
    // every one of them. Empty, so that no query is sure to, if one of them has
    // values that no comparison can count on.
    struct Common {
        std::array<double, 3u> minimum;
        std::array<double, 3u> maximum;
    };
    std::vector<Common> commons(sourceRecordCount_);
    struct Holder {
        std::size_t end;
        u32 recordIndex;
        Box box;
    };
    std::vector<Holder> holders;
    for (std::size_t index = 0u; index < sourceRecordCount_; ++index) {
        while (!holders.empty() && holders.back().end <= index) {
            holders.pop_back();
        }
        const u32 recordIndex = static_cast<u32>(index);
        const Box box = boxOf(sourceRecords_[index].Bounds());
        Common &common = commons[index];
        constexpr double Infinity = std::numeric_limits<double>::infinity();
        for (std::size_t axis = 0u; axis < 3u; ++axis) {
            const double half = box.half[axis] - box.rounding[axis];
            common.minimum[axis] =
                    box.isUsable ? box.center[axis] - half : Infinity;
            common.maximum[axis] =
                    box.isUsable ? box.center[axis] + half : -Infinity;
        }

        RecordParent &result = recordParents_[index];
        result.parentToAsk = recordIndex;
        for (std::size_t level = holders.size(); level-- > 0u;) {
            const Holder &holder = holders[level];
            const auto isInside = [&](std::size_t axis) {
                return box.isUsable && holder.box.isUsable &&
                       std::fabs(box.center[axis] - holder.box.center[axis]) +
                                       box.half[axis] + box.rounding[axis] +
                                       holder.box.rounding[axis] <
                               holder.box.half[axis];
            };
            if (isInside(0u) && isInside(1u) && isInside(2u)) {
                continue;
            }
            result.parentToAsk = holder.recordIndex;
            const Common &around = commons[holder.recordIndex];
            for (std::size_t axis = 0u; axis < 3u; ++axis) {
                common.minimum[axis] = std::max(
                        common.minimum[axis], around.minimum[axis]);
                common.maximum[axis] = std::min(
                        common.maximum[axis], around.maximum[axis]);
            }
            break;
        }

        const auto sureCenter = [&](std::size_t axis) {
            const double sum = common.minimum[axis] + common.maximum[axis];
            return std::isfinite(sum) ? static_cast<float>(sum * 0.5) : 0.0f;
        };
        // Negative where only a query of some size is sure to meet them all.
        const auto sureHalf = [&](std::size_t axis) {
            return static_cast<float>(
                    (common.maximum[axis] - common.minimum[axis]) * 0.5);
        };
        result.sureBounds = {
            {sureCenter(0u), sureCenter(1u), sureCenter(2u)},
            {sureHalf(0u), sureHalf(1u), sureHalf(2u)},
        };
        const std::size_t end =
                index + sourceRecords_[index].SubtreeEntryCount();
        if (end > index + 1u) {
            holders.push_back({end, recordIndex, box});
        }
    }
}

bool OptimizedCpuStaticSurfaceTransformGroup::IsReachedBy(
        const GmBoxAligned &movingBounds, u32 recordIndex) const noexcept {
    using forevervalidator::simulation::OptimizedCpuStaticBoundsOverlap;
    if (OptimizedCpuStaticBoundsOverlap(
                movingBounds, SureBoundsAt(recordIndex))) {
        return true;
    }
    for (u32 child = recordIndex, parent = ParentToAskOf(child);
         parent != child; child = parent, parent = ParentToAskOf(child)) {
        if (!OptimizedCpuStaticBoundsOverlap(
                    movingBounds, sourceRecords_[parent].Bounds())) {
            return false;
        }
    }
    return true;
}

// The surfaces whose boxes meet these bounds, in order.
void OptimizedCpuStaticSurfaceTransformGroup::CollectSurfaceRecords(
        const GmBoxAligned &bounds, std::vector<u32> *recordIndices) const {
    recordIndices->clear();
    OptimizedCpuStaticBvh::Span acceleratedSpan;
    if (surfaceBvh_.CandidateSpanFor(bounds, &acceleratedSpan)) {
        if (acceleratedSpan.size != 0u) {
            recordIndices->assign(
                    acceleratedSpan.data,
                    acceleratedSpan.data + acceleratedSpan.size);
        }
        return;
    }
    u32 sourceIndex = 0u;
    while (sourceIndex < sourceRecordCount_) {
        const CHmsCollisionManagerSColOctreeCell &record =
                sourceRecords_[sourceIndex];
        if (!forevervalidator::simulation::OptimizedCpuStaticBoundsOverlap(
                    bounds, record.Bounds())) {
            sourceIndex += record.SubtreeEntryCount();
            continue;
        }
        if (record.ContainsSurface()) {
            recordIndices->push_back(sourceIndex);
        }
        ++sourceIndex;
    }
}

void OptimizedCpuStaticSurfaceTransformGroup::CollectNearTriangles(
        const GmVec3 &packetMinimum,
        const GmVec3 &packetMaximum,
        float boxReach) const {
    // Room for the passes to come: a little on every side, and more where the
    // car goes, as fast as since the last pass.
    constexpr float Margin = 0.2f;
    constexpr float Passes = 30.0f;
    constexpr float LongestWay = 24.0f;
    constexpr float LongestStep = 1.0f;
    const auto way = [&](float corner, float lastCorner) {
        const float step = corner - lastCorner;
        return std::fabs(step) <= LongestStep
                ? std::clamp(step * Passes, -LongestWay, LongestWay)
                : 0.0f;
    };
    const GmVec3 ahead = {way(packetMinimum.x, lastPacketCorner_.x),
                          way(packetMinimum.y, lastPacketCorner_.y),
                          way(packetMinimum.z, lastPacketCorner_.z)};
    const GmVec3 minimum = {
        packetMinimum.x - Margin + std::min(ahead.x, 0.0f),
        packetMinimum.y - Margin + std::min(ahead.y, 0.0f),
        packetMinimum.z - Margin + std::min(ahead.z, 0.0f),
    };
    const GmVec3 maximum = {
        packetMaximum.x + Margin + std::max(ahead.x, 0.0f),
        packetMaximum.y + Margin + std::max(ahead.y, 0.0f),
        packetMaximum.z + Margin + std::max(ahead.z, 0.0f),
    };
    nearTriangles_.Reset(minimum, maximum);
    const GmBoxAligned region = {
        {(minimum.x + maximum.x) * 0.5f,
         (minimum.y + maximum.y) * 0.5f,
         (minimum.z + maximum.z) * 0.5f},
        {(maximum.x - minimum.x) * 0.5f + 0.01f,
         (maximum.y - minimum.y) * 0.5f + 0.01f,
         (maximum.z - minimum.z) * 0.5f + 0.01f},
    };
    // The records that the ordinary collision's boxes may meet from there.
    const auto roomAlong = [boxReach](float center, float halfExtent) {
        constexpr float Roundings = 32.0f;
        return 0.01f +
               std::max(OptimizedCpuNearRecordLooseness * halfExtent,
                        boxReach) +
               Roundings * std::numeric_limits<float>::epsilon() *
                       (std::fabs(center) + halfExtent);
    };
    const GmVec3 room = {
        roomAlong(region.center.x, region.halfExtents.x),
        roomAlong(region.center.y, region.halfExtents.y),
        roomAlong(region.center.z, region.halfExtents.z),
    };
    GmBoxAligned wideRegion = region;
    wideRegion.halfExtents.x += room.x;
    wideRegion.halfExtents.y += room.y;
    wideRegion.halfExtents.z += room.z;
    CollectSurfaceRecords(wideRegion, &nearRecords_);
    for (const u32 recordIndex : nearRecords_) {
        const OptimizedCpuCertifiedStaticMeshPacket &mesh =
                certifiedMeshPackets_[recordIndex];
        OptimizedCpuNearMargins margins;
        if (mesh.IsAvailable()) {
            margins = OptimizedCpuNearMarginsFor(
                    mesh.meshIso, minimum, maximum);
        }
        if (margins.mesh == 0.0f) {
            nearTriangles_.AddRecord(
                    sourceRecords_[recordIndex].Bounds(), room, recordIndex);
            continue;
        }
        GmBoxAligned query;
        query.SetMult(region, mesh.meshInverse);
        // Farther out for the triangles that are touched from there.
        const GmVec3 &size = mesh.hierarchy.packetCells->bounds.halfExtents;
        const float pointMargin = margins.point *
                (margins.reach + 4.0f * (size.x + size.y + size.z));
        const auto farther = [&](GmVec3 half, float slack) {
            const float tilt = pointMargin * slack;
            half.x += margins.mesh +
                    std::min(tilt, OptimizedCpuNearLooseness * half.x);
            half.y += margins.mesh +
                    std::min(tilt, OptimizedCpuNearLooseness * half.y);
            half.z += margins.mesh +
                    std::min(tilt, OptimizedCpuNearLooseness * half.z);
            return half;
        };
        const GmVec3 needleHalf =
                farther(query.halfExtents, mesh.hierarchy.slack);
        query.halfExtents = farther(
                query.halfExtents,
                std::min(mesh.hierarchy.slack, OptimizedCpuOrdinarySlack));
        nearTriangles_.AddMesh(recordIndex, mesh, margins, query, needleHalf);
    }
}

bool OptimizedCpuStaticSurfaceTransformGroup::NearContactsFor(
        const OptimizedCpuPreparedEllipsoidMeshPacket &prepared,
        const OptimizedCpuNearLanes &lanes,
        NearContacts *result) const noexcept {
    if (!nearTriangles_.Covers(lanes.minimumOfAll, lanes.maximumOfAll) ||
        !(lanes.boxReach <= nearBoxReach_)) {
        // The largest maps end at about 8 km. Farther out than this, the
        // rounding may be larger than the margins of the tests.
        constexpr float Farthest = 65536.0f;
        const auto near = [](const GmVec3 &corner) {
            return std::fabs(corner.x) <= Farthest &&
                   std::fabs(corner.y) <= Farthest &&
                   std::fabs(corner.z) <= Farthest;
        };
        if (!near(lanes.minimumOfAll) || !near(lanes.maximumOfAll)) {
            nearTriangles_.Clear();
            return false;
        }
        try {
            // The suspension moves the shapes a little against each other.
            nearBoxReach_ = lanes.boxReach + 0.1f;
            CollectNearTriangles(
                    lanes.minimumOfAll, lanes.maximumOfAll, nearBoxReach_);
            nearContacts_.resize(nearTriangles_.Size() + 1u);
        } catch (const std::bad_alloc &) {
            nearTriangles_.Clear();
            return false;
        }
    }
    lastPacketCorner_ = lanes.minimumOfAll;
    if (nearTriangles_.Size() == 0u) {
        *result = {};
        return true;
    }
    result->size = FindOptimizedCpuNearContacts(
            nearTriangles_, prepared, lanes, nearContacts_.data());
    result->data = nearContacts_.data();
    return true;
}

bool OptimizedCpuStaticSurfaceTransformGroup::TemporalCandidateSpanFor(
        const CPlugTree &movingTree,
        u32 temporalSlotOrdinal,
        const GmBoxAligned &movingBounds,
        TemporalCandidateSpan *result) const noexcept {
    if (result == nullptr || sourceRecords_ == nullptr ||
        sourceRecordCount_ == 0u) {
        return false;
    }

    auto contains = [](const GmBoxAligned &outer,
                       const GmBoxAligned &inner) {
        return inner.center.x - inner.halfExtents.x >=
                       outer.center.x - outer.halfExtents.x &&
               inner.center.x + inner.halfExtents.x <=
                       outer.center.x + outer.halfExtents.x &&
               inner.center.y - inner.halfExtents.y >=
                       outer.center.y - outer.halfExtents.y &&
               inner.center.y + inner.halfExtents.y <=
                       outer.center.y + outer.halfExtents.y &&
               inner.center.z - inner.halfExtents.z >=
                       outer.center.z - outer.halfExtents.z &&
               inner.center.z + inner.halfExtents.z <=
                       outer.center.z + outer.halfExtents.z;
    };

    TemporalCandidateEntry *entry = nullptr;
    bool entryTagMatches = false;
    if (temporalSlotOrdinal < ordinalTemporalCandidates_.size()) {
        entry = &ordinalTemporalCandidates_[temporalSlotOrdinal];
        if (entry->movingTree == &movingTree) {
            entryTagMatches = true;
        } else if (entry->movingTree == nullptr) {
            entry->movingTree = &movingTree;
        } else {
            entry = nullptr;
        }
    }
    if (entry == nullptr) {
        entry = TemporalCandidateFallbackFor(
                movingTree, &entryTagMatches);
        if (entry == nullptr) {
            return false;
        }
    }
    if (entryTagMatches &&
        contains(entry->validityBounds, movingBounds)) {
        result->size = entry->candidateRecordIndices.size();
        result->data = result->size == 0u
                ? nullptr
                : entry->candidateRecordIndices.data();
        return true;
    }

    try {
        constexpr float FatMargin = 8.0f;
        entry->validityBounds = movingBounds;
        entry->validityBounds.halfExtents.x += FatMargin;
        entry->validityBounds.halfExtents.y += FatMargin;
        entry->validityBounds.halfExtents.z += FatMargin;
        // The boxes within these may meet others by a few roundings more.
        GmBoxAligned searched = entry->validityBounds;
        const auto grow = [](float center, float &halfExtent) {
            constexpr float Roundings = 32.0f;
            halfExtent += Roundings * std::numeric_limits<float>::epsilon() *
                    (std::fabs(center) + halfExtent);
        };
        grow(searched.center.x, searched.halfExtents.x);
        grow(searched.center.y, searched.halfExtents.y);
        grow(searched.center.z, searched.halfExtents.z);
        CollectSurfaceRecords(searched, &entry->candidateRecordIndices);
        result->size = entry->candidateRecordIndices.size();
        result->data = result->size == 0u
                ? nullptr
                : entry->candidateRecordIndices.data();
        return true;
    } catch (const std::bad_alloc &) {
        if (entry != nullptr) {
            entry->movingTree = nullptr;
            entry->candidateRecordIndices.clear();
        }
        return false;
    }
}

#if defined(_MSC_VER)
#define FOREVERVALIDATOR_COLD_NOINLINE __declspec(noinline)
#elif defined(__GNUC__) || defined(__clang__)
#define FOREVERVALIDATOR_COLD_NOINLINE __attribute__((cold, noinline))
#else
#define FOREVERVALIDATOR_COLD_NOINLINE
#endif

FOREVERVALIDATOR_COLD_NOINLINE
OptimizedCpuStaticSurfaceTransformGroup::TemporalCandidateEntry *
OptimizedCpuStaticSurfaceTransformGroup::TemporalCandidateFallbackFor(
        const CPlugTree &movingTree,
        bool *entryTagMatches) const noexcept {
    for (TemporalCandidateEntry &candidate : temporalCandidates_) {
        if (candidate.movingTree == &movingTree) {
            *entryTagMatches = true;
            return &candidate;
        }
    }
    try {
        temporalCandidates_.push_back({});
        TemporalCandidateEntry *entry = &temporalCandidates_.back();
        entry->movingTree = &movingTree;
        *entryTagMatches = false;
        return entry;
    } catch (const std::bad_alloc &) {
        return nullptr;
    }
}

#undef FOREVERVALIDATOR_COLD_NOINLINE

void OptimizedCpuStaticSurfaceTransformGroup::ClearTemporalCandidates(
        void) const noexcept {
    for (TemporalCandidateEntry &entry : ordinalTemporalCandidates_) {
        entry = TemporalCandidateEntry{};
    }
    temporalCandidates_.clear();
    nearTriangles_.Clear();
}

OptimizedCpuStaticSurfaceTransformCache::
~OptimizedCpuStaticSurfaceTransformCache(void) {
    ClearTemporalCandidates();
}

std::shared_ptr<const OptimizedCpuStaticMeshTriangleSidecar>
OptimizedCpuMeshSidecars::Find(const GmSurfMesh &mesh) const {
    const auto found = entries_.find(&mesh);
    return found != entries_.end() && found->second.sidecar->IsFor(mesh)
                   ? found->second.sidecar
                   : nullptr;
}

void OptimizedCpuMeshSidecars::Keep(
        CPlugSurface &surface,
        const GmSurfMesh &mesh,
        std::shared_ptr<const OptimizedCpuStaticMeshTriangleSidecar> sidecar) {
    Entry &entry = entries_[&mesh];
    entry.surface.MwSetNod(&surface);
    entry.sidecar = std::move(sidecar);
}

void OptimizedCpuMeshSidecars::Clear(void) noexcept {
    entries_.clear();
}

bool OptimizedCpuStaticSurfaceTransformCache::TryRebuild(
        const CHmsCollisionManagerSZone &zone,
        OptimizedCpuMeshSidecars *kept) noexcept {
    try {
        OptimizedCpuStaticSurfaceTransformCache rebuilt;
        rebuilt.sourceZone_ = &zone;
        for (u32 groupIndex = 0u;
             groupIndex < CHmsCollisionManager_GroupCount;
             ++groupIndex) {
            const CHmsCollisionManagerSGroup *group =
                    zone.GroupAtOrNull(groupIndex);
            OptimizedCpuStaticSurfaceTransformGroup &cachedGroup =
                    rebuilt.groups_[groupIndex];
            cachedGroup.sourceGroup_ = group;
            if (group == nullptr) {
                continue;
            }
            const auto &records = group->staticTrees.Entries();
            cachedGroup.sourceRecords_ = records.data();
            cachedGroup.sourceRecordCount_ = records.size();
            cachedGroup.staticBroadPhaseArithmeticIsBounded_ = true;
            for (const CHmsCollisionManagerSColOctreeCell &record : records) {
                const GmBoxAligned &bounds = record.Bounds();
                if (!OptimizedCpuIsBoundedBroadPhaseVector(bounds.center) ||
                    !OptimizedCpuIsBoundedBroadPhaseVector(bounds.halfExtents)) {
                    cachedGroup.staticBroadPhaseArithmeticIsBounded_ = false;
                    break;
                }
            }
            cachedGroup.CollectRecordParents();
            cachedGroup.inverses_.resize(records.size());
            cachedGroup.triangleSidecars_.resize(records.size(), nullptr);
            cachedGroup.certifiedMeshPackets_.resize(records.size());
            std::vector<OptimizedCpuStaticBvh::Entry> surfaceEntries;
            surfaceEntries.reserve(records.size());
            for (std::size_t recordIndex = 0u;
                 recordIndex < records.size();
                 ++recordIndex) {
                if (!records[recordIndex].ContainsSurface()) {
                    continue;
                }
                surfaceEntries.push_back({
                    static_cast<u32>(recordIndex),
                    records[recordIndex].Bounds(),
                });
                const CHmsCollisionManagerSColOctreeCell::StaticSurface
                        &surface = records[recordIndex].SurfaceData();
                cachedGroup.inverses_[recordIndex].SetInverse(
                        surface.location);

                const GmSurf *geometry = surface.surface == nullptr
                        ? nullptr
                        : surface.surface->Geometry();
                if (geometry == nullptr ||
                    typeid(*geometry) != typeid(GmSurfMesh)) {
                    continue;
                }
                const GmSurfMesh &mesh =
                        static_cast<const GmSurfMesh &>(*geometry);
                if (ContainsMesh(
                            rebuilt.unavailableTriangleSidecarMeshes_,
                            mesh)) {
                    continue;
                }
                std::shared_ptr<const OptimizedCpuStaticMeshTriangleSidecar>
                        built = rebuilt.triangleSidecars_.Find(mesh);
                if (built == nullptr) {
                    if (kept != nullptr) built = kept->Find(mesh);
                    if (built == nullptr) {
                        auto candidate = std::make_shared<
                                OptimizedCpuStaticMeshTriangleSidecar>();
                        if (!candidate->TryBuild(mesh)) {
                            rebuilt.unavailableTriangleSidecarMeshes_
                                    .push_back(&mesh);
                            continue;
                        }
                        built = std::move(candidate);
                        if (kept != nullptr) {
                            kept->Keep(*surface.surface, mesh, built);
                        }
                    }
                    rebuilt.triangleSidecars_.Keep(
                            *surface.surface, mesh, built);
                }
                const OptimizedCpuStaticMeshTriangleSidecar *sidecar =
                        built.get();
                cachedGroup.triangleSidecars_[recordIndex] = sidecar;
                OptimizedCpuStaticMeshTriangleHierarchyView hierarchy;
                if (IsFiniteTransform(
                            cachedGroup.inverses_[recordIndex]) &&
                    sidecar->TriangleHierarchyView(&hierarchy)) {
                    cachedGroup.certifiedMeshPackets_[recordIndex] = {
                        &mesh,
                        surface.location,
                        cachedGroup.inverses_[recordIndex],
                        sidecar,
                        hierarchy,
                        OptimizedCpuMeshTurnOf(
                                surface.location,
                                cachedGroup.inverses_[recordIndex]),
                    };
                }
            }
            cachedGroup.surfaceBvh_.TryBuild(
                    surfaceEntries, records.size());
        }
        *this = std::move(rebuilt);
        return true;
    } catch (const std::bad_alloc &) {
        Clear();
        return false;
    }
}

void OptimizedCpuStaticSurfaceTransformCache::Clear(void) noexcept {
    sourceZone_ = nullptr;
    certifiedZone_ = nullptr;
    certifiedMovingTree_ = nullptr;
    movingEllipsoidPacketPlan_.Clear();
    carTick_.Forget();
    for (OptimizedCpuStaticSurfaceTransformGroup &group : groups_) {
        group.ClearTemporalCandidates();
        group.sourceGroup_ = nullptr;
        group.sourceRecords_ = nullptr;
        group.sourceRecordCount_ = 0u;
        group.staticBroadPhaseArithmeticIsBounded_ = false;
        group.boundedMovingTrees_.fill(nullptr);
        group.boundedMovingTreeCount_ = 0u;
        group.wholePassPredictions_.fill({});
        group.recordParents_.clear();
        group.inverses_.clear();
        group.triangleSidecars_.clear();
        group.certifiedMeshPackets_.clear();
        group.surfaceBvh_.Clear();
    }
    triangleSidecars_.Clear();
    unavailableTriangleSidecarMeshes_.clear();
}

bool OptimizedCpuStaticSurfaceTransformCache::CertifyForAdvance(
        const CHmsCollisionManagerSZone &zone,
        const CPlugTree *movingTree) noexcept {
    certifiedZone_ = nullptr;
    certifiedMovingTree_ = nullptr;
    movingEllipsoidPacketPlan_.Clear();
    carTick_.Forget();
    if (sourceZone_ != &zone) {
        return false;
    }

    for (u32 groupIndex = 0u;
         groupIndex < CHmsCollisionManager_GroupCount;
         ++groupIndex) {
        const CHmsCollisionManagerSGroup *group =
                zone.GroupAtOrNull(groupIndex);
        const OptimizedCpuStaticSurfaceTransformGroup &cachedGroup =
                groups_[groupIndex];
        if (cachedGroup.sourceGroup_ != group) {
            return false;
        }
        if (group == nullptr) {
            continue;
        }

        const auto &records = group->staticTrees.Entries();
        if (cachedGroup.sourceRecords_ != records.data() ||
            cachedGroup.sourceRecordCount_ != records.size() ||
            cachedGroup.inverses_.size() != records.size() ||
            cachedGroup.triangleSidecars_.size() != records.size() ||
            cachedGroup.certifiedMeshPackets_.size() != records.size()) {
            return false;
        }
        for (std::size_t recordIndex = 0u;
             recordIndex < records.size();
             ++recordIndex) {
            const CHmsCollisionManagerSColOctreeCell &record =
                    records[recordIndex];
            // Static tree flags remain immutable during the synchronous
            // advance, so cached record loops can omit this dependent load.
            if (record.ContainsSurface() &&
                (record.SurfaceData().tree == nullptr ||
                 !record.SurfaceData().tree->AllowsSurfaceCollision())) {
                return false;
            }
            const OptimizedCpuStaticMeshTriangleSidecar *sidecar =
                    cachedGroup.triangleSidecars_[recordIndex];
            if (sidecar == nullptr) {
                continue;
            }
            if (!record.ContainsSurface()) {
                return false;
            }
            const CHmsCollisionManagerSColOctreeCell::StaticSurface
                    &surface = record.SurfaceData();
            const GmSurf *geometry = surface.surface == nullptr
                    ? nullptr
                    : surface.surface->Geometry();
            if (geometry == nullptr ||
                typeid(*geometry) != typeid(GmSurfMesh) ||
                !sidecar->IsFor(
                        static_cast<const GmSurfMesh &>(*geometry))) {
                return false;
            }
            const OptimizedCpuCertifiedStaticMeshPacket &packet =
                    cachedGroup.certifiedMeshPackets_[recordIndex];
            if (!packet.IsAvailable()) {
                continue;
            }
            OptimizedCpuStaticMeshTriangleHierarchyView hierarchy;
            if (packet.sourceMesh != geometry ||
                packet.triangles != sidecar ||
                std::memcmp(&packet.meshIso,
                            &surface.location,
                            sizeof(GmIso4)) != 0 ||
                std::memcmp(&packet.meshInverse,
                            &cachedGroup.inverses_[recordIndex],
                            sizeof(GmIso4)) != 0 ||
                !sidecar->TriangleHierarchyView(&hierarchy) ||
                packet.hierarchy.cells != hierarchy.cells ||
                packet.hierarchy.packetCells != hierarchy.packetCells ||
                packet.hierarchy.packetGroups != hierarchy.packetGroups ||
                packet.hierarchy.count != hierarchy.count ||
                packet.hierarchy.packetGroupCount !=
                        hierarchy.packetGroupCount ||
                packet.hierarchy.maximumTraversalDepth !=
                        hierarchy.maximumTraversalDepth) {
                return false;
            }
        }
    }

    if (movingTree != nullptr) {
        (void)movingEllipsoidPacketPlan_.TryBuild(*movingTree);
    }
    certifiedZone_ = &zone;
    certifiedMovingTree_ = movingTree;
    return true;
}

bool OptimizedCpuStaticSurfaceTransformCache::CertifyForRuntimeAdvance(
        const CHmsCollisionManagerSZone &zone,
        const CPlugTree *movingTree) noexcept {
    // Replay runtime construction owns the static scene and the vehicle
    // collision-tree topology for the lifetime of this cache. Dynamic clone
    // restore changes transforms and physics state in place, but not either
    // identity. Keep the full CertifyForAdvance path available to callers
    // that can mutate scene data directly.
    if (certifiedZone_ == &zone &&
        certifiedMovingTree_ == movingTree) {
        return true;
    }
    return CertifyForAdvance(zone, movingTree);
}

void OptimizedCpuStaticSurfaceTransformCache::
ClearRuntimeTemporalCandidates(
        const CHmsCollisionManagerSZone &zone,
        const CPlugTree *movingTree) noexcept {
    if (certifiedZone_ != &zone ||
        certifiedMovingTree_ != movingTree) {
        ClearTemporalCandidates();
        return;
    }
    for (OptimizedCpuStaticSurfaceTransformGroup &group : groups_) {
        group.ClearTemporalCandidates();
    }
}

void OptimizedCpuStaticSurfaceTransformCache::ClearTemporalCandidates(
        void) noexcept {
    certifiedZone_ = nullptr;
    certifiedMovingTree_ = nullptr;
    movingEllipsoidPacketPlan_.Clear();
    carTick_.Forget();
    for (OptimizedCpuStaticSurfaceTransformGroup &group : groups_) {
        group.ClearTemporalCandidates();
    }
}

const OptimizedCpuMovingEllipsoidPacketPlan *
OptimizedCpuStaticSurfaceTransformCache::MovingEllipsoidPacketPlanFor(
        const CPlugTree &movingTree) const noexcept {
    return movingEllipsoidPacketPlan_.IsFor(movingTree) &&
                    movingEllipsoidPacketPlan_.LaneCount() >= 2u &&
                    movingEllipsoidPacketPlan_.SphereLanes() == 0u
            ? &movingEllipsoidPacketPlan_
            : nullptr;
}

const OptimizedCpuMovingEllipsoidPacketPlan *
OptimizedCpuStaticSurfaceTransformCache::MovingShapesPlanFor(
        const CPlugTree &movingTree) const noexcept {
    return movingEllipsoidPacketPlan_.IsFor(movingTree)
            ? &movingEllipsoidPacketPlan_
            : nullptr;
}

const OptimizedCpuMovingEllipsoidPacketPlan *
OptimizedCpuStaticSurfaceTransformCache::MakeMovingShapesPlanFor(
        const CPlugTree &movingTree) const noexcept {
    if (!movingEllipsoidPacketPlan_.IsFor(movingTree)) {
        (void)movingEllipsoidPacketPlan_.TryBuild(movingTree);
    }
    return MovingShapesPlanFor(movingTree);
}

bool OptimizedCpuStaticSurfaceTransformCache::IsFor(
        const CHmsCollisionManagerSZone &zone) const noexcept {
    return sourceZone_ == &zone;
}

bool OptimizedCpuStaticSurfaceTransformCache::IsCertifiedFor(
        const CHmsCollisionManagerSZone &zone) const noexcept {
    return certifiedZone_ == &zone;
}

const OptimizedCpuStaticSurfaceTransformGroup *
OptimizedCpuStaticSurfaceTransformCache::GroupFor(
        const CHmsCollisionManagerSGroup &group) const noexcept {
    for (const OptimizedCpuStaticSurfaceTransformGroup &candidate : groups_) {
        if (candidate.sourceGroup_ != &group) {
            continue;
        }
        // Static-tree records are immutable after scene construction. Check
        // the vector backing and count once per group pass; any rebuild uses
        // the established uncached OptimizedCpu path for the whole pass.
        const auto &records = group.staticTrees.Entries();
        if (candidate.sourceRecords_ != records.data() ||
            candidate.sourceRecordCount_ != records.size() ||
            candidate.inverses_.size() != records.size() ||
            candidate.triangleSidecars_.size() != records.size()) {
            return nullptr;
        }
        return &candidate;
    }
    return nullptr;
}
