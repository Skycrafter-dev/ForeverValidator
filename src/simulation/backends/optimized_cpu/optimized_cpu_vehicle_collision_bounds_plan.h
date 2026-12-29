#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

#include "engine/core/gm_types.h"
#include "simulation/backends/optimized_cpu/optimized_cpu_branch_hints.h"

struct CPlugSurface;
struct CPlugSurfaceGeom;
struct CPlugTree;

namespace forevervalidator::simulation {

// Compiles the vehicle collision-tree shapes: one undecorated root and a fixed
// ordered list of direct surface leaves, one or some of which have leaves of
// their own unless the car is Stadium's. Refresh replays the authoritative
// scalar box transforms and ordered unions exactly, but avoids recursive
// virtual traversal and repeated decoration discovery. Any other tree is
// refreshed as the car does it itself; its boxes can wait like the others.
class OptimizedCpuVehicleCollisionBoundsPlan final {
public:
    static constexpr std::size_t MaxChildCount = 16u;

    void Build(CPlugTree &root) noexcept;
    bool TryRefresh(void) const noexcept;
    void RefreshRuntimeCertified(void) const noexcept {
        if (mayWait_) {
            isWaiting_ = true;
            return;
        }
        RefreshUnchecked();
    }
    void Clear(void) noexcept;

    // While it may wait, RefreshRuntimeCertified leaves the boxes as they are;
    // who wants to read them calls MakeIfWaiting first. Until the next refresh
    // nothing moves that they depend on.
    void LetWait(bool mayWait) const noexcept {
        MakeIfWaiting();
        mayWait_ = mayWait;
    }
    void MakeIfWaiting(void) const noexcept {
        if (isWaiting_) {
            RefreshUnchecked();
        }
    }

    bool IsAvailable(void) const noexcept {
        return root_ != nullptr;
    }

    // Another one for each tree and for each size of its surfaces that the plan
    // was made for.
    u32 Revision(void) const noexcept { return revision_; }

    std::size_t ChildCount(void) const noexcept {
        return childCount_;
    }

    bool IsFor(const CPlugTree *root) const noexcept {
        return IsAvailable() && root_ == root;
    }

private:
    struct Child;

    bool TryCollectChildren(CPlugTree &root) noexcept;
    FV_TICK_CALL void RefreshUnchecked(void) const noexcept;
    const GmBoxAligned &BoxWithLeaves(const Child &child) const noexcept;

    struct Child {
        CPlugTree *tree = nullptr;
        CPlugSurface *surface = nullptr;
        CPlugSurfaceGeom *geometry = nullptr;
        GmBoxAligned geometryBounds{};
        // The box turned by the last rotation of the leaf, which only moves on
        // most steps.
        mutable GmMat3 rotation{};
        mutable GmBoxAligned turnedBounds{};
        mutable bool turned = false;
        // Its own leaves, among all those of the children.
        std::uint8_t firstLeaf = 0u;
        std::uint8_t endLeaf = 0u;
        // If it has some: where it was when `turnedBounds` was made, which is
        // then its whole box with theirs.
        mutable GmIso4 place{};
    };
    struct Leaf {
        CPlugTree *tree = nullptr;
        mutable GmIso4 place{};
        mutable GmBoxAligned box{};
    };
    static constexpr std::size_t MaxLeafCount = 8u;

    CPlugTree *root_ = nullptr;
    std::array<Child, MaxChildCount> children_{};
    std::array<Leaf, MaxLeafCount> leaves_{};
    std::size_t leafCount_ = 0u;
    // None if the tree is of another shape.
    std::size_t childCount_ = 0u;
    u32 revision_ = 0u;
    mutable bool mayWait_ = false;
    mutable bool isWaiting_ = false;
};

}  // namespace forevervalidator::simulation
