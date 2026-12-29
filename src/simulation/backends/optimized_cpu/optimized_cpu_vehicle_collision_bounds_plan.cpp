#include "simulation/backends/optimized_cpu/optimized_cpu_float_rules.h"
#include "simulation/backends/optimized_cpu/optimized_cpu_vehicle_collision_bounds_plan.h"

#include <cmath>
#include <cstring>
#include <typeinfo>

#include "engine/rendering/plug_tree.h"
#include "simulation/backends/optimized_cpu/optimized_cpu_binary32_math.h"
#include "simulation/backends/optimized_cpu/optimized_cpu_vector_box.h"

namespace forevervalidator::simulation {

namespace {

inline float OrderedRowProduct(float x,
                               float xValue,
                               float y,
                               float yValue,
                               float z,
                               float zValue) noexcept {
    const float xy = x * xValue + y * yValue;
    return xy + z * zValue;
}

inline void TurnCertifiedBox(GmBoxAligned &output,
                             const GmBoxAligned &source,
                             const GmMat3 &rotation) noexcept {
    const GmVec3 &sourceCenter = source.center;
    const GmVec3 &sourceHalf = source.halfExtents;

    const float centerX = OrderedRowProduct(
            rotation.basisX.x, sourceCenter.x,
            rotation.basisY.x, sourceCenter.y,
            rotation.basisZ.x, sourceCenter.z);
    const float centerY = OrderedRowProduct(
            rotation.basisX.y, sourceCenter.x,
            rotation.basisY.y, sourceCenter.y,
            rotation.basisZ.y, sourceCenter.z);
    const float centerZ = OrderedRowProduct(
            rotation.basisX.z, sourceCenter.x,
            rotation.basisY.z, sourceCenter.y,
            rotation.basisZ.z, sourceCenter.z);
    output.center = {centerX, centerY, centerZ};

    output.halfExtents = {
        OrderedRowProduct(
                std::fabs(rotation.basisX.x), sourceHalf.x,
                std::fabs(rotation.basisY.x), sourceHalf.y,
                std::fabs(rotation.basisZ.x), sourceHalf.z),
        OrderedRowProduct(
                std::fabs(rotation.basisX.y), sourceHalf.x,
                std::fabs(rotation.basisY.y), sourceHalf.y,
                std::fabs(rotation.basisZ.y), sourceHalf.z),
        OrderedRowProduct(
                std::fabs(rotation.basisX.z), sourceHalf.x,
                std::fabs(rotation.basisY.z), sourceHalf.y,
                std::fabs(rotation.basisZ.z), sourceHalf.z),
    };
}

#if FOREVERVALIDATOR_INLINE_X86_BINARY32

inline bool HasSameBits(const GmMat3 &left, const GmMat3 &right) noexcept {
    const auto differs = [](const float *a, const float *b) noexcept {
        return _mm_xor_si128(
                _mm_loadu_si128(reinterpret_cast<const __m128i *>(a)),
                _mm_loadu_si128(reinterpret_cast<const __m128i *>(b)));
    };
    const __m128i difference = _mm_or_si128(
            _mm_or_si128(differs(&left.basisX.x, &right.basisX.x),
                         differs(&left.basisY.y, &right.basisY.y)),
            _mm_xor_si128(
                    _mm_castps_si128(_mm_load_ss(&left.basisZ.z)),
                    _mm_castps_si128(_mm_load_ss(&right.basisZ.z))));
    return _mm_movemask_epi8(
                   _mm_cmpeq_epi8(difference, _mm_setzero_si128())) == 0xffff;
}

inline bool HasSamePlace(const GmIso4 &left, const GmIso4 &right) noexcept {
    const float *const a = &left.rotation.basisX.x;
    const float *const b = &right.rotation.basisX.x;
    __m128i equal = _mm_set1_epi32(-1);
    for (std::size_t first = 0u; first < 12u; first += 4u) {
        equal = _mm_and_si128(
                equal,
                _mm_cmpeq_epi32(
                        _mm_loadu_si128(
                                reinterpret_cast<const __m128i *>(a + first)),
                        _mm_loadu_si128(
                                reinterpret_cast<const __m128i *>(b + first))));
    }
    return _mm_movemask_epi8(equal) == 0xffff;
}

#else

inline bool HasSamePlace(const GmIso4 &left, const GmIso4 &right) noexcept {
    return std::memcmp(&left, &right, sizeof(GmIso4)) == 0;
}

inline void TransformCertifiedBox(GmBoxAligned &output,
                                  const GmBoxAligned &source,
                                  const GmIso4 &transform) noexcept {
    TurnCertifiedBox(output, source, transform.rotation);
    output.center = {
        output.center.x + transform.translation.x,
        output.center.y + transform.translation.y,
        output.center.z + transform.translation.z,
    };
}

// The plan only accepts geometry boxes that are valid for tree refresh.
// GmBoxAligned::SetMult applies absolute rotation elements to non-negative
// half-extents, so a finite transformed child remains valid. Preserve the
// authoritative ordered union arithmetic while avoiding the generic invalid-
// box guards and out-of-line call on every certified child.
inline void AddCertifiedBox(GmBoxAligned &merged,
                            const GmBoxAligned &other) noexcept {
    if (other.halfExtents.x < 0.0f) {
        // Defensive parity for a corrupted runtime transform. The certified
        // vehicle path never takes this branch.
        merged.AddValidPlugTreeBox(other);
        return;
    }

    GmVec3 minPoint = {
        merged.center.x - merged.halfExtents.x,
        merged.center.y - merged.halfExtents.y,
        merged.center.z - merged.halfExtents.z,
    };
    GmVec3 maxPoint = {
        merged.center.x + merged.halfExtents.x,
        merged.center.y + merged.halfExtents.y,
        merged.center.z + merged.halfExtents.z,
    };
    float otherX = other.center.x - other.halfExtents.x;
    float otherY = other.center.y - other.halfExtents.y;
    float otherZ = other.center.z - other.halfExtents.z;
    if (minPoint.x > otherX) {
        minPoint.x = otherX;
    }
    if (minPoint.y > otherY) {
        minPoint.y = otherY;
    }
    if (minPoint.z > otherZ) {
        minPoint.z = otherZ;
    }

    otherX = other.center.x + other.halfExtents.x;
    otherY = other.center.y + other.halfExtents.y;
    otherZ = other.center.z + other.halfExtents.z;
    if (maxPoint.x < otherX) {
        maxPoint.x = otherX;
    }
    if (maxPoint.y < otherY) {
        maxPoint.y = otherY;
    }
    if (maxPoint.z < otherZ) {
        maxPoint.z = otherZ;
    }
    merged.SetMinMax(minPoint, maxPoint);
}

#endif

}  // namespace

void OptimizedCpuVehicleCollisionBoundsPlan::Build(CPlugTree &root) noexcept {
    OptimizedCpuVehicleCollisionBoundsPlan candidate;
    if (!candidate.TryCollectChildren(root)) {
        candidate.childCount_ = 0u;
    }
    candidate.root_ = &root;
    candidate.revision_ = revision_ + 1u;
    *this = candidate;
}

bool OptimizedCpuVehicleCollisionBoundsPlan::TryCollectChildren(
        CPlugTree &root) noexcept {
    const std::size_t childCount = root.GetChildCount();
    if (typeid(root) != typeid(CPlugTree) ||
        root.Visual() != nullptr || root.Surface() != nullptr ||
        childCount < 2u || childCount > MaxChildCount) {
        return false;
    }

    childCount_ = childCount;
    for (std::size_t childIndex = 0u;
         childIndex < childCount;
         ++childIndex) {
        CPlugTree *child = root.GetChild(childIndex);
        CPlugSurface *surface = child != nullptr ? child->Surface() : nullptr;
        CPlugSurfaceGeom *geometry =
                surface != nullptr ? surface->GeometryNode() : nullptr;
        if (child == nullptr || typeid(*child) != typeid(CPlugTree) ||
            child->Visual() != nullptr ||
            surface == nullptr || geometry == nullptr ||
            !geometry->Bounds().IsValidForPlugTreeRefresh()) {
            return false;
        }
        Child &entry = children_[childIndex];
        entry.tree = child;
        entry.surface = surface;
        entry.geometry = geometry;
        entry.geometryBounds = geometry->Bounds();
        entry.firstLeaf = static_cast<std::uint8_t>(leafCount_);
        for (u32 index = 0u; index < child->GetChildCount(); ++index) {
            CPlugTree *leaf = child->GetChild(index);
            if (leaf == nullptr || typeid(*leaf) != typeid(CPlugTree) ||
                leaf->GetChildCount() != 0u || leaf->Visual() != nullptr ||
                leaf->Surface() == nullptr ||
                leaf->Surface()->GeometryNode() == nullptr ||
                !leaf->Surface()->GeometryNode()->Bounds()
                         .IsValidForPlugTreeRefresh() ||
                leafCount_ == MaxLeafCount) {
                return false;
            }
            leaves_[leafCount_++].tree = leaf;
        }
        entry.endLeaf = static_cast<std::uint8_t>(leafCount_);
    }
    return true;
}

bool OptimizedCpuVehicleCollisionBoundsPlan::TryRefresh(void) const noexcept {
    if (!IsAvailable()) {
        return false;
    }
    // The leaves of a child can have another size, which it finds out itself.
    if (childCount_ == 0u || leafCount_ != 0u) {
        root_->UpdateBoundingBox(0);
        isWaiting_ = false;
        return true;
    }
    if (root_->GetChildCount() != childCount_ ||
        root_->Visual() != nullptr || root_->Surface() != nullptr) {
        return false;
    }

    // Prove every source and operation target before changing any box. If a
    // caller mutates topology or geometry, the authoritative recursive path
    // can therefore run without needing to repair a partial transition.
    for (std::size_t childIndex = 0u;
         childIndex < childCount_;
         ++childIndex) {
        const Child &child = children_[childIndex];
        if (root_->GetChild(childIndex) != child.tree ||
            child.tree->GetChildCount() != 0u ||
            child.tree->Visual() != nullptr ||
            child.tree->Surface() != child.surface ||
            child.surface->GeometryNode() != child.geometry ||
            std::memcmp(&child.geometry->Bounds(),
                        &child.geometryBounds,
                        sizeof(GmBoxAligned)) != 0) {
            return false;
        }
    }

    RefreshUnchecked();
    return true;
}

// Makes its box and those of its leaves again if one of them has moved since.
const GmBoxAligned &OptimizedCpuVehicleCollisionBoundsPlan::BoxWithLeaves(
        const Child &child) const noexcept {
    bool isSame = child.turned &&
                  HasSamePlace(child.tree->LocalIso(), child.place);
    for (std::size_t leaf = child.firstLeaf; leaf < child.endLeaf; ++leaf) {
        isSame = isSame && HasSamePlace(leaves_[leaf].tree->LocalIso(),
                                        leaves_[leaf].place);
    }
    if (isSame) {
        child.tree->SetTreeBounds(child.turnedBounds);
        for (std::size_t leaf = child.firstLeaf; leaf < child.endLeaf;
             ++leaf) {
            leaves_[leaf].tree->SetTreeBounds(leaves_[leaf].box);
        }
        return child.turnedBounds;
    }
    child.tree->UpdateBoundingBox(0);
    child.place = child.tree->LocalIso();
    child.turnedBounds = child.tree->Box();
    child.turned = true;
    for (std::size_t leaf = child.firstLeaf; leaf < child.endLeaf; ++leaf) {
        leaves_[leaf].place = leaves_[leaf].tree->LocalIso();
        leaves_[leaf].box = leaves_[leaf].tree->Box();
    }
    return child.turnedBounds;
}

void OptimizedCpuVehicleCollisionBoundsPlan::RefreshUnchecked(
        void) const noexcept {
    isWaiting_ = false;
    if (childCount_ == 0u) {
        root_->UpdateBoundingBox(0);
        return;
    }
#if FOREVERVALIDATOR_INLINE_X86_BINARY32
    VectorBox merged{};
    for (std::size_t childIndex = 0u;
         childIndex < childCount_;
         ++childIndex) {
        const Child &child = children_[childIndex];
        VectorBox childBounds;
        if (child.firstLeaf != child.endLeaf) {
            // The body, which seldom moves in its car.
            childBounds = LoadBox(BoxWithLeaves(child));
        } else {
            if (child.tree->HasLocalTransform()) {
                const GmIso4 &transform = child.tree->LocalIso();
                if (!child.turned ||
                    !HasSameBits(transform.rotation, child.rotation)) {
                    child.rotation = transform.rotation;
                    TurnCertifiedBox(child.turnedBounds,
                                     child.geometryBounds,
                                     child.rotation);
                    child.turned = true;
                }
                const __m128 last = _mm_loadu_ps(&transform.rotation.basisZ.z);
                childBounds = LoadBox(child.turnedBounds);
                childBounds.center = _mm_add_ps(
                        childBounds.center,
                        _mm_shuffle_ps(last, last, _MM_SHUFFLE(0, 3, 2, 1)));
            } else {
                childBounds = LoadBox(child.geometryBounds);
            }
            SetTreeBox(*child.tree, childBounds);
        }
        merged = childIndex == 0u ? childBounds
                                  : UniteBoxes(merged, childBounds);
    }

    SetTreeBox(*root_, root_->HasLocalTransform()
                               ? TransformBox(merged, root_->LocalIso())
                               : merged);
#else
    GmBoxAligned merged;
    for (std::size_t childIndex = 0u;
         childIndex < childCount_;
         ++childIndex) {
        const Child &child = children_[childIndex];
        GmBoxAligned childBounds;
        if (child.firstLeaf != child.endLeaf) {
            childBounds = BoxWithLeaves(child);
        } else if (child.tree->HasLocalTransform()) {
            TransformCertifiedBox(
                    childBounds, child.geometryBounds, child.tree->LocalIso());
        } else {
            childBounds = child.geometryBounds;
        }
        child.tree->SetTreeBounds(childBounds);
        if (childIndex == 0u) {
            merged = childBounds;
        } else {
            AddCertifiedBox(merged, childBounds);
        }
    }

    GmBoxAligned rootBounds;
    if (root_->HasLocalTransform()) {
        TransformCertifiedBox(rootBounds, merged, root_->LocalIso());
    } else {
        rootBounds = merged;
    }
    root_->SetTreeBounds(rootBounds);
#endif
}

void OptimizedCpuVehicleCollisionBoundsPlan::Clear(void) noexcept {
    root_ = nullptr;
    childCount_ = 0u;
    ++revision_;
    mayWait_ = false;
    isWaiting_ = false;
}

}  // namespace forevervalidator::simulation
