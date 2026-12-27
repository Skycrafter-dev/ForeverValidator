#include "simulation/backends/optimized_cpu/optimized_cpu_vehicle_collision_bounds_plan.h"

#include <cmath>
#include <cstring>
#include <typeinfo>

#include "engine/rendering/plug_tree.h"
#include "simulation/backends/optimized_cpu/optimized_cpu_binary32_math.h"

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

// A box as two vectors, whose fourth lanes mean nothing.
struct VectorBox {
    __m128 center;
    __m128 halfExtents;
};

inline VectorBox LoadBox(const GmBoxAligned &box) noexcept {
    const __m128 low = _mm_loadu_ps(&box.center.x);
    const __m128 high = _mm_loadu_ps(&box.center.z);
    return {low, _mm_shuffle_ps(high, high, _MM_SHUFFLE(3, 3, 2, 1))};
}

inline void SetTreeBox(CPlugTree &tree, const VectorBox &box) noexcept {
    const __m128 middle = _mm_shuffle_ps(
            box.center, box.halfExtents, _MM_SHUFFLE(0, 0, 2, 2));
    GmBoxAligned bounds;
    _mm_storeu_ps(
            &bounds.center.x,
            _mm_shuffle_ps(box.center, middle, _MM_SHUFFLE(2, 0, 1, 0)));
    _mm_storel_pi(
            reinterpret_cast<__m64 *>(&bounds.halfExtents.y),
            _mm_shuffle_ps(box.halfExtents, box.halfExtents,
                           _MM_SHUFFLE(3, 3, 2, 1)));
    tree.SetTreeBounds(bounds);
}

// The union as GmBoxAligned's, which keeps the first of two equal ends.
inline VectorBox UniteBoxes(const VectorBox &merged,
                            const VectorBox &other) noexcept {
    const __m128 half = _mm_set1_ps(0.5f);
    const __m128 minimum = _mm_min_ps(
            _mm_sub_ps(other.center, other.halfExtents),
            _mm_sub_ps(merged.center, merged.halfExtents));
    const __m128 maximum = _mm_max_ps(
            _mm_add_ps(other.center, other.halfExtents),
            _mm_add_ps(merged.center, merged.halfExtents));
    return {_mm_mul_ps(_mm_add_ps(minimum, maximum), half),
            _mm_mul_ps(_mm_sub_ps(maximum, minimum), half)};
}

inline VectorBox TransformBox(const VectorBox &box,
                              const GmIso4 &transform) noexcept {
    const auto turn = [](__m128 value, __m128 x, __m128 y, __m128 z) noexcept {
        const __m128 xy = _mm_add_ps(
                _mm_mul_ps(x, _mm_shuffle_ps(value, value, 0x00)),
                _mm_mul_ps(y, _mm_shuffle_ps(value, value, 0x55)));
        return _mm_add_ps(
                xy, _mm_mul_ps(z, _mm_shuffle_ps(value, value, 0xaa)));
    };
    const __m128 sign = _mm_set1_ps(-0.0f);
    const __m128 last = _mm_loadu_ps(&transform.rotation.basisZ.z);
    const __m128 translation =
            _mm_shuffle_ps(last, last, _MM_SHUFFLE(0, 3, 2, 1));
    const __m128 x = _mm_loadu_ps(&transform.rotation.basisX.x);
    const __m128 y = _mm_loadu_ps(&transform.rotation.basisY.x);
    const __m128 z = _mm_loadu_ps(&transform.rotation.basisZ.x);
    return {_mm_add_ps(turn(box.center, x, y, z), translation),
            turn(box.halfExtents, _mm_andnot_ps(sign, x),
                 _mm_andnot_ps(sign, y), _mm_andnot_ps(sign, z))};
}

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

#else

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

bool OptimizedCpuVehicleCollisionBoundsPlan::TryBuild(
        CPlugTree &root) noexcept {
    OptimizedCpuVehicleCollisionBoundsPlan candidate;
    const std::size_t childCount = root.GetChildCount();
    if (typeid(root) != typeid(CPlugTree) ||
        root.Visual() != nullptr || root.Surface() != nullptr ||
        childCount < 2u || childCount > MaxChildCount) {
        Clear();
        return false;
    }

    candidate.root_ = &root;
    candidate.childCount_ = childCount;
    for (std::size_t childIndex = 0u;
         childIndex < childCount;
         ++childIndex) {
        CPlugTree *child = root.GetChild(childIndex);
        CPlugSurface *surface = child != nullptr ? child->Surface() : nullptr;
        CPlugSurfaceGeom *geometry =
                surface != nullptr ? surface->GeometryNode() : nullptr;
        if (child == nullptr || typeid(*child) != typeid(CPlugTree) ||
            child->GetChildCount() != 0u || child->Visual() != nullptr ||
            surface == nullptr || geometry == nullptr ||
            !geometry->Bounds().IsValidForPlugTreeRefresh()) {
            Clear();
            return false;
        }
        candidate.children_[childIndex] = {
            child,
            surface,
            geometry,
            geometry->Bounds(),
            GmMat3{},
            GmBoxAligned{},
            false,
        };
    }
    *this = candidate;
    return true;
}

bool OptimizedCpuVehicleCollisionBoundsPlan::TryRefresh(void) const noexcept {
    if (!IsAvailable() || root_->GetChildCount() != childCount_ ||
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

void OptimizedCpuVehicleCollisionBoundsPlan::
RefreshRuntimeCertified(void) const noexcept {
    RefreshUnchecked();
}

void OptimizedCpuVehicleCollisionBoundsPlan::RefreshUnchecked(
        void) const noexcept {
#if FOREVERVALIDATOR_INLINE_X86_BINARY32
    VectorBox merged{};
    for (std::size_t childIndex = 0u;
         childIndex < childCount_;
         ++childIndex) {
        const Child &child = children_[childIndex];
        VectorBox childBounds;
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
        if (child.tree->HasLocalTransform()) {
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
}

}  // namespace forevervalidator::simulation
