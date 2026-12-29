#pragma once

// The small vector, matrix and box functions, inline: they run many times per
// substep. Included by gm_types.h.

#include <algorithm>
#include <cmath>

#include "engine/core/gm_types.h"

// Compilers leave many of these out of line otherwise, for the size.
#if defined(_MSC_VER)
#define GM_INLINE __forceinline
#elif defined(__GNUC__) || defined(__clang__)
#define GM_INLINE inline __attribute__((always_inline))
#else
#define GM_INLINE inline
#endif

namespace GmMath {

GM_INLINE float SumProducts(const GmVec3 &left, const GmVec3 &right) {
    const float xy = left.x * right.x + left.y * right.y;
    return xy + left.z * right.z;
}

GM_INLINE float Dot(const GmVec3 &left, const GmVec3 &right) {
    return SumProducts(left, right);
}

GM_INLINE float LengthSquared(const GmVec3 &value) {
    return SumProducts(value, value);
}

GM_INLINE GmVec3 Add(const GmVec3 &left, const GmVec3 &right) {
    return {left.x + right.x, left.y + right.y, left.z + right.z};
}

GM_INLINE GmVec3 Subtract(const GmVec3 &left, const GmVec3 &right) {
    return {left.x - right.x, left.y - right.y, left.z - right.z};
}

GM_INLINE GmVec3 Scale(const GmVec3 &value, float scale) {
    return {value.x * scale, value.y * scale, value.z * scale};
}

GM_INLINE GmVec3 Negate(const GmVec3 &value) {
    return {-value.x, -value.y, -value.z};
}

GM_INLINE GmVec3 Cross(const GmVec3 &left, const GmVec3 &right) {
    return {
            left.y * right.z - left.z * right.y,
            left.z * right.x - left.x * right.z,
            left.x * right.y - left.y * right.x,
    };
}

GM_INLINE GmVec3 TransformDirection(const GmMat3 &matrix,
                          const GmVec3 &direction) {
    return {
            (matrix.basisX.x * direction.x + matrix.basisY.x * direction.y) +
                    matrix.basisZ.x * direction.z,
            (matrix.basisX.y * direction.x + matrix.basisY.y * direction.y) +
                    matrix.basisZ.y * direction.z,
            (matrix.basisX.z * direction.x + matrix.basisY.z * direction.y) +
                    matrix.basisZ.z * direction.z,
    };
}

GM_INLINE GmVec3 TransformDirectionTranspose(const GmMat3 &matrix,
                                   const GmVec3 &direction) {
    return {
            Dot(matrix.basisX, direction),
            Dot(matrix.basisY, direction),
            Dot(matrix.basisZ, direction),
    };
}

GM_INLINE GmVec3 TransformPoint(const GmIso4 &transform, const GmVec3 &point) {
    return Add(TransformDirection(transform.rotation, point),
               transform.translation);
}

GM_INLINE GmMat3 Compose(const GmMat3 &first, const GmMat3 &second) {
    GmMat3 result;
    result.basisX = TransformDirection(second, first.basisX);
    result.basisY = TransformDirection(second, first.basisY);
    result.basisZ = TransformDirection(second, first.basisZ);
    return result;
}

GM_INLINE GmMat3 MultiplyByTranspose(const GmMat3 &left, const GmMat3 &right) {
    GmMat3 result;
    const GmVec3 rightColumnX = right.basisX;
    const GmVec3 rightColumnY = right.basisY;
    const GmVec3 rightColumnZ = right.basisZ;
    result.basisX = {
            Dot(rightColumnX, left.basisX),
            Dot(rightColumnY, left.basisX),
            Dot(rightColumnZ, left.basisX),
    };
    result.basisY = {
            Dot(rightColumnX, left.basisY),
            Dot(rightColumnY, left.basisY),
            Dot(rightColumnZ, left.basisY),
    };
    result.basisZ = {
            Dot(rightColumnX, left.basisZ),
            Dot(rightColumnY, left.basisZ),
            Dot(rightColumnZ, left.basisZ),
    };
    return result;
}

}  // namespace GmMath

GM_INLINE GmVec3 GmVec3::Zero(void) {
    GmVec3 zeroVector = {0.0f, 0.0f, 0.0f};
    return zeroVector;
}

GM_INLINE GmVec3 GmVec3::ZeroForComputeCorpusForces(void) {
    GmVec3 zeroVector = {0.0f, 0.0f, 0.0f};
    return zeroVector;
}

GM_INLINE float GmVec3::Dot(const GmVec3 &rhs) const {
    return x * rhs.x + y * rhs.y + z * rhs.z;
}

GM_INLINE float GmVec3::Component(GmAxis axis) const {
    if (axis == GmAxis::X) {
        return x;
    }
    if (axis == GmAxis::Y) {
        return y;
    }
    return z;
}

GM_INLINE float GmVec3::LengthSquaredForCollision(void) const {
    return y * y + x * x + z * z;
}

GM_INLINE float GmVec3::LengthSquaredYXZ(void) const {
    float xy = y * y +
                     x * x;
    return (xy +
                                        z * z);
}

GM_INLINE GmVec3 GmVec3::Negated(void) const {
    GmVec3 out = {-x, -y, -z};
    return out;
}

GM_INLINE GmVec3 GmVec3::operator-(const GmVec3 &rhs) const {
    GmVec3 out = {x - rhs.x, y - rhs.y, z - rhs.z};
    return out;
}

GM_INLINE GmVec3 GmVec3::Cross(const GmVec3 &rhs) const {
    GmVec3 out = {
        y * rhs.z - z * rhs.y,
        z * rhs.x - x * rhs.z,
        x * rhs.y - y * rhs.x,
    };
    return out;
}

GM_INLINE GmVec3 GmVec3::SubtractForCollision(const GmVec3 &rhs) const {
    GmVec3 out = {
        (x - rhs.x),
        (y - rhs.y),
        (z - rhs.z),
    };
    return out;
}

GM_INLINE GmVec3 GmVec3::AddForCollision(const GmVec3 &rhs) const {
    GmVec3 out = {
        (x + rhs.x),
        (y + rhs.y),
        (z + rhs.z),
    };
    return out;
}

GM_INLINE GmVec3 GmVec3::ScaleForCollision(float scale) const {
    GmVec3 out = {
        (x * scale),
        (y * scale),
        (z * scale),
    };
    return out;
}

GM_INLINE float GmVec3::MinComponentForGmSurf(void) const {
    float out = x < y ? x : y;
    return out < z ? out : z;
}

GM_INLINE float GmVec3::MaxComponentForGmSurf(void) const {
    float out = x > y ? x : y;
    return out > z ? out : z;
}

GM_INLINE void GmVec3::MultEllipsoidMeshWorldNormalForGmSurf(
        const GmMat3 &rotation) {
    const GmVec3 sourceVector = *this;
    const float resultX = (
            (
                    rotation.Element(GmAxis::X, GmAxis::X) * sourceVector.x +
                    rotation.Element(GmAxis::X, GmAxis::Y) * sourceVector.y) +
            rotation.Element(GmAxis::X, GmAxis::Z) * sourceVector.z);
    const float resultY = (
            (
                    rotation.Element(GmAxis::Y, GmAxis::X) * sourceVector.x +
                    rotation.Element(GmAxis::Y, GmAxis::Y) * sourceVector.y) +
            rotation.Element(GmAxis::Y, GmAxis::Z) * sourceVector.z);
    const float resultZ = (
            (
                    rotation.Element(GmAxis::Z, GmAxis::X) * sourceVector.x +
                    rotation.Element(GmAxis::Z, GmAxis::Y) * sourceVector.y) +
            rotation.Element(GmAxis::Z, GmAxis::Z) * sourceVector.z);
    x = resultX;
    y = resultY;
    z = resultZ;
}

GM_INLINE void GmVec3::MultInverseIso4LocalForGmSurf(const GmIso4 &iso) {
    x -= iso.translation.x;
    y -= iso.translation.y;
    z -= iso.translation.z;
    MultTranspose(iso.RotationMatrix());
}

GM_INLINE GmVec3 GmVec3::LocalToWorldMat3ForSolveImpulse(
        const GmMat3 &rotation) const {
    GmVec3 out = {
        (rotation.Element(GmAxis::X, GmAxis::Y) * y +
         rotation.Element(GmAxis::X, GmAxis::X) * x) +
                rotation.Element(GmAxis::X, GmAxis::Z) * z,
        (rotation.Element(GmAxis::Y, GmAxis::X) * x +
         rotation.Element(GmAxis::Y, GmAxis::Y) * y) +
                rotation.Element(GmAxis::Y, GmAxis::Z) * z,
        (rotation.Element(GmAxis::Z, GmAxis::X) * x +
         rotation.Element(GmAxis::Z, GmAxis::Y) * y) +
                rotation.Element(GmAxis::Z, GmAxis::Z) * z,
    };
    return out;
}

GM_INLINE GmVec3 GmVec3::LocalToWorldMat3SideAForSolveImpulse(
        const GmMat3 &rotation) const {
    GmVec3 out = {
        (rotation.Element(GmAxis::X, GmAxis::Y) * y +
         rotation.Element(GmAxis::X, GmAxis::X) * x) +
                rotation.Element(GmAxis::X, GmAxis::Z) * z,
        (rotation.Element(GmAxis::Y, GmAxis::Y) * y +
         rotation.Element(GmAxis::Y, GmAxis::X) * x) +
                rotation.Element(GmAxis::Y, GmAxis::Z) * z,
        (rotation.Element(GmAxis::Z, GmAxis::Y) * y +
         rotation.Element(GmAxis::Z, GmAxis::X) * x) +
                rotation.Element(GmAxis::Z, GmAxis::Z) * z,
    };
    return out;
}

GM_INLINE void GmVec3::ScaleInPlaceForComputeCorpusForces(float scale) {
    x = x * scale;
    y = y * scale;
    z = scale * z;
}

GM_INLINE void GmVec3::AccumulateForComputeCorpusForces(const GmVec3 &value) {
    x = value.x + x;
    y = value.y + y;
    z = value.z + z;
}

GM_INLINE void GmVec3::AddScaledForComputeCorpusForces(GmVec3 value, float scale) {
    value.ScaleInPlaceForComputeCorpusForces(scale);
    AccumulateForComputeCorpusForces(value);
}

GM_INLINE void GmVec3::SetMult(const GmVec3 &source, const GmMat3 &matrix) {
    *this = GmMath::TransformDirection(matrix, source);
}

GM_INLINE void GmVec3::SetMult(const GmVec3 &source, const GmIso4 &transform) {
    *this = GmMath::TransformPoint(transform, source);
}

GM_INLINE void GmVec3::SetMultTranspose(const GmVec3 &source,
                              const GmMat3 &matrix) {
    *this = GmMath::TransformDirectionTranspose(matrix, source);
}

GM_INLINE void GmVec3::Mult(const GmIso4 &transform) {
    *this = GmMath::TransformPoint(transform, *this);
}

GM_INLINE void GmVec3::Mult(const GmMat3 &matrix) {
    *this = GmMath::TransformDirection(matrix, *this);
}

GM_INLINE void GmVec3::MultTranspose(const GmMat3 &matrix) {
    *this = GmMath::TransformDirectionTranspose(matrix, *this);
}

GM_INLINE void GmVec3::MultInverse(const GmIso4 &transform) {
    *this = GmMath::TransformDirectionTranspose(
            transform.rotation,
            GmMath::Subtract(*this, transform.translation));
}

GM_INLINE void GmIso4::GetDir(GmVec3 &out) const {
    out = rotation.basisZ;
}

GM_INLINE void GmMat3::Set(const GmMat3 &rhs) {
    *this = rhs;
}

GM_INLINE void GmMat3::SetIdentity(void) {
    basisX = {1.0f, 0.0f, 0.0f};
    basisY = {0.0f, 1.0f, 0.0f};
    basisZ = {0.0f, 0.0f, 1.0f};
}

GM_INLINE void GmMat3::Set(GmQuat quaternion) {
    const float twoX = quaternion.x * 2.0f;
    const float twoY = quaternion.y * 2.0f;
    const float twoZ = quaternion.z * 2.0f;
    const float xw2 = quaternion.w * twoX;
    const float yw2 = quaternion.w * twoY;
    const float zw2 = quaternion.w * twoZ;
    const float xx2 = quaternion.x * twoX;
    const float xy2 = quaternion.x * twoY;
    const float xz2 = quaternion.x * twoZ;
    const float yy2 = quaternion.y * twoY;
    const float yz2 = quaternion.y * twoZ;
    const float zz2 = quaternion.z * twoZ;

    basisX = {
            (1.0f - yy2) - zz2,
            xy2 + zw2,
            xz2 - yw2,
    };
    basisY = {
            xy2 - zw2,
            (1.0f - xx2) - zz2,
            yz2 + xw2,
    };
    basisZ = {
            xz2 + yw2,
            yz2 - xw2,
            (1.0f - xx2) - yy2,
    };
}

GM_INLINE void GmMat3::Mult(float scale) {
    basisX = GmMath::Scale(basisX, scale);
    basisY = GmMath::Scale(basisY, scale);
    basisZ = GmMath::Scale(basisZ, scale);
}

GM_INLINE void GmMat3::SetTranspose(const GmMat3 &rhs) {
    const GmMat3 source = rhs;
    basisX = {source.basisX.x, source.basisY.x, source.basisZ.x};
    basisY = {source.basisX.y, source.basisY.y, source.basisZ.y};
    basisZ = {source.basisX.z, source.basisY.z, source.basisZ.z};
}

GM_INLINE void GmMat3::SetMult(const GmMat3 &lhs, const GmMat3 &rhs) {
    *this = GmMath::Compose(lhs, rhs);
}

GM_INLINE void GmMat3::Mult(const GmMat3 &rhs) {
    *this = GmMath::Compose(*this, rhs);
}

GM_INLINE void GmMat3::LeftMult(const GmMat3 &lhs) {
    *this = GmMath::Compose(lhs, *this);
}

GM_INLINE void GmMat3::MultTranspose(const GmMat3 &rhs) {
    *this = GmMath::MultiplyByTranspose(*this, rhs);
}

GM_INLINE void GmIso4::Set(const GmMat3 &newRotation,
                 const GmVec3 &newTranslation) {
    rotation = newRotation;
    translation = newTranslation;
}

GM_INLINE void GmIso4::SetTranslation(const GmVec3 &newTranslation) {
    translation = newTranslation;
}

GM_INLINE void GmIso4::SetIdentity(void) {
    rotation.SetIdentity();
    translation = {};
}

GM_INLINE void GmIso4::SetInverse(const GmIso4 &rhs) {
    GmMat3 inverseRotation;
    inverseRotation.SetTranspose(rhs.rotation);
    const GmVec3 inverseTranslation = GmMath::TransformDirection(
            inverseRotation,
            GmMath::Negate(rhs.translation));
    Set(inverseRotation, inverseTranslation);
}

GM_INLINE void GmIso4::SetMult(const GmIso4 &lhs, const GmIso4 &rhs) {
    const GmIso4 left = lhs;
    const GmIso4 right = rhs;
    rotation = GmMath::Compose(left.rotation, right.rotation);
    translation = GmMath::TransformPoint(right, left.translation);
}

GM_INLINE void GmIso4::Mult(const GmIso4 &rhs) {
    SetMult(*this, rhs);
}

GM_INLINE void GmIso4::MultInverse(const GmIso4 &rhs) {
    GmIso4 inverse;
    inverse.SetInverse(rhs);
    Mult(inverse);
}

GM_INLINE void GmIso4::LeftMult(const GmIso4 &lhs) {
    SetMult(lhs, *this);
}

GM_INLINE GmVec3 GmIso4::TranslationForGmSurf(void) const {
    return translation;
}

GM_INLINE GmVec3 GmIso4::TransformPointForGmSurf(const GmVec3 &pointRef) const {
    GmVec3 point = pointRef;
    point.Mult(*this);
    return point;
}

GM_INLINE GmVec3 GmIso4::SetMultPointForGmSurf(const GmVec3 &point) const {
    GmVec3 out;
    out.SetMult(point, *this);
    return out;
}

GM_INLINE GmVec3 GmIso4::InverseRotateTranslatedPointForGmSurf(const GmVec3 &point) const {
    GmVec3 out = point.SubtractForCollision(TranslationForGmSurf());
    out.MultTranspose(RotationMatrix());
    return out;
}

namespace GmBoxMath {

GM_INLINE bool AxisIntervalsOverlap(float centerA,
                          float extentA,
                          float centerB,
                          float extentB) {
    const float distance = std::fabs(centerB - centerA);
    const float extentSum = extentB + extentA;
    return !(extentSum < distance);
}

GM_INLINE GmVec3 Minimum(const GmVec3 &left, const GmVec3 &right) {
    return {
            std::min(left.x, right.x),
            std::min(left.y, right.y),
            std::min(left.z, right.z),
    };
}

GM_INLINE GmVec3 Maximum(const GmVec3 &left, const GmVec3 &right) {
    return {
            std::max(left.x, right.x),
            std::max(left.y, right.y),
            std::max(left.z, right.z),
    };
}

GM_INLINE GmMat3 AbsoluteElements(const GmMat3 &matrix) {
    GmMat3 result;
    result.basisX = {
            std::fabs(matrix.basisX.x),
            std::fabs(matrix.basisX.y),
            std::fabs(matrix.basisX.z),
    };
    result.basisY = {
            std::fabs(matrix.basisY.x),
            std::fabs(matrix.basisY.y),
            std::fabs(matrix.basisY.z),
    };
    result.basisZ = {
            std::fabs(matrix.basisZ.x),
            std::fabs(matrix.basisZ.y),
            std::fabs(matrix.basisZ.z),
    };
    return result;
}

}  // namespace GmBoxMath

GM_INLINE GmBoxAligned GmBoxAligned::FromCenterHalfExtents(const GmVec3 &center,
                                                 const GmVec3 &halfExtents) {
    return {center, halfExtents};
}

GM_INLINE GmVec3 GmBoxAligned::Center(void) const {
    return center;
}

GM_INLINE GmVec3 GmBoxAligned::HalfExtents(void) const {
    return halfExtents;
}

GM_INLINE int GmBoxAligned::TestInter(const GmBoxAligned &rhs) const {
    if (!GmBoxMath::AxisIntervalsOverlap(center.z, halfExtents.z,
                              rhs.center.z, rhs.halfExtents.z)) {
        return 0;
    }
    if (!GmBoxMath::AxisIntervalsOverlap(center.y, halfExtents.y,
                              rhs.center.y, rhs.halfExtents.y)) {
        return 0;
    }
    return GmBoxMath::AxisIntervalsOverlap(center.x, halfExtents.x,
                                rhs.center.x, rhs.halfExtents.x)
            ? 1
            : 0;
}

GM_INLINE void GmBoxAligned::SetMinMax(const GmVec3 &minPoint,
                             const GmVec3 &maxPoint) {
    center = GmMath::Scale(GmMath::Add(minPoint, maxPoint), 0.5f);
    halfExtents = GmMath::Scale(
            GmMath::Subtract(maxPoint, minPoint),
            0.5f);
}

GM_INLINE void GmBoxAligned::GetDiag(GmVec3 &out) const {
    out = GmMath::Scale(halfExtents, 2.0f);
}

GM_INLINE void GmBoxAligned::SetMult(const GmBoxAligned &box,
                           const GmIso4 &transform) {
    const GmBoxAligned source = box;
    center = GmMath::TransformPoint(transform, source.center);
    const GmMat3 absoluteRotation = GmBoxMath::AbsoluteElements(transform.rotation);
    halfExtents = GmMath::TransformDirection(
            absoluteRotation,
            source.halfExtents);
}

GM_INLINE void GmBoxAligned::Mult(const GmIso4 &transform) {
    SetMult(*this, transform);
}

GM_INLINE void GmBoxAligned::Union(const GmBoxAligned &other) {
    if (!(halfExtents.x >= 0.0f)) {
        *this = other;
        return;
    }
    if (!(other.halfExtents.x >= 0.0f)) {
        return;
    }

    const GmVec3 minPoint = GmBoxMath::Minimum(
            GmMath::Subtract(center, halfExtents),
            GmMath::Subtract(other.center, other.halfExtents));
    const GmVec3 maxPoint = GmBoxMath::Maximum(
            GmMath::Add(center, halfExtents),
            GmMath::Add(other.center, other.halfExtents));
    SetMinMax(minPoint, maxPoint);
}

GM_INLINE void GmSpring<float>::Integrate(float dt) {
    const float acceleration =
            (target - value) * stiffness - damping * velocity;
    const float nextVelocity = acceleration * dt + velocity;
    velocity = nextVelocity;
    value = dt * nextVelocity + value;
}
