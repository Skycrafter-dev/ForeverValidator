#ifndef FOREVERVALIDATOR_EXPERIMENTAL_BODY_ANGULAR_VELOCITY_H
#define FOREVERVALIDATOR_EXPERIMENTAL_BODY_ANGULAR_VELOCITY_H

namespace forevervalidator::experimental {

struct BodyAngularVelocityReading { float pitch, yaw, roll; };

// Dot the world angular speed with the *sampled* physics basis. Use the
// native binary32 operation order; do not normalize, decompose a quaternion,
// or take differences of Euler angles. Shared by CPU, device and Twin.
template<class Basis, class Vector>
#if defined(__CUDACC__) || defined(__HIPCC__)
__host__ __device__
#endif
inline BodyAngularVelocityReading ProjectBodyAngularVelocity(const Basis &body, const Vector &v) {
    const auto dot = [&](const auto &axis) {
        return v.x * axis.x + v.y * axis.y + v.z * axis.z;
    };
    return {dot(body.basisX), dot(body.basisY), dot(body.basisZ)};
}

} // namespace forevervalidator::experimental

#endif
