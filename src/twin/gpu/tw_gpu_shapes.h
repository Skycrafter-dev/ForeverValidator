// Twin GPU engine: a car's shapes as the device reads them, made on the host or on the device (a car whose size scripts
// change).
#ifndef TW_GPU_SHAPES_H
#define TW_GPU_SHAPES_H

#include <cmath>
#include <cstdint>
#include <cstring>

#include "tw_collide.h"
#include "tw_gpu_world.h"
#include "tw_math_config.h"

namespace tw::gpu {

TW_HD inline void ShapesOf(const collide::CarShapes &car, CarShapesG &out) {
    out.hanging = car.hanging;
    for (int k = 0; k < 6; ++k) out.base[k][0] = out.base[k][1] = out.base[k][2] = 0.0f;
    for (int k = 0; k < 8; ++k) {   // CcCollision::Init's lane constants
        const collide::CarShape &sh = car.shape[k];
        float base[3];
        const collide::Iso local = car.OnParent(k, base);
        for (int a = 0; a < 3 && CarShapesG::MayHang(k); ++a) out.base[k][a] = base[a];
        const float touch = car.sphere[k] > 1.0f ? car.sphere[k] : 1.0f;   // CarShapes::Touch
        for (int j = 0; j < 9; ++j) out.lr[k][j] = local.r[j];
        for (int a = 0; a < 3; ++a) {
            out.lt[k][a] = local.t[a];
            out.rad[k][a] = sh.radii[a];
            const float reach = sh.radii[a] * touch;
            out.r2[k][a] = reach * reach;
            out.irad[k][a] = 1.0f / sh.radii[a];
        }
        for (int a = 0; a < 3; ++a) {   // the half extent along car axis a: sqrt(sum_i rad_i^2 lr_{i,a}^2) (lr's columns i)
            double q = 0.0;
            for (int i = 0; i < 3; ++i) q += double(sh.radii[i]) * sh.radii[i] * (double(local.r[3 * i + a]) * local.r[3 * i + a]);
            const float half = static_cast<float>(2.002 * sqrt(q));   // and the next float
            std::uint32_t bits;
            std::memcpy(&bits, &half, sizeof bits);
            ++bits;
            std::memcpy(&out.hc[k][a], &bits, sizeof bits);
        }
        out.wheel[k] = sh.wheel;
        out.sphere[k] = car.sphere[k];
    }
    constexpr float kFar = 1e30f, kSpare = 0.02f;
    for (int a = 0; a < 3; ++a) {
        out.reachLo[a] = kFar;
        out.reachHi[a] = -kFar;
    }
    out.wheelLo = kFar;
    out.wheelHi = -kFar;
    for (int k = 0; k < 8; ++k) {   // hc is 2.002 x the half extent, rounded up; a sphere reaches its radius (CarShapes::Touch) at most
        const float touch = car.sphere[k] > 1.0f ? car.sphere[k] : 1.0f;
        for (int a = 0; a < 3; ++a) {
            const float half = out.hc[k][a] * 0.5f * touch + kSpare, lo = out.lt[k][a] - half, hi = out.lt[k][a] + half;
            float &l = a == 1 && out.wheel[k] >= 0 ? out.wheelLo : out.reachLo[a];
            float &h = a == 1 && out.wheel[k] >= 0 ? out.wheelHi : out.reachHi[a];
            if (lo < l) l = lo;
            if (hi > h) h = hi;
        }
    }
}

}  // namespace tw::gpu

#endif
