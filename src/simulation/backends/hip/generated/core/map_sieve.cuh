// Generated from src/simulation/backends/cuda/core/map_sieve.cuh by tools/hipify_backend.py. Do not edit.
#include "hip/hip_runtime.h"
// The sieve of the map table: a shape of the car and a flat piece of the map. It only leaves out: any arithmetic will do that errs to the safe side.
#pragma once
#include "simulation/backends/hip/generated/core/near.cuh"
namespace nearlist {
// How far off its plane a contact can be for a shape of the body, in the piece's own scale (for a wheel: BodyRoom); the square of the piece's turn, and a third more (FlatPiece::half).
__device__ __forceinline__ float PlaneRoomOf(std::uint32_t half) { return fmaf(static_cast<float>(half >> 30u), 0.75f * BodyRoom, BodyRoom); }
__device__ __forceinline__ float TurnOf(std::uint32_t half) { return 1.333f * __uint_as_float((half >> 27u & 3u) * 8u + 109u << 23u); }
// What rounding can make of 'wide' (Sieve): m.Qm - (m.Qn)^2 / n.Qn, never below 0 and at most W^2 (Q: the shape's support, W its largest radius, w its smallest, |m| <= 1 as rounded; u = 2^-24). The terms of m.Qm add up to at most 2 W^2 whatever their signs
// (|yz s3| <= yy s1 + zz s2) and each is rounded 5 times: 10 u W^2. m.Qn: each of the parts of Qn is at most W sqrt(n.Qn), of terms that add up to at most 2 W |n| W, rounded 6 times, and |n| <= sqrt(n.Qn) / w: an error of at most 6 u . 2 sqrt(3) W^2 / w
// against sqrt(n.Qn); squared and divided it counts twice, times W: 42 u W^2 (W / w); 'per' (NearRoot's square) is good to 8 u: 8 u W^2. Together less than (18 + 42 W / w) u W^2, which is below 6.0e-5 for an ellipsoid with W up to 2 m and 5.5 times w. A map gets no table
// for a car that needs more (TableMaker::Prepare).
constexpr float Rounding = 1.0e-4f;   // (added to it, before it is made smaller by 'left', whose own error, relative to 1, is below 12 u)
// Which of the piece's triangles (bit 0, bit 1) the exact test has to see. What a shape and a triangle touch in is one of two:
// - a place of the triangle in the ellipsoid: so it is in the ellipse that the ellipsoid cuts out of the piece's plane, and that has to reach the piece's box, and of its two sides the triangle's;
// - or the place of the plane, as the exact test's floats see it, that is nearest to the center (in the space where the ellipsoid is a ball): the ellipse's middle, but for the angle between that plane and the true one: in that space the middle is off by the center's
//   way to the plane times that angle's tangent. So it is within the ellipse made smaller by that factor; and the angle decides how far off the plane the center can be ('room').
__device__ __forceinline__ std::uint32_t Sieve(const Hot &hot, const FlatPiece &p, std::uint32_t h, const float4 &r0, const float4 &r1, const float4 &r2, float tx, float ty, float tz, float cy) {
    const float cx = hot.x[h], cz = hot.z[h], widest = hot.widest[h];
    const float (&s)[4] = hot.sieve[h];
    const float nx = Dot3(p.plane[0], p.plane[1], p.plane[2], r0.x, r0.y, r0.z), ny = Dot3(p.plane[0], p.plane[1], p.plane[2], r1.x, r1.y, r1.z), nz = Dot3(p.plane[0], p.plane[1], p.plane[2], r2.x, r2.y, r2.z);
    const float off = fmaf(nz, cz, fmaf(ny, cy, fmaf(nx, cx, Dot3(p.plane[0], p.plane[1], p.plane[2], tx, ty, tz) - p.plane[3])));
    const float twist = 0.5f * s[3], sx = s[0] * nx, sy = fmaf(s[1], ny, twist * nz), sz = fmaf(s[2], nz, twist * ny);
    const float root = NearRoot(fmaf(sz, nz, fmaf(sy, ny, sx * nx)) + 1.0e-30f), per = root * root, by = off * per;   // (no plane is known: n is 0, and so is by)
    const float away = fabsf(off), room = h < 4u ? BodyRoom : PlaneRoomOf(p.half), far = fmaxf(away - room, 0.0f), beyond = fmaxf(away - BodyRoom, 0.0f), left = fmaxf(1.00001f - beyond * beyond * per, TurnOf(p.half) * (away * away * per)), loose = widest * BodyRoom * root;
    const float ex = fmaf(-sx, by, cx), ey = fmaf(-sy, by, cy), ez = fmaf(-sz, by, cz);
    // (how far the ellipse reaches from its middle along a direction of the car's space, and whether that is as far as 'far')
    const auto reaches = [&](float x, float y, float z, float far) {
        const float along = fmaf(z, sz, fmaf(y, sy, x * sx)), wide = fmaf(-along * along, per, fmaf(y * z, s[3], fmaf(z * z, s[2], fmaf(y * y, s[1], fmaf(x * x, s[0], Rounding))))), least = fmaxf(far - loose, 0.0f);
        return least * least <= fmaf(wide, left, 1.0e-6f);
    };
    const auto half = [&](std::uint32_t axis) { const std::uint32_t v = p.half >> 9u * axis & 511u; return v == 511u ? 1.0e9f : static_cast<float>(v) * (1.0f / HalfSteps); };
    const float x = fmaf(ez, r2.x, fmaf(ey, r1.x, fmaf(ex, r0.x, tx))), y = fmaf(ez, r2.y, fmaf(ey, r1.y, fmaf(ex, r0.y, ty))), z = fmaf(ez, r2.z, fmaf(ey, r1.z, fmaf(ex, r0.z, tz)));
    const bool near = (off > -room) & (far * far * per < 1.00001f) & reaches(r0.x, r1.x, r2.x, fabsf(x - p.middle[0]) - half(0u)) & reaches(r0.y, r1.y, r2.y, fabsf(y - p.middle[1]) - half(1u)) & reaches(r0.z, r1.z, r2.z, fabsf(z - p.middle[2]) - half(2u));
    const float side = Dot3(x, y, z, p.side[0], p.side[1], p.side[2]) - p.side[3];
    const bool both = reaches(Dot3(p.side[0], p.side[1], p.side[2], r0.x, r0.y, r0.z), Dot3(p.side[0], p.side[1], p.side[2], r1.x, r1.y, r1.z), Dot3(p.side[0], p.side[1], p.side[2], r2.x, r2.y, r2.z), fabsf(side) - BodyRoom);
    return (near & ((side < 0.0f) | both) ? 1u : 0u) | (near & ((side >= 0.0f) | both) ? p.half >> 28u & 2u : 0u);
}
}  // namespace nearlist
