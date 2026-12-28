// Architect C: lanes for the rival stage. The FV-form (exact) part is shared with the M3 stage in
// src/twin/world/tw_exact_lanes.h (tw::exact::lanes); this file adds C's noise-level narrow phase.
#ifndef CC_LANES_H
#define CC_LANES_H

#include "tw_exact_lanes.h"

#define CC_LI TW_EXL_INLINE

namespace tw::collide_c {
namespace lanes = tw::exact::lanes;
}

namespace tw::collide_c::noise {
using namespace tw::exact::lanes;

// ---- noise-level narrow phase (lead decision 2026-11-08: contacts within gate-1 floors, decisions
// equal to FV's except at near-ties) ---------------------------------------------------------

// (the overloads of 16 lanes below would hide them from one float)
using tw::exact::lanes::K;
using tw::exact::lanes::Select;
using tw::exact::lanes::Sqrt;

// lane-type helpers for UnitContact (scalar float/bool for the GPU engine, F4/B4 here; F16/B16 below on AVX-512)
TW_EXL_GENERIC float Zero(float) { return 0.0f; }
TW_EXL_GENERIC bool NoMask(bool) { return false; }
TW_EXL_GENERIC float Max(float a, float b) { return a > b ? a : b; }   // as _mm_max_ps
TW_EXL_GENERIC bool AndNot(bool a, bool b) { return a && !b; }
TW_EXL_GENERIC int Bits(bool m) { return m ? 1 : 0; }
#if TW_EXL_SSE
CC_LI F4 Zero(F4) { return F4{_mm_setzero_ps()}; }
CC_LI B4 NoMask(B4) { return B4{_mm_setzero_ps()}; }
CC_LI F4 Max(F4 a, F4 b) { return F4{_mm_max_ps(a.v, b.v)}; }   // a > b ? a : b
#endif

#if defined(__AVX512F__) && TW_EXL_SSE
// ---- 16 AVX-512 lanes ------------------------------------------------------------------
struct F16 { __m512 v; };
struct B16 { __mmask16 m; };
CC_LI F16 operator+(F16 a, F16 b) { return {_mm512_add_ps(a.v, b.v)}; }
CC_LI F16 operator-(F16 a, F16 b) { return {_mm512_sub_ps(a.v, b.v)}; }
CC_LI F16 operator*(F16 a, F16 b) { return {_mm512_mul_ps(a.v, b.v)}; }
CC_LI F16 operator/(F16 a, F16 b) { return {_mm512_div_ps(a.v, b.v)}; }
CC_LI F16 operator-(F16 a) { return {_mm512_castsi512_ps(_mm512_xor_si512(_mm512_castps_si512(a.v), _mm512_set1_epi32(static_cast<int>(0x80000000u))))}; }
CC_LI F16 Sqrt(F16 a) { return {_mm512_sqrt_ps(a.v)}; }
CC_LI F16 K(float s, F16) { return {_mm512_set1_ps(s)}; }
CC_LI F16 Zero(F16) { return {_mm512_setzero_ps()}; }
CC_LI F16 Max(F16 a, F16 b) { return {_mm512_max_ps(a.v, b.v)}; }
CC_LI B16 operator<(F16 a, F16 b) { return {_mm512_cmp_ps_mask(a.v, b.v, _CMP_LT_OQ)}; }
CC_LI B16 operator>(F16 a, F16 b) { return {_mm512_cmp_ps_mask(a.v, b.v, _CMP_GT_OQ)}; }
CC_LI B16 operator<=(F16 a, F16 b) { return {_mm512_cmp_ps_mask(a.v, b.v, _CMP_LE_OQ)}; }
CC_LI B16 operator&(B16 a, B16 b) { return {static_cast<__mmask16>(a.m & b.m)}; }
CC_LI B16 operator|(B16 a, B16 b) { return {static_cast<__mmask16>(a.m | b.m)}; }
CC_LI B16 AndNot(B16 a, B16 b) { return {static_cast<__mmask16>(a.m & ~b.m)}; }
CC_LI B16 NoMask(B16) { return {0}; }
CC_LI F16 Select(B16 m, F16 a, F16 b) { return {_mm512_mask_blend_ps(m.m, b.v, a.v)}; }   // m ? a : b
CC_LI int Bits(B16 m) { return m.m; }
// 16 rows of 16 floats -> 16 columns (r[i] lane l = row l's float i)
CC_LI void Transpose16(__m512 r[16]) {
    __m512 t[16];
#pragma GCC unroll 16
    for (int i = 0; i < 16; i += 2) {
        t[i] = _mm512_unpacklo_ps(r[i], r[i + 1]);
        t[i + 1] = _mm512_unpackhi_ps(r[i], r[i + 1]);
    }
#pragma GCC unroll 16
    for (int i = 0; i < 16; i += 4) {
        r[i] = _mm512_shuffle_ps(t[i], t[i + 2], _MM_SHUFFLE(1, 0, 1, 0));
        r[i + 1] = _mm512_shuffle_ps(t[i], t[i + 2], _MM_SHUFFLE(3, 2, 3, 2));
        r[i + 2] = _mm512_shuffle_ps(t[i + 1], t[i + 3], _MM_SHUFFLE(1, 0, 1, 0));
        r[i + 3] = _mm512_shuffle_ps(t[i + 1], t[i + 3], _MM_SHUFFLE(3, 2, 3, 2));
    }
#pragma GCC unroll 16
    for (int k = 0; k < 4; ++k) {
        const __m512 a = r[k], b = r[4 + k], c = r[8 + k], d = r[12 + k];
        const __m512 ab0 = _mm512_shuffle_f32x4(a, b, _MM_SHUFFLE(2, 0, 2, 0));
        const __m512 ab1 = _mm512_shuffle_f32x4(a, b, _MM_SHUFFLE(3, 1, 3, 1));
        const __m512 cd0 = _mm512_shuffle_f32x4(c, d, _MM_SHUFFLE(2, 0, 2, 0));
        const __m512 cd1 = _mm512_shuffle_f32x4(c, d, _MM_SHUFFLE(3, 1, 3, 1));
        t[k] = _mm512_shuffle_f32x4(ab0, cd0, _MM_SHUFFLE(2, 0, 2, 0));
        t[4 + k] = _mm512_shuffle_f32x4(ab1, cd1, _MM_SHUFFLE(2, 0, 2, 0));
        t[8 + k] = _mm512_shuffle_f32x4(ab0, cd0, _MM_SHUFFLE(3, 1, 3, 1));
        t[12 + k] = _mm512_shuffle_f32x4(ab1, cd1, _MM_SHUFFLE(3, 1, 3, 1));
    }
#pragma GCC unroll 16
    for (int i = 0; i < 16; ++i) r[i] = t[i];
}
#endif

template <class B, class F>
TW_EXL_GENERIC V3<F> Select3(const B &m, const V3<F> &a, const V3<F> &b) { return {Select(m, a.x, b.x), Select(m, a.y, b.y), Select(m, a.z, b.z)}; }   // m ? a : b
template <class F>
TW_EXL_GENERIC F Component(const V3<F> &v, int a) { return a == 0 ? v.x : a == 1 ? v.y : v.z; }

// exact::MakeFrameFv's meshToUnit alone (FV's operations; the maps back to world are not needed).
// invRadii = 1 / radii (the caller's, the same IEEE quotients).
// kSpheres: FV tests a sphere (*radius > 0; its radius in metres) in the mesh's own coordinates. Its meshToUnit then changes
// nothing, and backOut is the sphere's place in the mesh (SphereTriangleOf).
template <bool kSpheres = false, class F>
TW_EXL_GENERIC I3<F> MakeMeshToUnitInv(const I3<F> &ell, const V3<F> &invRadii, const I3<F> &mesh, I3<F> *backOut = nullptr, const F *radius = nullptr) {
    const I3<F> ellipsoidToMesh = MultInverse(ell, mesh);
    I3<F> m2u = Inverse(ellipsoidToMesh);
    // for WorldPayload: the inverse of the rounded meshToEllipsoid
    if (backOut) *backOut = Inverse(m2u);
    ScaleRows(m2u, invRadii);
    if constexpr (kSpheres) {
        const F zero = Zero(F{}), one = K(1.0f, zero);
        const auto round = zero < *radius;
        const I3<F> same = Diagonal(V3<F>{one, one, one});
        for (int a = 0; a < 3; ++a) m2u.r.c[a] = Select3(round, same.r.c[a], m2u.r.c[a]);
        m2u.t = Select3(round, same.t, m2u.t);
        if (backOut) backOut->t = Select3(round, ellipsoidToMesh.t, backOut->t);
    }
    return m2u;
}
template <bool kSpheres = false, class F>
TW_EXL_GENERIC I3<F> MakeMeshToUnit(const I3<F> &ell, const V3<F> &rad, const I3<F> &mesh, I3<F> *backOut = nullptr, const F *radius = nullptr) {
    const F one = K(1.0f, rad.x);
    return MakeMeshToUnitInv<kSpheres>(ell, V3<F>{one / rad.x, one / rad.y, one / rad.z}, mesh, backOut, radius);
}

// FV's SSphereMeshCollide::CollideTriangle on unit-space vertices, operation for operation
// (tw_exact_fast.h FvCollide / FvTriangle, lanes as masks): degenerate skip, plane reach
// 0 <= pd <= 1, the first violated edge in stored order (reject beyond reach; else a feature at the
// start vertex, the edge point or the end vertex, with FV's distance tests and its endpoint-B form:
// normal from sqrt(distance)), else the FACE. On FV's unit-space vertices the decisions and the
// unit-space payload are FV's bits. Masks: face, feat (a contact each); outputs P, N, Sep, K = n in
// unit space.
// kSpheres: some shapes are FV's spheres. FV tests those in the mesh's metres and axes, with the triangle's stored normal,
// about the sphere's centre: the same operations with that centre and radius in place of 0 and 1 (vu: the mesh's corners,
// MakeMeshToUnitInv). Two triangles that share an edge so give contacts whose last digits, and with them their order in
// the response, are FV's. The metres also show at the end vertex: the endpoint-B form compares a distance with a squared
// radius and takes its root. N is not a unit vector there, and FV leaves a sphere's like that (WorldPayload). A sphere of
// more than a metre so takes corners beyond its surface, of the triangles that FV asks it about: those whose box in the
// mesh's axes meets the sphere's (the cube around it in its own axes, taken into the mesh's).
template <class F>
struct SphereTriangle {
    F radius;            // in metres; 0: the shape is an ellipsoid, and the rest is not read
    I3<F> toMesh;        // the sphere's place in the mesh
    V3<F> normal;        // the triangle's stored normal
};
template <class F>
TW_EXL_GENERIC SphereTriangle<F> SphereTriangleOf(const I3<F> &back, const F &radius, const V3<F> &stored) {
    return {radius, back, stored};
}
// Whether the box of a triangle (its corners in the mesh) misses that of a sphere, along the mesh's axes. turn: the sphere's axes there.
template <class F>
TW_EXL_GENERIC auto BoxMissesSphere(const V3<F> v[3], const V3<F> &centre, const F &radius, const M3<F> &turn) {
    const F zero = Zero(F{});
    const V3<F> at[3] = {Sub(v[0], centre), Sub(v[1], centre), Sub(v[2], centre)};
    auto apart = zero < zero;
    for (int a = 0; a < 3; ++a) {
        const V3<F> own = Row(turn, a), p = {Component(at[0], a), Component(at[1], a), Component(at[2], a)};
        const F half = radius * (Max(own.x, zero - own.x) + Max(own.y, zero - own.y) + Max(own.z, zero - own.z));
        const auto above = (half < p.x) & (half < p.y) & (half < p.z);
        const auto below = (half < zero - p.x) & (half < zero - p.y) & (half < zero - p.z);
        apart = apart | above | below;
    }
    return apart;
}
template <class F, class B, bool kSpheres = false>
TW_EXL_GENERIC void UnitContact(const V3<F> vu[3], float kDirEpsSq, float kCollisionDistance, B *face, B *feat, V3<F> *P, V3<F> *N, V3<F> *Sep, V3<F> *Kn,
                                const SphereTriangle<F> *sphere = nullptr) {
    const F zero = Zero(F{}), one = K(1.0f, zero), eps = K(kDirEpsSq, zero), cdist = K(kCollisionDistance, zero);
    const B none = NoMask(B{});
    F lenSq;
    const V3<F> nr = UnitNormal(vu, &lenSq);
    B und = eps < lenSq;
    const F invLen = one / Sqrt(lenSq);
    V3<F> centre = {zero, zero, zero};
    F reach = one, reachSq = one;
    V3<F> n = {nr.x * invLen, nr.y * invLen, invLen * nr.z};
    if constexpr (kSpheres) {
        const B round = zero < sphere->radius;
        n = Select3(round, sphere->normal, n);
        und = und | round;
        centre = Select3(round, sphere->toMesh.t, centre);
        reach = Select(round, sphere->radius, one);
        reachSq = reach * reach;
    }
    const F pd = Dot(Sub(centre, vu[0]), n);
    und = AndNot(AndNot(und, reach < pd), pd < zero);
    const F edgeReach = Sqrt(Max(reachSq - pd * pd, zero));
    const V3<F> proj = Add(centre, Scale(n, -pd));
    B fe = none, cont = none, endB = none;
    V3<F> fpt = {zero, zero, zero};
    F minD = zero;
    for (int e = 0; e < 3; ++e) {
        const V3<F> &start = vu[e];
        const V3<F> &end = vu[e == 2 ? 0 : e + 1];
        const V3<F> E = Sub(end, start);
        const F el2 = Dot(E, E);
        const F s = one / Sqrt(el2);
        const B big = eps < el2;
        const V3<F> dir = {Select(big, E.x * s, E.x), Select(big, E.y * s, E.y), Select(big, E.z * s, E.z)};
        const V3<F> enrm = Cross(dir, n);
        const V3<F> rel = Sub(proj, start);
        const F ed = Dot(rel, enrm);
        und = AndNot(und, edgeReach < ed);   // beyond reach: no contact
        const B viol = und & (zero < ed);
        if (Bits(viol)) {
            const F fs = Dot(rel, dir);
            const F fend = Dot(Sub(proj, end), dir);
            const B cA = viol & (fs < zero);
            const B cB = AndNot(AndNot(viol, cA), zero < fend);
            const B cC = AndNot(AndNot(viol, cA), cB);
            const V3<F> pB = Sub(proj, Scale(enrm, ed));
            fpt = {Select(cA, start.x, Select(cB, pB.x, Select(cC, end.x, fpt.x))), Select(cA, start.y, Select(cB, pB.y, Select(cC, end.y, fpt.y))),
                   Select(cA, start.z, Select(cB, pB.z, Select(cC, end.z, fpt.z)))};
            minD = Select(cB, cdist, Select(viol, eps, minD));
            cont = cont | cA;
            endB = endB | cC;
            fe = fe | viol;
            und = AndNot(und, viol);
        }
    }
    *face = und & (zero < pd);
    // features: FV's EmitFeature (squared distance tests) or EmitEndpointB (distance tests, sqrt(d))
    const V3<F> toC = Sub(centre, fpt);
    const F dSq = Dot(toC, toC);
    const F d = Sqrt(dSq);
    const B okF = AndNot(AndNot(AndNot(fe, endB), cont & (reachSq < dSq)), AndNot(fe, minD < dSq));
    B okB = AndNot(AndNot(endB, reachSq < d), AndNot(endB, minD < d));
    if constexpr (kSpheres) {
        const B beyond = okB & (reach < d);
        if (Bits(beyond)) okB = AndNot(okB, beyond & BoxMissesSphere(vu, centre, reach, sphere->toMesh.r));
    }
    *feat = okF | okB;
    const F dd = Select(endB, Sqrt(d), d);
    const F inv = one / dd;
    const V3<F> normal = Scale(toC, inv);
    const V3<F> pen = Scale(toC, (dd - reach) * inv);
    const F along = Dot(pen, n);
    const B f = *face;
    *P = {Select(f, proj.x, fpt.x), Select(f, proj.y, fpt.y), Select(f, proj.z, fpt.z)};
    *N = {Select(f, n.x, normal.x), Select(f, n.y, normal.y), Select(f, n.z, normal.z)};
    const F sepS = Select(f, pd - reach, along);
    *Sep = Scale(n, sepS);
    *Kn = n;
}

// The unit-space contact back to world through FV's maps, FV's bits: c2w = D(rad) back mesh, n2w = D(1 / rad) back mesh
// (exact::MakeFrameFv; back = the inverse of the rounded meshToEllipsoid), P = c2w P, Sep = c2w.r Sep, N = normalize(n2w.r N).
// Left out: the diagonal factors' zero terms (they add +-0) and n2w's translation (FV does not use it).
// kSpheres: a sphere's contact (*radius > 0) is in the mesh's coordinates (UnitContact), and FV only takes it to the world.
template <class F, class B, bool kSpheres = false>
TW_EXL_GENERIC void WorldPayloadWith(const M3<F> &c2w, const M3<F> &n2w, const I3<F> &mesh, const V3<F> &backT, const V3<F> &P, const V3<F> &N, const V3<F> &Sep,
                                     float kDirEpsSq, V3<F> *Pw, V3<F> *Nw, V3<F> *Sw, const F *radius = nullptr) {
    if constexpr (kSpheres) {
        const F zero = Zero(F{});
        const B round = zero < *radius;
        M3<F> places, normals;
        for (int a = 0; a < 3; ++a) {
            places.c[a] = Select3(round, mesh.r.c[a], c2w.c[a]);
            normals.c[a] = Select3(round, mesh.r.c[a], n2w.c[a]);
        }
        *Pw = Add(TDir(places, P), Select3(round, mesh.t, TPoint(mesh, backT)));
        const V3<F> normal = TDir(normals, N);
        *Nw = Select3(round, normal, NormalizeSel<F, B>(normal, kDirEpsSq));
        *Sw = TDir(places, Sep);
    } else {
        *Pw = Add(TDir(c2w, P), TPoint(mesh, backT));
        *Nw = NormalizeSel<F, B>(TDir(n2w, N), kDirEpsSq);
        *Sw = TDir(c2w, Sep);
    }
}
template <class F, class B, bool kSpheres = false>
TW_EXL_GENERIC void WorldPayload(const I3<F> &mesh, const I3<F> &back, const V3<F> &r, const V3<F> &ir, const V3<F> &P, const V3<F> &N, const V3<F> &Sep,
                                 float kDirEpsSq, V3<F> *Pw, V3<F> *Nw, V3<F> *Sw, const F *radius = nullptr) {
    const M3<F> c2w = {{TDir(mesh.r, Scale(back.r.c[0], r.x)), TDir(mesh.r, Scale(back.r.c[1], r.y)), TDir(mesh.r, Scale(back.r.c[2], r.z))}};
    const M3<F> n2w = {{TDir(mesh.r, Scale(back.r.c[0], ir.x)), TDir(mesh.r, Scale(back.r.c[1], ir.y)), TDir(mesh.r, Scale(back.r.c[2], ir.z))}};
    WorldPayloadWith<F, B, kSpheres>(c2w, n2w, mesh, back.t, P, N, Sep, kDirEpsSq, Pw, Nw, Sw, radius);
}


#if TW_EXL_SSE
CC_LI void UnitContact4(const V3<F4> vu[3], float kDirEpsSq, float kCollisionDistance, B4 *face, B4 *feat, V3<F4> *P, V3<F4> *N, V3<F4> *Sep,
                        V3<F4> *Kn) {
    UnitContact<F4, B4>(vu, kDirEpsSq, kCollisionDistance, face, feat, P, N, Sep, Kn);
}
#endif

}  // namespace tw::collide_c::noise

#endif
