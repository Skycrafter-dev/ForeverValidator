// Twin GPU engine: C's collision from a list of the triangles around the car that a lane keeps for many substeps
// (as the CPU's candidate memo, cc_memo.cpp, and the exact engine's near list do), in place of a walk of the tree at every
// one. The contacts are the same bits as DetectT's (tw_gpu_collide.cuh):
//
//   Reach      the box around the car (the car's own box, turned: a few products, no root), holding all its shapes' boxes
//   Collect    when Reach leaves the kept box: the ranks whose triangle can touch a car anywhere inside a larger box (Reach
//              grown by a margin and by some ticks of travel), in rank order. The lanes of a warp collect together.
//   then per call, with no pointer chase and no sort:
//   A          the kept ranks whose box meets Reach and whose plane passes through it, four at a time
//   B          these against the eight shapes' boxes, planes and edges: per shape a mask of the ranks to try
//   C          the tries, shape by shape and rank by rank, in one loop: a lane goes on to its next shape without waiting for
//              the others to end theirs. The merge as DetectT's.
//
// Why the same bits. A shape's contacts come only from triangles that the narrow phase accepts; A, B and Collect drop a (shape,
// rank) pair only if DetectT drops it too or UnitContact finds no contact for it:
//   - the triangle's exact box does not meet a box holding the shape's box (phase 2's own test, on a larger box);
//   - the whole box is in front of the triangle's plane, or behind it, or beyond one of its edge planes by more than
//     UnionFront's, BoxPlaneMask's and EdgeOut's margins (their comments; the ellipsoid, its centre with it, lies in the box).
// What passes goes through the narrow phase in the same order (shape, then rank), and the merge sees the same contacts.
// A list too long for the room (kKeptRanks ranks), or more than kKeptTries of its ranks near at once: false, and DetectAt does it.
#ifndef TW_GPU_NEAR_CUH
#define TW_GPU_NEAR_CUH

#include "tw_gpu_collide.cuh"

// 0: every call walks the tree. Off: on an RTX 5060 the list halved the speed (wide-speed x0.52, long-finish x0.52, short-speed
// x0.60, clips x0.68 of the walk); not measured on another card.
#ifndef TW_GPU_NEAR_KEPT
#define TW_GPU_NEAR_KEPT 0
#endif
// Collect's box: the margin on every side, and the seconds of travel ahead
#ifndef TW_GPU_NEAR_MARGIN
#define TW_GPU_NEAR_MARGIN 0.35f
#endif
#ifndef TW_GPU_NEAR_LEAD
#define TW_GPU_NEAR_LEAD 0.08f
#endif
#ifndef TW_NEAR_COUNT
#define TW_NEAR_COUNT(what, by) ((void)0)   // (the processor's test counts)
#endif

namespace tw::gpu::dev {

constexpr int kKeptRanks = 256;      // ranks kept (a multiple of 4)
constexpr int kKeptWide = 48;   // ... in a box of the full margin
constexpr int kKeptTries = 64;      // ranks that shapes may touch at once (bits of a mask)
constexpr int kKeptLeaves = 160;

// A lane's list. Valid for a car inside `box` in the world of `nodes`; nothing else of the lane's matters (another job, a respawn).
struct NearKept {
    const NodeQ *nodes = nullptr;   // null: no list
    Box box;
    std::int32_t n;                 // kKeptRanks + 1: too many
    alignas(16) std::uint32_t rank[kKeptRanks];
};

__device__ __forceinline__ bool Inside(const Box &a, const Box &b) {
    return (b.lo[0] <= a.lo[0]) & (b.lo[1] <= a.lo[1]) & (b.lo[2] <= a.lo[2]) & (a.hi[0] <= b.hi[0]) & (a.hi[1] <= b.hi[1]) & (a.hi[2] <= b.hi[2]);
}

// The box around the car: CarShapesG::reach* (the shapes' extents in the car's axes, the wheels' without their absorption),
// turned. Holds every ShapeBox: a shape's half extent along a world axis is |sum_b R_ab v_b| <= sum_b |R_ab| h_b (BoxPlaneMask),
// and reach has 2 cm on top, for eps and the rounding.
struct CarBox {   // the car's own box: its middle in the world, its half extents along the car's axes; and the world's box around it
    V3 mid;
    float half[3];
    Box box;
};
__device__ __forceinline__ CarBox Reach(const CarShapesG &car, const float pos[3], const model::M3 &R, const float absorb[4]) {
    const float most = fmaxf(fmaxf(absorb[0], absorb[1]), fmaxf(absorb[2], absorb[3]));
    const float least = fminf(fminf(absorb[0], absorb[1]), fminf(absorb[2], absorb[3]));
    const float lo[3] = {car.reachLo[0], fminf(car.reachLo[1], car.wheelLo - most), car.reachLo[2]};
    const float hi[3] = {car.reachHi[0], fmaxf(car.reachHi[1], car.wheelHi - least), car.reachHi[2]};
    CarBox o;
    float c[3];
    float *h = o.half;
    for (int a = 0; a < 3; ++a) {
        c[a] = (lo[a] + hi[a]) * 0.5f;
        h[a] = (hi[a] - lo[a]) * 0.5f;
    }
    const float m[3][3] = {{R.c0.x, R.c1.x, R.c2.x}, {R.c0.y, R.c1.y, R.c2.y}, {R.c0.z, R.c1.z, R.c2.z}};
    Box &b = o.box;
    float at[3];
    for (int a = 0; a < 3; ++a) {
        const float mid = at[a] = __fmaf_rn(m[a][2], c[2], __fmaf_rn(m[a][1], c[1], __fmaf_rn(m[a][0], c[0], pos[a])));
        const float half = __fmaf_rn(1e-5f, fabsf(pos[a]), __fmaf_rn(fabsf(m[a][2]), h[2], __fmaf_rn(fabsf(m[a][1]), h[1], fabsf(m[a][0]) * h[0])));
        b.lo[a] = mid - half;
        b.hi[a] = mid + half;
    }
    o.mid = V3{at[0], at[1], at[2]};
    return o;
}

// BoxPlaneMask's margin without |w| for every centre in the box
__device__ __forceinline__ float PlaneBase(const Box &u) {
    return 0.02f + 2e-5f * ((fmaxf(fabsf(u.lo[0]), fabsf(u.hi[0])) + fmaxf(fabsf(u.lo[1]), fabsf(u.hi[1]))) + fmaxf(fabsf(u.lo[2]), fabsf(u.hi[2])));
}
// The triangle's plane passes through the box, but for the margin: else the box is in front of it (UnionFront) or behind it (then
// every shape's centre is, and BoxPlaneMask drops each). (bs: lo + hi, bd: hi - lo). A degenerate plane, a NaN: true.
__device__ __forceinline__ bool PlaneCrosses(const float4 &pl, const V3 &bs, const V3 &bd, float mBase) {
    const float M = mBase + 2e-5f * fabsf(pl.w);
    const float sum = __fmaf_rn(pl.z, bs.z, __fmaf_rn(pl.y, bs.y, pl.x * bs.x));
    const float sup = __fmaf_rn(fabsf(pl.z), bd.z, __fmaf_rn(fabsf(pl.y), bd.y, fabsf(pl.x) * bd.x));
    return !(sum - sup > (pl.w + M) * 2.0f) & !(sum + sup < (pl.w - M) * 2.0f);
}
__device__ __forceinline__ bool Meets(const float4 &lo, const float4 &hi, const Box &q) {
    return (lo.x <= q.hi[0]) & (q.lo[0] <= hi.x) & (lo.y <= q.hi[1]) & (q.lo[1] <= hi.y) & (lo.z <= q.hi[2]) & (q.lo[2] <= hi.z);
}
// The triangle's box meets the car's own box along the car's axes, and its plane passes through it (PlaneCrosses, with the car's
// box in place of the world's around it). Each shape's box is the world's around an ellipsoid that lies in the car's box, 2 cm
// inside, so a triangle whose box is beyond the car's box touches no ellipsoid.
__device__ __forceinline__ bool MeetsCar(const float4 &lo, const float4 &hi, const float4 &pl, const CarBox &o, const L::M3<float> &R, float mBase) {
    const V3 c{(lo.x + hi.x) * 0.5f - o.mid.x, (lo.y + hi.y) * 0.5f - o.mid.y, (lo.z + hi.z) * 0.5f - o.mid.z};
    const V3 e{(hi.x - lo.x) * 0.5f, (hi.y - lo.y) * 0.5f, (hi.z - lo.z) * 0.5f};
    bool out = false;
    float sup = 0.0f;
    for (int a = 0; a < 3; ++a) {
        const V3 &r = R.c[a];
        const float d = __fmaf_rn(r.z, c.z, __fmaf_rn(r.y, c.y, r.x * c.x));
        const float s = __fmaf_rn(fabsf(r.z), e.z, __fmaf_rn(fabsf(r.y), e.y, fabsf(r.x) * e.x));
        out |= fabsf(d) - s > o.half[a] + mBase;
        sup = __fmaf_rn(fabsf(__fmaf_rn(r.z, pl.z, __fmaf_rn(r.y, pl.y, r.x * pl.x))), o.half[a], sup);
    }
    const float d = __fmaf_rn(pl.z, o.mid.z, __fmaf_rn(pl.y, o.mid.y, pl.x * o.mid.x)) - pl.w;
    out |= fabsf(d) - sup > mBase + 2e-5f * fabsf(pl.w);
    return !out;
}
struct EdgesOf {
    float off[3], m[3][3];
};
__device__ __forceinline__ EdgesOf Edges(const uint4 &a, const uint4 &b) {   // RankE
    return EdgesOf{{__uint_as_float(a.x), __uint_as_float(a.y), __uint_as_float(a.z)},
                   {{Lo16(a.w), Hi16(a.w), Lo16(b.x)}, {Hi16(b.x), Lo16(b.y), Hi16(b.y)}, {Lo16(b.z), Hi16(b.z), Lo16(b.w)}}};
}
// The whole box beyond one of the triangle's edge planes (EdgeOut on a box: its nearest corner instead of centre and radius).
__device__ __forceinline__ bool BoxBeyondEdge(const EdgesOf &e, const V3 &bs, const V3 &bd, float mBase) {
    constexpr float k = 0x1p-16f;   // m = q 2^-15, and bs, bd are twice the middle and the half extents
    bool out = false;
    for (int i = 0; i < 3; ++i) {
        const float mid = __fmaf_rn(e.m[i][2], bs.z * k, __fmaf_rn(e.m[i][1], bs.y * k, e.m[i][0] * (bs.x * k)));
        const float sup = __fmaf_rn(fabsf(e.m[i][2]), bd.z * k, __fmaf_rn(fabsf(e.m[i][1]), bd.y * k, fabsf(e.m[i][0]) * (bd.x * k)));
        out |= (mid - sup) - e.off[i] > __fmaf_rn(2e-5f, fabsf(e.off[i]), mBase);
    }
    return out;
}
// EdgeOut for the eight shapes (bit k: shape k is beyond an edge plane), the shape's centre as the middle of its box and its
// extent along the edge's normal m as BoxPlaneMask bounds it (sum_a |m.R_a| hc_a, 1.001 x the ellipsoid's at least) in place of its
// largest radius: the ellipsoid lies in m.x <= m.c + extent, the triangle's points all have m.x <= off. The margin is twice EdgeOut's.
__device__ __forceinline__ unsigned EdgeOutMask8(const EdgesOf &e, const Box box[8], const I3 &carIso, const CarShapesG &car, float mBase) {
    constexpr float k16 = 0x1p-16f;
    float lim[3], m[3][3], ext[3][3];
    for (int i = 0; i < 3; ++i) {
        lim[i] = e.off[i] + __fmaf_rn(2e-5f, fabsf(e.off[i]), mBase);
        for (int a = 0; a < 3; ++a) m[i][a] = e.m[i][a] * k16;   // for lo + hi, and hc (2.002 x the half extent)
        for (int a = 0; a < 3; ++a) ext[i][a] = fabsf(__fmaf_rn(carIso.r.c[a].z, m[i][2], __fmaf_rn(carIso.r.c[a].y, m[i][1], carIso.r.c[a].x * m[i][0])));
    }
    unsigned out = 0u;
    for (int k = 0; k < 8; ++k) {
        const float x = box[k].lo[0] + box[k].hi[0], y = box[k].lo[1] + box[k].hi[1], z = box[k].lo[2] + box[k].hi[2];
        bool o = false;
        for (int i = 0; i < 3; ++i) {
            const float reach = __fmaf_rn(ext[i][2], car.hc[k][2], __fmaf_rn(ext[i][1], car.hc[k][1], ext[i][0] * car.hc[k][0]));
            o |= __fmaf_rn(m[i][2], z, __fmaf_rn(m[i][1], y, m[i][0] * x)) - lim[i] > reach;
        }
        out |= static_cast<unsigned>(o) << k;
    }
    return out;
}

// An instance's iso in three loads issued together.
__device__ __forceinline__ I3 IsoAt(const DevWorld &w, std::uint32_t inst) {
    const float4 *p = reinterpret_cast<const float4 *>(w.iso + 12u * inst);
    const float4 a = __ldg(p), b = __ldg(p + 1), c = __ldg(p + 2);
    return I3{L::M3<float>{{V3{a.x, a.y, a.z}, V3{a.w, b.x, b.y}, V3{b.z, b.w, c.x}}}, V3{c.y, c.z, c.w}};
}

__device__ __forceinline__ OutRecG OutRecAt(const DevWorld &w, std::uint32_t tri) {   // in two loads
    const uint4 a = __ldg(reinterpret_cast<const uint4 *>(w.outRec + tri));
    const unsigned b = __ldg(reinterpret_cast<const unsigned *>(w.outRec + tri) + 4);
    return OutRecG{{__uint_as_float(a.x), __uint_as_float(a.y), __uint_as_float(a.z)}, a.w, static_cast<std::uint8_t>(b & 255u),
                   static_cast<std::uint8_t>(b >> 8 & 255u), {0u, 0u}};
}

// The ranks that can touch a car inside k.box, into k (n = kKeptRanks + 1: they do not fit).
__device__ __forceinline__ void CollectBox(const DevWorld &w, NearKept &k, int room) {
    const Box g = k.box;
    uint2 rec[kKeptLeaves];   // a leaf's first rank and hits, sorted by first rank
    std::uint32_t stack[kStack];
    int sp = 0, nl = 0;
    std::uint32_t node = w.root;
    k.n = kKeptRanks + 1;
    for (;;) {
        std::uint32_t first;
        bool leaf;
        TW_NEAR_COUNT(0, 1);
        unsigned mk = QuantMask(w.qnodes[node], g, &first, &leaf);
        if (!leaf) {
            if (mk != 0u) {
                node = first + static_cast<std::uint32_t>(__ffs(mk) - 1);
                for (mk &= mk - 1u; mk != 0u; mk &= mk - 1u) stack[sp++] = first + static_cast<std::uint32_t>(__ffs(mk) - 1);
                continue;
            }
        } else if (mk != 0u) {
            if (nl == kKeptLeaves) return;
            int i = nl++;
            for (; i > 0 && rec[i - 1].x > first; --i) rec[i] = rec[i - 1];
            rec[i] = make_uint2(first, mk);
        }
        if (sp == 0) break;
        node = stack[--sp];
    }
    const V3 bs{g.lo[0] + g.hi[0], g.lo[1] + g.hi[1], g.lo[2] + g.hi[2]}, bd{g.hi[0] - g.lo[0], g.hi[1] - g.lo[1], g.hi[2] - g.lo[2]};
    const float mBase = PlaneBase(g);
    int n = 0;
    std::uint32_t first = 0u;
    unsigned mask = 0u;
    for (int i = 0;;) {
        if (mask == 0u) {
            if (i == nl) break;
            first = rec[i].x;
            mask = rec[i++].y;
        }
        const std::uint32_t r = first + static_cast<std::uint32_t>(__ffs(mask) - 1);
        mask &= mask - 1u;
        const float4 *bp = reinterpret_cast<const float4 *>(w.rankBox + r);
        const uint4 *ep = reinterpret_cast<const uint4 *>(w.rankE + r);
        const float4 lo = __ldg(bp), hi = __ldg(bp + 1), pl = __ldg(reinterpret_cast<const float4 *>(w.rankN + r));
        const uint4 ea = __ldg(ep), eb = __ldg(ep + 1);
        TW_NEAR_COUNT(1, 1);
        if (!(Meets(lo, hi, g) & PlaneCrosses(pl, bs, bd, mBase) & !BoxBeyondEdge(Edges(ea, eb), bs, bd, mBase))) continue;
        if (n == room) return;
        k.rank[n++] = r;
    }
    k.n = n;
}
// The list for a car at `u` moving with `vel`; where there is too much around it, for a smaller box.
#if defined(__HIPCC__)
__device__ __noinline__ void Collect(const DevWorld &w, const Box &u, const float vel[3], NearKept &k) {
#else
__device__ __forceinline__ void Collect(const DevWorld &w, const Box &u, const float vel[3], NearKept &k) {
#endif
    k.nodes = w.qnodes;
    float grow = 1.0f;
#pragma unroll 1
    for (int go = 0; go < 2; ++go) {
        for (int a = 0; a < 3; ++a) {
            const float ahead = vel[a] * (TW_GPU_NEAR_LEAD * grow), m = TW_GPU_NEAR_MARGIN * grow;
            k.box.lo[a] = u.lo[a] - m + fminf(ahead, 0.0f);
            k.box.hi[a] = u.hi[a] + m + fmaxf(ahead, 0.0f);
        }
        TW_NEAR_COUNT(2, 1);
        CollectBox(w, k, go == 0 ? kKeptWide : kKeptRanks);
        if (k.n <= kKeptRanks) return;
        grow = 0.25f;
    }
}

// False: not done, DetectAt has to (then `out` is not written).
__device__ __forceinline__ bool DetectNear(const DevWorld &w, const CarShapesG &car, const float pos[3], const model::M3 &R, const float absorb[4],
                                           const float vel[3], NearKept &kept, GpuContacts &out) {
    const CarBox own = Reach(car, pos, R, absorb);
    const Box &u = own.box;
    {
        const unsigned am = __activemask();
        const bool need = !(kept.nodes == w.qnodes && Inside(u, kept.box));
        if (__builtin_expect(__any_sync(am, need), 0)) {
            // a warp-mate collects: this lane too when it would soon
            Box soon;
            for (int a = 0; a < 3; ++a) {
                const float ahead = vel[a] * (TW_GPU_NEAR_LEAD * 0.4f);
                soon.lo[a] = u.lo[a] + fminf(ahead, 0.0f);
                soon.hi[a] = u.hi[a] + fmaxf(ahead, 0.0f);
            }
            if (need || !Inside(soon, kept.box)) Collect(w, u, vel, kept);
        }
    }
    const int nk = kept.n;
    TW_NEAR_COUNT(7, nk > kKeptRanks);
    if (nk > kKeptRanks) return false;
    out.n = 0;
    out.overflow = false;
    out.rawLost = 0u;
    if (nk == 0) return true;

    // A and B: the kept ranks near the car now (a mask of a window of 32, four looked at together), then these against the shapes
    const I3 carIso{L::M3<float>{{V3{R.c0.x, R.c0.y, R.c0.z}, V3{R.c1.x, R.c1.y, R.c1.z}, V3{R.c2.x, R.c2.y, R.c2.z}}}, V3{pos[0], pos[1], pos[2]}};
    std::uint32_t cand[kKeptTries];
    int nc = 0;
    alignas(16) unsigned long long tries[8];   // per shape the candidates to try
    unsigned shapes = 0u;
    {
        const float mBase = PlaneBase(u);
        Box box[8];
        bool boxes = false;
        unsigned long long mine[8] = {};
#pragma unroll 1
        for (int base = 0; base < nk; base += 32) {
            unsigned close = 0u;
            const int end = nk - base < 32 ? nk - base : 32;
#pragma unroll 1
            for (int i = 0; i < end; i += 4) {
                const uint4 q = *reinterpret_cast<const uint4 *>(&kept.rank[base + i]);
                const std::uint32_t r[4] = {q.x, i + 1 < end ? q.y : q.x, i + 2 < end ? q.z : q.x, i + 3 < end ? q.w : q.x};   // past the end: the first again
                float4 lo[4], hi[4], pl[4];
                for (int t = 0; t < 4; ++t) {
                    const float4 *bp = reinterpret_cast<const float4 *>(w.rankBox + r[t]);
                    lo[t] = __ldg(bp);
                    hi[t] = __ldg(bp + 1);
                    pl[t] = __ldg(reinterpret_cast<const float4 *>(w.rankN + r[t]));
                }
                for (int t = 0; t < 4; ++t) close |= static_cast<unsigned>(Meets(lo[t], hi[t], u) & MeetsCar(lo[t], hi[t], pl[t], own, carIso.r, mBase)) << (i + t);
                TW_NEAR_COUNT(3, 4);
            }
            if (end < 32) close &= (1u << end) - 1u;
            if (close == 0u) continue;
            if (!boxes) {
                boxes = true;
                bool ok = true;
                for (int k = 0; k < 8; ++k) box[k] = ShapeBoxT<true>(car, k, ShapePose<Hang::None>(car, carIso, absorb, k), ok);
                if (!ok)
                    for (int k = 0; k < 8; ++k) box[k] = ShapeBoxT<false>(car, k, ShapePose<Hang::None>(car, carIso, absorb, k), ok);
            }
            TW_NEAR_COUNT(4, __popc(close));
#pragma unroll 1
            do {
                const std::uint32_t r = kept.rank[base + __ffs(close) - 1];
                close &= close - 1u;
                const float4 *bp = reinterpret_cast<const float4 *>(w.rankBox + r);
                const uint4 *ep = reinterpret_cast<const uint4 *>(w.rankE + r);
                const float4 lo = __ldg(bp), hi = __ldg(bp + 1), pl = __ldg(reinterpret_cast<const float4 *>(w.rankN + r));
                const uint4 ea = __ldg(ep), eb = __ldg(ep + 1);
                const unsigned sm = OverlapMask8(lo, hi, box) & BoxPlaneMask(pl, box, mBase, carIso, car) & ~EdgeOutMask8(Edges(ea, eb), box, carIso, car, mBase);
                if (sm == 0u) continue;
                TW_NEAR_COUNT(8, nc == kKeptTries);
                if (nc == kKeptTries) return false;
                shapes |= sm;
                for (int k = 0; k < 8; ++k) mine[k] |= static_cast<unsigned long long>(sm >> k & 1u) << nc;
                cand[nc++] = r;
            } while (close != 0u);
        }
        for (int k = 0; k < 8; ++k) tries[k] = mine[k];
    }
    if (shapes == 0u) return true;

    // C: the tries (ShapesOut's loop body, one loop over all shapes)
    constexpr int kMax = model::kRespMaxContacts;
    V3 primK[kKeptTries];
    int n = 0, n0 = 0, np = 0;
    int k = 0;
    I3 ell{};
    V3 irad{};
    UnitFrame f;
    f.inst = 0xFFFFFFFFu;
    unsigned long long cur = 0ull, again = 0ull;   // the shape's candidates left; its contacts that are not primary, to make again
    bool second = false;
    for (;;) {
        if (cur == 0ull) {
            if (!second & (again != 0ull)) {   // the shape's primaries are out: the others again, tested against them
                cur = again;
                second = true;
            } else {
                if (shapes == 0u) break;
                k = __ffs(shapes) - 1;
                shapes &= shapes - 1u;
                cur = tries[k];
                again = 0ull;
                second = false;
                n0 = n;
                np = 0;
                ell = ShapePose<Hang::None>(car, carIso, absorb, k);
                irad = V3{car.irad[k][0], car.irad[k][1], car.irad[k][2]};
                f.inst = 0xFFFFFFFFu;
            }
        }
        // The next try whose plane the shape touches: PlaneMayTouch, as the walk has it. Not only for speed: for a sliver whose
        // normal the narrow phase gets wrong it decides whether there is a contact.
        int at;
        const uint4 *rp;
        bool may;
#pragma unroll 1
        do {
            at = __ffsll(cur) - 1;
            cur &= cur - 1ull;
            rp = reinterpret_cast<const uint4 *>(w.rankN + cand[at]);
            TW_NEAR_COUNT(9, 1);
            may = second || PlaneMayTouch(__ldg(reinterpret_cast<const float4 *>(rp)), ell, car.rad[k]);
        } while (!may && cur != 0ull);
        if (!may) continue;
        const uint4 rb = __ldg(rp + 1), rc = __ldg(rp + 2), rd = __ldg(rp + 3);
        const std::uint32_t inst = rb.x, tri = rb.y;
        TW_NEAR_COUNT(5, 1);
        TW_NEAR_COUNT(6, inst != f.inst);
        if (inst != f.inst) {
            f.inst = inst;
            f.m2u = N::MakeMeshToUnitInv(ell, irad, IsoAt(w, inst), &f.back);
        }
        bool face, feat;
        V3 P, Nn, S, Kn;
        {
            const V3 vu[3] = {L::TPoint(f.m2u, V3{__uint_as_float(rb.z), __uint_as_float(rb.w), __uint_as_float(rc.x)}),
                              L::TPoint(f.m2u, V3{__uint_as_float(rc.y), __uint_as_float(rc.z), __uint_as_float(rc.w)}),
                              L::TPoint(f.m2u, V3{__uint_as_float(rd.x), __uint_as_float(rd.y), __uint_as_float(rd.z)})};
            UnitContactW<false>(vu, w.k.dirEpsSq, w.k.collisionDistance, &face, &feat, &P, &Nn, &S, &Kn);
        }
        if (!second) {
            if (!face) {
                again |= static_cast<unsigned long long>(feat) << at;
                continue;
            }
            if (n >= kMax) { out.overflow = true; break; }
        }
        V3 oP, oN, oS;
        Payload<false>(w, car, k, (rd.w & kRankAxes) != 0u, ell, IsoAt(w, inst), f.back, P, Nn, S, &oP, &oN, &oS);
        if (second) {
            int j = 0;
            for (; j < np; ++j) {
                const model::RespContact &pc = out.c[n0 + j];
                if (NearlyEqual(Kn, primK[j]) || w.k.normalAlignment < L::Dot(oN, V3{pc.N[0], pc.N[1], pc.N[2]})) break;
            }
            if (j < np) continue;
            if (n >= kMax) { out.overflow = true; break; }
        }
        const OutRecG rec = OutRecAt(w, tri);
        FillOutV(out.c[n++], oP, oN, oS, !second, rec, k);
        if (!second) primK[np++] = Kn;
    }
    out.n = n;
    return true;
}

}  // namespace tw::gpu::dev

#endif
