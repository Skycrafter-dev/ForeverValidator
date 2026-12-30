// Generated from src/simulation/backends/cuda/core/near_exact.cuh by tools/hipify_backend.py. Do not edit.
#include "hip/hip_runtime.h"
// The exact collision of an ellipsoid of the car with a triangle, where the surface stands straight and the car's matrix holds no zero: nearly every test.
// The present way's numbers (Search::Exact, UnitContact), to the bit, without the work whose outcome is known:
//  - A surface that stands straight (Ground::what, asked by the host): its two turns hold nothing but 0, 1 and -1 and turn by quarters about the height, and are each other's inverse. A product with such a matrix takes a number
//    from another place, with another sign: x * 1 + y * 0 + z * 0 is x, rounded or not. So the way into the mesh and back is the shape's own matrix; only the order of the sums into the mesh is the mesh's (x, y, z there: at an odd
//    quarter x and z change places). What may come out otherwise is the sign of a zero. The contact's normal and way out are only read after a product with the car's matrix (RespondTogether), and of three numbers times three that are
//    not zero, summed, a zero's sign is nothing unless all three are zero; where the contact is, only after the car's own place is taken away. A car whose matrix has a zero in it goes the general way (Search::Clean).
//  - A wheel has the car's matrix; the other shapes of Car::plain have two of its rows put together (Shape::rows).
//  - Third has proven, with a margin for everything that rounds here, of most pairs that the center's foot is within all three edges: they are not asked.
#pragma once
namespace nearlist {
// A triangle of a surface that stands straight. at: where its mesh's zero is; low bits of 'what': StandsStraight's; center, half: the surface's bounds in the world; corner and those of its own box in the mesh's space, order x, y, z,
// x with the other sign where 'what' & 1, z where 'what' & 2 (bit 31, of a zero too).
struct LeanFace { GmVec3 at; std::uint32_t what; GmVec3 center, half, corner[3], ownCenter, ownHalf; };
__device__ __forceinline__ GmVec3 TurnedSign(const GmVec3 &v, std::uint32_t what) { return {__uint_as_float(__float_as_uint(v.x) ^ what << 31u), v.y, __uint_as_float(__float_as_uint(v.z) ^ what >> 1u << 31u)}; }
// The matrix of a shape of Car::plain in the world. Every thread of the warp has to come here.
__device__ __forceinline__ GmMat3 LeanTurn(const GmMat3 &r, const Shape &shape, bool body) {   // (body: it is no wheel)
    GmMat3 s = r;
    if (HipCoreAny(0xffffffffu, body)) {
        if (body) {
            const bool nose = shape.nose != 0u;
            const GmVec3 one = {nose ? r.basisX.x : r.basisY.x, nose ? r.basisX.y : r.basisY.y, nose ? r.basisX.z : r.basisY.z};
            const float a = shape.rows[0], c = shape.rows[1], d = shape.rows[2], e = shape.rows[3];
            s.basisX = {nose ? r.basisZ.x : r.basisX.x, nose ? r.basisZ.y : r.basisX.y, nose ? r.basisZ.z : r.basisX.z};
            s.basisY = {one.x * a + r.basisZ.x * c, one.y * a + r.basisZ.y * c, one.z * a + r.basisZ.z * c};
            s.basisZ = {r.basisY.x * d + r.basisZ.x * e, r.basisY.y * d + r.basisZ.y * e, r.basisY.z * d + r.basisZ.z * e};
        }
    }
    return s;
}
struct LeanFound { GmVec3 normal, separation, point, face; bool found, primary; };
// The ways of any surface and any car, in the present way's own operations (Search::Exact): into the shape's unit sphere (rows, less shift), out of it for a place and for a normal; and what the two box tests say.
struct AnyWays { GmMat3 in; GmVec3 shift; GmIso4 out; GmMat3 normal; GmVec3 corner[3]; bool meets; };
__device__ __forceinline__ AnyWays WaysOf(const GmIso4 &shapeWorld, const Shape &shape, const HipSceneSurfacePlace &place, const LeanFace &its, const GmBoxAligned &own) {   // (own: the triangle's box as the scene has it)
    const GmVec3 radii = {shape.radius[0], shape.radius[1], shape.radius[2]}, perRadii = {shape.perRadius[0], shape.perRadius[1], shape.perRadius[2]};
    const GmIso4 toMesh = cd::Compose(shapeWorld, place.worldToLocal);
    GmIso4 toUnit = cd::Inverse(toMesh);
    const GmIso4 again = {toMesh.rotation, cd::TransformDirection(toMesh.rotation, cd::Negate(toUnit.translation))};   // cd::Inverse(cd::Inverse(toMesh))
    cd::ScaleRows(toUnit, perRadii);
    const auto box = [&](const GmIso4 &at) { return GmBoxAligned{at.translation, Halves(at.rotation, radii)}; };
    return {cd::Transpose(toUnit.rotation), cd::Negate(toUnit.translation), cd::Compose(GmIso4{Stretched(again.rotation, radii), FromZero(again)}, place.localToWorld), cd::Compose(Stretched(again.rotation, perRadii), place.localToWorld.rotation),
            {TurnedSign(its.corner[0], its.what), TurnedSign(its.corner[1], its.what), TurnedSign(its.corner[2], its.what)},
            static_cast<bool>(Meet(box(shapeWorld), GmBoxAligned{its.center, its.half}) & Meet(box(toMesh), own))};
}
struct NoWays { __device__ __forceinline__ AnyWays operator()() const { return {}; } };
// center, s: the shape's place and matrix in the world (the car's own for a wheel, LeanTurn). look: LeanLook's or Third's word for the edges; 0: nothing is known of them, they are looked at here.
// All but what comes in and goes out is in the order of the mesh's axes: at an odd quarter x is the world's z, and z its x.
// general: this one goes the general way, which 'ways' makes (a surface that does not stand straight, or a car with a zero in its matrix): from there on both are the same operations, down to the zeros' signs.
template <class Ways = NoWays> __device__ __forceinline__ LeanFound LeanContact(const GmMat3 &s, const GmVec3 &center, const Shape &shape, std::uint32_t look, const LeanFace &its, bool general = false, const Ways &ways = {}) {
    constexpr std::uint32_t Every = 0xffffffffu;
    const GmVec3 radii = {shape.radius[0], shape.radius[1], shape.radius[2]}, perRadii = {shape.perRadius[0], shape.perRadius[1], shape.perRadius[2]};
    const bool odd = (its.what & 4u) != 0u;
    const auto times = [](const GmVec3 &v, float by) { return GmVec3{v.x * by, v.y * by, v.z * by}; };
    const auto swap = [&](const GmVec3 &v) { return GmVec3{odd ? v.z : v.x, v.y, odd ? v.x : v.z}; };
    const auto dot = [](const GmVec3 &row, const GmVec3 &v) { return (row.x * v.x + row.y * v.y) + row.z * v.z; };
    const GmMat3 turn = {swap(s.basisX), swap(s.basisY), swap(s.basisZ)};
    GmMat3 grown = {times(turn.basisX, radii.x), times(turn.basisY, radii.y), times(turn.basisZ, radii.z)}, shrunk = {times(turn.basisX, perRadii.x), times(turn.basisY, perRadii.y), times(turn.basisZ, perRadii.z)};
    const GmVec3 at = swap(its.at), there = swap(cd::Subtract(center, its.at));   // (there: the center from the surface's zero)
    const GmVec3 back = {dot(turn.basisX, there), dot(turn.basisY, there), dot(turn.basisZ, there)};   // (minus the present way's)
    GmVec3 origin = cd::Add(cd::TransformDirection(turn, back), at);
    // The boxes. (Halves of the shape's matrix is the sum of what is made already)
    const GmVec3 half = {(fabsf(grown.basisX.x) + fabsf(grown.basisY.x)) + fabsf(grown.basisZ.x), (fabsf(grown.basisX.y) + fabsf(grown.basisY.y)) + fabsf(grown.basisZ.y), (fabsf(grown.basisX.z) + fabsf(grown.basisY.z)) + fabsf(grown.basisZ.z)};
    bool meets = Meet(GmBoxAligned{center, swap(half)}, GmBoxAligned{its.center, its.half}) & Meet(GmBoxAligned{there, half}, GmBoxAligned{its.ownCenter, its.ownHalf});
    GmVec3 shift = {back.x * perRadii.x, back.y * perRadii.y, back.z * perRadii.z}, corner[3] = {its.corner[0], its.corner[1], its.corner[2]};
    GmMat3 in = shrunk;
    bool changed = odd;   // (whether x and z are the other way round at the end)
    if constexpr (!std::is_same_v<Ways, NoWays>) if (HipCoreAny(Every, general)) {
        if (general) {
            const AnyWays any = ways();
            in = any.in; shift = any.shift; corner[0] = any.corner[0]; corner[1] = any.corner[1]; corner[2] = any.corner[2]; grown = any.out.rotation; origin = any.out.translation; shrunk = any.normal; meets = any.meets; changed = false;
        }
    }
    const auto turnedBack = [&](const GmVec3 &v) { return GmVec3{changed ? v.z : v.x, v.y, changed ? v.x : v.z}; };
    GmVec3 u[3];
#pragma unroll
    for (std::uint32_t k = 0u; k < 3u; ++k) u[k] = {dot(in.basisX, corner[k]) - shift.x, dot(in.basisY, corner[k]) - shift.y, dot(in.basisZ, corner[k]) - shift.z};
    const GmVec3 edge01 = cd::Subtract(u[1], u[0]), edge02 = cd::Subtract(u[2], u[0]);
    const GmVec3 cross = {edge02.z * edge01.y - edge02.y * edge01.z, edge01.z * edge02.x - edge02.z * edge01.x, edge01.x * edge02.y - edge02.x * edge01.y};
    const float crossSquared = (cross.y * cross.y + cross.x * cross.x) + cross.z * cross.z;
    LeanFound out;
    const float perCross = quick::InverseRoot(crossSquared);
    out.face = cd::Scale(cross, perCross);
    const float height = -dot(u[0], out.face);
    const bool good = (crossSquared > cd::DirectionEpsilonSquared) & !(1.0f < height) & !(height < 0.0f) & meets;
    // Which side of the edges the foot is on. UnitContact asks edge k for (foot - start) . (along x face), where along is the edge by its length, and foot - start is -start but for a part along the face: for the numbers u and face as they are
    // here, whatever they were rounded from, that is -(face . (start x end)) / the edge's length. It rounds by less than 12 epsilon (the farthest corner from 0, U, and 1), times the edge (2 U at the most), and the three products here by less
    // than 8 epsilon U^2 each, the third one out of their sum, which is the cross product's length, by 30: 60 epsilon (1 + U)^2 in all, taken four times.
    if (HipCoreAny(Every, look == 0u)) {
        const auto side = [&](const GmVec3 &a, const GmVec3 &b) { const float3 c = Cross3(make_float3(a.x, a.y, a.z), make_float3(b.x, b.y, b.z)); return Dot3(c.x, c.y, c.z, out.face.x, out.face.y, out.face.z); };
        const auto more = [](const GmVec3 &v, float sum) { return fmaf(v.z, v.z, fmaf(v.y, v.y, fmaf(v.x, v.x, sum))); };
        const float first = side(u[0], u[1]), second = side(u[1], u[2]), third = fmaf(crossSquared, perCross, -first) - second, least = 6.0e-5f * more(u[2], more(u[1], more(u[0], 1.0f)));
        const std::uint32_t unknown = 2u | 3u << 2u, behind = second > least ? (third > least ? 1u : third < -least ? 2u | 2u << 2u : unknown) : second < -least ? 2u | 1u << 2u : unknown;
        const std::uint32_t mine = first > least ? behind : first < -least ? 2u : unknown;
        look = look == 0u ? mine : look;
    }
    // The face's own contact; then what an edge or a corner makes of it.
    const GmVec3 none = {0.0f, 0.0f, 0.0f};
    GmVec3 point = cd::Add(none, cd::Scale(out.face, -height)), normal = out.face;   // (none: for a zero's sign)
    float by = height - 1.0f;
    out.found = height > 0.0f; out.primary = true;
    if (HipCoreAny(Every, look != 1u)) {
        if (look != 1u) {   // (UnitContact's operations)
            const float under = 1.0f - height * height, reach = under > 0.0f ? quick::Root(under) : 0.0f;
            const std::uint32_t first = (look & 2u) != 0u ? look >> 2u : 3u;   // (3: which edge is not known, the first one is asked first)
            const bool one = first == 1u, two = first == 2u, known = first != 3u;
            const auto turned = [&](const GmVec3 &a, const GmVec3 &b, const GmVec3 &c) { return GmVec3{two ? c.x : one ? b.x : a.x, two ? c.y : one ? b.y : a.y, two ? c.z : one ? b.z : a.z}; };
            GmVec3 start = turned(u[0], u[1], u[2]), end = turned(u[1], u[2], u[0]), last = u[2], along, outward, foot = point, away;
            float beyond;
            bool beside = false;
#pragma unroll 1
            for (std::uint32_t edge = 0u; edge < 3u; ++edge) {
                along = cd::Subtract(end, start);
                const float square = cd::Dot(along, along);
                if (cd::DirectionEpsilonSquared < square) along = cd::Scale(along, quick::InverseRoot(square));
                outward = cd::Cross(along, out.face); away = cd::Subtract(foot, start);
                beyond = cd::Dot(away, outward);
                beside = beyond > 0.0f;
                if (beside | known) break;
                const GmVec3 before = start;
                start = end; end = last; last = before;
            }
            if (beside) {
                const bool nothing = reach < beyond, atStart = cd::Dot(away, along) < 0.0f, on = !atStart & !(0.0f < cd::Dot(cd::Subtract(foot, end), along));
                const auto choose = [&](float a, float b, float c) { return atStart ? a : on ? b : c; };
                point = {choose(start.x, foot.x + outward.x * -beyond, end.x), choose(start.y, foot.y + outward.y * -beyond, end.y), choose(start.z, foot.z + outward.z * -beyond, end.z)};
                const GmVec3 toCenter = cd::Subtract(none, point);
                float square = cd::Dot(toCenter, toCenter), distance = quick::Root(square);
                if (!atStart & !on) { square = distance; distance = quick::Root(distance); }
                out.found = !(nothing | (!on & (1.0f < square)) | !((on ? cd::CollisionDistance : cd::DirectionEpsilonSquared) < square));
                const float inverse = quick::Inverse(distance);
                normal = cd::Scale(toCenter, inverse);
                by = cd::Dot(cd::Scale(toCenter, (distance - 1.0f) * inverse), out.face);
                out.primary = false;
            }
        }
    }
    out.found = out.found & good;
    // Out into the world.
    out.point = turnedBack(cd::Add(cd::TransformDirection(grown, point), origin));
    const GmVec3 across = turnedBack(cd::TransformDirection(shrunk, normal));   // (its square is summed in the world's order)
    const float square = cd::Dot(across, across);
    out.normal = cd::Scale(across, cd::DirectionEpsilonSquared < square ? quick::InverseRoot(square) : 1.0f);
    out.separation = turnedBack(cd::TransformDirection(grown, cd::Scale(out.face, by)));
    return out;
}
}  // namespace nearlist
