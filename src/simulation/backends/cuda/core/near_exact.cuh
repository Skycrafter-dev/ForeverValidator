// The exact collision of an ellipsoid of the car with a triangle, where the surface stands straight and the car's matrix holds no zero: nearly every test.
// The present way's numbers (Search::Exact, UnitContact), to the bit, without the work whose outcome is known:
//  - A surface that stands straight (MapFace::what, asked by the host): its two turns hold nothing but 0, 1 and -1 and turn by quarters about the height, and are each other's inverse. A product with such a matrix takes a number
//    from another place, with another sign: x * 1 + y * 0 + z * 0 is x, rounded or not. So the way into the mesh and back is the shape's own matrix; only the order of the sums into the mesh is the mesh's (x, y, z there: at an odd
//    quarter x and z change places). What may come out otherwise is the sign of a zero. The contact's normal and way out are only read after a product with the car's matrix (RespondTogether), and of three numbers times three that are
//    not zero, summed, a zero's sign is nothing unless all three are zero; where the contact is, only after the car's own place is taken away. A car whose matrix has a zero in it goes the general way (Search::Clean).
//  - A wheel has the car's matrix; the other shapes of Car::plain have two of its rows put together (Shape::rows).
//  - Third has proven, with a margin for everything that rounds here, of most pairs that the center's foot is within all three edges: they are not asked.
#pragma once
namespace nearlist {
struct LeanFound { GmVec3 normal, separation, point, face; bool found, primary; };
// center: the shape's in the world; r: the car's matrix; within: the foot is known to be within the edges.
__device__ __forceinline__ LeanFound LeanContact(const GmMat3 &r, const GmVec3 &center, const Shape &shape, bool within, const MapFace &its) {
    constexpr std::uint32_t Every = 0xffffffffu;
    const GmVec3 radii = {shape.radius[0], shape.radius[1], shape.radius[2]}, perRadii = {shape.perRadius[0], shape.perRadius[1], shape.perRadius[2]};
    const bool odd = (its.what & 4u) != 0u;
    const auto times = [](const GmVec3 &v, float by) { return GmVec3{v.x * by, v.y * by, v.z * by}; };
    GmMat3 s = r;
    const bool body = shape.wheel >= 4u;
    if (__any_sync(Every, body)) {
        if (body) {
            const bool nose = shape.nose != 0u;
            const GmVec3 one = {nose ? r.basisX.x : r.basisY.x, nose ? r.basisX.y : r.basisY.y, nose ? r.basisX.z : r.basisY.z};
            const float a = shape.rows[0], c = shape.rows[1], d = shape.rows[2], e = shape.rows[3];
            s.basisX = {nose ? r.basisZ.x : r.basisX.x, nose ? r.basisZ.y : r.basisX.y, nose ? r.basisZ.z : r.basisX.z};
            s.basisY = {one.x * a + r.basisZ.x * c, one.y * a + r.basisZ.y * c, one.z * a + r.basisZ.z * c};
            s.basisZ = {r.basisY.x * d + r.basisZ.x * e, r.basisY.y * d + r.basisZ.y * e, r.basisY.z * d + r.basisZ.z * e};
        }
    }
    const GmMat3 grown = {times(s.basisX, radii.x), times(s.basisY, radii.y), times(s.basisZ, radii.z)}, shrunk = {times(s.basisX, perRadii.x), times(s.basisY, perRadii.y), times(s.basisZ, perRadii.z)};
    // Into the mesh: 'from' is the center from the surface's zero, still the world's way round.
    const GmVec3 from = cd::Subtract(center, its.at);
    const auto swap = [&](const GmVec3 &v) { return GmVec3{odd ? v.z : v.x, v.y, odd ? v.x : v.z}; };
    const auto dot = [](const GmVec3 &row, const GmVec3 &v) { return (row.x * v.x + row.y * v.y) + row.z * v.z; };
    const GmVec3 there = swap(from), x = swap(shrunk.basisX), y = swap(shrunk.basisY), z = swap(shrunk.basisZ);
    const GmVec3 back = {dot(swap(s.basisX), there), dot(swap(s.basisY), there), dot(swap(s.basisZ), there)};   // (less than nothing: minus the present way's)
    const GmVec3 shift = {back.x * perRadii.x, back.y * perRadii.y, back.z * perRadii.z};
    GmVec3 u[3];
#pragma unroll
    for (std::uint32_t k = 0u; k < 3u; ++k) {
        const GmVec3 &v = its.corner[k].at;
        u[k] = {dot(x, v) - shift.x, dot(y, v) - shift.y, dot(z, v) - shift.z};
    }
    const GmVec3 edge01 = cd::Subtract(u[1], u[0]), edge02 = cd::Subtract(u[2], u[0]);
    const GmVec3 cross = {edge02.z * edge01.y - edge02.y * edge01.z, edge01.z * edge02.x - edge02.z * edge01.x, edge01.x * edge02.y - edge02.x * edge01.y};
    const float crossSquared = (cross.y * cross.y + cross.x * cross.x) + cross.z * cross.z;
    LeanFound out;
    out.face = cd::Scale(cross, quick::InverseRoot(crossSquared));
    const float height = -dot(u[0], out.face);
    // The face's own contact; then what an edge or a corner makes of it.
    GmVec3 point = cd::Scale(out.face, -height), normal = out.face;
    float by = height - 1.0f;
    out.found = height > 0.0f; out.primary = true;
    if (__any_sync(Every, !within)) {
        if (!within) {   // (UnitContact's operations)
            const float under = 1.0f - height * height, reach = under > 0.0f ? quick::Root(under) : 0.0f;
            GmVec3 start = u[0], end = u[1], last = u[2], along, outward, foot = point, away;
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
                if (beside) break;
                const GmVec3 before = start;
                start = end; end = last; last = before;
            }
            if (beside) {
                const bool nothing = reach < beyond, atStart = cd::Dot(away, along) < 0.0f, on = !atStart & !(0.0f < cd::Dot(cd::Subtract(foot, end), along));
                const auto choose = [&](float a, float b, float c) { return atStart ? a : on ? b : c; };
                point = {choose(start.x, foot.x + outward.x * -beyond, end.x), choose(start.y, foot.y + outward.y * -beyond, end.y), choose(start.z, foot.z + outward.z * -beyond, end.z)};
                const GmVec3 toCenter = cd::Negate(point);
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
    // The boxes. (Halves of the shape's matrix is the sum of what is made already; into the mesh it is the same numbers in other places)
    const GmVec3 half = {(fabsf(grown.basisX.x) + fabsf(grown.basisY.x)) + fabsf(grown.basisZ.x), (fabsf(grown.basisX.y) + fabsf(grown.basisY.y)) + fabsf(grown.basisZ.y), (fabsf(grown.basisX.z) + fabsf(grown.basisY.z)) + fabsf(grown.basisZ.z)};
    const GmVec3 halfThere = swap(half);
    const bool meets = Meet(GmBoxAligned{center, half}, GmBoxAligned{its.center, its.half}) & Meet(GmBoxAligned{there, halfThere}, GmBoxAligned{its.leafCenter, its.leafHalf})   // (where the mesh has the other sign the table's numbers have it, too)
       ;
    out.found = out.found & (crossSquared > cd::DirectionEpsilonSquared) & !(1.0f < height) & !(height < 0.0f) & meets;
    // Out into the world.
    const GmVec3 origin = cd::Add(cd::TransformDirection(s, back), its.at);
    out.point = cd::Add(cd::TransformDirection(grown, point), origin);
    out.normal = cd::TransformDirection(shrunk, normal);
    const float square = cd::Dot(out.normal, out.normal);
    out.normal = cd::Scale(out.normal, cd::DirectionEpsilonSquared < square ? quick::InverseRoot(square) : 1.0f);
    out.separation = cd::TransformDirection(grown, cd::Scale(out.face, by));
    return out;
}
}  // namespace nearlist
