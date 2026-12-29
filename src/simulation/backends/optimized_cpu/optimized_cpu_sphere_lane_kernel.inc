// The spheres among a car's shapes against triangles near them, for one
// instruction set: included by optimized_cpu_cached_collision_detection.cpp once
// per set, after the kernel of the direct-lane star.
//
// It goes through the pairs of a sphere and a triangle, two at once, each in one
// half of the registers. Nearly all of them are contacts with the triangle's
// face. Of the others it only finds those that are none; the rest is left to
// CollideSphereLane.

using SphereTriangle = OptimizedCpuStaticMeshSphereTriangle;

struct SpherePairVector {
    V8F x;
    V8F y;
    V8F z;
};

FV_PACKET_INLINE V8F SpherePairDot(const SpherePairVector &left,
                                   const SpherePairVector &right) noexcept {
    return V8_add_ps(V8_add_ps(V8_mul_ps(left.x, right.x),
                               V8_mul_ps(left.y, right.y)),
                     V8_mul_ps(left.z, right.z));
}

// The sum of the columns, each times one of these: as TransformDirection does
// it, for all axes at once.
FV_PACKET_INLINE V8F SpherePairTurn(const V8F (&columns)[3u],
                                    const SpherePairVector &way) noexcept {
    return V8_add_ps(V8_add_ps(V8_mul_ps(columns[0u], way.x),
                               V8_mul_ps(columns[1u], way.y)),
                     V8_mul_ps(columns[2u], way.z));
}

// The pairs' places, four bits for each, where this holds.
FV_PACKET_INLINE std::uint32_t SpherePairIsLess(V8F a, V8F b) noexcept {
    return static_cast<std::uint32_t>(
            V8_movemask_ps(V8_cmp_ps(a, b, _CMP_LT_OQ)));
}

FV_PACKET_INLINE std::uint32_t SpherePairIsLessOrSame(V8F a, V8F b) noexcept {
    return static_cast<std::uint32_t>(
            V8_movemask_ps(V8_cmp_ps(a, b, _CMP_LE_OQ)));
}

// The same four floats for both pairs.
FV_PACKET_INLINE V8F SpherePairRow(const float *row) noexcept {
    return V8_loadu2_ps(row, row);
}

// A row of each pair's triangle.
FV_PACKET_INLINE V8F SpherePairRows(
        const SphereTriangle *const (&triangles)[2u],
        std::size_t row) noexcept {
    return V8_loadu2_ps(triangles[0u]->rows[row], triangles[1u]->rows[row]);
}

// The lanes of the pairs at once, given each of the packet's as four bytes, and
// a lane's value for each pair.
#if defined(FV_SPHERE_LANES_APART)
struct SpherePairLanes {
    std::size_t first;
    std::size_t second;
};

FV_PACKET_INLINE SpherePairLanes SpherePairLanesOf(
        const std::uint64_t (&bytes)[4u], std::size_t pair) noexcept {
    const std::uint64_t both = bytes[pair / 2u];
    return {static_cast<std::size_t>(both & 0x7u),
            static_cast<std::size_t>(both >> 32u & 0x7u)};
}

FV_PACKET_INLINE V8F SpherePairOf(const void *values,
                                  const SpherePairLanes &lanes) noexcept {
    // Some of them are no floats.
    const auto ofLane = [values](std::size_t lane) {
        std::int32_t bits;
        std::memcpy(&bits, static_cast<const char *>(values) + lane * 4u, 4u);
        return _mm_castsi128_ps(_mm_set1_epi32(bits));
    };
    return V8_join_ps(ofLane(lanes.first), ofLane(lanes.second));
}
#else
using SpherePairLanes = V8I;

FV_PACKET_INLINE SpherePairLanes SpherePairLanesOf(
        const std::uint64_t (&bytes)[4u], std::size_t pair) noexcept {
    return V8_lanes_epi32(bytes[pair / 2u]);
}

FV_PACKET_INLINE V8F SpherePairOf(const void *values,
                                  const SpherePairLanes &lanes) noexcept {
    return V8_pick_ps(V8_load_ps(static_cast<const float *>(values)), lanes);
}
#endif

// Each pair's four rows one after the other.
FV_PACKET_INLINE void SpherePairStore(const V8F (&rows)[4u],
                                      std::byte (*contacts)[64u]) noexcept {
    for (std::size_t row = 0u; row < 4u; ++row) {
        V8_storeu2_ps(reinterpret_cast<float *>(contacts[0u]) + 4u * row,
                      reinterpret_cast<float *>(contacts[1u]) + 4u * row,
                      rows[row]);
    }
}

// A bit for each pair, its first of four.
FV_PACKET_INLINE std::uint32_t SpherePairsWithFirst(
        std::uint32_t bits) noexcept {
    bits &= 0x11u;
    return (bits | bits >> 3u) & 0x3u;
}

// The same for any of its four.
FV_PACKET_INLINE std::uint32_t SpherePairsWithAny(std::uint32_t bits) noexcept {
    bits |= bits >> 2u;
    return SpherePairsWithFirst(bits | bits >> 1u);
}

// The lanes of these pairs, given each pair's as a bit in a byte.
FV_PACKET_INLINE std::uint32_t SphereLanesOfPairs(
        std::uint32_t pairs, std::uint64_t laneBits) noexcept {
    // The pair's own bit in each byte, then the highest one, then all.
    const std::uint64_t own = pairs * std::uint64_t{0x0101010101010101u} &
            std::uint64_t{0x8040201008040201u};
    const std::uint64_t highest =
            (own + std::uint64_t{0x7f7f7f7f7f7f7f7fu}) &
            std::uint64_t{0x8080808080808080u};
    std::uint64_t lanes = laneBits & (highest >> 7u) * 0xffu;
    lanes |= lanes >> 32u;
    lanes |= lanes >> 16u;
    lanes |= lanes >> 8u;
    return static_cast<std::uint32_t>(lanes & 0xffu);
}

// What of a mesh's place all its pairs take. The rows are the columns of the
// rotations and the translations.
struct SpherePairMesh {
    // The mesh's x, then nothing, then its y and z.
    V8F toMesh[3u];
    V8F toMeshWay;
    V8F toWorld[3u];
    V8F toWorldWay;
    // The world's y and z, then nothing, then its x.
    V8F toWorldTurned[3u];
    V8F parentMargin;
};

FV_PACKET_INLINE SpherePairMesh SpherePairMeshOf(
        const OptimizedCpuCertifiedStaticMeshPacket &mesh) noexcept {
    static_assert(sizeof(GmIso4) == 12u * sizeof(float));
    const float *const toMesh = reinterpret_cast<const float *>(&mesh.meshInverse);
    const float *const toWorld = reinterpret_cast<const float *>(&mesh.meshIso);
    SpherePairMesh result;
    // Each load takes a value more: the next one, or that before the last three.
    for (std::size_t column = 0u; column < 3u; ++column) {
        result.toMesh[column] = V8_permute_ps(
                SpherePairRow(toMesh + 3u * column), _MM_SHUFFLE(2, 1, 0, 0));
        result.toWorld[column] = SpherePairRow(toWorld + 3u * column);
        result.toWorldTurned[column] = V8_permute_ps(
                result.toWorld[column], _MM_SHUFFLE(0, 0, 2, 1));
    }
    result.toMeshWay = V8_permute_ps(
            SpherePairRow(toMesh + 8u), _MM_SHUFFLE(3, 2, 1, 1));
    result.toWorldWay = V8_permute_ps(
            SpherePairRow(toWorld + 8u), _MM_SHUFFLE(3, 3, 2, 1));
    result.parentMargin = V8_set1_ps(mesh.hierarchy.parentMargin);
    return result;
}

// Whether there are contacts, a bit for each of two pairs.
struct SpherePairAnswer {
    // With the triangle's face; they are in their places.
    std::uint32_t faces;
    // CollideSphereLane has to tell.
    std::uint32_t open;
    // Of the open ones, those that surely meet all boxes around the triangle.
    std::uint32_t boxes;
    // Those that touch an edge or nothing, and whose contact's normal, if there
    // is one, is within 26 degrees of the triangle's.
    std::uint32_t edges;
};

// What Reference does for each of these two pairs, with the same operations
// in the same order.
FV_PACKET_INLINE SpherePairAnswer CollideSpherePairs(
        const OptimizedCpuPreparedEllipsoidMeshPacket &prepared,
        const OptimizedCpuPacketFloatLanes &sphereRadii,
        const OptimizedCpuPacketFloatLanes &sureReaches,
        const OptimizedCpuPacketFloatLanes &steepReaches,
        const SpherePairMesh &mesh,
        const OptimizedCpuPacketContactOwners &owners,
        const SpherePairLanes &lanes,
        const SphereTriangle *const (&triangles)[2u],
        std::byte (*contacts)[64u]) noexcept {
    const V8F zero = V8_setzero_ps();
    const V8F center = V8_add_ps(
            SpherePairTurn(mesh.toMesh,
                           {SpherePairOf(&prepared.worldTx, lanes),
                            SpherePairOf(&prepared.worldTy, lanes),
                            SpherePairOf(&prepared.worldTz, lanes)}),
            mesh.toMeshWay);
    const SpherePairVector centers = {
        V8_permute_ps(center, 0x00), V8_permute_ps(center, 0xaa),
        V8_permute_ps(center, 0xff)};
    const SpherePairVector starts = {
        SpherePairRows(triangles, SphereTriangle::Starts),
        SpherePairRows(triangles, SphereTriangle::Starts + 1u),
        SpherePairRows(triangles, SphereTriangle::Starts + 2u)};
    const SpherePairVector normals = {
        SpherePairRows(triangles, SphereTriangle::Normals),
        SpherePairRows(triangles, SphereTriangle::Normals + 1u),
        SpherePairRows(triangles, SphereTriangle::Normals + 2u)};
    const V8F radii = SpherePairOf(&sphereRadii, lanes);

    // The last places are about the plane.
    const V8F planeDistance = V8_permute_ps(
            SpherePairDot({V8_sub_ps(centers.x, starts.x),
                           V8_sub_ps(centers.y, starts.y),
                           V8_sub_ps(centers.z, starts.z)}, normals), 0xff);
    const SpherePairVector normal = {
        V8_permute_ps(normals.x, 0xff), V8_permute_ps(normals.y, 0xff),
        V8_permute_ps(normals.z, 0xff)};
    const SpherePairVector projected = {
        V8_sub_ps(centers.x, V8_mul_ps(normal.x, planeDistance)),
        V8_sub_ps(centers.y, V8_mul_ps(normal.y, planeDistance)),
        V8_sub_ps(centers.z, V8_mul_ps(normal.z, planeDistance))};
    const V8F edgeDistances = SpherePairDot(
            {V8_sub_ps(projected.x, starts.x), V8_sub_ps(projected.y, starts.y),
             V8_sub_ps(projected.z, starts.z)}, normals);

    // The sphere's box reaches at least the sure reach, and one that meets the
    // cell's by more than the margin meets those of all around it.
    const V8F boxCenter = SpherePairRows(triangles, SphereTriangle::BoxCenter);
    const V8F boxHalf = SpherePairRows(triangles, SphereTriangle::BoxHalf);
    const V8F apart = V8_andnot_ps(
            V8_set1_ps(-0.0f),
            V8_sub_ps(V8_blend_ps(boxCenter, center, 0x22), center));
    const std::uint32_t mayMissBox = SpherePairIsLess(
            V8_add_ps(boxHalf, SpherePairOf(&sureReaches, lanes)),
            V8_add_ps(apart, mesh.parentMargin));

    const std::uint32_t outside = SpherePairIsLess(zero, edgeDistances) & 0x77u;
    const std::uint32_t inReach = SpherePairsWithFirst(
            SpherePairIsLessOrSame(planeDistance, radii) &
            SpherePairIsLessOrSame(zero, planeDistance));
    const std::uint32_t open = SpherePairsWithAny(
            outside | mayMissBox | SpherePairIsLessOrSame(planeDistance, zero));
    SpherePairAnswer answer = {inReach & ~open, inReach & open, 0u, 0u};
    if (answer.open != 0u) {
        // Farther outside of the first such edge than the sphere reaches.
        const std::uint32_t tooFar = SpherePairIsLess(
                V8_sqrt_ps(V8_max_ps(
                        V8_sub_ps(V8_mul_ps(radii, radii),
                                  V8_mul_ps(planeDistance, planeDistance)),
                        zero)),
                edgeDistances);
        const std::uint32_t first =
                outside & ~((outside << 1u & 0x66u) | (outside << 2u & 0x44u));
        answer.open &= ~SpherePairsWithAny(first & tooFar);
        answer.boxes = answer.open & ~SpherePairsWithAny(mayMissBox);
        // The way from the edge to the center is planeDistance along the normal
        // and no longer than the radius: that is the cosine of the angle.
        answer.edges = answer.open & SpherePairsWithAny(outside) &
                SpherePairsWithFirst(SpherePairIsLessOrSame(
                        SpherePairOf(&steepReaches, lanes), planeDistance));
    }

    const V8F inward = V8_sub_ps(planeDistance, radii);
    const V8F separation = SpherePairTurn(
            mesh.toWorld, {V8_mul_ps(normal.x, inward),
                           V8_mul_ps(normal.y, inward),
                           V8_mul_ps(normal.z, inward)});
    const V8F point = V8_add_ps(SpherePairTurn(mesh.toWorld, projected),
                               mesh.toWorldWay);
    const V8F turnedNormal = SpherePairTurn(mesh.toWorldTurned, normal);
    static_assert(offsetof(GmCollision, impulseNormal) == 12u &&
                  offsetof(GmCollision, contactPoint) == 24u &&
                  offsetof(GmCollision, localMaterialA) == 36u &&
                  offsetof(GmCollision, localMaterialB) == 38u &&
                  offsetof(GmCollision, materialA) == 40u &&
                  offsetof(GmCollision, sphereMergePrimary) == 42u &&
                  offsetof(GmCollision, extraNegated) == 44u);
    // Bytes 36 to 43 in the middle places, with the triangle's material.
    const V8F materials = V8_or_ps(
            V8_blend_ps(SpherePairOf(owners.localMaterials.data(), lanes),
                        SpherePairOf(owners.faceMaterials.data(), lanes), 0x44),
            V8_blend_ps(zero, boxCenter, 0x22));
    const V8F rows[4u] = {
        V8_blend_ps(separation, turnedNormal, 0x88),
        V8_movelh_ps(turnedNormal, point),
        V8_blend_ps(V8_blend_ps(normals.x, materials, 0x66),
                    V8_permute_ps(point, 0xaa), 0x11),
        V8_movehl_ps(V8_unpackhi_ps(normals.y, normals.z), zero)};
    SpherePairStore(rows, contacts);
    return answer;
}

// Whether the first of two triangles of a mesh has the normal of the second, up
// to half a degree, and its corners in one plane with it, up to little of what a
// radius is: a needle's normal may be off by more.
FV_PACKET_INLINE bool SphereTriangleGoesOn(
        const SphereTriangle &triangle, const SphereTriangle &other) noexcept {
    const auto at = [](const SphereTriangle &of, std::size_t first,
                       std::size_t place) {
        return GmVec3{of.rows[first][place], of.rows[first + 1u][place],
                      of.rows[first + 2u][place]};
    };
    const auto dot = [](const GmVec3 &one, const GmVec3 &two) {
        return one.x * two.x + one.y * two.y + one.z * two.z;
    };
    const GmVec3 normal = at(triangle, SphereTriangle::Normals, 3u);
    const GmVec3 otherNormal = at(other, SphereTriangle::Normals, 3u);
    const GmVec3 corner = at(triangle, SphereTriangle::Starts, 0u);
    const auto isInPlane = [&](std::size_t place) {
        const GmVec3 there = at(triangle, SphereTriangle::Starts, place);
        return std::fabs(dot({there.x - corner.x, there.y - corner.y,
                              there.z - corner.z}, normal)) < 0.002f;
    };
    return dot(normal, otherNormal) > 0.99999f &&
           dot(normal, normal) < 1.00001f &&
           dot(otherNormal, otherNormal) < 1.00001f && isInPlane(1u) &&
           isInPlane(2u);
}

// The lanes with a contact, whose contacts are added in the triangles' order,
// but for those of edges that merging surely leaves out.
FV_DIRECT_LANE_TARGET
std::uint32_t CollideSphereLanesPacked(
        const OptimizedCpuPreparedEllipsoidMeshPacket &prepared,
        const OptimizedCpuPacketFloatLanes &sphereRadii,
        std::uint32_t activeMask,
        const OptimizedCpuCertifiedStaticMeshPacket &mesh,
        const OptimizedCpuPacketTriangle *candidates,
        std::size_t candidateCount,
        const OptimizedCpuPacketContactOwners &owners,
        OptimizedCpuPassContacts *contacts) {
    constexpr std::size_t Width = OptimizedCpuPreparedEllipsoidMeshPacket::Width;
    // Each half extent of the sphere's box in the mesh's space is the radius
    // times the sum of a row of the turn's sizes, which is no less than the
    // row's length: nearly 1, if both rotations are such. The room is that of a
    // sphere's lane, and endless if its rotation is none.
    OptimizedCpuPacketFloatLanes sureReaches;
    {
        const V8F radii = V8_load_ps(sphereRadii.values.data());
        V8_store_ps(sureReaches.values.data(),
                    V8_sub_ps(radii,
                              V8_mul_ps(radii,
                                        V8_load_ps(prepared.turnRoom
                                                           .values.data()))));
    }
    // From here on a center above an edge's triangle is above the edge rather
    // than beside it, for radii next to which the places' roundings are nothing.
    OptimizedCpuPacketFloatLanes steepReaches;
    {
        const V8F radii = V8_load_ps(sphereRadii.values.data());
        const V8F isUsual = V8_and_ps(
                V8_cmp_ps(V8_set1_ps(0.2f), radii, _CMP_LT_OQ),
                V8_cmp_ps(radii, V8_set1_ps(2.0f), _CMP_LT_OQ));
        V8_store_ps(steepReaches.values.data(),
                    V8_blendv_ps(
                            V8_set1_ps(std::numeric_limits<float>::infinity()),
                            V8_mul_ps(radii, V8_set1_ps(0.9f)), isUsual));
    }
    const auto bytesOf = [](const std::uint8_t (&bytes)[8u]) {
        std::uint64_t value;
        std::memcpy(&value, bytes, sizeof(value));
        return value;
    };
    // As the ellipsoids' pairs are collected: each triangle writes eight and
    // moves on by those that count, some of them perhaps into the next packet.
    std::array<u32, Width * 3u> cells;
    const auto addCells = [&cells](std::size_t first, u32 cell) {
        for (std::size_t pair = 0u; pair < Width; ++pair) {
            cells[first + pair] = cell;
        }
    };
    std::uint64_t lanes = 0u;
    std::uint64_t laneBits = 0u;
    std::size_t count = 0u;
    std::uint32_t hitLanes = 0u;
    for (std::size_t index = 0u;;) {
        std::uint32_t lastMask = 0u;
        std::size_t countBefore = 0u;
        for (; index < candidateCount && count < Width; ++index) {
            lastMask = candidates[index].laneMask & activeMask;
            countBefore = count;
            lanes |= bytesOf(OptimizedCpuPacketLanesOf.lanes[lastMask])
                    << (count * 8u);
            laneBits |= bytesOf(OptimizedCpuPacketLanesOf.bits[lastMask])
                    << (count * 8u);
            addCells(count, candidates[index].cellIndex);
            count += OptimizedCpuPacketLanesOf.counts[lastMask];
        }
        if (count == 0u) {
            break;
        }
        // Valid ones after the last pair, unless there are eight behind it.
        const std::size_t pairCount = std::min(count, Width);
        addCells(count, cells[0u]);
        OptimizedCpuPassContacts::Packet &packet = contacts->Next(owners);
        std::uint32_t faces = 0u;
        std::uint32_t open = 0u;
        std::uint32_t boxes = 0u;
        std::uint32_t edges = 0u;
        const SphereTriangle *const all = mesh.hierarchy.sphereTriangles;
        {
            const SpherePairMesh pairMesh = SpherePairMeshOf(mesh);
            alignas(16) std::uint64_t repeated[Width / 2u];
            {
                __m128i bytes = _mm_loadl_epi64(
                        reinterpret_cast<const __m128i *>(&lanes));
                bytes = _mm_unpacklo_epi8(bytes, bytes);
                _mm_store_si128(reinterpret_cast<__m128i *>(repeated),
                                _mm_unpacklo_epi16(bytes, bytes));
                _mm_store_si128(reinterpret_cast<__m128i *>(repeated + 2u),
                                _mm_unpackhi_epi16(bytes, bytes));
            }
            for (std::size_t pair = 0u; pair < pairCount; pair += 2u) {
                const SphereTriangle *const pairTriangles[2u] = {
                    all + cells[pair], all + cells[pair + 1u]};
                const SpherePairAnswer answer = CollideSpherePairs(
                        prepared, sphereRadii, sureReaches, steepReaches,
                        pairMesh, owners,
                        SpherePairLanesOf(repeated, pair),
                        pairTriangles, packet.rows + pair);
                faces |= answer.faces << pair;
                open |= answer.open << pair;
                boxes |= answer.boxes << pair;
                edges |= answer.edges << pair;
            }
        }
        const std::uint32_t used = (1u << pairCount) - 1u;
        faces &= used;
        std::uint32_t hits = faces;
        for (open &= used; open != 0u; open &= open - 1u) {
            const std::size_t pair =
                    static_cast<std::size_t>(__builtin_ctz(open));
            if ((edges >> pair & 1u) != 0u) {
                // Merging leaves an edge's contact out for one with a face of
                // the same lane, if their normals are within 30 degrees.
                std::uint32_t same = 0u;
                for (std::uint32_t left = faces; left != 0u;
                     left &= left - 1u) {
                    const unsigned int face =
                            static_cast<unsigned int>(__builtin_ctz(left));
                    same |= ((lanes >> (8u * face) ^ lanes >> (8u * pair)) &
                             0x7u) == 0u &&
                                    SphereTriangleGoesOn(all[cells[pair]],
                                                         all[cells[face]])
                            ? 1u
                            : 0u;
                }
                if (same != 0u) {
                    continue;
                }
            }
            const SphereLaneHit hit = CollideSphereLane(
                    prepared, static_cast<std::size_t>(lanes >> (pair * 8u) & 0x7u),
                    mesh, cells[pair], (boxes >> pair & 1u) != 0u, owners,
                    packet.rows[pair]);
            hits |= (hit != SphereLaneHit::None ? 1u : 0u) << pair;
            faces |= (hit == SphereLaneHit::Face ? 1u : 0u) << pair;
        }
        if (hits != 0u) {
            packet.isInRows = true;
            packet.hits = hits;
            packet.faces = faces;
            std::memcpy(packet.lanes, &lanes, Width);
            packet.laneBits = laneBits;
            packet.hitLanes = SphereLanesOfPairs(hits, laneBits);
            hitLanes |= packet.hitLanes;
            packet.staticCorpus = owners.staticCorpus;
            packet.groupPair = owners.groupPair;
            packet.staticTree = owners.staticTree;
            packet.staticSurface = owners.staticSurface;
            contacts->Keep();
        }
        if (count > Width) {
            // What the last triangle has beyond this packet.
            const std::size_t taken = (Width - countBefore) * 8u;
            lanes = bytesOf(OptimizedCpuPacketLanesOf.lanes[lastMask]) >> taken;
            laneBits =
                    bytesOf(OptimizedCpuPacketLanesOf.bits[lastMask]) >> taken;
            addCells(0u, cells[Width]);
            count -= Width;
        } else if (index == candidateCount) {
            break;
        } else {
            lanes = 0u;
            laneBits = 0u;
            count = 0u;
        }
    }
    return hitLanes;
}
