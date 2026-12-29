// The spheres among a car's shapes against triangles near them, for one
// instruction set: included by optimized_cpu_cached_collision_detection.cpp once
// per set, after the kernel of the direct-lane star.

struct SphereLaneVector {
    V8F x;
    V8F y;
    V8F z;
};

FV_PACKET_INLINE V8F SphereLaneDot(const SphereLaneVector &left,
                                   const SphereLaneVector &right) noexcept {
    return V8_add_ps(V8_add_ps(V8_mul_ps(left.x, right.x),
                               V8_mul_ps(left.y, right.y)),
                     V8_mul_ps(left.z, right.z));
}

FV_PACKET_INLINE SphereLaneVector SphereLaneFrom(
        const SphereLaneVector &point, const GmVec3 &start) noexcept {
    return {V8_sub_ps(point.x, V8_set1_ps(start.x)),
            V8_sub_ps(point.y, V8_set1_ps(start.y)),
            V8_sub_ps(point.z, V8_set1_ps(start.z))};
}

FV_PACKET_INLINE SphereLaneVector SphereLaneOfAll(
        const GmVec3 &value) noexcept {
    return {V8_set1_ps(value.x), V8_set1_ps(value.y), V8_set1_ps(value.z)};
}

// As TransformDirection does it.
FV_PACKET_INLINE SphereLaneVector SphereLaneTurn(
        const GmMat3 &rotation, const SphereLaneVector &way) noexcept {
    return {SphereLaneDot(SphereLaneOfAll({rotation.basisX.x,
                                           rotation.basisY.x,
                                           rotation.basisZ.x}), way),
            SphereLaneDot(SphereLaneOfAll({rotation.basisX.y,
                                           rotation.basisY.y,
                                           rotation.basisZ.y}), way),
            SphereLaneDot(SphereLaneOfAll({rotation.basisX.z,
                                           rotation.basisY.z,
                                           rotation.basisZ.z}), way)};
}

// How far the turned box of a sphere reaches on one axis, of which these are
// the values of the box's own axes.
FV_PACKET_INLINE V8F SphereLaneHalf(V8F x, V8F y, V8F z, V8F radii) noexcept {
    const V8F positive = V8_castsi256_ps(V8_set1_epi32(0x7fffffff));
    return V8_add_ps(
            V8_add_ps(V8_mul_ps(V8_and_ps(x, positive), radii),
                      V8_mul_ps(V8_and_ps(y, positive), radii)),
            V8_mul_ps(V8_and_ps(z, positive), radii));
}

FV_PACKET_INLINE V8F SphereLaneBoxMisses(V8F center,
                                         V8F half,
                                         float boxCenter,
                                         float boxHalf,
                                         float margin) noexcept {
    const V8F positive = V8_castsi256_ps(V8_set1_epi32(0x7fffffff));
    const V8F apart = V8_and_ps(
            V8_sub_ps(V8_set1_ps(boxCenter), center), positive);
    return V8_cmp_ps(V8_add_ps(V8_set1_ps(boxHalf), half),
                     V8_add_ps(apart, V8_set1_ps(margin)), _CMP_LT_OQ);
}

// The lanes whose boxes meet the one of a cell by more than this.
FV_PACKET_INLINE std::uint32_t SphereLanesMeeting(
        const SphereLaneVector &centers,
        const SphereLaneVector &halves,
        const GmBoxAligned &bounds,
        float margin) noexcept {
    const V8F missed = V8_or_ps(
            V8_or_ps(SphereLaneBoxMisses(centers.z, halves.z, bounds.center.z,
                                         bounds.halfExtents.z, margin),
                     SphereLaneBoxMisses(centers.y, halves.y, bounds.center.y,
                                         bounds.halfExtents.y, margin)),
            SphereLaneBoxMisses(centers.x, halves.x, bounds.center.x,
                                bounds.halfExtents.x, margin));
    return ~static_cast<std::uint32_t>(V8_movemask_ps(missed));
}

// What GmCollision_Sphere_Triangles_... does for each of these lanes, with the
// same operations in the same order. Only the lanes that touch the plane of a
// triangle outside of one of its edges take that way itself. Returns the lanes
// with a contact.
FV_DIRECT_LANE_TARGET
std::uint32_t CollideSphereLanesPacked(
        const OptimizedCpuPreparedEllipsoidMeshPacket &prepared,
        const OptimizedCpuPacketFloatLanes &sphereRadii,
        std::uint32_t activeMask,
        const OptimizedCpuCertifiedStaticMeshPacket &mesh,
        const OptimizedCpuPacketTriangle *candidates,
        std::size_t candidateCount,
        const OptimizedCpuPacketContactOwners &owners,
        SphereContacts *contacts) {
    const OptimizedCpuStaticMeshTriangleHierarchyView &hierarchy =
            mesh.hierarchy;
    const V8F negate = V8_set1_ps(-0.0f);
    const V8F zero = V8_setzero_ps();
    const V8F radii = V8_load_ps(sphereRadii.values.data());
    const GmMat3 &toMesh = mesh.meshInverse.rotation;
    SphereLaneVector centers = SphereLaneTurn(
            toMesh, {V8_load_ps(prepared.worldTx.values.data()),
                     V8_load_ps(prepared.worldTy.values.data()),
                     V8_load_ps(prepared.worldTz.values.data())});
    const GmVec3 &meshOrigin = mesh.meshInverse.translation;
    centers.x = V8_add_ps(centers.x, V8_set1_ps(meshOrigin.x));
    centers.y = V8_add_ps(centers.y, V8_set1_ps(meshOrigin.y));
    centers.z = V8_add_ps(centers.z, V8_set1_ps(meshOrigin.z));
    // The box around the turned box of each.
    const SphereLaneVector x = SphereLaneTurn(
            toMesh, {V8_load_ps(prepared.worldXx.values.data()),
                     V8_load_ps(prepared.worldYx.values.data()),
                     V8_load_ps(prepared.worldZx.values.data())});
    const SphereLaneVector y = SphereLaneTurn(
            toMesh, {V8_load_ps(prepared.worldXy.values.data()),
                     V8_load_ps(prepared.worldYy.values.data()),
                     V8_load_ps(prepared.worldZy.values.data())});
    const SphereLaneVector z = SphereLaneTurn(
            toMesh, {V8_load_ps(prepared.worldXz.values.data()),
                     V8_load_ps(prepared.worldYz.values.data()),
                     V8_load_ps(prepared.worldZz.values.data())});
    const SphereLaneVector halves = {
        SphereLaneHalf(x.x, y.x, z.x, radii),
        SphereLaneHalf(x.y, y.y, z.y, radii),
        SphereLaneHalf(x.z, y.z, z.z, radii)};

    std::uint32_t hitMask = 0u;
    for (std::size_t index = 0u; index < candidateCount; ++index) {
        std::uint32_t wanted = candidates[index].laneMask & activeMask;
        if (wanted == 0u) {
            continue;
        }
        u32 cellIndex = candidates[index].cellIndex;
        const OptimizedCpuStaticMeshPacketCell &cell =
                hierarchy.packetCells[cellIndex];
        const OptimizedCpuStaticMeshTriangleData &triangle =
                mesh.triangles->TriangleAt(cell.triangleIndex);
        const SphereLaneVector normal = SphereLaneOfAll(triangle.normal);
        const V8F planeDistance = SphereLaneDot(
                SphereLaneFrom(centers, triangle.vertices[0u]), normal);
        wanted &= ~static_cast<std::uint32_t>(V8_movemask_ps(V8_or_ps(
                V8_cmp_ps(radii, planeDistance, _CMP_LT_OQ),
                V8_cmp_ps(planeDistance, zero, _CMP_LT_OQ))));
        if (wanted == 0u) {
            continue;
        }
        const V8F edgeReach = V8_sqrt_ps(V8_and_ps(
                V8_sub_ps(V8_mul_ps(radii, radii),
                          V8_mul_ps(planeDistance, planeDistance)),
                V8_cmp_ps(planeDistance, radii, _CMP_LE_OQ)));
        const V8F back = V8_xor_ps(planeDistance, negate);
        const SphereLaneVector projected = {
            V8_add_ps(centers.x, V8_mul_ps(normal.x, back)),
            V8_add_ps(centers.y, V8_mul_ps(normal.y, back)),
            V8_add_ps(centers.z, V8_mul_ps(normal.z, back))};
        // The first edge that a lane is outside of settles it.
        std::uint32_t inside = wanted;
        std::uint32_t atEdge = 0u;
        for (std::size_t edge = 0u; edge < 3u; ++edge) {
            const V8F edgeDistance = SphereLaneDot(
                    SphereLaneFrom(projected, triangle.vertices[edge]),
                    SphereLaneOfAll(triangle.edgeNormals[edge]));
            const std::uint32_t outside = static_cast<std::uint32_t>(
                    V8_movemask_ps(V8_cmp_ps(zero, edgeDistance, _CMP_LT_OQ)));
            const std::uint32_t tooFar = static_cast<std::uint32_t>(
                    V8_movemask_ps(
                            V8_cmp_ps(edgeReach, edgeDistance, _CMP_LT_OQ)));
            atEdge |= inside & outside & ~tooFar;
            inside &= ~(outside | tooFar);
        }
        inside &= static_cast<std::uint32_t>(
                V8_movemask_ps(V8_cmp_ps(zero, planeDistance, _CMP_LT_OQ)));
        if ((inside | atEdge) == 0u) {
            continue;
        }
        for (; atEdge != 0u; atEdge &= atEdge - 1u) {
            const std::size_t lane =
                    static_cast<std::size_t>(__builtin_ctz(atEdge));
            if (CollideSphereLane(prepared, lane, mesh, candidates[index],
                                  owners, contacts)) {
                hitMask |= 1u << lane;
            }
        }
        if (inside == 0u) {
            continue;
        }
        if ((inside & ~SphereLanesMeeting(centers, halves, cell.bounds,
                                          hierarchy.parentMargin)) != 0u) {
            // A lane only just meets the box, or not: ask the parents' too.
            inside &= SphereLanesMeeting(centers, halves, cell.bounds, 0.0f);
            for (u32 parent = hierarchy.parents[cellIndex];
                 parent != cellIndex && inside != 0u;
                 cellIndex = parent, parent = hierarchy.parents[cellIndex]) {
                inside &= SphereLanesMeeting(
                        centers, halves, hierarchy.packetCells[parent].bounds,
                        0.0f);
            }
            if (inside == 0u) {
                continue;
            }
        }

        const V8F inward = V8_sub_ps(planeDistance, radii);
        const SphereLaneVector separations = SphereLaneTurn(
                mesh.meshIso.rotation, {V8_mul_ps(normal.x, inward),
                                        V8_mul_ps(normal.y, inward),
                                        V8_mul_ps(normal.z, inward)});
        const SphereLaneVector points =
                SphereLaneTurn(mesh.meshIso.rotation, projected);
        const SphereLaneVector normals =
                SphereLaneTurn(mesh.meshIso.rotation, normal);
        const GmVec3 &origin = mesh.meshIso.translation;
        OptimizedCpuPacketFloatLanes separation[3u];
        OptimizedCpuPacketFloatLanes point[3u];
        OptimizedCpuPacketFloatLanes worldNormal[3u];
        V8_store_ps(separation[0u].values.data(), separations.x);
        V8_store_ps(separation[1u].values.data(), separations.y);
        V8_store_ps(separation[2u].values.data(), separations.z);
        V8_store_ps(point[0u].values.data(),
                    V8_add_ps(points.x, V8_set1_ps(origin.x)));
        V8_store_ps(point[1u].values.data(),
                    V8_add_ps(points.y, V8_set1_ps(origin.y)));
        V8_store_ps(point[2u].values.data(),
                    V8_add_ps(points.z, V8_set1_ps(origin.z)));
        V8_store_ps(worldNormal[0u].values.data(), normals.x);
        V8_store_ps(worldNormal[1u].values.data(), normals.y);
        V8_store_ps(worldNormal[2u].values.data(), normals.z);
        hitMask |= inside;
        for (; inside != 0u; inside &= inside - 1u) {
            const std::size_t lane =
                    static_cast<std::size_t>(__builtin_ctz(inside));
            GmCollision &contact = contacts->Add(lane, true);
            contact.separation = {separation[0u].values[lane],
                                  separation[1u].values[lane],
                                  separation[2u].values[lane]};
            contact.contactPoint = {point[0u].values[lane],
                                    point[1u].values[lane],
                                    point[2u].values[lane]};
            contact.impulseNormal = {worldNormal[0u].values[lane],
                                     worldNormal[1u].values[lane],
                                     worldNormal[2u].values[lane]};
            contact.localMaterialB = triangle.material;
            contact.extraNegated = triangle.normal;
        }
    }
    return hitMask;
}
