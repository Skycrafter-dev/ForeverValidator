// The direct-lane star's eight traversal lanes at once, for one instruction
// set: included by optimized_cpu_cached_collision_detection.cpp once per set,
// in a namespace of its own, after the set's operations (V8F, V8_add_ps...)
// and FV_PACKET_INLINE / FV_DIRECT_LANE_TARGET (its function attributes).
// Every set computes the same lanes bit for bit.

FV_PACKET_INLINE V8F DirectLaneDot3(
        V8F x,
        V8F y,
        V8F z,
        float coefficientX,
        float coefficientY,
        float coefficientZ) noexcept {
    const V8F xy = V8_add_ps(
            V8_mul_ps(V8_set1_ps(coefficientX), x),
            V8_mul_ps(V8_set1_ps(coefficientY), y));
    return V8_add_ps(
            xy,
            V8_mul_ps(V8_set1_ps(coefficientZ), z));
}

FV_PACKET_INLINE V8F DirectLaneAbsoluteBroadcast(float value) noexcept {
    return V8_and_ps(
            V8_set1_ps(value),
            V8_castsi256_ps(V8_set1_epi32(0x7fffffff)));
}

FV_PACKET_INLINE V8F DirectLaneAbsoluteDot3(
        V8F x,
        V8F y,
        V8F z,
        float coefficientX,
        float coefficientY,
        float coefficientZ) noexcept {
    const V8F xy = V8_add_ps(
            V8_mul_ps(DirectLaneAbsoluteBroadcast(coefficientX), x),
            V8_mul_ps(DirectLaneAbsoluteBroadcast(coefficientY), y));
    return V8_add_ps(
            xy,
            V8_mul_ps(
                    DirectLaneAbsoluteBroadcast(coefficientZ), z));
}

FV_PACKET_INLINE V8I DirectLaneBoundedValueMask(V8F values) noexcept {
    const V8I magnitude = V8_and_si256(
            V8_castps_si256(values),
            V8_set1_epi32(0x7fffffff));
    const V8I exponent = V8_srli_epi32(magnitude, 23);
    const V8I zero = V8_cmpeq_epi32(
            magnitude, V8_setzero_si256());
    const V8I atLeastMinimum = V8_cmpgt_epi32(
            exponent, V8_set1_epi32(66));
    const V8I atMostMaximum = V8_cmpgt_epi32(
            V8_set1_epi32(188), exponent);
    return V8_or_si256(
            zero,
            V8_and_si256(atLeastMinimum, atMostMaximum));
}

FV_PACKET_INLINE bool DirectLaneBoxValuesAreBounded(
        V8F centerX,
        V8F centerY,
        V8F centerZ,
        V8F halfX,
        V8F halfY,
        V8F halfZ) noexcept {
    V8I bounded = DirectLaneBoundedValueMask(centerX);
    bounded = V8_and_si256(
            bounded, DirectLaneBoundedValueMask(centerY));
    bounded = V8_and_si256(
            bounded, DirectLaneBoundedValueMask(centerZ));
    bounded = V8_and_si256(
            bounded, DirectLaneBoundedValueMask(halfX));
    bounded = V8_and_si256(
            bounded, DirectLaneBoundedValueMask(halfY));
    bounded = V8_and_si256(
            bounded, DirectLaneBoundedValueMask(halfZ));
    return V8_movemask_epi8(bounded) == -1;
}

// Four floats at each of eight places, by place.
FV_PACKET_INLINE void DirectLaneTranspose(
        const std::array<const float *, EllipsoidPacketWidth> &places,
        V8F (&values)[4u]) noexcept {
    __m128 low[4u];
    __m128 high[4u];
    for (std::size_t index = 0u; index < 4u; ++index) {
        low[index] = _mm_loadu_ps(places[index]);
        high[index] = _mm_loadu_ps(places[index + 4u]);
    }
    _MM_TRANSPOSE4_PS(low[0u], low[1u], low[2u], low[3u]);
    _MM_TRANSPOSE4_PS(high[0u], high[1u], high[2u], high[3u]);
    for (std::size_t index = 0u; index < 4u; ++index) {
        values[index] = V8_join_ps(low[index], high[index]);
    }
}

// The boxes of the star's lanes in the world; false if the packed arithmetic
// may leave another floating status than the ordinary one.
FV_DIRECT_LANE_TARGET
bool DirectLaneStarBoundsPacked(
        const GmIso4 &rootLocation,
        const OptimizedCpuMovingEllipsoidPacketPlan &movingPlan,
        forevervalidator::simulation::OptimizedCpuStaticBoundsPacket8
                *bounds) noexcept {
    const auto *planLanes = movingPlan.LaneData();
    std::array<const float *, EllipsoidPacketWidth> places;
    for (std::size_t laneIndex = 0u;
         laneIndex < EllipsoidPacketWidth;
         ++laneIndex) {
        places[laneIndex] = reinterpret_cast<const float *>(
                &planLanes[laneIndex].tree->Box());
    }
    // The center, then the half extents.
    static_assert(sizeof(GmBoxAligned) == 6u * sizeof(float));
    V8F first[4u];
    V8F last[4u];
    DirectLaneTranspose(places, first);
    for (const float *&place : places) {
        place += 2;
    }
    DirectLaneTranspose(places, last);
    const V8F centerX = first[0u];
    const V8F centerY = first[1u];
    const V8F centerZ = first[2u];
    const V8F halfX = first[3u];
    const V8F halfY = last[2u];
    const V8F halfZ = last[3u];
    if (!DirectLaneBoxValuesAreBounded(
                centerX,
                centerY,
                centerZ,
                halfX,
                halfY,
                halfZ)) {
        return false;
    }
    const GmMat3 &rotation = rootLocation.rotation;

    V8F transformedCenterX = DirectLaneDot3(
            centerX, centerY, centerZ,
            rotation.basisX.x, rotation.basisY.x, rotation.basisZ.x);
    V8F transformedCenterY = DirectLaneDot3(
            centerX, centerY, centerZ,
            rotation.basisX.y, rotation.basisY.y, rotation.basisZ.y);
    V8F transformedCenterZ = DirectLaneDot3(
            centerX, centerY, centerZ,
            rotation.basisX.z, rotation.basisY.z, rotation.basisZ.z);
    transformedCenterX = V8_add_ps(
            transformedCenterX,
            V8_set1_ps(rootLocation.translation.x));
    transformedCenterY = V8_add_ps(
            transformedCenterY,
            V8_set1_ps(rootLocation.translation.y));
    transformedCenterZ = V8_add_ps(
            transformedCenterZ,
            V8_set1_ps(rootLocation.translation.z));
    const V8F transformedHalfX = DirectLaneAbsoluteDot3(
            halfX, halfY, halfZ,
            rotation.basisX.x, rotation.basisY.x, rotation.basisZ.x);
    const V8F transformedHalfY = DirectLaneAbsoluteDot3(
            halfX, halfY, halfZ,
            rotation.basisX.y, rotation.basisY.y, rotation.basisZ.y);
    const V8F transformedHalfZ = DirectLaneAbsoluteDot3(
            halfX, halfY, halfZ,
            rotation.basisX.z, rotation.basisY.z, rotation.basisZ.z);

    V8_store_ps(bounds->centerX, transformedCenterX);
    V8_store_ps(bounds->centerY, transformedCenterY);
    V8_store_ps(bounds->centerZ, transformedCenterZ);
    V8_store_ps(bounds->extentX, transformedHalfX);
    V8_store_ps(bounds->extentY, transformedHalfY);
    V8_store_ps(bounds->extentZ, transformedHalfZ);
    return true;
}

// The places and the radii of the star's ellipsoids: what the mesh packet
// needs before it makes contacts. The buffers and materials are left out.
FV_DIRECT_LANE_TARGET
void PrepareDirectLaneStarPacked(
        const GmIso4 &rootLocation,
        const OptimizedCpuMovingEllipsoidPacketPlan &movingPlan,
        OptimizedCpuPreparedEllipsoidMeshPacket *prepared) noexcept {
    const auto *planNodes = movingPlan.NodeData();
    const auto *planLanes = movingPlan.LaneData();
    std::array<const float *, EllipsoidPacketWidth> places;
    std::array<const GmVec3 *, EllipsoidPacketWidth> radii;
    std::uint32_t rootMask = 0u;
    for (std::size_t laneIndex = 0u;
         laneIndex < EllipsoidPacketWidth;
         ++laneIndex) {
        const OptimizedCpuMovingEllipsoidPacketPlan::Node &node =
                planNodes[laneIndex + 1u];
        places[laneIndex] = reinterpret_cast<const float *>(
                node.usesLocalTransform ? &node.tree->LocalIso()
                                        : &rootLocation);
        if (!node.usesLocalTransform) {
            rootMask |= 1u << laneIndex;
        }
        radii[laneIndex] = &static_cast<const GmSurfEllipsoid &>(
                *planLanes[laneIndex].surface->Geometry()).radii;
    }
    static_assert(sizeof(GmIso4) == 12u * sizeof(float));
    V8F local[3u][4u];
    for (V8F (&values)[4u] : local) {
        DirectLaneTranspose(places, values);
        for (const float *&place : places) {
            place += 4;
        }
    }

    const V8I bitValues = V8_setr_epi32(
            0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80);
    const V8F atRoot = V8_castsi256_ps(V8_cmpeq_epi32(
            V8_and_si256(V8_set1_epi32(static_cast<int>(rootMask)), bitValues),
            bitValues));
    // The local transform and then the root's, or the root's alone.
    const GmMat3 &rotation = rootLocation.rotation;
    const GmVec3 *const rootBases[4u] = {
        &rotation.basisX, &rotation.basisY, &rotation.basisZ,
        &rootLocation.translation};
    OptimizedCpuPacketFloatLanes *const world[4u][3u] = {
        {&prepared->worldXx, &prepared->worldYx, &prepared->worldZx},
        {&prepared->worldXy, &prepared->worldYy, &prepared->worldZy},
        {&prepared->worldXz, &prepared->worldYz, &prepared->worldZz},
        {&prepared->worldTx, &prepared->worldTy, &prepared->worldTz},
    };
    for (std::size_t basis = 0u; basis < 4u; ++basis) {
        const V8F x = local[basis * 3u / 4u][basis * 3u % 4u];
        const V8F y = local[(basis * 3u + 1u) / 4u][(basis * 3u + 1u) % 4u];
        const V8F z = local[(basis * 3u + 2u) / 4u][(basis * 3u + 2u) % 4u];
        V8F worldX = DirectLaneDot3(
                x, y, z,
                rotation.basisX.x, rotation.basisY.x, rotation.basisZ.x);
        V8F worldY = DirectLaneDot3(
                x, y, z,
                rotation.basisX.y, rotation.basisY.y, rotation.basisZ.y);
        V8F worldZ = DirectLaneDot3(
                x, y, z,
                rotation.basisX.z, rotation.basisY.z, rotation.basisZ.z);
        if (basis == 3u) {
            worldX = V8_add_ps(worldX, V8_set1_ps(rootBases[3u]->x));
            worldY = V8_add_ps(worldY, V8_set1_ps(rootBases[3u]->y));
            worldZ = V8_add_ps(worldZ, V8_set1_ps(rootBases[3u]->z));
        }
        const GmVec3 &root = *rootBases[basis];
        V8_store_ps(world[basis][0u]->values.data(),
                    V8_blendv_ps(worldX, V8_set1_ps(root.x), atRoot));
        V8_store_ps(world[basis][1u]->values.data(),
                    V8_blendv_ps(worldY, V8_set1_ps(root.y), atRoot));
        V8_store_ps(world[basis][2u]->values.data(),
                    V8_blendv_ps(worldZ, V8_set1_ps(root.z), atRoot));
    }

    const V8F one = V8_set1_ps(1.0f);
#define FV_DIRECT_LANE_RADII(axis) \
    V8_join_ps(_mm_setr_ps(radii[0u]->axis, radii[1u]->axis, \
                           radii[2u]->axis, radii[3u]->axis), \
               _mm_setr_ps(radii[4u]->axis, radii[5u]->axis, \
                           radii[6u]->axis, radii[7u]->axis))
    const V8F radiiX = FV_DIRECT_LANE_RADII(x);
    const V8F radiiY = FV_DIRECT_LANE_RADII(y);
    const V8F radiiZ = FV_DIRECT_LANE_RADII(z);
#undef FV_DIRECT_LANE_RADII
    V8_store_ps(prepared->radiiX.values.data(), radiiX);
    V8_store_ps(prepared->radiiY.values.data(), radiiY);
    V8_store_ps(prepared->radiiZ.values.data(), radiiZ);
    V8_store_ps(prepared->inverseRadiiX.values.data(), V8_div_ps(one, radiiX));
    V8_store_ps(prepared->inverseRadiiY.values.data(), V8_div_ps(one, radiiY));
    V8_store_ps(prepared->inverseRadiiZ.values.data(), V8_div_ps(one, radiiZ));
    prepared->laneCount = EllipsoidPacketWidth;
    prepared->preparedMask = 0xffu;
}

FV_DIRECT_LANE_TARGET
std::size_t CollectDirectLaneStarTraversalLanesPacked(
        const GmIso4 &rootLocation,
        const OptimizedCpuMovingEllipsoidPacketPlan &movingPlan,
        EllipsoidPacketTraversalLanes *lanes) {
    const auto *planNodes = movingPlan.NodeData();
    const auto *planLanes = movingPlan.LaneData();
    forevervalidator::simulation::OptimizedCpuStaticBoundsPacket8 packed;
    if (!DirectLaneStarBoundsPacked(rootLocation, movingPlan, &packed)) {
        return 0u;
    }
    for (std::size_t laneIndex = 0u;
         laneIndex < EllipsoidPacketWidth;
         ++laneIndex) {
        const OptimizedCpuMovingEllipsoidPacketPlan::Lane &planLane =
                planLanes[laneIndex];
        const OptimizedCpuMovingEllipsoidPacketPlan::Node &node =
                planNodes[laneIndex + 1u];
        GmIso4 location = node.usesLocalTransform
                ? node.tree->LocalIso()
                : rootLocation;
        if (node.usesLocalTransform) {
            location.Mult(rootLocation);
        }
        const GmBoxAligned bounds = {
            {
                packed.centerX[laneIndex],
                packed.centerY[laneIndex],
                packed.centerZ[laneIndex],
            },
            {
                packed.extentX[laneIndex],
                packed.extentY[laneIndex],
                packed.extentZ[laneIndex],
            },
        };
        lanes->ConstructAt(
                laneIndex,
                planLane.tree,
                planLane.surface,
                location,
                bounds,
                planLane.temporalSlotOrdinal);
    }
    return EllipsoidPacketWidth;
}
