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
    const V8F a = V8_loadu2_ps(places[0u], places[4u]);
    const V8F b = V8_loadu2_ps(places[1u], places[5u]);
    const V8F c = V8_loadu2_ps(places[2u], places[6u]);
    const V8F d = V8_loadu2_ps(places[3u], places[7u]);
    const V8F lowAb = V8_unpacklo_ps(a, b);
    const V8F lowCd = V8_unpacklo_ps(c, d);
    const V8F highAb = V8_unpackhi_ps(a, b);
    const V8F highCd = V8_unpackhi_ps(c, d);
    values[0u] = V8_movelh_ps(lowAb, lowCd);
    values[1u] = V8_movehl_ps(lowAb, lowCd);
    values[2u] = V8_movelh_ps(highAb, highCd);
    values[3u] = V8_movehl_ps(highAb, highCd);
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
