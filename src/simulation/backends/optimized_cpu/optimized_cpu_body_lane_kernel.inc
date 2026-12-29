// The lanes of a car that has a body with shapes of its own, for one instruction
// set: included by optimized_cpu_cached_collision_detection.cpp once per set,
// after the kernel of the direct-lane star, whose functions it uses.

// A column, or the translation, of each lane's parent.
FV_PACKET_INLINE V8F BodyLaneParent(const OptimizedCpuCarParents &parents,
                                    V8F belowBody,
                                    std::size_t column,
                                    std::size_t axis) noexcept {
    return V8_blendv_ps(V8_set1_ps(parents.root[column][axis]),
                        V8_set1_ps(parents.body[column][axis]),
                        belowBody);
}

// The places of the lanes, each its local one and then the body's or the
// root's. False if the shapes are no longer turned against each other, or the
// body's no longer placed, as they were measured.
FV_DIRECT_LANE_TARGET
bool PlaceBodyLanesPacked(
        const OptimizedCpuCarParents &parents,
        const OptimizedCpuCarLayout &layout,
        OptimizedCpuPreparedEllipsoidMeshPacket *prepared) noexcept {
    std::array<const float *, EllipsoidPacketWidth> places;
    for (std::size_t lane = 0u; lane < EllipsoidPacketWidth; ++lane) {
        places[lane] = reinterpret_cast<const float *>(layout.places[lane]);
    }
    static_assert(sizeof(GmIso4) == 12u * sizeof(float));
    V8F local[3u][4u];
    for (V8F (&values)[4u] : local) {
        DirectLaneTranspose(places, values);
        for (const float *&place : places) {
            place += 4;
        }
    }

    const V8F belowBody = V8_load_ps(
            reinterpret_cast<const float *>(layout.belowBody.data()));
    V8I difference = V8_setzero_si256();
    for (std::size_t value = 0u; value < 12u; ++value) {
        V8F changed = V8_xor_ps(local[value / 4u][value % 4u],
                                V8_load_ps(layout.measured[value].values.data()));
        if (value >= 9u) {
            // The wheels go up and down.
            changed = V8_and_ps(changed, belowBody);
        }
        difference = V8_or_si256(difference, V8_castps_si256(changed));
    }

    OptimizedCpuPacketFloatLanes *const world[3u][4u] = {
        {&prepared->worldXx, &prepared->worldXy, &prepared->worldXz,
         &prepared->worldTx},
        {&prepared->worldYx, &prepared->worldYy, &prepared->worldYz,
         &prepared->worldTy},
        {&prepared->worldZx, &prepared->worldZy, &prepared->worldZz,
         &prepared->worldTz},
    };
    for (std::size_t axis = 0u; axis < 3u; ++axis) {
        const V8F x = BodyLaneParent(parents, belowBody, 0u, axis);
        const V8F y = BodyLaneParent(parents, belowBody, 1u, axis);
        const V8F z = BodyLaneParent(parents, belowBody, 2u, axis);
        for (std::size_t basis = 0u; basis < 4u; ++basis) {
            const std::size_t first = basis * 3u;
            V8F value = V8_add_ps(
                    V8_add_ps(
                            V8_mul_ps(x, local[first / 4u][first % 4u]),
                            V8_mul_ps(y, local[(first + 1u) / 4u]
                                              [(first + 1u) % 4u])),
                    V8_mul_ps(z, local[(first + 2u) / 4u][(first + 2u) % 4u]));
            if (basis == 3u) {
                value = V8_add_ps(value, BodyLaneParent(parents, belowBody, 3u, axis));
            }
            V8_store_ps(world[axis][basis]->values.data(), value);
        }
    }
    return V8_movemask_epi8(
                   V8_cmpeq_epi32(difference, V8_setzero_si256())) == -1;
}

// The boxes of the lanes' trees in the world, as GetTransformedCollisionBox
// makes them. False if the packed arithmetic may leave another floating status
// than the ordinary one.
FV_DIRECT_LANE_TARGET
bool BodyLaneBoundsPacked(
        const OptimizedCpuCarParents &parents,
        const OptimizedCpuCarLayout &layout,
        forevervalidator::simulation::OptimizedCpuStaticBoundsPacket8
                *bounds) noexcept {
    std::array<const float *, EllipsoidPacketWidth> places;
    for (std::size_t lane = 0u; lane < EllipsoidPacketWidth; ++lane) {
        places[lane] = &layout.places[lane]->rotation.basisZ.z;
    }
    // The last value of the rotation, then the translation.
    V8F local[4u];
    DirectLaneTranspose(places, local);
    V8F centers[3u];
    V8F halves[3u];
    for (std::size_t axis = 0u; axis < 3u; ++axis) {
        centers[axis] = V8_add_ps(
                V8_load_ps(layout.turnedCenters[axis].values.data()),
                local[axis + 1u]);
        halves[axis] = V8_load_ps(layout.halfExtents[axis].values.data());
    }
    if (!DirectLaneBoxValuesAreBounded(centers[0u], centers[1u], centers[2u],
                                       halves[0u], halves[1u], halves[2u])) {
        return false;
    }
    const V8F belowBody = V8_load_ps(
            reinterpret_cast<const float *>(layout.belowBody.data()));
    const V8F positive = V8_castsi256_ps(V8_set1_epi32(0x7fffffff));
    V8F outCenters[3u];
    V8F outHalves[3u];
    for (std::size_t axis = 0u; axis < 3u; ++axis) {
        const V8F x = BodyLaneParent(parents, belowBody, 0u, axis);
        const V8F y = BodyLaneParent(parents, belowBody, 1u, axis);
        const V8F z = BodyLaneParent(parents, belowBody, 2u, axis);
        const V8F center = V8_add_ps(
                V8_add_ps(V8_mul_ps(x, centers[0u]),
                          V8_mul_ps(y, centers[1u])),
                V8_mul_ps(z, centers[2u]));
        outCenters[axis] = V8_add_ps(
                center, BodyLaneParent(parents, belowBody, 3u, axis));
        outHalves[axis] = V8_add_ps(
                V8_add_ps(V8_mul_ps(V8_and_ps(x, positive), halves[0u]),
                          V8_mul_ps(V8_and_ps(y, positive), halves[1u])),
                V8_mul_ps(V8_and_ps(z, positive), halves[2u]));
    }
    V8_store_ps(bounds->centerX, outCenters[0u]);
    V8_store_ps(bounds->centerY, outCenters[1u]);
    V8_store_ps(bounds->centerZ, outCenters[2u]);
    V8_store_ps(bounds->extentX, outHalves[0u]);
    V8_store_ps(bounds->extentY, outHalves[1u]);
    V8_store_ps(bounds->extentZ, outHalves[2u]);
    return true;
}
