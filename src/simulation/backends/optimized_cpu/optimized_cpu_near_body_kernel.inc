// The lanes of a car that has a body with shapes of its own, where none of the
// shapes is turned against the car, for one instruction set: included by
// optimized_cpu_near_triangles.cpp once per set, after the kernel of the
// searches, whose functions it uses.

// Whether the eight values begin a rotation that turns nothing: all bits zero in
// the lanes where they do.
FV_PACKET_INLINE V8F NearFromStraight(const GmIso4 &place) {
    const V8F straight = V8_castsi256_ps(V8_setr_epi32(
            0x3f800000, 0, 0, 0, 0x3f800000, 0, 0, 0));
    return V8_xor_ps(V8_loadu_ps(&place.rotation.basisX.x), straight);
}

// Looks where the shapes are in their parents' spaces. False if one is turned or
// one of the body's has moved in it.
FV_PACKET_TARGET bool LookAtNearBody(OptimizedCpuNearBody *body) noexcept {
    static_assert(sizeof(GmIso4) == 12u * sizeof(float));
    V8F changes = NearFromStraight(*body->body);
    __m128 rows[8u];
    for (std::size_t lane = 0u; lane < 8u; ++lane) {
        changes = V8_or_ps(changes, NearFromStraight(*body->places[lane]));
        rows[lane] = _mm_loadu_ps(
                &body->places[lane]->rotation.basisX.x + 8u);
    }
    // The last value of the turns, and the lanes' ways.
    V8F last[4u];
    NearTranspose(rows, last);
    const V8F one = V8_set1_ps(1.0f);
    changes = V8_or_ps(
            changes,
            V8_or_ps(V8_xor_ps(last[0u], one),
                     V8_xor_ps(V8_set1_ps(body->body->rotation.basisZ.z), one)));
    // The wheels go up and down.
    changes = V8_or_ps(
            changes,
            V8_and_ps(
                    V8_load_ps(reinterpret_cast<const float *>(
                            body->belowBody.data())),
                    V8_or_ps(V8_xor_ps(last[1u], NearLoad(body->ways[0u])),
                             V8_or_ps(V8_xor_ps(last[2u],
                                                NearLoad(body->ways[1u])),
                                      V8_xor_ps(last[3u],
                                                NearLoad(body->ways[2u]))))));
    if (V8_movemask_epi8(V8_cmpeq_epi32(V8_castps_si256(changes),
                                        V8_setzero_si256())) != -1) {
        return false;
    }
    NearStore(last[1u], &body->ways[0u]);
    NearStore(last[2u], &body->ways[1u]);
    NearStore(last[3u], &body->ways[2u]);
    return true;
}

// A lane's axes are the root's, one of which times 1 and the others times 0: with
// no zero among their values and all of them finite, those are the same bits. The
// same goes for the body's axes. So each lane only moves its own way along the
// root's axes, from where its parent is.
FV_PACKET_TARGET bool PlaceNearBody(
        OptimizedCpuNearBody *body,
        const OptimizedCpuNearStarPlace &place,
        OptimizedCpuPreparedEllipsoidMeshPacket *prepared,
        OptimizedCpuNearLanes *lanes) noexcept {
    const __m128 columns[4u] = {
        _mm_load_ps(place.axes), _mm_load_ps(place.axes + 4u),
        _mm_load_ps(place.axes + 8u), _mm_load_ps(place.origin)};
    const __m128 zero = _mm_setzero_ps();
    const int zeros = _mm_movemask_ps(_mm_or_ps(
            _mm_or_ps(_mm_cmpeq_ps(columns[0u], zero),
                      _mm_cmpeq_ps(columns[1u], zero)),
            _mm_cmpeq_ps(columns[2u], zero)));
    // By the world's axis.
    NearThree rootRows = {columns[0u], columns[1u], columns[2u]};
    __m128 unused = zero;
    _MM_TRANSPOSE4_PS(rootRows.x, rootRows.y, rootRows.z, unused);
    if ((zeros & 0x7) != 0 || !NearIsRotation(rootRows) ||
        (place.lastHeights == nullptr && !LookAtNearBody(body))) {
        return false;
    }
    const V8F belowBody = V8_load_ps(
            reinterpret_cast<const float *>(body->belowBody.data()));
    NearVector ways = {NearLoad(body->ways[0u]), NearLoad(body->ways[1u]),
                       NearLoad(body->ways[2u])};
    if (place.lastHeights != nullptr) {
        const __m128 heights = _mm_load_ps(place.lastHeights);
        ways.y = V8_blendv_ps(
                V8_pick_ps(V8_join_ps(heights, heights),
                           V8_castps_si256(V8_load_ps(
                                   reinterpret_cast<const float *>(
                                           body->heights.data())))),
                ways.y, belowBody);
    }

    const NearVector axes[3u] = {NearColumn(place.axes),
                                 NearColumn(place.axes + 4u),
                                 NearColumn(place.axes + 8u)};
    NearStore(axes[0u].x, &prepared->worldXx);
    NearStore(axes[0u].y, &prepared->worldYx);
    NearStore(axes[0u].z, &prepared->worldZx);
    NearStore(axes[1u].x, &prepared->worldXy);
    NearStore(axes[1u].y, &prepared->worldYy);
    NearStore(axes[1u].z, &prepared->worldZy);
    NearStore(axes[2u].x, &prepared->worldXz);
    NearStore(axes[2u].y, &prepared->worldYz);
    NearStore(axes[2u].z, &prepared->worldZz);

    const GmVec3 &bodyWay = body->body->translation;
    alignas(16) std::array<float, 4u> bodyOrigin;
    _mm_store_ps(
            bodyOrigin.data(),
            _mm_add_ps(
                    _mm_add_ps(
                            _mm_add_ps(_mm_mul_ps(columns[0u],
                                                  _mm_set1_ps(bodyWay.x)),
                                       _mm_mul_ps(columns[1u],
                                                  _mm_set1_ps(bodyWay.y))),
                            _mm_mul_ps(columns[2u], _mm_set1_ps(bodyWay.z))),
                    columns[3u]));
    const NearVector ofRoot = NearColumn(place.origin);
    const NearVector ofBody = NearColumn(bodyOrigin.data());
    NearVector centers = NearTurned(ways, axes);
    centers = {
        V8_add_ps(centers.x, V8_blendv_ps(ofRoot.x, ofBody.x, belowBody)),
        V8_add_ps(centers.y, V8_blendv_ps(ofRoot.y, ofBody.y, belowBody)),
        V8_add_ps(centers.z, V8_blendv_ps(ofRoot.z, ofBody.z, belowBody))};
    NearStore(centers.x, &prepared->worldTx);
    NearStore(centers.y, &prepared->worldTy);
    NearStore(centers.z, &prepared->worldTz);
    NearSetLanes(*prepared, axes, centers, lanes);
    // In one with maximumOfAll, as the two are read next.
    _mm_store_ps(&lanes->maximumOfAll.x,
                 _mm_or_ps(_mm_load_ps(&lanes->maximumOfAll.x),
                           _mm_setr_ps(0.0f, 0.0f, 0.0f, body->boxReach)));
    return true;
}
