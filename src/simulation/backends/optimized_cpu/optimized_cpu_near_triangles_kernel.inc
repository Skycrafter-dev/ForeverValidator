// The searches among the triangles around the car, for one instruction set:
// included by optimized_cpu_near_triangles.cpp once per set, in a namespace of
// its own, after the set's operations and FV_PACKET_INLINE / FV_PACKET_TARGET.

struct NearVector {
    V8F x;
    V8F y;
    V8F z;
};

FV_PACKET_INLINE V8F NearDot(const NearVector &left, const NearVector &right) {
    return V8_add_ps(
            V8_add_ps(V8_mul_ps(left.x, right.x), V8_mul_ps(left.y, right.y)),
            V8_mul_ps(left.z, right.z));
}

FV_PACKET_INLINE V8F NearAbs(V8F value) {
    return V8_andnot_ps(V8_set1_ps(-0.0f), value);
}

FV_PACKET_INLINE V8F NearLoad(const OptimizedCpuPacketFloatLanes &lanes) {
    return V8_load_ps(lanes.values.data());
}

FV_PACKET_INLINE void NearStore(V8F value, OptimizedCpuPacketFloatLanes *lanes) {
    V8_store_ps(lanes->values.data(), value);
}

FV_PACKET_INLINE float NearLowest(V8F values) {
    values = V8_min_ps(values, V8_permute2f128_ps(values, values, 0x01));
    values = V8_min_ps(values, V8_permute_ps(values, _MM_SHUFFLE(1, 0, 3, 2)));
    values = V8_min_ps(values, V8_permute_ps(values, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtss_f32(V8_castps256_ps128(values));
}

FV_PACKET_INLINE float NearHighest(V8F values) {
    values = V8_max_ps(values, V8_permute2f128_ps(values, values, 0x01));
    values = V8_max_ps(values, V8_permute_ps(values, _MM_SHUFFLE(1, 0, 3, 2)));
    values = V8_max_ps(values, V8_permute_ps(values, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtss_f32(V8_castps256_ps128(values));
}

FV_PACKET_TARGET std::size_t FindNearTriangles(
        const OptimizedCpuNearTriangleSet &set,
        const GmVec3 &minimum,
        const GmVec3 &maximum,
        u32 *triangleIndices) noexcept {
    const V8F minimumX = V8_set1_ps(minimum.x);
    const V8F minimumY = V8_set1_ps(minimum.y);
    const V8F minimumZ = V8_set1_ps(minimum.z);
    const V8F maximumX = V8_set1_ps(maximum.x);
    const V8F maximumY = V8_set1_ps(maximum.y);
    const V8F maximumZ = V8_set1_ps(maximum.z);
    const OptimizedCpuNearBoxes8 *boxes = set.Boxes();
    const std::size_t count = set.Size();
    std::size_t found = 0u;
    for (std::size_t first = 0u; first < count; first += 8u, ++boxes) {
        const V8F x = V8_and_ps(
                V8_cmp_ps(V8_load_ps(boxes->minimumX.data()), maximumX,
                          _CMP_LE_OQ),
                V8_cmp_ps(minimumX, V8_load_ps(boxes->maximumX.data()),
                          _CMP_LE_OQ));
        const V8F y = V8_and_ps(
                V8_cmp_ps(V8_load_ps(boxes->minimumY.data()), maximumY,
                          _CMP_LE_OQ),
                V8_cmp_ps(minimumY, V8_load_ps(boxes->maximumY.data()),
                          _CMP_LE_OQ));
        const V8F z = V8_and_ps(
                V8_cmp_ps(V8_load_ps(boxes->minimumZ.data()), maximumZ,
                          _CMP_LE_OQ),
                V8_cmp_ps(minimumZ, V8_load_ps(boxes->maximumZ.data()),
                          _CMP_LE_OQ));
        const std::uint32_t bits = static_cast<std::uint32_t>(
                V8_movemask_ps(V8_and_ps(V8_and_ps(x, y), z)));
        const std::uint8_t *const lanes = OptimizedCpuPacketLanesOf.lanes[bits];
        for (std::size_t lane = 0u; lane < 8u; ++lane) {
            triangleIndices[found + lane] =
                    static_cast<u32>(first) + lanes[lane];
        }
        found += OptimizedCpuPacketLanesOf.counts[bits];
    }
    return found;
}

FV_PACKET_TARGET bool PrepareNearLanes(
        const OptimizedCpuPreparedEllipsoidMeshPacket &prepared,
        OptimizedCpuNearLanes *lanes) noexcept {
    const NearVector axes[3u] = {
        {NearLoad(prepared.worldXx), NearLoad(prepared.worldYx), NearLoad(prepared.worldZx)},
        {NearLoad(prepared.worldXy), NearLoad(prepared.worldYy), NearLoad(prepared.worldZy)},
        {NearLoad(prepared.worldXz), NearLoad(prepared.worldYz), NearLoad(prepared.worldZz)},
    };
    const V8F one = V8_set1_ps(1.0f);
    V8F skew = NearAbs(V8_sub_ps(NearDot(axes[0u], axes[0u]), one));
    skew = V8_max_ps(NearAbs(V8_sub_ps(NearDot(axes[1u], axes[1u]), one)), skew);
    skew = V8_max_ps(NearAbs(V8_sub_ps(NearDot(axes[2u], axes[2u]), one)), skew);
    skew = V8_max_ps(NearAbs(NearDot(axes[0u], axes[1u])), skew);
    skew = V8_max_ps(NearAbs(NearDot(axes[0u], axes[2u])), skew);
    skew = V8_max_ps(NearAbs(NearDot(axes[1u], axes[2u])), skew);
    if (V8_movemask_ps(V8_cmp_ps(
                skew, V8_set1_ps(OptimizedCpuNearRotationTolerance),
                _CMP_LT_OQ)) != 0xff) {
        return false;
    }

    const V8F radii[3u] = {
        NearLoad(prepared.radiiX),
        NearLoad(prepared.radiiY),
        NearLoad(prepared.radiiZ),
    };
    NearVector squares = {V8_setzero_ps(), V8_setzero_ps(), V8_setzero_ps()};
    for (std::size_t axis = 0u; axis < 3u; ++axis) {
        const NearVector half = {
            V8_mul_ps(axes[axis].x, radii[axis]),
            V8_mul_ps(axes[axis].y, radii[axis]),
            V8_mul_ps(axes[axis].z, radii[axis]),
        };
        squares.x = V8_add_ps(squares.x, V8_mul_ps(half.x, half.x));
        squares.y = V8_add_ps(squares.y, V8_mul_ps(half.y, half.y));
        squares.z = V8_add_ps(squares.z, V8_mul_ps(half.z, half.z));
        NearStore(half.x, &lanes->axes[axis][0u]);
        NearStore(half.y, &lanes->axes[axis][1u]);
        NearStore(half.z, &lanes->axes[axis][2u]);
    }
    const V8F centers[3u] = {
        NearLoad(prepared.worldTx),
        NearLoad(prepared.worldTy),
        NearLoad(prepared.worldTz),
    };
    const V8F extents[3u] = {
        V8_sqrt_ps(squares.x), V8_sqrt_ps(squares.y), V8_sqrt_ps(squares.z)};
    float lowest[3u];
    float highest[3u];
    for (std::size_t axis = 0u; axis < 3u; ++axis) {
        const V8F minimum = V8_sub_ps(centers[axis], extents[axis]);
        const V8F maximum = V8_add_ps(centers[axis], extents[axis]);
        NearStore(minimum, &lanes->minimum[axis]);
        NearStore(maximum, &lanes->maximum[axis]);
        lowest[axis] = NearLowest(minimum);
        highest[axis] = NearHighest(maximum);
    }
    lanes->minimumOfAll = {lowest[0u], lowest[1u], lowest[2u]};
    lanes->maximumOfAll = {highest[0u], highest[1u], highest[2u]};
    lanes->boxReach = 0.0f;
    return true;
}

FV_PACKET_TARGET std::size_t FindNearContacts(
        const OptimizedCpuNearTriangleSet &set,
        const OptimizedCpuPreparedEllipsoidMeshPacket &prepared,
        const OptimizedCpuNearLanes &lanes,
        u32 *triangleIndices,
        OptimizedCpuPacketTriangle *contacts) noexcept {
    const std::size_t triangleCount = FindNearTriangles(
            set, lanes.minimumOfAll, lanes.maximumOfAll, triangleIndices);
    if (triangleCount == 0u) {
        return 0u;
    }
    const NearVector axisX = {
        NearLoad(lanes.axes[0u][0u]), NearLoad(lanes.axes[0u][1u]), NearLoad(lanes.axes[0u][2u])};
    const NearVector axisY = {
        NearLoad(lanes.axes[1u][0u]), NearLoad(lanes.axes[1u][1u]), NearLoad(lanes.axes[1u][2u])};
    const NearVector axisZ = {
        NearLoad(lanes.axes[2u][0u]), NearLoad(lanes.axes[2u][1u]), NearLoad(lanes.axes[2u][2u])};
    const NearVector center = {
        NearLoad(prepared.worldTx), NearLoad(prepared.worldTy), NearLoad(prepared.worldTz)};
    const NearVector minimum = {
        NearLoad(lanes.minimum[0u]), NearLoad(lanes.minimum[1u]), NearLoad(lanes.minimum[2u])};
    const NearVector maximum = {
        NearLoad(lanes.maximum[0u]), NearLoad(lanes.maximum[1u]), NearLoad(lanes.maximum[2u])};
    const OptimizedCpuNearTriangle *const triangles = set.Triangles();

    std::size_t found = 0u;
    for (std::size_t index = 0u; index < triangleCount; ++index) {
        const OptimizedCpuNearTriangle &triangle =
                triangles[triangleIndices[index]];
        const V8F x = V8_and_ps(
                V8_cmp_ps(V8_set1_ps(triangle.minimum.x), maximum.x, _CMP_LE_OQ),
                V8_cmp_ps(minimum.x, V8_set1_ps(triangle.maximum.x), _CMP_LE_OQ));
        const V8F y = V8_and_ps(
                V8_cmp_ps(V8_set1_ps(triangle.minimum.y), maximum.y, _CMP_LE_OQ),
                V8_cmp_ps(minimum.y, V8_set1_ps(triangle.maximum.y), _CMP_LE_OQ));
        const V8F z = V8_and_ps(
                V8_cmp_ps(V8_set1_ps(triangle.minimum.z), maximum.z, _CMP_LE_OQ),
                V8_cmp_ps(minimum.z, V8_set1_ps(triangle.maximum.z), _CMP_LE_OQ));
        const V8F overlap = V8_and_ps(V8_and_ps(x, y), z);

        // In front of the plane, and no farther than the ellipsoid reaches.
        const NearVector normal = {
            V8_set1_ps(triangle.normal.x),
            V8_set1_ps(triangle.normal.y),
            V8_set1_ps(triangle.normal.z),
        };
        const V8F height = V8_sub_ps(
                NearDot(normal, center), V8_set1_ps(triangle.distance));
        const V8F margin = V8_set1_ps(triangle.margin);
        const NearVector reach = {
            NearDot(normal, axisX), NearDot(normal, axisY), NearDot(normal, axisZ)};
        const V8F gap = V8_max_ps(V8_sub_ps(height, margin), V8_setzero_ps());
        const V8F touches = V8_and_ps(
                V8_cmp_ps(V8_sub_ps(V8_setzero_ps(), margin), height,
                          _CMP_LE_OQ),
                V8_cmp_ps(V8_mul_ps(gap, gap), NearDot(reach, reach),
                          _CMP_LE_OQ));
        const std::uint32_t laneMask = static_cast<std::uint32_t>(
                V8_movemask_ps(V8_and_ps(overlap, touches)));
        contacts[found] = {
            triangle.recordIndex, triangle.cellIndex, laneMask};
        found += laneMask != 0u ? 1u : 0u;
    }
    return found;
}
