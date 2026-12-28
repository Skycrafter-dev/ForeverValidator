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

FV_PACKET_INLINE NearVector NearBroadcast(const GmVec3 &value) {
    return {V8_set1_ps(value.x), V8_set1_ps(value.y), V8_set1_ps(value.z)};
}

// How far the points are in front of a plane.
FV_PACKET_INLINE V8F NearHeight(
        const GmVec3 &normal, float distance, const NearVector &points) {
    return V8_sub_ps(
            NearDot(NearBroadcast(normal), points), V8_set1_ps(distance));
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
    using Set = OptimizedCpuNearTriangleSet;
    const float *const lowX = set.Values(Set::MinimumX);
    const float *const lowY = set.Values(Set::MinimumY);
    const float *const lowZ = set.Values(Set::MinimumZ);
    const float *const highX = set.Values(Set::MaximumX);
    const float *const highY = set.Values(Set::MaximumY);
    const float *const highZ = set.Values(Set::MaximumZ);
    const std::size_t count = set.Size();
    std::size_t found = 0u;
    for (std::size_t first = 0u; first < count; first += 8u) {
        const V8F x = V8_and_ps(
                V8_cmp_ps(V8_load_ps(lowX + first), maximumX,
                          _CMP_LE_OQ),
                V8_cmp_ps(minimumX, V8_load_ps(highX + first),
                          _CMP_LE_OQ));
        const V8F y = V8_and_ps(
                V8_cmp_ps(V8_load_ps(lowY + first), maximumY,
                          _CMP_LE_OQ),
                V8_cmp_ps(minimumY, V8_load_ps(highY + first),
                          _CMP_LE_OQ));
        const V8F z = V8_and_ps(
                V8_cmp_ps(V8_load_ps(lowZ + first), maximumZ,
                          _CMP_LE_OQ),
                V8_cmp_ps(minimumZ, V8_load_ps(highZ + first),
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

// The lanes of the group whose boxes meet the query: those that no axis keeps
// apart, as the collision itself tests a mesh's cells.
FV_PACKET_INLINE std::uint32_t NearGroupLanes(
        const OptimizedCpuNearBoxGroup &group,
        const NearVector &center,
        const NearVector &halfExtents) {
    const V8F x = V8_cmp_ps(
            V8_add_ps(V8_load_ps(group.halfExtents[0u].data()), halfExtents.x),
            NearAbs(V8_sub_ps(V8_load_ps(group.centers[0u].data()), center.x)),
            _CMP_LT_OQ);
    const V8F y = V8_cmp_ps(
            V8_add_ps(V8_load_ps(group.halfExtents[1u].data()), halfExtents.y),
            NearAbs(V8_sub_ps(V8_load_ps(group.centers[1u].data()), center.y)),
            _CMP_LT_OQ);
    const V8F z = V8_cmp_ps(
            V8_add_ps(V8_load_ps(group.halfExtents[2u].data()), halfExtents.z),
            NearAbs(V8_sub_ps(V8_load_ps(group.centers[2u].data()), center.z)),
            _CMP_LT_OQ);
    return static_cast<std::uint32_t>(
            V8_movemask_ps(V8_or_ps(V8_or_ps(x, y), z))) ^ 0xffu;
}

// FindOptimizedCpuNearBoxes, with twice MostInLevel() + 8 places for numbers.
FV_PACKET_TARGET std::size_t FindNearBoxes(
        const OptimizedCpuNearBoxTree &tree,
        const GmBoxAligned &query,
        const GmVec3 &needleHalfExtents,
        const OptimizedCpuNearBoxTargets &targets,
        u32 *numbers) noexcept {
    const NearVector center = NearBroadcast(query.center);
    const NearVector half = NearBroadcast(query.halfExtents);
    const NearVector halfForNeedles = NearBroadcast(needleHalfExtents);
    const OptimizedCpuNearBoxGroup *const groups = tree.Groups();
    // Each level takes the numbers of one half to the other; the last one
    // leaves them in the first.
    u32 *const second = numbers + tree.MostInLevel() + 8u;
    u32 *found = tree.LevelCount() % 2u == 0u ? numbers : second;
    u32 *next = tree.LevelCount() % 2u == 0u ? second : numbers;
    std::size_t count = tree.OutermostCount();
    for (std::size_t index = 0u; index < count; ++index) {
        found[index] = tree.FirstOutermost() + static_cast<u32>(index);
    }
    for (u32 level = tree.LevelCount(); level-- > 0u;) {
        std::size_t nextCount = 0u;
        for (std::size_t index = 0u; index < count; ++index) {
            const OptimizedCpuNearBoxGroup &group = groups[found[index]];
            std::uint32_t bits = NearGroupLanes(group, center, half);
            if (group.needleLanes != 0u) {
                bits |= NearGroupLanes(group, center, halfForNeedles) &
                        group.needleLanes;
            }
            bits &= group.lanes;
            const std::uint8_t *const lanes =
                    OptimizedCpuPacketLanesOf.lanes[bits];
            for (std::size_t lane = 0u; lane < 8u; ++lane) {
                next[nextCount + lane] = group.first + lanes[lane];
            }
            nextCount += OptimizedCpuPacketLanesOf.counts[bits];
        }
        const OptimizedCpuNearBoxTargets ahead = level == 0u
                ? targets
                : OptimizedCpuNearBoxTargets{groups, sizeof(*groups)};
        for (std::size_t index = 0u; index < nextCount; ++index) {
            for (std::size_t offset = 0u; offset < ahead.size; offset += 64u) {
                _mm_prefetch(static_cast<const char *>(ahead.place) +
                                     next[index] * ahead.size + offset,
                             _MM_HINT_T0);
            }
        }
        count = nextCount;
        std::swap(found, next);
    }
    return count;
}

// Turns these triangles of a mesh into the world's space, eight at once, and
// adds those that meet the region.
FV_PACKET_TARGET void PlaceMeshTriangles(
        const GmIso4 &meshIso,
        const OptimizedCpuStaticMeshNearTriangle *triangles,
        const u32 *numbers,
        std::size_t count,
        u32 recordIndex,
        const OptimizedCpuNearMargins &margins,
        const GmVec3 &regionMinimum,
        const GmVec3 &regionMaximum,
        OptimizedCpuNearTriangleSet::Addition *addition) noexcept {
    using Set = OptimizedCpuNearTriangleSet;
    // By the world's axis.
    const NearVector rows[3u] = {
        {V8_set1_ps(meshIso.rotation.basisX.x),
         V8_set1_ps(meshIso.rotation.basisY.x),
         V8_set1_ps(meshIso.rotation.basisZ.x)},
        {V8_set1_ps(meshIso.rotation.basisX.y),
         V8_set1_ps(meshIso.rotation.basisY.y),
         V8_set1_ps(meshIso.rotation.basisZ.y)},
        {V8_set1_ps(meshIso.rotation.basisX.z),
         V8_set1_ps(meshIso.rotation.basisY.z),
         V8_set1_ps(meshIso.rotation.basisZ.z)},
    };
    const NearVector origin = NearBroadcast(meshIso.translation);
    const NearVector lowest = NearBroadcast(regionMinimum);
    const NearVector highest = NearBroadcast(regionMaximum);
    const V8F infinity = V8_set1_ps(std::numeric_limits<float>::infinity());
    const V8I bitValues = V8_setr_epi32(
            0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80);
    std::size_t added = 0u;
    for (std::size_t first = 0u; first < count; first += 8u) {
        std::size_t used = std::min<std::size_t>(count - first, 8u);
        const float *sources[8u];
        for (std::size_t lane = 0u; lane < 8u; ++lane) {
            sources[lane] = reinterpret_cast<const float *>(
                    triangles +
                    numbers[first + std::min(lane, used - 1u)]);
        }
        // The points, the normal and the slack.
        V8F values[16u];
        for (std::size_t column = 0u; column < 16u; column += 4u) {
            __m128 low[4u];
            __m128 high[4u];
            for (std::size_t lane = 0u; lane < 4u; ++lane) {
                low[lane] = _mm_load_ps(sources[lane] + column);
                high[lane] = _mm_load_ps(sources[lane + 4u] + column);
            }
            _MM_TRANSPOSE4_PS(low[0u], low[1u], low[2u], low[3u]);
            _MM_TRANSPOSE4_PS(high[0u], high[1u], high[2u], high[3u]);
            for (std::size_t value = 0u; value < 4u; ++value) {
                values[column + value] = V8_join_ps(low[value], high[value]);
            }
        }
        NearVector points[3u];
        for (std::size_t point = 0u; point < 3u; ++point) {
            const NearVector source = {values[point * 3u],
                                       values[point * 3u + 1u],
                                       values[point * 3u + 2u]};
            points[point] = {
                V8_add_ps(NearDot(rows[0u], source), origin.x),
                V8_add_ps(NearDot(rows[1u], source), origin.y),
                V8_add_ps(NearDot(rows[2u], source), origin.z),
            };
        }
        NearVector minimum = {
            V8_min_ps(V8_min_ps(points[0u].x, points[1u].x), points[2u].x),
            V8_min_ps(V8_min_ps(points[0u].y, points[1u].y), points[2u].y),
            V8_min_ps(V8_min_ps(points[0u].z, points[1u].z), points[2u].z),
        };
        NearVector maximum = {
            V8_max_ps(V8_max_ps(points[0u].x, points[1u].x), points[2u].x),
            V8_max_ps(V8_max_ps(points[0u].y, points[1u].y), points[2u].y),
            V8_max_ps(V8_max_ps(points[0u].z, points[1u].z), points[2u].z),
        };
        const V8F size = V8_add_ps(
                V8_add_ps(V8_sub_ps(maximum.x, minimum.x),
                          V8_sub_ps(maximum.y, minimum.y)),
                V8_sub_ps(maximum.z, minimum.z));
        const V8F tilt = V8_mul_ps(
                V8_mul_ps(V8_set1_ps(margins.point),
                          V8_add_ps(V8_set1_ps(margins.reach), size)),
                values[12u]);
        const V8F margin = V8_add_ps(V8_set1_ps(margins.mesh), tilt);
        // Tilted by that much, it may be touched from anywhere.
        constexpr float LargestTilt = 8.0f;
        const V8F boxMargin = V8_blendv_ps(
                infinity, margin,
                V8_cmp_ps(tilt, V8_set1_ps(LargestTilt), _CMP_LT_OQ));
        minimum = {V8_sub_ps(minimum.x, boxMargin),
                   V8_sub_ps(minimum.y, boxMargin),
                   V8_sub_ps(minimum.z, boxMargin)};
        maximum = {V8_add_ps(maximum.x, boxMargin),
                   V8_add_ps(maximum.y, boxMargin),
                   V8_add_ps(maximum.z, boxMargin)};
        const V8F meets = V8_and_ps(
                V8_and_ps(
                        V8_and_ps(V8_cmp_ps(minimum.x, highest.x, _CMP_LE_OQ),
                                  V8_cmp_ps(lowest.x, maximum.x, _CMP_LE_OQ)),
                        V8_and_ps(V8_cmp_ps(minimum.y, highest.y, _CMP_LE_OQ),
                                  V8_cmp_ps(lowest.y, maximum.y, _CMP_LE_OQ))),
                V8_and_ps(V8_cmp_ps(minimum.z, highest.z, _CMP_LE_OQ),
                          V8_cmp_ps(lowest.z, maximum.z, _CMP_LE_OQ)));
        const std::uint32_t kept =
                static_cast<std::uint32_t>(V8_movemask_ps(meets)) &
                ((1u << used) - 1u);
        if (kept == 0u) {
            continue;
        }
        while ((kept >> (used - 1u)) == 0u) {
            --used;
        }
        // Nothing meets the box of one left out.
        const V8F keptLanes = V8_castsi256_ps(V8_cmpeq_epi32(
                V8_and_si256(V8_set1_epi32(static_cast<int>(kept)), bitValues),
                bitValues));
        minimum.x = V8_blendv_ps(infinity, minimum.x, keptLanes);
        const NearVector source = {values[9u], values[10u], values[11u]};
        const NearVector normal = {
            NearDot(rows[0u], source),
            NearDot(rows[1u], source),
            NearDot(rows[2u], source),
        };
        const auto &places = addition->values;
        V8_storeu_ps(places[Set::MinimumX] + added, minimum.x);
        V8_storeu_ps(places[Set::MinimumY] + added, minimum.y);
        V8_storeu_ps(places[Set::MinimumZ] + added, minimum.z);
        V8_storeu_ps(places[Set::MaximumX] + added, maximum.x);
        V8_storeu_ps(places[Set::MaximumY] + added, maximum.y);
        V8_storeu_ps(places[Set::MaximumZ] + added, maximum.z);
        V8_storeu_ps(places[Set::NormalX] + added, normal.x);
        V8_storeu_ps(places[Set::NormalY] + added, normal.y);
        V8_storeu_ps(places[Set::NormalZ] + added, normal.z);
        V8_storeu_ps(places[Set::Distance] + added, NearDot(normal, points[0u]));
        V8_storeu_ps(places[Set::Margin] + added, margin);
        for (std::size_t lane = 0u; lane < used; ++lane) {
            const u32 number = numbers[first + lane];
            addition->recordIndices[added + lane] = recordIndex;
            addition->cellIndices[added + lane] = triangles[number].cellIndex;
            addition->numbers[added + lane] = number;
        }
        added += used;
    }
    addition->count = added;
}

// The x, y and z of a triangle's three points or edges.
struct NearThree {
    __m128 x;
    __m128 y;
    __m128 z;
};

FV_PACKET_INLINE __m128 NearDot(const NearThree &left, const NearThree &right) {
    return _mm_add_ps(_mm_add_ps(_mm_mul_ps(left.x, right.x),
                                 _mm_mul_ps(left.y, right.y)),
                      _mm_mul_ps(left.z, right.z));
}

FV_PACKET_INLINE NearThree NearThreeOf(const GmVec3 &value) {
    return {_mm_set1_ps(value.x), _mm_set1_ps(value.y), _mm_set1_ps(value.z)};
}

// The next one in each place.
FV_PACKET_INLINE NearThree NearNext(const NearThree &value) {
    constexpr int Next = _MM_SHUFFLE(3, 0, 2, 1);
    return {_mm_shuffle_ps(value.x, value.x, Next),
            _mm_shuffle_ps(value.y, value.y, Next),
            _mm_shuffle_ps(value.z, value.z, Next)};
}

FV_PACKET_TARGET void MakeNearEdges(
        const OptimizedCpuNearTriangleSet::Source &source,
        const GmVec3 &triangleNormal,
        OptimizedCpuNearEdges *edges) noexcept {
    const GmIso4 &iso = *source.iso;
    const float *const values = &source.triangle->vertices[0u].x;
    NearThree local = {_mm_loadu_ps(values),
                       _mm_loadu_ps(values + 3u),
                       _mm_loadu_ps(values + 6u)};
    __m128 unused = _mm_setzero_ps();
    _MM_TRANSPOSE4_PS(local.x, local.y, local.z, unused);
    const GmMat3 &rotation = iso.rotation;
    const NearThree starts = {
        NearDot(NearThreeOf({rotation.basisX.x, rotation.basisY.x,
                             rotation.basisZ.x}), local),
        NearDot(NearThreeOf({rotation.basisX.y, rotation.basisY.y,
                             rotation.basisZ.y}), local),
        NearDot(NearThreeOf({rotation.basisX.z, rotation.basisY.z,
                             rotation.basisZ.z}), local),
    };
    const NearThree ends = NearNext(starts);
    const NearThree along = {_mm_sub_ps(ends.x, starts.x),
                             _mm_sub_ps(ends.y, starts.y),
                             _mm_sub_ps(ends.z, starts.z)};
    const NearThree normal = NearThreeOf(triangleNormal);
    const NearThree across = {
        _mm_sub_ps(_mm_mul_ps(along.y, normal.z), _mm_mul_ps(along.z, normal.y)),
        _mm_sub_ps(_mm_mul_ps(along.z, normal.x), _mm_mul_ps(along.x, normal.z)),
        _mm_sub_ps(_mm_mul_ps(along.x, normal.y), _mm_mul_ps(along.y, normal.x)),
    };
    // Of a tiny edge, or one that is not in the plane, it says nothing.
    constexpr float MinimumLength = 1.0e-6f;
    constexpr float MinimumShare = 0.01f;
    const __m128 lengthSquared = NearDot(across, across);
    const __m128 isKnown = _mm_and_ps(
            _mm_cmplt_ps(_mm_set1_ps(MinimumLength * MinimumLength),
                         lengthSquared),
            _mm_cmplt_ps(_mm_mul_ps(_mm_set1_ps(MinimumShare * MinimumShare),
                                    NearDot(along, along)),
                         lengthSquared));
    const __m128 scale = _mm_and_ps(
            isKnown,
            _mm_div_ps(_mm_set1_ps(1.0f), _mm_sqrt_ps(lengthSquared)));
    const NearThree outward = {_mm_mul_ps(across.x, scale),
                               _mm_mul_ps(across.y, scale),
                               _mm_mul_ps(across.z, scale)};
    // The whole triangle is behind it even if rounding turned a short edge.
    const NearThree origin = NearThreeOf(iso.translation);
    const NearThree first = {_mm_add_ps(starts.x, origin.x),
                             _mm_add_ps(starts.y, origin.y),
                             _mm_add_ps(starts.z, origin.z)};
    const NearThree second = NearNext(first);
    const NearThree third = NearNext(second);
    _mm_store_ps(edges->normalsX.data(), outward.x);
    _mm_store_ps(edges->normalsY.data(), outward.y);
    _mm_store_ps(edges->normalsZ.data(), outward.z);
    _mm_store_ps(edges->distances.data(),
                 _mm_max_ps(_mm_max_ps(NearDot(outward, first),
                                       NearDot(outward, second)),
                            NearDot(outward, third)));
}

FV_PACKET_INLINE V8F NearEdgeHeight(
        const OptimizedCpuNearEdges &edges,
        std::size_t edge,
        const NearVector &points) {
    return NearHeight({edges.normalsX[edge], edges.normalsY[edge],
                       edges.normalsZ[edge]},
                      edges.distances[edge], points);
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
        OptimizedCpuNearTriangleSet &set,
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
    using Set = OptimizedCpuNearTriangleSet;
    const float *const lowX = set.Values(Set::MinimumX);
    const float *const lowY = set.Values(Set::MinimumY);
    const float *const lowZ = set.Values(Set::MinimumZ);
    const float *const highX = set.Values(Set::MaximumX);
    const float *const highY = set.Values(Set::MaximumY);
    const float *const highZ = set.Values(Set::MaximumZ);
    const float *const normalX = set.Values(Set::NormalX);
    const float *const normalY = set.Values(Set::NormalY);
    const float *const normalZ = set.Values(Set::NormalZ);
    const float *const distances = set.Values(Set::Distance);
    const float *const margins = set.Values(Set::Margin);
    const u32 *const recordIndices = set.RecordIndices();
    const u32 *const cellIndices = set.CellIndices();

    std::size_t found = 0u;
    std::size_t pairCount = 0u;
    for (std::size_t index = 0u; index < triangleCount; ++index) {
        const u32 triangle = triangleIndices[index];
        const V8F x = V8_and_ps(
                V8_cmp_ps(V8_set1_ps(lowX[triangle]), maximum.x, _CMP_LE_OQ),
                V8_cmp_ps(minimum.x, V8_set1_ps(highX[triangle]), _CMP_LE_OQ));
        const V8F y = V8_and_ps(
                V8_cmp_ps(V8_set1_ps(lowY[triangle]), maximum.y, _CMP_LE_OQ),
                V8_cmp_ps(minimum.y, V8_set1_ps(highY[triangle]), _CMP_LE_OQ));
        const V8F z = V8_and_ps(
                V8_cmp_ps(V8_set1_ps(lowZ[triangle]), maximum.z, _CMP_LE_OQ),
                V8_cmp_ps(minimum.z, V8_set1_ps(highZ[triangle]), _CMP_LE_OQ));
        const V8F overlap = V8_and_ps(V8_and_ps(x, y), z);

        // In front of the plane, and no farther than the ellipsoid reaches.
        const NearVector normal = {
            V8_set1_ps(normalX[triangle]),
            V8_set1_ps(normalY[triangle]),
            V8_set1_ps(normalZ[triangle]),
        };
        const V8F height = V8_sub_ps(
                NearDot(normal, center), V8_set1_ps(distances[triangle]));
        const V8F margin = V8_set1_ps(margins[triangle]);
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
            recordIndices[triangle], cellIndices[triangle], laneMask};
        triangleIndices[found] = triangle;
        found += laneMask != 0u ? 1u : 0u;
        pairCount += OptimizedCpuPacketLanesOf.counts[laneMask];
    }
    // The collision takes eight pairs of a lane and a triangle at once.
    if (pairCount <= 8u) {
        return found;
    }

    // Fewer after a look at the edges. A contact is at a point of the triangle
    // that the ellipsoid holds, and so does the ball around it: from the
    // ellipsoid's center to there is no farther than its longest radius, and
    // no nearer than the way to the plane and, within it, to an edge that the
    // center is outside of. The margin covers both as it does for the plane.
    constexpr float RadiusTolerance = 1.0001f;
    const V8F radius = V8_mul_ps(
            V8_max_ps(V8_max_ps(NearLoad(prepared.radiiX),
                                NearLoad(prepared.radiiY)),
                      NearLoad(prepared.radiiZ)),
            V8_set1_ps(RadiusTolerance));
    const V8F squaredRadius = V8_mul_ps(radius, radius);
    std::size_t kept = 0u;
    for (std::size_t index = 0u; index < found; ++index) {
        const u32 triangle = triangleIndices[index];
        const V8F margin = V8_set1_ps(margins[triangle]);
        const GmVec3 normal = {
            normalX[triangle], normalY[triangle], normalZ[triangle]};
        if (!set.EdgesAreMade(triangle)) {
            OptimizedCpuNearEdges made;
            MakeNearEdges(set.SourceOf(triangle), normal, &made);
            set.SetEdges(triangle, made);
        }
        const OptimizedCpuNearEdges &edges = set.EdgesOf(triangle);
        const V8F gap = V8_max_ps(
                V8_sub_ps(NearHeight(normal, distances[triangle], center),
                          margin),
                V8_setzero_ps());
        V8F outside = V8_max_ps(
                V8_max_ps(NearEdgeHeight(edges, 0u, center),
                          NearEdgeHeight(edges, 1u, center)),
                NearEdgeHeight(edges, 2u, center));
        outside = V8_max_ps(V8_sub_ps(outside, margin), V8_setzero_ps());
        const V8F squaredWay = V8_add_ps(
                V8_mul_ps(gap, gap), V8_mul_ps(outside, outside));
        const std::uint32_t laneMask = contacts[index].laneMask &
                static_cast<std::uint32_t>(V8_movemask_ps(V8_cmp_ps(
                        squaredWay, squaredRadius, _CMP_LE_OQ)));
        contacts[kept] = {
            contacts[index].recordIndex, contacts[index].cellIndex, laneMask};
        kept += laneMask != 0u ? 1u : 0u;
    }
    return kept;
}
