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

// The x, y and z of a column, each in all lanes.
FV_PACKET_INLINE NearVector NearColumn(const float *column) {
    return {V8_set1_ps(column[0u]), V8_set1_ps(column[1u]),
            V8_set1_ps(column[2u])};
}

FV_PACKET_INLINE NearVector NearTurned(
        const NearVector &value, const NearVector (&columns)[3u]) {
    return {
        NearDot({columns[0u].x, columns[1u].x, columns[2u].x}, value),
        NearDot({columns[0u].y, columns[1u].y, columns[2u].y}, value),
        NearDot({columns[0u].z, columns[1u].z, columns[2u].z}, value),
    };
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

FV_PACKET_INLINE std::size_t NearCountOf(std::uint32_t lanes) {
#if defined(FV_PACKET_MASKS)
    return static_cast<std::size_t>(_mm_popcnt_u32(lanes));
#else
    return OptimizedCpuPacketLanesOf.counts[lanes];
#endif
}

FV_PACKET_INLINE std::size_t NearCountOfWord(std::uint64_t word) {
#if defined(FV_PACKET_WIDENS_BYTES)
    return static_cast<std::size_t>(
            _mm_popcnt_u32(static_cast<std::uint32_t>(word)) +
            _mm_popcnt_u32(static_cast<std::uint32_t>(word >> 32u)));
#else
    constexpr std::uint64_t Twos = 0x5555555555555555u;
    constexpr std::uint64_t Fours = 0x3333333333333333u;
    constexpr std::uint64_t Bytes = 0x0f0f0f0f0f0f0f0fu;
    word -= (word >> 1u) & Twos;
    word = (word & Fours) + ((word >> 2u) & Fours);
    word = (word + (word >> 4u)) & Bytes;
    return static_cast<std::size_t>((word * 0x0101010101010101u) >> 56u);
#endif
}

// The numbers of these lanes, counted from the first, in order; it writes eight
// whatever there are.
FV_PACKET_INLINE void NearStoreNumbers(
        std::uint32_t lanes, u32 first, u32 *numbers) {
#if defined(FV_PACKET_WIDENS_BYTES)
    const __m128i picked = _mm_loadl_epi64(reinterpret_cast<const __m128i *>(
            OptimizedCpuPacketLanesOf.lanes[lanes]));
    _mm256_storeu_si256(
            reinterpret_cast<__m256i *>(numbers),
            _mm256_add_epi32(_mm256_cvtepu8_epi32(picked),
                             _mm256_set1_epi32(static_cast<int>(first))));
#else
    for (std::size_t lane = 0u; lane < 8u; ++lane) {
        numbers[lane] = first + OptimizedCpuPacketLanesOf.lanes[lanes][lane];
    }
#endif
}

// The sums of the search, rounded once where the processor can. None of them
// gets into a contact.
FV_PACKET_INLINE V8F NearRoughDot(
        const NearVector &left, const NearVector &right) {
    return V8_fmadd_ps(
            left.x, right.x,
            V8_fmadd_ps(left.y, right.y, V8_mul_ps(left.z, right.z)));
}

// Two ends of an axis in one value: the first in the low half.
FV_PACKET_INLINE V8I NearEnds(V8I first, V8I second) {
    return V8_or_si256(V8_and_si256(first, V8_set1_epi32(0xffff)),
                       V8_slli_epi32(second, 16));
}

// The lanes in which one of the two halves of an axis is negative have their
// sign set.
FV_PACKET_INLINE V8I NearAnyNegative(V8I x, V8I y, V8I z) {
    const V8I halves = V8_or_si256(V8_or_si256(x, y), z);
    return V8_or_si256(halves, V8_slli_epi32(halves, 16));
}

FV_PACKET_INLINE V8I NearEveryInt(const std::int32_t &value) {
#if defined(FV_PACKET_WIDENS_BYTES)
    return V8_castps_si256(_mm256_broadcast_ss(
            reinterpret_cast<const float *>(&value)));
#else
    return V8_set1_epi32(value);
#endif
}

// Four values of each lane to the place in its face.
FV_PACKET_INLINE void NearToFaces(
        const V8F &first, const V8F &second, const V8F &third,
        const V8F &fourth, std::size_t place, OptimizedCpuNearFace *faces) {
    __m128 low[4u] = {V8_low_ps(first), V8_low_ps(second), V8_low_ps(third),
                      V8_low_ps(fourth)};
    __m128 high[4u] = {V8_high_ps(first), V8_high_ps(second), V8_high_ps(third),
                       V8_high_ps(fourth)};
    _MM_TRANSPOSE4_PS(low[0u], low[1u], low[2u], low[3u]);
    _MM_TRANSPOSE4_PS(high[0u], high[1u], high[2u], high[3u]);
    constexpr std::size_t Size = sizeof(*faces) / sizeof(float);
    float *const values = reinterpret_cast<float *>(faces) + place;
    for (std::size_t lane = 0u; lane < 4u; ++lane) {
        _mm_store_ps(values + lane * Size, low[lane]);
        _mm_store_ps(values + (lane + 4u) * Size, high[lane]);
    }
}

// The upper halves of an end pair's halves, as eight bytes each.
FV_PACKET_INLINE void NearStoreScanEnds(
        V8I ends, std::int8_t *lower, std::int8_t *upper) {
    const auto wordsOf = [](V8I values) FV_PACKET_LAMBDA {
        const V8F bits = V8_castsi256_ps(values);
        return _mm_packs_epi32(_mm_castps_si128(V8_low_ps(bits)),
                               _mm_castps_si128(V8_high_ps(bits)));
    };
    const __m128i bytes = _mm_packs_epi16(
            wordsOf(V8_srai_epi32(V8_slli_epi32(ends, 16), 24)),
            wordsOf(V8_srai_epi32(ends, 24)));
    _mm_storel_epi64(reinterpret_cast<__m128i *>(lower), bytes);
    _mm_storel_epi64(reinterpret_cast<__m128i *>(upper), _mm_unpackhi_epi64(bytes, bytes));
}

// A value from memory in all lanes. The load does it, wherever the compiler
// thinks that the value is.
FV_PACKET_INLINE V8F NearEvery(const float &value) {
    return V8_every_ps(value);
}

FV_PACKET_INLINE V8F NearMaskOf(std::uint32_t lanes) {
    const V8I bitValues = V8_setr_epi32(
            0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80);
    return V8_castsi256_ps(V8_cmpeq_epi32(
            V8_and_si256(V8_set1_epi32(static_cast<int>(lanes)), bitValues),
            bitValues));
}

// Turns these triangles of a mesh into the world's space, eight at once, and
// adds those that meet the region.
FV_PACKET_TARGET void AddNearTriangles(
        const GmIso4 &meshIso,
        const OptimizedCpuStaticMeshNearTriangle *triangles,
        const u32 *numbers,
        std::size_t count,
        u32 recordIndex,
        const OptimizedCpuNearMargins &margins,
        OptimizedCpuNearFaces *result) noexcept {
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
    const V8F origin[3u] = {
        V8_set1_ps(meshIso.translation.x - result->middle[0u]),
        V8_set1_ps(meshIso.translation.y - result->middle[1u]),
        V8_set1_ps(meshIso.translation.z - result->middle[2u]),
    };
    const V8F zero = V8_setzero_ps();
    const V8F infinity = V8_set1_ps(std::numeric_limits<float>::infinity());
    const V8F largest = V8_set1_ps(std::numeric_limits<float>::max());
    const V8I regionEnds = V8_set1_epi32(0x7d017d01);
    static_assert(OptimizedCpuNearFaces::FarthestStep == 32000.0f);
    std::size_t added = result->size;
    for (std::size_t first = 0u; first < count; first += 8u) {
        std::size_t used = std::min<std::size_t>(count - first, 8u);
        const float *sources[8u];
        for (std::size_t lane = 0u; lane < 8u; ++lane) {
            sources[lane] = reinterpret_cast<const float *>(
                    triangles + numbers[first + std::min(lane, used - 1u)]);
        }
        // The points, the normal, the slack and the cell.
        V8F values[16u];
        for (std::size_t column = 0u; column < 16u; column += 4u) {
            const V8F half[4u] = {
                V8_loadu2_ps(sources[0u] + column, sources[4u] + column),
                V8_loadu2_ps(sources[1u] + column, sources[5u] + column),
                V8_loadu2_ps(sources[2u] + column, sources[6u] + column),
                V8_loadu2_ps(sources[3u] + column, sources[7u] + column)};
            const V8F low01 = V8_unpacklo_ps(half[0u], half[1u]);
            const V8F low23 = V8_unpacklo_ps(half[2u], half[3u]);
            const V8F high01 = V8_unpackhi_ps(half[0u], half[1u]);
            const V8F high23 = V8_unpackhi_ps(half[2u], half[3u]);
            values[column] = V8_movelh_ps(low01, low23);
            values[column + 1u] = V8_movehl_ps(low01, low23);
            values[column + 2u] = V8_movelh_ps(high01, high23);
            values[column + 3u] = V8_movehl_ps(high01, high23);
        }
        NearVector points[3u];
        for (std::size_t point = 0u; point < 3u; ++point) {
            const V8F *const source = values + 3u * point;
            const auto along = [&](std::size_t axis)
                    FV_PACKET_LAMBDA {
                return V8_fmadd_ps(
                        rows[axis].x, source[0u],
                        V8_fmadd_ps(rows[axis].y, source[1u],
                                    V8_fmadd_ps(rows[axis].z, source[2u],
                                                origin[axis])));
            };
            points[point] = {along(0u), along(1u), along(2u)};
        }
        const auto lowestOf = [&](V8F a, V8F b, V8F c) FV_PACKET_LAMBDA {
            return V8_min_ps(V8_min_ps(a, b), c);
        };
        const auto highestOf = [&](V8F a, V8F b, V8F c) FV_PACKET_LAMBDA {
            return V8_max_ps(V8_max_ps(a, b), c);
        };
        const V8F lowest[3u] = {
            lowestOf(points[0u].x, points[1u].x, points[2u].x),
            lowestOf(points[0u].y, points[1u].y, points[2u].y),
            lowestOf(points[0u].z, points[1u].z, points[2u].z)};
        const V8F highest[3u] = {
            highestOf(points[0u].x, points[1u].x, points[2u].x),
            highestOf(points[0u].y, points[1u].y, points[2u].y),
            highestOf(points[0u].z, points[1u].z, points[2u].z)};
        const V8F size = V8_add_ps(
                V8_add_ps(V8_sub_ps(highest[0u], lowest[0u]),
                          V8_sub_ps(highest[1u], lowest[1u])),
                V8_sub_ps(highest[2u], lowest[2u]));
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
        V8I ends[3u];
        for (std::size_t axis = 0u; axis < 3u; ++axis) {
            const V8F steps = V8_set1_ps(result->steps[axis]);
            // Two steps outward for the roundings of both sides. What is no
            // number becomes the lowest one, which meets everything.
            const auto end = [&](V8F distance) FV_PACKET_LAMBDA {
                const V8F inSteps = V8_min_ps(
                        V8_max_ps(V8_mul_ps(distance, steps),
                                  V8_set1_ps(-32760.0f)),
                        V8_set1_ps(32760.0f));
                return V8_cvtps_epi32(
                        V8_sub_ps(inSteps, V8_set1_ps(2.0f)));
            };
            ends[axis] = NearEnds(
                    end(V8_sub_ps(lowest[axis], boxMargin)),
                    end(V8_sub_ps(V8_sub_ps(zero, highest[axis]), boxMargin)));
        }
        const std::uint32_t kept =
                ~static_cast<std::uint32_t>(
                        V8_movemask_ps(V8_castsi256_ps(NearAnyNegative(
                                V8_subs_epi16(regionEnds, ends[0u]),
                                V8_subs_epi16(regionEnds, ends[1u]),
                                V8_subs_epi16(regionEnds, ends[2u]))))) &
                ((1u << used) - 1u);
        if (kept == 0u) {
            continue;
        }
        while ((kept >> (used - 1u)) == 0u) {
            --used;
        }
        // Nothing meets the box of one left out.
        ends[0u] = V8_castps_si256(V8_blendv_ps(
                V8_castsi256_ps(V8_set1_epi32(
                        OptimizedCpuNearFaces::EmptyEnds)),
                V8_castsi256_ps(ends[0u]), NearMaskOf(kept)));
        const NearVector source = {values[9u], values[10u], values[11u]};
        NearVector normal = {
            NearRoughDot(rows[0u], source),
            NearRoughDot(rows[1u], source),
            NearRoughDot(rows[2u], source)};
        const V8F farthest = V8_add_ps(NearRoughDot(normal, points[0u]), margin);
        // Without a usable plane it may be touched from anywhere.
        const V8F usable = V8_cmp_ps(NearAbs(farthest), largest, _CMP_LE_OQ);
        normal = {V8_and_ps(normal.x, usable), V8_and_ps(normal.y, usable),
                  V8_and_ps(normal.z, usable)};
        const V8F distance = V8_and_ps(farthest, usable);
        const V8F behind = V8_blendv_ps(
                V8_set1_ps(OptimizedCpuNearFaces::BehindEverything),
                V8_add_ps(margin, margin), usable);
        const V8F twiceX = V8_add_ps(normal.x, normal.x);
        OptimizedCpuNearFace *const faces = result->faces.data() + added;
        const V8F records = V8_castsi256_ps(
                V8_set1_epi32(static_cast<int>(recordIndex)));
        NearToFaces(V8_castsi256_ps(ends[0u]), V8_castsi256_ps(ends[1u]),
                    V8_castsi256_ps(ends[2u]), records, 0u, faces);
        NearToFaces(normal.x, normal.y, normal.z, distance, 4u, faces);
        NearToFaces(V8_mul_ps(normal.x, normal.x),
                    V8_mul_ps(normal.y, normal.y),
                    V8_mul_ps(twiceX, normal.y),
                    V8_mul_ps(twiceX, normal.z), 8u, faces);
        NearToFaces(V8_mul_ps(V8_add_ps(normal.y, normal.y), normal.z),
                    behind, values[13u], zero, 12u, faces);
        // Across each edge in the plane, out of the triangle.
        for (std::size_t edge = 0u; edge < 3u; ++edge) {
            const NearVector &start = points[edge];
            const NearVector &end = points[edge == 2u ? 0u : edge + 1u];
            const NearVector along = {V8_sub_ps(end.x, start.x),
                                      V8_sub_ps(end.y, start.y),
                                      V8_sub_ps(end.z, start.z)};
            const NearVector across = {
                V8_fmsub_ps(along.y, normal.z, V8_mul_ps(along.z, normal.y)),
                V8_fmsub_ps(along.z, normal.x, V8_mul_ps(along.x, normal.z)),
                V8_fmsub_ps(along.x, normal.y, V8_mul_ps(along.y, normal.x)),
            };
            // Of a tiny edge, or one that is not in the plane, it says nothing.
            constexpr float MinimumLength = 1.0e-6f;
            constexpr float MinimumShare = 0.01f;
            const V8F lengthSquared = NearRoughDot(across, across);
            const V8F isKnown = V8_and_ps(
                    V8_cmp_ps(V8_set1_ps(MinimumLength * MinimumLength),
                              lengthSquared, _CMP_LT_OQ),
                    V8_cmp_ps(V8_mul_ps(
                                      V8_set1_ps(MinimumShare * MinimumShare),
                                      NearRoughDot(along, along)),
                              lengthSquared, _CMP_LT_OQ));
            const V8F scale = V8_and_ps(
                    isKnown,
                    V8_div_ps(V8_set1_ps(1.0f), V8_sqrt_ps(lengthSquared)));
            const NearVector outward = {
                V8_and_ps(isKnown, V8_mul_ps(across.x, scale)),
                V8_and_ps(isKnown, V8_mul_ps(across.y, scale)),
                V8_and_ps(isKnown, V8_mul_ps(across.z, scale))};
            // The whole triangle is behind it even if rounding turned a short
            // edge.
            const V8F reach = V8_and_ps(
                    isKnown,
                    highestOf(NearRoughDot(outward, points[0u]),
                              NearRoughDot(outward, points[1u]),
                              NearRoughDot(outward, points[2u])));
            NearToFaces(outward.x, outward.y, outward.z,
                        V8_add_ps(reach, margin), 16u + 4u * edge, faces);
        }
        for (std::size_t axis = 0u; axis < 3u; ++axis) {
            NearStoreScanEnds(ends[axis], result->ScanEnds(axis) + added,
                              result->ScanEnds(axis + 3u) + added);
        }
        added += used;
    }
    result->size = added;
}

// The x, y and z of three points or directions.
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

// The next one in each place.
FV_PACKET_INLINE NearThree NearNext(const NearThree &value) {
    constexpr int Next = _MM_SHUFFLE(3, 0, 2, 1);
    return {_mm_shuffle_ps(value.x, value.x, Next),
            _mm_shuffle_ps(value.y, value.y, Next),
            _mm_shuffle_ps(value.z, value.z, Next)};
}

// How far the rotations' columns are from unit length and right angles.
FV_PACKET_INLINE V8F NearSkew(const NearVector (&axes)[3u]) {
    const V8F one = V8_set1_ps(1.0f);
    V8F skew = NearAbs(V8_sub_ps(NearDot(axes[0u], axes[0u]), one));
    skew = V8_max_ps(NearAbs(V8_sub_ps(NearDot(axes[1u], axes[1u]), one)), skew);
    skew = V8_max_ps(NearAbs(V8_sub_ps(NearDot(axes[2u], axes[2u]), one)), skew);
    skew = V8_max_ps(NearAbs(NearDot(axes[0u], axes[1u])), skew);
    skew = V8_max_ps(NearAbs(NearDot(axes[0u], axes[2u])), skew);
    return V8_max_ps(NearAbs(NearDot(axes[1u], axes[2u])), skew);
}

constexpr float NearLongestTolerance = 1.0002f;

FV_PACKET_INLINE void NearSetLongestSquare(
        const OptimizedCpuPreparedEllipsoidMeshPacket &prepared,
        OptimizedCpuNearLanes *lanes) {
    const V8F radius = V8_max_ps(V8_max_ps(NearLoad(prepared.radiiX),
                                           NearLoad(prepared.radiiY)),
                                 NearLoad(prepared.radiiZ));
    NearStore(V8_mul_ps(V8_mul_ps(radius, radius),
                        V8_set1_ps(NearLongestTolerance)),
              &lanes->longestSquare);
}

// The lowest of four values in each half: of x, of y and of z, whatever follows.
FV_PACKET_INLINE V8F NearLowestOfHalves(V8F x, V8F y, V8F z) {
    const V8F ofXy = V8_min_ps(V8_unpacklo_ps(x, y), V8_unpackhi_ps(x, y));
    const V8F ofZ = V8_min_ps(V8_unpacklo_ps(z, z), V8_unpackhi_ps(z, z));
    return V8_min_ps(V8_movelh_ps(ofXy, ofZ), V8_movehl_ps(ofXy, ofZ));
}

// The lower four of two values' lanes with the upper four, whichever is lower:
// what is left of the first one in the low half.
FV_PACKET_INLINE V8F NearLowerFour(V8F first, V8F second) {
    return V8_min_ps(V8_join_ps(V8_low_ps(first), V8_low_ps(second)),
                     V8_join_ps(V8_high_ps(first), V8_high_ps(second)));
}

// The boxes, from the squares of half their sizes.
FV_PACKET_INLINE void NearSetBoxes(
        const NearVector &centers,
        const NearVector &squares,
        OptimizedCpuNearLanes *lanes) {
    const NearVector extents = {
        V8_sqrt_ps(squares.x), V8_sqrt_ps(squares.y), V8_sqrt_ps(squares.z)};
    const NearVector minimum = {V8_sub_ps(centers.x, extents.x),
                                V8_sub_ps(centers.y, extents.y),
                                V8_sub_ps(centers.z, extents.z)};
    const NearVector maximum = {V8_add_ps(centers.x, extents.x),
                                V8_add_ps(centers.y, extents.y),
                                V8_add_ps(centers.z, extents.z)};
    NearStore(minimum.x, &lanes->minimum[0u]);
    NearStore(minimum.y, &lanes->minimum[1u]);
    NearStore(minimum.z, &lanes->minimum[2u]);
    NearStore(maximum.x, &lanes->maximum[0u]);
    NearStore(maximum.y, &lanes->maximum[1u]);
    NearStore(maximum.z, &lanes->maximum[2u]);
    // The highest is the lowest of the negatives, turned around again.
    static_assert(offsetof(OptimizedCpuNearLanes, minimumOfAll) % 32u == 0u &&
                  offsetof(OptimizedCpuNearLanes, maximumOfAll) ==
                          offsetof(OptimizedCpuNearLanes, minimumOfAll) + 16u &&
                  offsetof(OptimizedCpuNearLanes, boxReach) ==
                          offsetof(OptimizedCpuNearLanes, maximumOfAll) + 12u);
    const V8F sign = V8_set1_ps(-0.0f);
    const V8F corners = NearLowestOfHalves(
            NearLowerFour(minimum.x, V8_xor_ps(maximum.x, sign)),
            NearLowerFour(minimum.y, V8_xor_ps(maximum.y, sign)),
            NearLowerFour(minimum.z, V8_xor_ps(maximum.z, sign)));
    // boxReach is zero.
    constexpr int Sign = std::numeric_limits<int>::min();
    V8_store_ps(&lanes->minimumOfAll.x,
                V8_and_ps(V8_xor_ps(corners,
                                    V8_castsi256_ps(V8_setr_epi32(
                                            0, 0, 0, 0, Sign, Sign, Sign, 0))),
                          V8_castsi256_ps(V8_setr_epi32(
                                  -1, -1, -1, -1, -1, -1, -1, 0))));
}

// The axes of the lanes in the world, by the ellipsoid's.
struct NearAxes {
    NearVector of[3u];
};

FV_PACKET_INLINE NearAxes NearLoadAxes(
        const OptimizedCpuPreparedEllipsoidMeshPacket &prepared) {
    return {{
        {NearLoad(prepared.worldXx), NearLoad(prepared.worldYx),
         NearLoad(prepared.worldZx)},
        {NearLoad(prepared.worldXy), NearLoad(prepared.worldYy),
         NearLoad(prepared.worldZy)},
        {NearLoad(prepared.worldXz), NearLoad(prepared.worldYz),
         NearLoad(prepared.worldZz)},
    }};
}

// Of the largest squared radius: more than the roundings of n'Mn (about forty at
// 6e-8, twice as many without fused sums), and than what a normal's length is
// off (up to 3e-5, squared).
constexpr float NearShapeTolerance = 1.0e-4f;

// What the search takes of lanes that are turned and nothing else.
FV_PACKET_INLINE void NearSetLanes(
        const OptimizedCpuPreparedEllipsoidMeshPacket &prepared,
        const NearVector (&axes)[3u],
        const NearVector &centers,
        OptimizedCpuNearLanes *lanes) {
    const V8F radii[3u] = {NearLoad(prepared.radiiX), NearLoad(prepared.radiiY),
                           NearLoad(prepared.radiiZ)};
    // The half axes, by the world's axis.
    const NearVector half[3u] = {
        {V8_mul_ps(axes[0u].x, radii[0u]), V8_mul_ps(axes[1u].x, radii[1u]),
         V8_mul_ps(axes[2u].x, radii[2u])},
        {V8_mul_ps(axes[0u].y, radii[0u]), V8_mul_ps(axes[1u].y, radii[1u]),
         V8_mul_ps(axes[2u].y, radii[2u])},
        {V8_mul_ps(axes[0u].z, radii[0u]), V8_mul_ps(axes[1u].z, radii[1u]),
         V8_mul_ps(axes[2u].z, radii[2u])},
    };
    const V8F xx = NearRoughDot(half[0u], half[0u]);
    const V8F yy = NearRoughDot(half[1u], half[1u]);
    const V8F zz = NearRoughDot(half[2u], half[2u]);
    NearStore(V8_sub_ps(xx, zz), &lanes->shape[0u]);
    NearStore(V8_sub_ps(yy, zz), &lanes->shape[1u]);
    NearStore(NearRoughDot(half[0u], half[1u]), &lanes->shape[2u]);
    NearStore(NearRoughDot(half[0u], half[2u]), &lanes->shape[3u]);
    NearStore(NearRoughDot(half[1u], half[2u]), &lanes->shape[4u]);
    NearStore(V8_fmadd_ps(V8_set1_ps(NearShapeTolerance),
                          V8_add_ps(V8_add_ps(xx, yy), zz), zz),
              &lanes->shape[5u]);
    NearSetLongestSquare(prepared, lanes);
    NearSetBoxes(centers, {xx, yy, zz}, lanes);
}

FV_PACKET_TARGET bool PrepareNearLanes(
        const OptimizedCpuPreparedEllipsoidMeshPacket &prepared,
        OptimizedCpuNearLanes *lanes) noexcept {
    const NearAxes axes = NearLoadAxes(prepared);
    if (V8_movemask_ps(V8_cmp_ps(
                NearSkew(axes.of),
                V8_set1_ps(OptimizedCpuNearRotationTolerance),
                _CMP_LT_OQ)) != 0xff) {
        return false;
    }
    NearSetLanes(prepared, axes.of,
                 {NearLoad(prepared.worldTx), NearLoad(prepared.worldTy),
                  NearLoad(prepared.worldTz)},
                 lanes);
    return true;
}

// Both rotations of a lane may be off by this much for the one they make to stay
// within the tolerance.
constexpr float NearPartTolerance = 0.4f * OptimizedCpuNearRotationTolerance;

FV_PACKET_INLINE bool NearIsRotation(const NearThree &axes) {
    const __m128 lengths = _mm_sub_ps(NearDot(axes, axes), _mm_set1_ps(1.0f));
    const __m128 angles = NearDot(axes, NearNext(axes));
    const __m128 sign = _mm_set1_ps(-0.0f);
    const __m128 tolerance = _mm_set1_ps(NearPartTolerance);
    return (_mm_movemask_ps(_mm_and_ps(
                    _mm_cmplt_ps(_mm_andnot_ps(sign, lengths), tolerance),
                    _mm_cmplt_ps(_mm_andnot_ps(sign, angles), tolerance))) &
            0x7) == 0x7;
}

FV_PACKET_INLINE void NearTranspose(
        const __m128 (&rows)[8u], V8F (&columns)[4u]) {
    __m128 low[4u] = {rows[0u], rows[1u], rows[2u], rows[3u]};
    __m128 high[4u] = {rows[4u], rows[5u], rows[6u], rows[7u]};
    _MM_TRANSPOSE4_PS(low[0u], low[1u], low[2u], low[3u]);
    _MM_TRANSPOSE4_PS(high[0u], high[1u], high[2u], high[3u]);
    for (std::size_t column = 0u; column < 4u; ++column) {
        columns[column] = V8_join_ps(low[column], high[column]);
    }
}

// Whether all leaves are turned as those of Stadium's car are, and what their
// ellipsoids are like in the tree's space then.
FV_PACKET_INLINE void TakePlainNearTurns(
        const OptimizedCpuPreparedEllipsoidMeshPacket &prepared,
        OptimizedCpuNearStar *star) {
    // Zero, or so large that no product with it gets lost.
    const auto isUsable = [](float value) {
        return value == 0.0f || std::fabs(value) > 1.0e-10f;
    };
    bool arePlain = star->atRoot == 0u && star->areAllowed;
    star->across = 0u;
    for (std::size_t lane = 0u; lane < 8u; ++lane) {
        const auto of = [&](std::size_t axis, std::size_t value) {
            return star->turns[axis][value].values[lane];
        };
        const bool isAlong = of(0u, 0u) == 1.0f && of(0u, 1u) == 0.0f &&
                of(0u, 2u) == 0.0f && of(1u, 0u) == 0.0f;
        const bool isAcross = of(0u, 0u) == 0.0f && of(0u, 1u) == 0.0f &&
                of(0u, 2u) == 1.0f && of(1u, 0u) == -1.0f &&
                of(1u, 1u) == 0.0f && of(1u, 2u) == 0.0f;
        arePlain = arePlain && (isAlong || isAcross) && of(2u, 0u) == 0.0f &&
                isUsable(of(1u, 1u)) && isUsable(of(1u, 2u)) &&
                isUsable(of(2u, 1u)) && isUsable(of(2u, 2u));
        star->across |= isAcross ? 1u << lane : 0u;
        const std::int32_t mask = isAcross ? -1 : 0;
        std::memcpy(&star->isAcross.values[lane], &mask, sizeof(mask));

        const float radii[3u] = {prepared.radiiX.values[lane],
                                 prepared.radiiY.values[lane],
                                 prepared.radiiZ.values[lane]};
        double squares[4u] = {};
        double sum = 0.0;
        float longest = 0.0f;
        for (std::size_t axis = 0u; axis < 3u; ++axis) {
            const double radius = radii[axis];
            const double x = of(axis, 0u) * radius;
            const double y = of(axis, 1u) * radius;
            const double z = of(axis, 2u) * radius;
            squares[0u] += x * x;
            squares[1u] += y * y;
            squares[2u] += z * z;
            squares[3u] += y * z;
            sum += radius * radius;
            longest = std::max(longest, radii[axis]);
        }
        for (std::size_t value = 0u; value < 4u; ++value) {
            star->squares[value].values[lane] =
                    static_cast<float>(squares[value]);
        }
        star->shapeRoom.values[lane] =
                static_cast<float>(sum * NearShapeTolerance);
        star->longestSquare.values[lane] =
                longest * longest * NearLongestTolerance;
    }
    star->arePlain = arePlain;
}

// The leaves' turns are new, or some of them.
FV_PACKET_TARGET void TakeNearTurns(
        const V8F &lastValues,
        const OptimizedCpuPreparedEllipsoidMeshPacket &prepared,
        OptimizedCpuNearStar *star) noexcept {
    __m128 rows[2u][8u];
    for (std::size_t lane = 0u; lane < 8u; ++lane) {
        const float *const values = &star->places[lane]->rotation.basisX.x;
        rows[0u][lane] = _mm_loadu_ps(values);
        rows[1u][lane] = _mm_loadu_ps(values + 4u);
        NearStore(V8_join_ps(rows[0u][lane], rows[1u][lane]),
                  &star->taken[lane]);
    }
    V8F values[2u][4u];
    NearTranspose(rows[0u], values[0u]);
    NearTranspose(rows[1u], values[1u]);
    NearVector axes[3u] = {
        {values[0u][0u], values[0u][1u], values[0u][2u]},
        {values[0u][3u], values[1u][0u], values[1u][1u]},
        {values[1u][2u], values[1u][3u], lastValues},
    };
    const V8F one = V8_set1_ps(1.0f);
    const V8F zero = V8_setzero_ps();
    const NearVector straight[3u] = {
        {one, zero, zero}, {zero, one, zero}, {zero, zero, one}};
    const V8F atRoot = NearMaskOf(star->atRoot);
    V8F isStraight = V8_cmp_ps(zero, zero, _CMP_EQ_OQ);
    for (std::size_t axis = 0u; axis < 3u; ++axis) {
        // What changes them is compared with the place, used or not.
        NearStore(axes[axis].x, &star->turns[axis][0u]);
        NearStore(axes[axis].y, &star->turns[axis][1u]);
        NearStore(axes[axis].z, &star->turns[axis][2u]);
        axes[axis] = {V8_blendv_ps(axes[axis].x, straight[axis].x, atRoot),
                      V8_blendv_ps(axes[axis].y, straight[axis].y, atRoot),
                      V8_blendv_ps(axes[axis].z, straight[axis].z, atRoot)};
        isStraight = V8_and_ps(
                isStraight,
                V8_and_ps(
                        V8_cmp_ps(axes[axis].x, straight[axis].x, _CMP_EQ_OQ),
                        V8_and_ps(V8_cmp_ps(axes[axis].y, straight[axis].y,
                                            _CMP_EQ_OQ),
                                  V8_cmp_ps(axes[axis].z, straight[axis].z,
                                            _CMP_EQ_OQ))));
    }
    star->turned = ~static_cast<std::uint32_t>(V8_movemask_ps(isStraight)) & 0xffu;
    star->areAllowed = V8_movemask_ps(V8_cmp_ps(
            NearSkew(axes), V8_set1_ps(NearPartTolerance), _CMP_LT_OQ)) == 0xff;

    star->areTurnedAlike = true;
    const GmIso4 *first = nullptr;
    for (std::size_t lane = 0u; lane < 8u; ++lane) {
        if ((star->turned >> lane & 1u) == 0u) {
            continue;
        }
        if (first == nullptr) {
            first = star->places[lane];
        }
        star->areTurnedAlike = star->areTurnedAlike &&
                std::memcmp(&first->rotation, &star->places[lane]->rotation,
                            sizeof(first->rotation)) == 0;
    }

    TakePlainNearTurns(prepared, star);
    star->areTaken = true;
}

// All lanes' axes, turned with the leaf's and then with the tree's.
FV_PACKET_TARGET void TurnNearStar(
        const OptimizedCpuNearStar &star,
        OptimizedCpuPacketFloatLanes *const (&world)[3u][3u]) noexcept {
    const NearVector rootAxes[3u] = {NearColumn(star.root[0u]),
                                     NearColumn(star.root[1u]),
                                     NearColumn(star.root[2u])};
    const V8F atRoot = NearMaskOf(star.atRoot);
    for (std::size_t axis = 0u; axis < 3u; ++axis) {
        const NearVector turned = NearTurned(
                {NearLoad(star.turns[axis][0u]), NearLoad(star.turns[axis][1u]),
                 NearLoad(star.turns[axis][2u])},
                rootAxes);
        NearStore(V8_blendv_ps(turned.x, rootAxes[axis].x, atRoot),
                  world[axis][0u]);
        NearStore(V8_blendv_ps(turned.y, rootAxes[axis].y, atRoot),
                  world[axis][1u]);
        NearStore(V8_blendv_ps(turned.z, rootAxes[axis].z, atRoot),
                  world[axis][2u]);
    }
}

// Where the leaves are if all of them are plain, whose origins these are. False,
// with nothing done, if the tree is not known to be turned and nothing else or
// a value is nearly zero.
//
// A leaf's axes are sums of three products with the tree's. Of plain leaves
// they have one or two that are not zero, and a zero changes no sum but one that
// is zero itself: without those products it is the same to the last bit.
//
// The squares and products of the tree's axes serve twice. By the world's axes
// i and j, those of each axis with itself add up to 1 for i = j and to 0
// otherwise if the tree is turned and nothing else. That is off by no more in
// any place than the largest singular value of R R' - 1, which R' R - 1 has too:
// so no product of two axes is off by more than three times as much.
// And they turn the ellipsoid, whose matrix in the tree's space has no xy and no
// xz.
FV_PACKET_INLINE bool PlacePlainNearStar(
        const OptimizedCpuNearStar &star,
        const OptimizedCpuNearStarPlace &place,
        const NearVector &origins,
        OptimizedCpuPreparedEllipsoidMeshPacket *prepared,
        OptimizedCpuNearLanes *lanes) {
    const float *const rootX = place.axes;
    const float *const rootY = place.axes + 4u;
    const float *const rootZ = place.axes + 8u;
    const auto next = [](__m128 value) FV_PACKET_LAMBDA {
        return _mm_shuffle_ps(value, value, _MM_SHUFFLE(3, 0, 2, 1));
    };
    const __m128 x = _mm_load_ps(rootX);
    const __m128 y = _mm_load_ps(rootY);
    const __m128 z = _mm_load_ps(rootZ);
    const __m128 nextY = next(y);
    const __m128 nextZ = next(z);
    // xx, yy, zz and xy, yz, zx of the world's.
    const __m128 ofX[2u] = {_mm_mul_ps(x, x), _mm_mul_ps(x, next(x))};
    const __m128 ofY[2u] = {_mm_mul_ps(y, y), _mm_mul_ps(y, nextY)};
    const __m128 ofZ[2u] = {_mm_mul_ps(z, z), _mm_mul_ps(z, nextZ)};
    const __m128 twoYz =
            _mm_add_ps(_mm_mul_ps(y, nextZ), _mm_mul_ps(nextY, z));
    const __m128 lengths = _mm_sub_ps(
            _mm_add_ps(_mm_add_ps(ofX[0u], ofY[0u]), ofZ[0u]),
            _mm_set1_ps(1.0f));
    const __m128 angles = _mm_add_ps(_mm_add_ps(ofX[1u], ofY[1u]), ofZ[1u]);
    const __m128 noSign = _mm_castsi128_ps(_mm_set1_epi32(0x7fffffff));
    const __m128 isTurned = _mm_cmplt_ps(
            _mm_max_ps(_mm_and_ps(lengths, noSign), _mm_and_ps(angles, noSign)),
            _mm_set1_ps(NearPartTolerance / 3.0f));
    // A value whose square is not zero is far above what a product with it
    // could lose.
    const __m128 isNonzero = _mm_cmplt_ps(
            _mm_setzero_ps(),
            _mm_min_ps(_mm_min_ps(ofX[0u], ofY[0u]), ofZ[0u]));
    if ((_mm_movemask_ps(_mm_and_ps(isTurned, isNonzero)) & 0x7) != 0x7) {
        return false;
    }

    // Written and read again: a load puts a value in all lanes for nothing.
    alignas(16) float products[4u][4u];
    _mm_store_ps(products[0u], ofX[1u]);
    _mm_store_ps(products[1u], ofY[1u]);
    _mm_store_ps(products[2u], ofZ[1u]);
    _mm_store_ps(products[3u], twoYz);
    __asm__ volatile("" : : "m"(products) : "memory");

    OptimizedCpuPacketFloatLanes *const world[3u][3u] = {
        {&prepared->worldXx, &prepared->worldXy, &prepared->worldXz},
        {&prepared->worldYx, &prepared->worldYy, &prepared->worldYz},
        {&prepared->worldZx, &prepared->worldZy, &prepared->worldZz},
    };
#if defined(FV_PACKET_MASKS)
    const __mmask8 isAcross = static_cast<__mmask8>(star.across);
#else
    const V8F isAcross = NearLoad(star.isAcross);
#endif
    const V8F sign = V8_set1_ps(-0.0f);
    const V8F yy = NearLoad(star.turns[1u][1u]);
    const V8F yz = NearLoad(star.turns[1u][2u]);
    const V8F zy = NearLoad(star.turns[2u][1u]);
    const V8F zz = NearLoad(star.turns[2u][2u]);
    const V8F squares[4u] = {NearLoad(star.squares[0u]),
                             NearLoad(star.squares[1u]),
                             NearLoad(star.squares[2u]),
                             NearLoad(star.squares[3u])};
    const V8F twiceYz = V8_add_ps(squares[3u], squares[3u]);
    V8F centers[3u];
    // The search waits for the boxes: their sizes come from the axes at once.
    V8F sizes[3u];
    for (std::size_t axis = 0u; axis < 3u; ++axis) {
        const V8F alongX = NearEvery(rootX[axis]);
        const V8F alongY = NearEvery(rootY[axis]);
        const V8F alongZ = NearEvery(rootZ[axis]);
        const V8F turnedY =
                V8_add_ps(V8_mul_ps(alongY, yy), V8_mul_ps(alongZ, yz));
#if defined(FV_PACKET_MASKS)
        NearStore(_mm256_mask_blend_ps(isAcross, alongX, alongZ),
                  world[axis][0u]);
        NearStore(_mm256_mask_xor_ps(turnedY, isAcross, alongX, sign),
                  world[axis][1u]);
#else
        NearStore(V8_blendv_ps(alongX, alongZ, isAcross), world[axis][0u]);
        NearStore(V8_blendv_ps(turnedY, V8_xor_ps(alongX, sign), isAcross),
                  world[axis][1u]);
#endif
        NearStore(V8_add_ps(V8_mul_ps(alongY, zy), V8_mul_ps(alongZ, zz)),
                  world[axis][2u]);
        centers[axis] = V8_add_ps(
                V8_add_ps(V8_add_ps(V8_mul_ps(alongX, origins.x),
                                    V8_mul_ps(alongY, origins.y)),
                          V8_mul_ps(alongZ, origins.z)),
                NearEvery(place.origin[axis]));
        sizes[axis] = V8_fmadd_ps(
                alongY,
                V8_fmadd_ps(alongY, squares[1u], V8_mul_ps(alongZ, twiceYz)),
                V8_fmadd_ps(alongZ, V8_mul_ps(alongZ, squares[2u]),
                            V8_mul_ps(alongX, V8_mul_ps(alongX, squares[0u]))));
    }
    NearStore(centers[0u], &prepared->worldTx);
    NearStore(centers[1u], &prepared->worldTy);
    NearStore(centers[2u], &prepared->worldTz);

    const auto mixed = [&](std::size_t place) FV_PACKET_LAMBDA {
        return V8_fmadd_ps(
                NearEvery(products[3u][place]), squares[3u],
                V8_fmadd_ps(
                        NearEvery(products[2u][place]), squares[2u],
                        V8_fmadd_ps(
                                NearEvery(products[1u][place]), squares[1u],
                                V8_mul_ps(NearEvery(products[0u][place]),
                                          squares[0u]))));
    };
    const NearVector extents = {sizes[0u], sizes[1u], sizes[2u]};
    NearStore(V8_sub_ps(extents.x, extents.z), &lanes->shape[0u]);
    NearStore(V8_sub_ps(extents.y, extents.z), &lanes->shape[1u]);
    NearStore(mixed(0u), &lanes->shape[2u]);
    NearStore(mixed(2u), &lanes->shape[3u]);
    NearStore(mixed(1u), &lanes->shape[4u]);
    NearStore(V8_add_ps(extents.z, NearLoad(star.shapeRoom)),
              &lanes->shape[5u]);
    NearStore(NearLoad(star.longestSquare), &lanes->longestSquare);
    NearSetBoxes({centers[0u], centers[1u], centers[2u]}, extents, lanes);
    return true;
}

// The same for leaves that are turned in any way.
FV_PACKET_TARGET bool PlaceAnyNearStar(
        const OptimizedCpuNearStar &star,
        const NearVector &origins,
        OptimizedCpuPreparedEllipsoidMeshPacket *prepared,
        OptimizedCpuNearLanes *lanes) noexcept {
    const __m128 columns[3u] = {_mm_load_ps(star.root[0u]),
                                _mm_load_ps(star.root[1u]),
                                _mm_load_ps(star.root[2u])};
    // By the world's axis.
    NearThree rootRows = {columns[0u], columns[1u], columns[2u]};
    __m128 unused = _mm_setzero_ps();
    _MM_TRANSPOSE4_PS(rootRows.x, rootRows.y, rootRows.z, unused);
    if (!star.areAllowed || !NearIsRotation(rootRows)) {
        return false;
    }

    // The axes of a leaf that is not turned are the tree's, bit for bit unless
    // one of the values is zero, whose sign the products may change. Those that
    // are turned are so in one way.
    OptimizedCpuPacketFloatLanes *const world[3u][3u] = {
        {&prepared->worldXx, &prepared->worldYx, &prepared->worldZx},
        {&prepared->worldXy, &prepared->worldYy, &prepared->worldZy},
        {&prepared->worldXz, &prepared->worldYz, &prepared->worldZz},
    };
    const __m128 zero = _mm_setzero_ps();
    const int zeros = _mm_movemask_ps(_mm_or_ps(
            _mm_or_ps(_mm_cmpeq_ps(columns[0u], zero),
                      _mm_cmpeq_ps(columns[1u], zero)),
            _mm_cmpeq_ps(columns[2u], zero)));
    if ((zeros & 0x7) != 0 || !star.areTurnedAlike) {
        TurnNearStar(star, world);
    } else {
        const V8F isTurned = NearMaskOf(star.turned);
        // If there is none, it does not matter whose turn this is.
        const std::size_t lane = static_cast<std::size_t>(
                __builtin_ctz(star.turned | 0x80u));
        for (std::size_t axis = 0u; axis < 3u; ++axis) {
            const auto &turn = star.turns[axis];
            alignas(16) std::array<float, 4u> turned;
            _mm_store_ps(
                    turned.data(),
                    _mm_add_ps(
                            _mm_add_ps(
                                    _mm_mul_ps(_mm_set1_ps(turn[0u].values[lane]),
                                               columns[0u]),
                                    _mm_mul_ps(_mm_set1_ps(turn[1u].values[lane]),
                                               columns[1u])),
                            _mm_mul_ps(_mm_set1_ps(turn[2u].values[lane]),
                                       columns[2u])));
            const NearVector straight = NearColumn(star.root[axis]);
            const NearVector other = NearColumn(turned.data());
            NearStore(V8_blendv_ps(straight.x, other.x, isTurned),
                      world[axis][0u]);
            NearStore(V8_blendv_ps(straight.y, other.y, isTurned),
                      world[axis][1u]);
            NearStore(V8_blendv_ps(straight.z, other.z, isTurned),
                      world[axis][2u]);
        }
    }

    const NearVector rootAxes[3u] = {NearColumn(star.root[0u]),
                                     NearColumn(star.root[1u]),
                                     NearColumn(star.root[2u])};
    const NearVector origin = NearColumn(star.root[3u]);
    NearVector centers = NearTurned(origins, rootAxes);
    centers = {V8_add_ps(centers.x, origin.x), V8_add_ps(centers.y, origin.y),
               V8_add_ps(centers.z, origin.z)};
    if (star.atRoot != 0u) {
        const V8F atRoot = NearMaskOf(star.atRoot);
        centers = {V8_blendv_ps(centers.x, origin.x, atRoot),
                   V8_blendv_ps(centers.y, origin.y, atRoot),
                   V8_blendv_ps(centers.z, origin.z, atRoot)};
    }
    NearStore(centers.x, &prepared->worldTx);
    NearStore(centers.y, &prepared->worldTy);
    NearStore(centers.z, &prepared->worldTz);

    NearSetLanes(*prepared, NearLoadAxes(*prepared).of, centers, lanes);
    return true;
}

// Where the leaves are in the tree, and how they are turned if that is new.
FV_PACKET_TARGET void LookAtNearLeaves(
        const OptimizedCpuPreparedEllipsoidMeshPacket &prepared,
        OptimizedCpuNearStar *star) noexcept {
    static_assert(sizeof(GmIso4) == 12u * sizeof(float));
    V8F changes = V8_setzero_ps();
    __m128 rows[8u];
    for (std::size_t lane = 0u; lane < 8u; ++lane) {
        const float *const values = &star->places[lane]->rotation.basisX.x;
        changes = V8_or_ps(changes,
                           V8_xor_ps(V8_loadu_ps(values),
                                     NearLoad(star->taken[lane])));
        rows[lane] = _mm_loadu_ps(values + 8u);
    }
    // The last value of the turns, and the leaves' origins.
    V8F last[4u];
    NearTranspose(rows, last);
    changes = V8_or_ps(changes,
                       V8_xor_ps(last[0u], NearLoad(star->turns[2u][2u])));
    if (V8_movemask_epi8(V8_cmpeq_epi32(V8_castps_si256(changes),
                                        V8_setzero_si256())) != -1 ||
        !star->areTaken) {
        TakeNearTurns(last[0u], prepared, star);
    }
    NearStore(last[1u], &star->origins[0u]);
    NearStore(last[2u], &star->origins[1u]);
    NearStore(last[3u], &star->origins[2u]);
}

FV_PACKET_TARGET bool PlaceNearStar(
        OptimizedCpuNearStar *star,
        const OptimizedCpuNearStarPlace &place,
        OptimizedCpuPreparedEllipsoidMeshPacket *prepared,
        OptimizedCpuNearLanes *lanes) noexcept {
    if (place.lastHeights == nullptr) {
        LookAtNearLeaves(*prepared, star);
    }
    NearVector origins = {NearLoad(star->origins[0u]),
                          NearLoad(star->origins[1u]),
                          NearLoad(star->origins[2u])};
    if (place.lastHeights != nullptr) {
        origins.y = V8_join_ps(V8_low_ps(origins.y),
                               _mm_load_ps(place.lastHeights));
    }
    if (star->arePlain &&
        PlacePlainNearStar(*star, place, origins, prepared, lanes)) {
        return true;
    }
    if (place.onlyPlain) {
        return false;
    }
    if (place.axes != star->root[0u]) {
        for (std::size_t axis = 0u; axis < 3u; ++axis) {
            _mm_store_ps(star->root[axis], _mm_load_ps(place.axes + 4u * axis));
        }
        _mm_store_ps(star->root[3u], _mm_load_ps(place.origin));
    }
    return PlaceAnyNearStar(*star, origins, prepared, lanes);
}

// The ends of the car's box, and the triangles among 32 whose boxes meet it.
#if defined(FV_PACKET_WIDENS_BYTES)
struct NearScanEnds {
    __m256i ends[6u];
};
FV_PACKET_INLINE std::uint32_t NearScan(
        const NearScanEnds &car, const OptimizedCpuNearFaces &set,
        std::size_t first) {
    __m256i apart = _mm256_setzero_si256();
    for (std::size_t row = 0u; row < 6u; ++row) {
        apart = _mm256_or_si256(
                apart,
                _mm256_subs_epi8(
                        car.ends[row],
                        _mm256_load_si256(reinterpret_cast<const __m256i *>(
                                set.ScanEnds(row) + first))));
    }
    return ~static_cast<std::uint32_t>(_mm256_movemask_epi8(apart));
}
#else
struct NearScanEnds {
    __m128i ends[6u];
};
FV_PACKET_INLINE __m128i NearEveryByte(std::int8_t value) {
    return _mm_set1_epi8(value);
}
FV_PACKET_INLINE std::uint32_t NearScan(
        const NearScanEnds &car, const OptimizedCpuNearFaces &set,
        std::size_t first) {
    std::uint32_t apart = 0u;
    for (std::size_t half = 0u; half < 2u; ++half) {
        __m128i any = _mm_setzero_si128();
        for (std::size_t row = 0u; row < 6u; ++row) {
            any = _mm_or_si128(
                    any,
                    _mm_subs_epi8(
                            car.ends[row],
                            _mm_load_si128(reinterpret_cast<const __m128i *>(
                                    set.ScanEnds(row) + first + 16u * half))));
        }
        apart |= static_cast<std::uint32_t>(_mm_movemask_epi8(any))
                << (16u * half);
    }
    return ~apart;
}
#endif

FV_PACKET_TARGET std::size_t FindNearContacts(
        const OptimizedCpuNearFaces &set,
        const OptimizedCpuPreparedEllipsoidMeshPacket &prepared,
        const OptimizedCpuNearLanes &lanes,
        OptimizedCpuPacketTriangle *contacts) noexcept {
    NearScanEnds car;
#if defined(FV_PACKET_WIDENS_BYTES)
    // All six at once, and in the registers of the vectors: the second byte of
    // each is the first after a shift by eight.
    const __m128 middles =
            _mm_setr_ps(set.middle[0u], set.middle[1u], set.middle[2u], 0.0f);
    const __m128 stepsOfAll =
            _mm_setr_ps(set.steps[0u], set.steps[1u], set.steps[2u], 0.0f);
    const auto endsOfAll = [&](__m128 distances) FV_PACKET_LAMBDA {
        return _mm256_broadcastsi128_si256(
                _mm_cvtps_epi32(_mm_mul_ps(distances, stepsOfAll)));
    };
    const __m256i upwards = endsOfAll(
            _mm_sub_ps(_mm_load_ps(&lanes.maximumOfAll.x), middles));
    const __m256i downwards = endsOfAll(
            _mm_sub_ps(middles, _mm_load_ps(&lanes.minimumOfAll.x)));
    for (std::size_t axis = 0u; axis < 3u; ++axis) {
        const __m256i place =
                _mm256_set1_epi8(static_cast<char>(4u * axis + 1u));
        car.ends[axis] = _mm256_shuffle_epi8(upwards, place);
        car.ends[axis + 3u] = _mm256_shuffle_epi8(downwards, place);
    }
#else
    {
        const float lowest[3u] = {lanes.minimumOfAll.x, lanes.minimumOfAll.y,
                                  lanes.minimumOfAll.z};
        const float highest[3u] = {lanes.maximumOfAll.x, lanes.maximumOfAll.y,
                                   lanes.maximumOfAll.z};
        for (std::size_t axis = 0u; axis < 3u; ++axis) {
            const auto end = [&](float distance) {
                return static_cast<std::int8_t>(
                        _mm_cvtss_si32(_mm_set_ss(distance * set.steps[axis])) >>
                        8);
            };
            car.ends[axis] =
                    NearEveryByte(end(highest[axis] - set.middle[axis]));
            car.ends[axis + 3u] =
                    NearEveryByte(end(set.middle[axis] - lowest[axis]));
        }
    }
#endif
    const V8F middle[3u] = {V8_set1_ps(set.middle[0u]),
                            V8_set1_ps(set.middle[1u]),
                            V8_set1_ps(set.middle[2u])};
    const NearVector center = {
        V8_sub_ps(NearLoad(prepared.worldTx), middle[0u]),
        V8_sub_ps(NearLoad(prepared.worldTy), middle[1u]),
        V8_sub_ps(NearLoad(prepared.worldTz), middle[2u])};
    const auto endsOf = [&](std::size_t axis) FV_PACKET_LAMBDA {
        const V8F steps = V8_set1_ps(set.steps[axis]);
        return NearEnds(
                V8_cvtps_epi32(V8_mul_ps(
                        V8_sub_ps(NearLoad(lanes.maximum[axis]), middle[axis]),
                        steps)),
                V8_cvtps_epi32(V8_mul_ps(
                        V8_sub_ps(middle[axis], NearLoad(lanes.minimum[axis])),
                        steps)));
    };
    const V8I endsX = endsOf(0u);
    const V8I endsY = endsOf(1u);
    const V8I endsZ = endsOf(2u);
    const V8F shape0 = NearLoad(lanes.shape[0u]);
    const V8F shape1 = NearLoad(lanes.shape[1u]);
    const V8F shape2 = NearLoad(lanes.shape[2u]);
    const V8F shape3 = NearLoad(lanes.shape[3u]);
    const V8F shape4 = NearLoad(lanes.shape[4u]);
    const V8F shape5 = NearLoad(lanes.shape[5u]);
    const V8F squaredRadius = NearLoad(lanes.longestSquare);
    const V8F zero = V8_setzero_ps();

    const auto height = [&](const std::array<float, 4u> &plane)
            FV_PACKET_LAMBDA {
        return V8_fmadd_ps(
                V8_set1_ps(plane[2u]), center.z,
                V8_fmadd_ps(V8_set1_ps(plane[1u]), center.y,
                            V8_fmsub_ps(V8_set1_ps(plane[0u]), center.x,
                                        V8_set1_ps(plane[3u]))));
    };
    // By their signs: the lanes whose boxes do not come to the triangle's, and
    // those that are not in front of its plane.
    const auto outside = [&](const OptimizedCpuNearFace &face, V8F above)
            FV_PACKET_LAMBDA {
        const V8I apart = NearAnyNegative(
                V8_subs_epi16(endsX, NearEveryInt(face.ends[0u])),
                V8_subs_epi16(endsY, NearEveryInt(face.ends[1u])),
                V8_subs_epi16(endsZ, NearEveryInt(face.ends[2u])));
        const V8F inFront = V8_add_ps(above, V8_set1_ps(face.behind));
        return V8_or_ps(inFront, V8_castsi256_ps(apart));
    };
    // And those that are farther than the ellipsoid reaches, or than the ball
    // around it: a contact is at a point of it that the ellipsoid holds, no
    // farther from the center than the longest radius and no nearer than the
    // way to the plane and, within it, to an edge that the center is outside
    // of. Either of the two decides by its sign.
    const auto farther = [&](const OptimizedCpuNearFace &face, V8F gap)
            FV_PACKET_LAMBDA {
        V8F reach = V8_fmadd_ps(V8_set1_ps(face.products[0u]), shape0, shape5);
        reach = V8_fmadd_ps(V8_set1_ps(face.products[1u]), shape1, reach);
        reach = V8_fmadd_ps(V8_set1_ps(face.products[2u]), shape2, reach);
        reach = V8_fmadd_ps(V8_set1_ps(face.products[3u]), shape3, reach);
        reach = V8_fmadd_ps(V8_set1_ps(face.products[4u]), shape4, reach);
        const V8F beside = V8_max_ps(
                V8_max_ps(height(face.edges[0u]), height(face.edges[1u])),
                V8_max_ps(height(face.edges[2u]), zero));
        return V8_or_ps(V8_fnmadd_ps(gap, gap, reach),
                        V8_fnmadd_ps(gap, gap,
                                     V8_fnmadd_ps(beside, beside,
                                                  squaredRadius)));
    };

    // From this many triangles on, the ways to the edges are left for a second
    // loop: most triangles are out before. For fewer, the end of one more loop
    // that the processor does not foresee costs more.
    constexpr std::size_t Many = 16u;
    constexpr std::size_t MaximumWords = 16u;
    std::size_t found = 0u;
    for (std::size_t start = 0u; start < set.size;
         start += 64u * MaximumWords) {
        const std::size_t end = std::min(set.size, start + 64u * MaximumWords);
        std::uint64_t words[MaximumWords];
        std::size_t firsts[MaximumWords];
        std::size_t used = 0u;
        std::size_t candidates = 0u;
        for (std::size_t first = start; first < end; first += 64u) {
            std::uint64_t left = NearScan(car, set, first);
            if (first + 32u < end) {
                left |= static_cast<std::uint64_t>(
                                NearScan(car, set, first + 32u))
                        << 32u;
            }
            words[used] = left;
            firsts[used] = first;
            used += left != 0u ? 1u : 0u;
            candidates += NearCountOfWord(left);
        }
        if (candidates < Many) {
            for (std::size_t word = 0u; word < used; ++word) {
                for (std::uint64_t left = words[word]; left != 0u;
                     left &= left - 1u) {
                    const OptimizedCpuNearFace &face =
                            set.faces[firsts[word] +
                                      static_cast<std::size_t>(
                                              __builtin_ctzll(left))];
                    const V8F above = height(face.plane);
                    const std::uint32_t laneMask = static_cast<std::uint32_t>(
                            V8_movemask_ps(V8_or_ps(
                                    farther(face, V8_max_ps(above, zero)),
                                    outside(face, above)))) ^ 0xffu;
                    contacts[found] = {face.recordIndex, face.cellIndex,
                                       laneMask, 0u};
                    found += laneMask != 0u ? 1u : 0u;
                }
            }
            continue;
        }
        // The ball without the edges leaves out only what it leaves out with
        // them: a square less, rounded or not, is no larger. So the same lanes
        // are left in the end.
        std::size_t kept = found;
        for (std::size_t word = 0u; word < used; ++word) {
            for (std::uint64_t left = words[word]; left != 0u;
                 left &= left - 1u) {
                const std::size_t number =
                        firsts[word] +
                        static_cast<std::size_t>(__builtin_ctzll(left));
                const OptimizedCpuNearFace &face = set.faces[number];
                const V8F above = height(face.plane);
                const V8F gap = V8_max_ps(above, zero);
                const std::uint32_t laneMask = static_cast<std::uint32_t>(
                        V8_movemask_ps(V8_or_ps(
                                V8_fnmadd_ps(gap, gap, squaredRadius),
                                outside(face, above)))) ^ 0xffu;
                contacts[kept].recordIndex = static_cast<u32>(number);
                contacts[kept].laneMask = laneMask;
                kept += laneMask != 0u ? 1u : 0u;
            }
        }
        for (std::size_t at = found; at < kept; ++at) {
            const OptimizedCpuNearFace &face =
                    set.faces[contacts[at].recordIndex];
            const V8F gap = V8_max_ps(height(face.plane), zero);
            const std::uint32_t laneMask =
                    contacts[at].laneMask &
                    ~static_cast<std::uint32_t>(
                            V8_movemask_ps(farther(face, gap)));
            contacts[found] = {face.recordIndex, face.cellIndex, laneMask, 0u};
            found += laneMask != 0u ? 1u : 0u;
        }
    }
    return found;
}
