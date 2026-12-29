// The walks down the trees of boxes to the triangles around the car, for one
// instruction set: included by optimized_cpu_near_triangles.cpp after
// optimized_cpu_near_triangles_kernel.inc.

// The upper ends of a query in the low halves and the lower ones' negatives in
// the high halves, by axis, in all lanes.
struct NearQuery {
    V8I x;
    V8I y;
    V8I z;
};

FV_PACKET_INLINE __m128 NearLoadThree(const GmVec3 &value) {
    return _mm_setr_ps(value.x, value.y, value.z, 0.0f);
}

FV_PACKET_INLINE void NearStoreQueryEnds(
        const OptimizedCpuNearBoxLevels &tree,
        __m128 center,
        __m128 halfExtents,
        std::array<std::int32_t, 4u> *ends) {
    const __m128 middle = _mm_sub_ps(center, NearLoadThree(tree.middle));
    const __m128 steps = NearLoadThree(tree.steps);
    const auto end = [&](__m128 distance) FV_PACKET_LAMBDA {
        return _mm_cvtps_epi32(_mm_max_ps(
                _mm_min_ps(_mm_mul_ps(distance, steps), _mm_set1_ps(32760.0f)),
                _mm_set1_ps(-32760.0f)));
    };
    _mm_store_si128(
            reinterpret_cast<__m128i *>(ends->data()),
            _mm_or_si128(
                    _mm_and_si128(end(_mm_add_ps(halfExtents, middle)),
                                  _mm_set1_epi32(0xffff)),
                    _mm_slli_epi32(end(_mm_sub_ps(halfExtents, middle)), 16)));
}

FV_PACKET_INLINE NearQuery NearLoadQuery(
        const std::array<std::int32_t, 4u> &ends) {
    return {NearEveryInt(ends[0u]), NearEveryInt(ends[1u]),
            NearEveryInt(ends[2u])};
}

// The lanes that no axis keeps apart from the query.
FV_PACKET_INLINE std::uint32_t NearLanesMeeting(
        const OptimizedCpuNearBoxGroup &group, const NearQuery &query) {
    const auto apart = [&](V8I ends, std::size_t axis) FV_PACKET_LAMBDA {
        return V8_subs_epi16(
                ends, V8_castps_si256(V8_load_ps(reinterpret_cast<const float *>(
                              group.ends[axis].data()))));
    };
    return static_cast<std::uint32_t>(V8_movemask_ps(V8_castsi256_ps(
                   NearAnyNegative(apart(query.x, 0u), apart(query.y, 1u),
                                   apart(query.z, 2u))))) ^
            0xffu;
}

// Writes the numbers of the boxes that meet the query, with room for eight, and
// returns how many they are.
FV_PACKET_INLINE std::size_t NearWriteFound(
        const OptimizedCpuNearBoxGroup &group,
        const NearQuery &query,
        const NearQuery &needleQuery,
        u32 *numbers) {
    std::uint32_t bits = NearLanesMeeting(group, query);
    if (group.needleLanes != 0u) {
        bits |= NearLanesMeeting(group, needleQuery) & group.needleLanes;
    }
    bits &= group.lanes;
    NearStoreNumbers(bits, group.first, numbers);
    return NearCountOf(bits);
}

FV_PACKET_INLINE void NearFetch(
        const void *place, const u32 *numbers, std::size_t count,
        std::size_t size) {
    for (std::size_t index = 0u; index < count; ++index) {
        for (std::size_t offset = 0u; offset < size; offset += 64u) {
            _mm_prefetch(static_cast<const char *>(place) +
                                 numbers[index] * size + offset,
                         _MM_HINT_T0);
        }
    }
}

// FindOptimizedCpuNearBoxes, with twice this room for numbers.
FV_PACKET_TARGET std::size_t FindNearBoxes(
        const OptimizedCpuNearBoxLevels &tree,
        std::size_t room,
        const GmBoxAligned &query,
        const GmVec3 &needleHalfExtents,
        const void *targets,
        std::size_t targetSize,
        u32 *numbers) noexcept {
    const __m128 center = NearLoadThree(query.center);
    alignas(16) std::array<std::int32_t, 4u> ends;
    alignas(16) std::array<std::int32_t, 4u> needleEnds;
    NearStoreQueryEnds(tree, center, NearLoadThree(query.halfExtents), &ends);
    NearStoreQueryEnds(tree, center, NearLoadThree(needleHalfExtents),
                       &needleEnds);
    const NearQuery all = NearLoadQuery(ends);
    const NearQuery needles = NearLoadQuery(needleEnds);
    // Each level takes the numbers of one half to the other; the last one
    // leaves them in the first.
    u32 *const second = numbers + room;
    u32 *found = tree.levelCount % 2u == 0u ? numbers : second;
    u32 *next = tree.levelCount % 2u == 0u ? second : numbers;
    std::size_t count = tree.outermostCount;
    for (std::size_t index = 0u; index < count; ++index) {
        found[index] = tree.firstOutermost + static_cast<u32>(index);
    }
    for (u32 level = tree.levelCount; level-- > 0u;) {
        std::size_t nextCount = 0u;
        for (std::size_t index = 0u; index < count; ++index) {
            nextCount += NearWriteFound(tree.groups[found[index]], all, needles,
                                        next + nextCount);
        }
        NearFetch(level == 0u ? targets : tree.groups, next, nextCount,
                  level == 0u ? targetSize : sizeof(*tree.groups));
        count = nextCount;
        std::swap(found, next);
    }
    return count;
}

// WalkOptimizedCpuNearMeshes.
FV_PACKET_TARGET void WalkNearMeshes(
        const OptimizedCpuNearSceneMesh *meshes,
        const u32 *meshNumbers,
        std::size_t count,
        const GmVec3 &minimum,
        const GmVec3 &maximum,
        const GmBoxAligned &region,
        OptimizedCpuNearWalk *walks,
        std::vector<u32> *numbers) {
    std::size_t used = 0u;
    const auto makeRoomFor = [&](std::size_t more) {
        if (numbers->size() < used + more) {
            MakeOptimizedCpuNearListLonger(numbers, 2u * (used + more));
        }
    };
    for (std::size_t index = 0u; index < count; ++index) {
        const OptimizedCpuNearBoxLevels &tree = meshes[meshNumbers[index]].tree;
        for (std::size_t group = 0u; group < tree.outermostCount; ++group) {
            const char *const place = reinterpret_cast<const char *>(
                    tree.groups + tree.firstOutermost + group);
            _mm_prefetch(place, _MM_HINT_T0);
            _mm_prefetch(place + 64u, _MM_HINT_T0);
        }
    }
    u32 mostLevels = 0u;
    for (std::size_t index = 0u; index < count; ++index) {
        const OptimizedCpuNearSceneMesh &mesh = meshes[meshNumbers[index]];
        OptimizedCpuNearWalk &walk = walks[index];
        walk.levels = 0u;
        walk.count = 0u;
        if (mesh.tree.groups == nullptr) {
            continue;
        }
        const OptimizedCpuNearMargins margins = OptimizedCpuNearMarginsOf(
                mesh.iso, mesh.skew, minimum, maximum);
        walk.margins = margins;
        // Farther out for the triangles that are touched from there.
        const float pointMargin =
                margins.point * (margins.reach + 4.0f * mesh.size);
        const float tilt =
                pointMargin * std::min(mesh.slack, OptimizedCpuOrdinarySlack);
        const float needleTilt = pointMargin * mesh.slack;
        // The columns of a rotation are the rows of its inverse; how far it is
        // from one is in the margins.
        const __m128 columnX = NearLoadThree(mesh.iso.rotation.basisX);
        const __m128 columnY = NearLoadThree(mesh.iso.rotation.basisY);
        const __m128 columnZ = NearLoadThree(mesh.iso.rotation.basisZ);
        const __m128 low = _mm_unpacklo_ps(columnX, columnY);
        const __m128 high = _mm_unpackhi_ps(columnX, columnY);
        const __m128 rows[3u] = {
            _mm_movelh_ps(low, columnZ),
            _mm_shuffle_ps(low, columnZ, _MM_SHUFFLE(3, 1, 3, 2)),
            _mm_shuffle_ps(high, columnZ, _MM_SHUFFLE(3, 2, 1, 0)),
        };
        const auto turned = [&](__m128 x, __m128 y, __m128 z, float valueX,
                                float valueY, float valueZ) FV_PACKET_LAMBDA {
            return V4_fmadd_ps(
                    x, _mm_set1_ps(valueX),
                    V4_fmadd_ps(y, _mm_set1_ps(valueY),
                                _mm_mul_ps(z, _mm_set1_ps(valueZ))));
        };
        const __m128 center = turned(
                rows[0u], rows[1u], rows[2u],
                region.center.x - mesh.iso.translation.x,
                region.center.y - mesh.iso.translation.y,
                region.center.z - mesh.iso.translation.z);
        const __m128 sign = _mm_set1_ps(-0.0f);
        const __m128 size = turned(
                _mm_andnot_ps(sign, rows[0u]), _mm_andnot_ps(sign, rows[1u]),
                _mm_andnot_ps(sign, rows[2u]), region.halfExtents.x,
                region.halfExtents.y, region.halfExtents.z);
        const __m128 loose =
                _mm_mul_ps(size, _mm_set1_ps(OptimizedCpuNearLooseness));
        const __m128 wide = _mm_add_ps(size, _mm_set1_ps(margins.mesh));
        NearStoreQueryEnds(
                mesh.tree, center,
                _mm_add_ps(wide, _mm_min_ps(_mm_set1_ps(tilt), loose)),
                &walk.ends);
        NearStoreQueryEnds(
                mesh.tree, center,
                _mm_add_ps(wide, _mm_min_ps(_mm_set1_ps(needleTilt), loose)),
                &walk.needleEnds);
        walk.levels = mesh.tree.levelCount;
        mostLevels = std::max(mostLevels, walk.levels);
        walk.first = static_cast<u32>(used);
        walk.count = mesh.tree.outermostCount;
        makeRoomFor(walk.count);
        for (u32 number = 0u; number < walk.count; ++number) {
            (*numbers)[used++] = mesh.tree.firstOutermost + number;
        }
    }
    // Every level's memory of all the meshes is on its way before the first of
    // it is looked at.
    for (; mostLevels != 0u; --mostLevels) {
        for (std::size_t index = 0u; index < count; ++index) {
            OptimizedCpuNearWalk &walk = walks[index];
            if (walk.levels == 0u) {
                continue;
            }
            const OptimizedCpuNearSceneMesh &mesh = meshes[meshNumbers[index]];
            makeRoomFor(8u * std::size_t{walk.count} + 8u);
            const NearQuery all = NearLoadQuery(walk.ends);
            const NearQuery needles = NearLoadQuery(walk.needleEnds);
            const u32 *const groups = numbers->data() + walk.first;
            u32 *const found = numbers->data() + used;
            std::size_t foundCount = 0u;
            for (u32 number = 0u; number < walk.count; ++number) {
                foundCount += NearWriteFound(mesh.tree.groups[groups[number]],
                                             all, needles, found + foundCount);
            }
            --walk.levels;
            if (walk.levels == 0u) {
                NearFetch(mesh.triangles, found, foundCount,
                          sizeof(*mesh.triangles));
            } else {
                NearFetch(mesh.tree.groups, found, foundCount,
                          sizeof(*mesh.tree.groups));
            }
            walk.first = static_cast<u32>(used);
            walk.count = static_cast<u32>(foundCount);
            used += foundCount;
        }
    }
}
