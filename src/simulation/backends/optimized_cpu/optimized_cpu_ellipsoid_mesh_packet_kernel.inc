// The eight-lane ellipsoid / mesh collision packet, for one instruction set:
// included by optimized_cpu_ellipsoid_mesh_packet.cpp once per set, in a
// namespace of its own, after the set's operations (V8F, V8_add_ps...:
// optimized_cpu_packet_simd_avx.inc or _sse2.inc) and FV_PACKET_TARGET /
// FV_PACKET_INLINE (its function attributes). Every set computes the same
// lanes bit for bit.

struct Vec3x8 {
    V8F x;
    V8F y;
    V8F z;
};

struct Mat3x8 {
    V8F xx, xy, xz;
    V8F yx, yy, yz;
    V8F zx, zy, zz;
};

struct Iso3x8 {
    Mat3x8 rotation;
    Vec3x8 translation;
};

struct Boxx8 {
    Vec3x8 center;
    Vec3x8 halfExtents;
};

FV_PACKET_INLINE V8F Load(const std::array<float, PacketWidth> &values) {
    return V8_load_ps(values.data());
}

FV_PACKET_INLINE V8F MaskForBits(std::uint32_t bits) {
    const V8I bitValues = V8_setr_epi32(
            0x01, 0x02, 0x04, 0x08,
            0x10, 0x20, 0x40, 0x80);
    const V8I selected = V8_and_si256(
            V8_set1_epi32(static_cast<int>(bits)), bitValues);
    return V8_castsi256_ps(
            V8_cmpeq_epi32(selected, bitValues));
}

FV_PACKET_INLINE std::uint32_t Bits(V8F mask) {
    return static_cast<std::uint32_t>(V8_movemask_ps(mask));
}

FV_PACKET_INLINE V8F And(V8F left, V8F right) {
    return V8_and_ps(left, right);
}

FV_PACKET_INLINE V8F AndNot(V8F left, V8F right) {
    return V8_andnot_ps(left, right);
}

FV_PACKET_INLINE V8F Or(V8F left, V8F right) {
    return V8_or_ps(left, right);
}

FV_PACKET_INLINE V8F Select(V8F mask, V8F yes, V8F no) {
    return V8_blendv_ps(no, yes, mask);
}

FV_PACKET_INLINE V8F Abs(V8F value) {
    return V8_andnot_ps(V8_set1_ps(-0.0f), value);
}

FV_PACKET_INLINE V8F Dot(const Vec3x8 &left, const Vec3x8 &right) {
    const V8F xy = V8_add_ps(
            V8_mul_ps(left.x, right.x),
            V8_mul_ps(left.y, right.y));
    return V8_add_ps(xy, V8_mul_ps(left.z, right.z));
}

FV_PACKET_INLINE Vec3x8 Add(const Vec3x8 &left, const Vec3x8 &right) {
    return {
        V8_add_ps(left.x, right.x),
        V8_add_ps(left.y, right.y),
        V8_add_ps(left.z, right.z),
    };
}

FV_PACKET_INLINE Vec3x8 Subtract(const Vec3x8 &left,
                               const Vec3x8 &right) {
    return {
        V8_sub_ps(left.x, right.x),
        V8_sub_ps(left.y, right.y),
        V8_sub_ps(left.z, right.z),
    };
}

FV_PACKET_INLINE Vec3x8 Scale(const Vec3x8 &value, V8F scale) {
    return {
        V8_mul_ps(value.x, scale),
        V8_mul_ps(value.y, scale),
        V8_mul_ps(value.z, scale),
    };
}

FV_PACKET_INLINE Vec3x8 Negate(const Vec3x8 &value) {
    const V8F sign = V8_set1_ps(-0.0f);
    return {
        V8_xor_ps(value.x, sign),
        V8_xor_ps(value.y, sign),
        V8_xor_ps(value.z, sign),
    };
}

FV_PACKET_INLINE Vec3x8 Cross(const Vec3x8 &left, const Vec3x8 &right) {
    return {
        V8_sub_ps(V8_mul_ps(left.y, right.z),
                      V8_mul_ps(left.z, right.y)),
        V8_sub_ps(V8_mul_ps(left.z, right.x),
                      V8_mul_ps(left.x, right.z)),
        V8_sub_ps(V8_mul_ps(left.x, right.y),
                      V8_mul_ps(left.y, right.x)),
    };
}

FV_PACKET_INLINE Vec3x8 Broadcast(const GmVec3 &value) {
    return {
        V8_set1_ps(value.x),
        V8_set1_ps(value.y),
        V8_set1_ps(value.z),
    };
}

FV_PACKET_INLINE Vec3x8 ZeroVector(void) {
    const V8F zero = V8_setzero_ps();
    return {zero, zero, zero};
}

FV_PACKET_INLINE Vec3x8 TransformDirection(const Mat3x8 &matrix,
                                         const Vec3x8 &value) {
    return {
        V8_add_ps(
                V8_add_ps(V8_mul_ps(matrix.xx, value.x),
                              V8_mul_ps(matrix.xy, value.y)),
                V8_mul_ps(matrix.xz, value.z)),
        V8_add_ps(
                V8_add_ps(V8_mul_ps(matrix.yx, value.x),
                              V8_mul_ps(matrix.yy, value.y)),
                V8_mul_ps(matrix.yz, value.z)),
        V8_add_ps(
                V8_add_ps(V8_mul_ps(matrix.zx, value.x),
                              V8_mul_ps(matrix.zy, value.y)),
                V8_mul_ps(matrix.zz, value.z)),
    };
}

FV_PACKET_INLINE Vec3x8 TransformPoint(const Iso3x8 &transform,
                                     const Vec3x8 &value) {
    return Add(TransformDirection(transform.rotation, value),
               transform.translation);
}

FV_PACKET_INLINE Vec3x8 Normalize(const Vec3x8 &value,
                                V8F activeMask) {
    const V8F lengthSquared = Dot(value, value);
    const V8F normalizeMask = And(
            activeMask,
            V8_cmp_ps(
                    V8_set1_ps(
                            PhysicsTolerance::SurfaceDirectionLengthSquared),
                    lengthSquared,
                    _CMP_LT_OQ));
    const V8F safeLengthSquared = Select(
            normalizeMask, lengthSquared, V8_set1_ps(1.0f));
    const V8F inverseLength = V8_div_ps(
            V8_set1_ps(1.0f), V8_sqrt_ps(safeLengthSquared));
    const Vec3x8 normalized = Scale(value, inverseLength);
    return {
        Select(normalizeMask, normalized.x, value.x),
        Select(normalizeMask, normalized.y, value.y),
        Select(normalizeMask, normalized.z, value.z),
    };
}

FV_PACKET_INLINE Iso3x8 LoadIso(
        const OptimizedCpuPreparedEllipsoidMeshPacket &prepared) {
    return {
        {
            Load(prepared.worldXx.values),
            Load(prepared.worldXy.values),
            Load(prepared.worldXz.values),
            Load(prepared.worldYx.values),
            Load(prepared.worldYy.values),
            Load(prepared.worldYz.values),
            Load(prepared.worldZx.values),
            Load(prepared.worldZy.values),
            Load(prepared.worldZz.values),
        },
        {
            Load(prepared.worldTx.values),
            Load(prepared.worldTy.values),
            Load(prepared.worldTz.values),
        },
    };
}

FV_PACKET_INLINE void Store(V8F value,
                          std::array<float, PacketWidth> *output) {
    V8_store_ps(output->data(), value);
}

FV_PACKET_INLINE void Store(const Vec3x8 &value,
                          std::array<float, PacketWidth> *x,
                          std::array<float, PacketWidth> *y,
                          std::array<float, PacketWidth> *z) {
    Store(value.x, x);
    Store(value.y, y);
    Store(value.z, z);
}

FV_PACKET_INLINE Iso3x8 BroadcastIso(const GmIso4 &transform) {
    return {
        {
            V8_set1_ps(transform.rotation.basisX.x),
            V8_set1_ps(transform.rotation.basisY.x),
            V8_set1_ps(transform.rotation.basisZ.x),
            V8_set1_ps(transform.rotation.basisX.y),
            V8_set1_ps(transform.rotation.basisY.y),
            V8_set1_ps(transform.rotation.basisZ.y),
            V8_set1_ps(transform.rotation.basisX.z),
            V8_set1_ps(transform.rotation.basisY.z),
            V8_set1_ps(transform.rotation.basisZ.z),
        },
        {
            V8_set1_ps(transform.translation.x),
            V8_set1_ps(transform.translation.y),
            V8_set1_ps(transform.translation.z),
        },
    };
}

FV_PACKET_INLINE Mat3x8 ComposeRotation(const Mat3x8 &first,
                                      const Mat3x8 &second) {
    const Vec3x8 basisX =
            TransformDirection(second, {first.xx, first.yx, first.zx});
    const Vec3x8 basisY =
            TransformDirection(second, {first.xy, first.yy, first.zy});
    const Vec3x8 basisZ =
            TransformDirection(second, {first.xz, first.yz, first.zz});
    return {
        basisX.x, basisY.x, basisZ.x,
        basisX.y, basisY.y, basisZ.y,
        basisX.z, basisY.z, basisZ.z,
    };
}

FV_PACKET_INLINE Iso3x8 Compose(const Iso3x8 &first,
                              const Iso3x8 &second) {
    return {
        ComposeRotation(first.rotation, second.rotation),
        TransformPoint(second, first.translation),
    };
}

FV_PACKET_INLINE Iso3x8 Inverse(const Iso3x8 &transform) {
    const Mat3x8 inverseRotation = {
        transform.rotation.xx,
        transform.rotation.yx,
        transform.rotation.zx,
        transform.rotation.xy,
        transform.rotation.yy,
        transform.rotation.zy,
        transform.rotation.xz,
        transform.rotation.yz,
        transform.rotation.zz,
    };
    return {
        inverseRotation,
        TransformDirection(inverseRotation, Negate(transform.translation)),
    };
}

// What the products of finite values with zero leave of a sum: its sign if the
// rest is zero, too, which is negative only if every part is.
FV_PACKET_INLINE V8F ZeroOf(V8F first, V8F second) {
    return V8_and_ps(V8_and_ps(first, second), V8_set1_ps(-0.0f));
}

// Compose for a first transform that only stretches along the axes.
FV_PACKET_INLINE Mat3x8 ComposeRotation(const Vec3x8 &scale,
                                      const Mat3x8 &second) {
    return {
        V8_add_ps(V8_mul_ps(second.xx, scale.x), ZeroOf(second.xy, second.xz)),
        V8_add_ps(V8_mul_ps(second.xy, scale.y), ZeroOf(second.xx, second.xz)),
        V8_add_ps(V8_mul_ps(second.xz, scale.z), ZeroOf(second.xx, second.xy)),
        V8_add_ps(V8_mul_ps(second.yx, scale.x), ZeroOf(second.yy, second.yz)),
        V8_add_ps(V8_mul_ps(second.yy, scale.y), ZeroOf(second.yx, second.yz)),
        V8_add_ps(V8_mul_ps(second.yz, scale.z), ZeroOf(second.yx, second.yy)),
        V8_add_ps(V8_mul_ps(second.zx, scale.x), ZeroOf(second.zy, second.zz)),
        V8_add_ps(V8_mul_ps(second.zy, scale.y), ZeroOf(second.zx, second.zz)),
        V8_add_ps(V8_mul_ps(second.zz, scale.z), ZeroOf(second.zx, second.zy)),
    };
}

FV_PACKET_INLINE Iso3x8 Compose(const Vec3x8 &scale, const Iso3x8 &second) {
    const Mat3x8 &rotation = second.rotation;
    return {
        ComposeRotation(scale, rotation),
        {
            V8_add_ps(ZeroOf(And(rotation.xx, rotation.xy), rotation.xz),
                      second.translation.x),
            V8_add_ps(ZeroOf(And(rotation.yx, rotation.yy), rotation.yz),
                      second.translation.y),
            V8_add_ps(ZeroOf(And(rotation.zx, rotation.zy), rotation.zz),
                      second.translation.z),
        },
    };
}

FV_PACKET_INLINE Iso3x8 ScaleRows(const Iso3x8 &transform,
                                const Vec3x8 &rowScale) {
    const Mat3x8 &rotation = transform.rotation;
    return {
        {
            V8_mul_ps(rowScale.x, rotation.xx),
            V8_mul_ps(rotation.xy, rowScale.x),
            V8_mul_ps(rowScale.x, rotation.xz),
            V8_mul_ps(rowScale.y, rotation.yx),
            V8_mul_ps(rotation.yy, rowScale.y),
            V8_mul_ps(rowScale.y, rotation.yz),
            V8_mul_ps(rowScale.z, rotation.zx),
            V8_mul_ps(rotation.zy, rowScale.z),
            V8_mul_ps(rowScale.z, rotation.zz),
        },
        {
            V8_mul_ps(transform.translation.x, rowScale.x),
            V8_mul_ps(transform.translation.y, rowScale.y),
            V8_mul_ps(transform.translation.z, rowScale.z),
        },
    };
}

FV_PACKET_INLINE Boxx8 TransformEllipsoidBox(
        const Iso3x8 &transform,
        const Vec3x8 &radii) {
    const Mat3x8 absoluteRotation = {
        Abs(transform.rotation.xx),
        Abs(transform.rotation.xy),
        Abs(transform.rotation.xz),
        Abs(transform.rotation.yx),
        Abs(transform.rotation.yy),
        Abs(transform.rotation.yz),
        Abs(transform.rotation.zx),
        Abs(transform.rotation.zy),
        Abs(transform.rotation.zz),
    };
    // Its middle is the place itself, but for the sign of a zero, which the
    // tests with the box do not see. (With a value that is not finite in the
    // rotation, half the box is none, too, and the tests pass as they did.)
    return {
        transform.translation,
        TransformDirection(absoluteRotation, radii),
    };
}

FV_PACKET_INLINE V8F BoundsMask(const Boxx8 &queries,
                                 const GmBoxAligned &candidate,
                                 V8F activeMask) {
    const V8F rejectZ = V8_cmp_ps(
            V8_add_ps(V8_set1_ps(candidate.halfExtents.z),
                          queries.halfExtents.z),
            Abs(V8_sub_ps(V8_set1_ps(candidate.center.z),
                              queries.center.z)),
            _CMP_LT_OQ);
    const V8F rejectY = V8_cmp_ps(
            V8_add_ps(V8_set1_ps(candidate.halfExtents.y),
                          queries.halfExtents.y),
            Abs(V8_sub_ps(V8_set1_ps(candidate.center.y),
                              queries.center.y)),
            _CMP_LT_OQ);
    const V8F rejectX = V8_cmp_ps(
            V8_add_ps(V8_set1_ps(candidate.halfExtents.x),
                          queries.halfExtents.x),
            Abs(V8_sub_ps(V8_set1_ps(candidate.center.x),
                              queries.center.x)),
            _CMP_LT_OQ);
    return AndNot(Or(Or(rejectZ, rejectY), rejectX), activeMask);
}

struct PacketGroupQueryBounds {
    __m128 minimumCenter;
    __m128 maximumCenter;
    __m128 maximumHalfExtents;
};

FV_PACKET_INLINE V8I InvalidPacketGroupFloatLanes(
        V8F values,
        bool rejectNegative) {
    const V8I bits = V8_castps_si256(values);
    const V8I magnitude = V8_and_si256(
            bits, V8_set1_epi32(0x7fffffffu));
    const V8I exponent = V8_srli_epi32(magnitude, 23u);
    const V8I zero = V8_cmpeq_epi32(
            magnitude, V8_setzero_si256());
    const V8I belowMinimum = V8_cmpgt_epi32(
            V8_set1_epi32(67), exponent);
    const V8I aboveMaximum = V8_cmpgt_epi32(
            exponent, V8_set1_epi32(187));
    V8I invalid = V8_andnot_si256(
            zero, V8_or_si256(belowMinimum, aboveMaximum));
    if (rejectNegative) {
        invalid = V8_or_si256(
                invalid, V8_srai_epi32(bits, 31u));
    }
    return invalid;
}

FV_PACKET_INLINE float HorizontalMinimum(V8F values) {
    values = V8_min_ps(
            values, V8_permute2f128_ps(values, values, 0x01));
    values = V8_min_ps(
            values,
            V8_permute_ps(values, _MM_SHUFFLE(1, 0, 3, 2)));
    values = V8_min_ps(
            values,
            V8_permute_ps(values, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtss_f32(V8_castps256_ps128(values));
}

FV_PACKET_INLINE float HorizontalMaximum(V8F values) {
    values = V8_max_ps(
            values, V8_permute2f128_ps(values, values, 0x01));
    values = V8_max_ps(
            values,
            V8_permute_ps(values, _MM_SHUFFLE(1, 0, 3, 2)));
    values = V8_max_ps(
            values,
            V8_permute_ps(values, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtss_f32(V8_castps256_ps128(values));
}

FV_PACKET_TARGET bool BuildPacketGroupQueryBounds(
        const Boxx8 &queries,
        std::uint32_t activeMask,
        PacketGroupQueryBounds *result) noexcept {
    if (result == nullptr || activeMask == 0u) {
        return false;
    }
    const V8F laneMask = MaskForBits(activeMask);
    V8I invalid = InvalidPacketGroupFloatLanes(
            queries.center.x, false);
    invalid = V8_or_si256(
            invalid,
            InvalidPacketGroupFloatLanes(queries.center.y, false));
    invalid = V8_or_si256(
            invalid,
            InvalidPacketGroupFloatLanes(queries.center.z, false));
    invalid = V8_or_si256(
            invalid,
            InvalidPacketGroupFloatLanes(queries.halfExtents.x, true));
    invalid = V8_or_si256(
            invalid,
            InvalidPacketGroupFloatLanes(queries.halfExtents.y, true));
    invalid = V8_or_si256(
            invalid,
            InvalidPacketGroupFloatLanes(queries.halfExtents.z, true));
    invalid = V8_and_si256(invalid, V8_castps_si256(laneMask));
    if (V8_movemask_ps(V8_castsi256_ps(invalid)) != 0) {
        return false;
    }

    const V8F positiveInfinity =
            V8_set1_ps(std::numeric_limits<float>::infinity());
    const V8F negativeInfinity =
            V8_set1_ps(-std::numeric_limits<float>::infinity());
    const V8F zero = V8_setzero_ps();
    result->minimumCenter = _mm_set_ps(
            0.0f,
            HorizontalMinimum(V8_blendv_ps(
                    positiveInfinity, queries.center.z, laneMask)),
            HorizontalMinimum(V8_blendv_ps(
                    positiveInfinity, queries.center.y, laneMask)),
            HorizontalMinimum(V8_blendv_ps(
                    positiveInfinity, queries.center.x, laneMask)));
    result->maximumCenter = _mm_set_ps(
            0.0f,
            HorizontalMaximum(V8_blendv_ps(
                    negativeInfinity, queries.center.z, laneMask)),
            HorizontalMaximum(V8_blendv_ps(
                    negativeInfinity, queries.center.y, laneMask)),
            HorizontalMaximum(V8_blendv_ps(
                    negativeInfinity, queries.center.x, laneMask)));
    result->maximumHalfExtents = _mm_set_ps(
            0.0f,
            HorizontalMaximum(V8_blendv_ps(
                    zero, queries.halfExtents.z, laneMask)),
            HorizontalMaximum(V8_blendv_ps(
                    zero, queries.halfExtents.y, laneMask)),
            HorizontalMaximum(V8_blendv_ps(
                    zero, queries.halfExtents.x, laneMask)));
    return true;
}

FV_PACKET_INLINE bool PacketGroupRejectsAll(
        const PacketGroupQueryBounds &queries,
        const OptimizedCpuStaticMeshPacketGroup &group) {
    const __m128 groupMinimumCenter =
            _mm_loadu_ps(&group.minimumCenter.x);
    const __m128 groupMaximumCenter =
            _mm_loadu_ps(&group.maximumCenter.x);
    __m128 groupMaximumHalfExtents;
    std::memcpy(
            &groupMaximumHalfExtents,
            &group.maximumHalfExtents.x,
            sizeof(groupMaximumHalfExtents));
    groupMaximumHalfExtents = V4_blend_ps(
            groupMaximumHalfExtents, _mm_setzero_ps(), 0x8);
    const __m128 reach = _mm_add_ps(
            groupMaximumHalfExtents, queries.maximumHalfExtents);
    const __m128 rejectLeft = V4_cmp_ps(
            reach,
            _mm_sub_ps(groupMinimumCenter, queries.maximumCenter),
            _CMP_LT_OQ);
    const __m128 rejectRight = V4_cmp_ps(
            reach,
            _mm_sub_ps(queries.minimumCenter, groupMaximumCenter),
            _CMP_LT_OQ);
    return (_mm_movemask_ps(_mm_or_ps(rejectLeft, rejectRight)) & 0x7) != 0;
}

// Every member is made in its place: copies of transforms from one place to
// another would wait for the stores just before them.
struct PacketExecution {
    const OptimizedCpuPreparedEllipsoidMeshPacket &setup;
    Boxx8 meshBounds;
    Iso3x8 meshToUnit;
    // Of what a lane touches. A lane with a contact has a finite rotation: any
    // other makes the normal of every triangle unusable.
    Iso3x8 contactToWorld;
    Mat3x8 normalToWorld;
    V8F packetMask;
    std::uint32_t hitMask = 0u;

    FV_PACKET_INLINE PacketExecution(
            const OptimizedCpuPreparedEllipsoidMeshPacket &preparedSetup,
            const Iso3x8 &ellipsoidToMesh,
            const Iso3x8 &meshToEllipsoid,
            const Vec3x8 &radii,
            const Vec3x8 &inverseRadii,
            const Iso3x8 &meshWorld,
            std::uint32_t activeMask) :
        setup(preparedSetup),
        meshBounds(TransformEllipsoidBox(ellipsoidToMesh, radii)),
        meshToUnit(ScaleRows(meshToEllipsoid, inverseRadii)),
        contactToWorld(Compose(
                Compose(radii, Inverse(meshToEllipsoid)), meshWorld)),
        normalToWorld(ComposeRotation(
                ComposeRotation(inverseRadii, ellipsoidToMesh.rotation),
                meshWorld.rotation)),
        packetMask(MaskForBits(activeMask)) {}

    FV_PACKET_INLINE void Emit(
            V8F mask,
            const Vec3x8 &normalUnit,
            const Vec3x8 &separationUnit,
            const Vec3x8 &contactUnit,
            const Vec3x8 &extraUnit,
            GmLocalMaterialIndex triangleMaterial,
            bool primary) {
        const std::uint32_t bits = Bits(mask);
        if (bits == 0u) {
            return;
        }

        const Vec3x8 contactWorld =
                TransformPoint(contactToWorld, contactUnit);
        Vec3x8 normalWorld =
                TransformDirection(normalToWorld, normalUnit);
        normalWorld = Normalize(normalWorld, mask);
        const Vec3x8 separationWorld =
                TransformDirection(contactToWorld.rotation, separationUnit);

        alignas(32) std::array<float, PacketWidth> nx{}, ny{}, nz{};
        alignas(32) std::array<float, PacketWidth> sx{}, sy{}, sz{};
        alignas(32) std::array<float, PacketWidth> cx{}, cy{}, cz{};
        alignas(32) std::array<float, PacketWidth> ex{}, ey{}, ez{};
        Store(normalWorld, &nx, &ny, &nz);
        Store(separationWorld, &sx, &sy, &sz);
        Store(contactWorld, &cx, &cy, &cz);
        Store(extraUnit, &ex, &ey, &ez);

        for (std::size_t lane = 0u; lane < PacketWidth; ++lane) {
            if ((bits & (1u << lane)) == 0u) {
                continue;
            }
            GmCollision &collision = setup.buffers[lane]->AddCollision();
            collision.impulseNormal = {nx[lane], ny[lane], nz[lane]};
            collision.separation = {sx[lane], sy[lane], sz[lane]};
            collision.contactPoint = {cx[lane], cy[lane], cz[lane]};
            collision.localMaterialA = setup.materials[lane];
            collision.localMaterialB = triangleMaterial;
            collision.sphereMergePrimary = primary;
            collision.extraNegated = {ex[lane], ey[lane], ez[lane]};
        }
        hitMask |= bits;
    }

    FV_PACKET_INLINE void EmitFeature(
            V8F terminalMask,
            const Vec3x8 &featurePoint,
            V8F minimumDistanceSquared,
            bool requireRadiusContainment,
            const Vec3x8 &triangleNormal,
            GmLocalMaterialIndex triangleMaterial) {
        if (Bits(terminalMask) == 0u) {
            return;
        }
        const Vec3x8 featureToCenter =
                Subtract(ZeroVector(), featurePoint);
        const V8F distanceSquared =
                Dot(featureToCenter, featureToCenter);
        V8F invalid = V8_cmp_ps(
                minimumDistanceSquared, distanceSquared, _CMP_NLT_UQ);
        if (requireRadiusContainment) {
            invalid = Or(
                    invalid,
                    V8_cmp_ps(
                            V8_set1_ps(1.0f),
                            distanceSquared,
                            _CMP_LT_OQ));
        }
        const V8F valid = AndNot(invalid, terminalMask);
        if (Bits(valid) == 0u) {
            return;
        }

        const V8F safeDistanceSquared =
                Select(valid, distanceSquared, V8_set1_ps(1.0f));
        const V8F distance = V8_sqrt_ps(safeDistanceSquared);
        const V8F inverseDistance =
                V8_div_ps(V8_set1_ps(1.0f), distance);
        const Vec3x8 normal = Scale(featureToCenter, inverseDistance);
        const V8F penetrationScale = V8_mul_ps(
                V8_sub_ps(distance, V8_set1_ps(1.0f)),
                inverseDistance);
        const Vec3x8 penetration =
                Scale(featureToCenter, penetrationScale);
        const V8F separationAlongNormal =
                Dot(penetration, triangleNormal);
        const Vec3x8 separation =
                Scale(triangleNormal, separationAlongNormal);
        Emit(valid,
             normal,
             separation,
             featurePoint,
             triangleNormal,
             triangleMaterial,
             false);
    }

    FV_PACKET_INLINE void EmitEndpoint(
            V8F terminalMask,
            const Vec3x8 &featurePoint,
            V8F minimumDistance,
            const Vec3x8 &triangleNormal,
            GmLocalMaterialIndex triangleMaterial) {
        if (Bits(terminalMask) == 0u) {
            return;
        }
        const Vec3x8 featureToCenter =
                Subtract(ZeroVector(), featurePoint);
        const V8F distanceSquared =
                Dot(featureToCenter, featureToCenter);
        const V8F safeDistanceSquared =
                Select(terminalMask, distanceSquared, V8_set1_ps(1.0f));
        const V8F distance = V8_sqrt_ps(safeDistanceSquared);
        const V8F invalid = Or(
                V8_cmp_ps(
                        V8_set1_ps(1.0f), distance, _CMP_LT_OQ),
                V8_cmp_ps(
                        minimumDistance, distance, _CMP_NLT_UQ));
        const V8F valid = AndNot(invalid, terminalMask);
        if (Bits(valid) == 0u) {
            return;
        }

        const V8F safeDistance =
                Select(valid, distance, V8_set1_ps(1.0f));
        const V8F endpointDistance = V8_sqrt_ps(safeDistance);
        const V8F inverseEndpointDistance =
                V8_div_ps(V8_set1_ps(1.0f), endpointDistance);
        const Vec3x8 normal =
                Scale(featureToCenter, inverseEndpointDistance);
        const V8F penetrationScale = V8_mul_ps(
                V8_sub_ps(endpointDistance, V8_set1_ps(1.0f)),
                inverseEndpointDistance);
        const Vec3x8 penetration =
                Scale(featureToCenter, penetrationScale);
        const V8F separationAlongNormal =
                Dot(penetration, triangleNormal);
        const Vec3x8 separation =
                Scale(triangleNormal, separationAlongNormal);
        Emit(valid,
             normal,
             separation,
             featurePoint,
             triangleNormal,
             triangleMaterial,
             false);
    }

    FV_PACKET_INLINE void CollideTriangle(
            const OptimizedCpuStaticMeshTriangleData &triangle,
            V8F candidateMask) {
        if (Bits(candidateMask) == 0u) {
            return;
        }

        const Vec3x8 vertex0 = TransformPoint(
                meshToUnit, Broadcast(triangle.vertices[0u]));
        const Vec3x8 vertex1 = TransformPoint(
                meshToUnit, Broadcast(triangle.vertices[1u]));
        const Vec3x8 vertex2 = TransformPoint(
                meshToUnit, Broadcast(triangle.vertices[2u]));
        const Vec3x8 edge01 = Subtract(vertex1, vertex0);
        const Vec3x8 edge02 = Subtract(vertex2, vertex0);

        Vec3x8 triangleNormal = {
            V8_sub_ps(V8_mul_ps(edge02.z, edge01.y),
                          V8_mul_ps(edge02.y, edge01.z)),
            V8_sub_ps(V8_mul_ps(edge01.z, edge02.x),
                          V8_mul_ps(edge02.z, edge01.x)),
            V8_sub_ps(V8_mul_ps(edge01.x, edge02.y),
                          V8_mul_ps(edge02.x, edge01.y)),
        };
        const V8F normalLengthSquared = V8_add_ps(
                V8_add_ps(
                        V8_mul_ps(triangleNormal.y, triangleNormal.y),
                        V8_mul_ps(triangleNormal.x, triangleNormal.x)),
                V8_mul_ps(triangleNormal.z, triangleNormal.z));
        const V8F usableNormal = And(
                candidateMask,
                V8_cmp_ps(
                        V8_set1_ps(
                                PhysicsTolerance::SurfaceDirectionLengthSquared),
                        normalLengthSquared,
                        _CMP_LT_OQ));
        if (Bits(usableNormal) == 0u) {
            return;
        }
        const V8F safeNormalLengthSquared = Select(
                usableNormal, normalLengthSquared, V8_set1_ps(1.0f));
        const V8F inverseNormalLength = V8_div_ps(
                V8_set1_ps(1.0f),
                V8_sqrt_ps(safeNormalLengthSquared));
        triangleNormal = Scale(triangleNormal, inverseNormalLength);

        const V8F planeDistance = Dot(
                Subtract(ZeroVector(), vertex0), triangleNormal);
        const V8F planeReject = Or(
                V8_cmp_ps(V8_set1_ps(1.0f),
                              planeDistance,
                              _CMP_LT_OQ),
                V8_cmp_ps(planeDistance,
                              V8_setzero_ps(),
                              _CMP_LT_OQ));
        V8F remaining = AndNot(planeReject, usableNormal);
        if (Bits(remaining) == 0u) {
            return;
        }

        const V8F safeRadicand = Select(
                remaining,
                V8_sub_ps(
                        V8_set1_ps(1.0f),
                        V8_mul_ps(planeDistance, planeDistance)),
                V8_setzero_ps());
        const V8F edgeReach = V8_sqrt_ps(safeRadicand);
        const Vec3x8 projectedPoint = Add(
                ZeroVector(),
                Scale(
                        triangleNormal,
                        V8_xor_ps(
                                planeDistance,
                                V8_set1_ps(-0.0f))));

        const Vec3x8 vertices[3u] = {vertex0, vertex1, vertex2};
        for (std::size_t edgeIndex = 0u; edgeIndex < 3u; ++edgeIndex) {
            if (Bits(remaining) == 0u) {
                break;
            }
            const std::size_t nextIndex = edgeIndex == 2u ? 0u : edgeIndex + 1u;
            const Vec3x8 edgeStart = vertices[edgeIndex];
            const Vec3x8 edgeEnd = vertices[nextIndex];
            Vec3x8 edgeDirection = Subtract(edgeEnd, edgeStart);
            edgeDirection = Normalize(edgeDirection, remaining);
            const Vec3x8 edgeNormal =
                    Cross(edgeDirection, triangleNormal);
            const V8F edgeDistance = Dot(
                    Subtract(projectedPoint, edgeStart), edgeNormal);

            const V8F rejected = And(
                    remaining,
                    V8_cmp_ps(edgeReach, edgeDistance, _CMP_LT_OQ));
            remaining = AndNot(rejected, remaining);
            const V8F outside = And(
                    remaining,
                    V8_cmp_ps(V8_setzero_ps(),
                                  edgeDistance,
                                  _CMP_LT_OQ));
            if (Bits(outside) == 0u) {
                continue;
            }

            const V8F alongFromStart = Dot(
                    Subtract(projectedPoint, edgeStart), edgeDirection);
            const V8F startFeature = And(
                    outside,
                    V8_cmp_ps(alongFromStart,
                                  V8_setzero_ps(),
                                  _CMP_LT_OQ));
            EmitFeature(
                    startFeature,
                    edgeStart,
                    V8_set1_ps(
                            PhysicsTolerance::SurfaceDirectionLengthSquared),
                    true,
                    triangleNormal,
                    triangle.material);

            const V8F afterStart = AndNot(startFeature, outside);
            const V8F alongFromEnd = Dot(
                    Subtract(projectedPoint, edgeEnd), edgeDirection);
            const V8F edgeFeature = And(
                    afterStart,
                    V8_cmp_ps(V8_setzero_ps(),
                                  alongFromEnd,
                                  _CMP_NLT_UQ));
            const Vec3x8 featurePoint = Add(
                    projectedPoint,
                    Scale(
                            edgeNormal,
                            V8_xor_ps(
                                    edgeDistance,
                                    V8_set1_ps(-0.0f))));
            EmitFeature(
                    edgeFeature,
                    featurePoint,
                    V8_set1_ps(PhysicsTolerance::CollisionDistance),
                    false,
                    triangleNormal,
                    triangle.material);

            const V8F endpoint = AndNot(edgeFeature, afterStart);
            EmitEndpoint(
                    endpoint,
                    edgeEnd,
                    V8_set1_ps(
                            PhysicsTolerance::SurfaceDirectionLengthSquared),
                    triangleNormal,
                    triangle.material);
            remaining = AndNot(outside, remaining);
        }

        const V8F face = And(
                remaining,
                V8_cmp_ps(V8_setzero_ps(),
                              planeDistance,
                              _CMP_LT_OQ));
        Emit(face,
             triangleNormal,
             Scale(
                     triangleNormal,
                     V8_sub_ps(
                             planeDistance, V8_set1_ps(1.0f))),
             projectedPoint,
             triangleNormal,
             triangle.material,
             true);
    }
};

FV_PACKET_TARGET bool RunPacket(
        const OptimizedCpuPreparedEllipsoidMeshPacket &setup,
        std::uint32_t activeMask,
        const GmIso4 &meshIso,
        const GmIso4 &meshInverse,
        const OptimizedCpuStaticMeshTriangleSidecar &triangles,
        const OptimizedCpuStaticMeshTriangleHierarchyView &hierarchy,
        std::uint32_t *hitMask) noexcept {
    if (hierarchy.packetCells == nullptr ||
        hierarchy.count == 0u ||
        hierarchy.maximumTraversalDepth > PacketTraversalCapacity) {
        return false;
    }
    const Iso3x8 ellipsoidWorld = LoadIso(setup);
    const Vec3x8 radii = {
        Load(setup.radiiX.values),
        Load(setup.radiiY.values),
        Load(setup.radiiZ.values),
    };
    const Vec3x8 inverseRadii = {
        Load(setup.inverseRadiiX.values),
        Load(setup.inverseRadiiY.values),
        Load(setup.inverseRadiiZ.values),
    };
    const Iso3x8 ellipsoidToMesh =
            Compose(ellipsoidWorld, BroadcastIso(meshInverse));
    PacketExecution execution(
            setup, ellipsoidToMesh, Inverse(ellipsoidToMesh), radii,
            inverseRadii, BroadcastIso(meshIso), activeMask);
    PacketGroupQueryBounds packetGroupQueries{};
    constexpr unsigned int MxcsrControlMask = 0xffc0u;
    constexpr unsigned int DeterministicMxcsrControl = 0x1f80u;
    const unsigned int mxcsr = _mm_getcsr();
    // The conservative group arithmetic can add only FE_INEXACT for certified
    // operands. Run it only when that sticky status is already set and the
    // default rounding/denormal controls are active; otherwise preserve the
    // authoritative per-cell path without executing extra floating work.
    const bool usePacketGroups =
            hierarchy.packetGroups != nullptr &&
            hierarchy.packetGroupCount != 0u &&
            (mxcsr & MxcsrControlMask) == DeterministicMxcsrControl &&
            (mxcsr & _MM_EXCEPT_INEXACT) != 0u &&
            BuildPacketGroupQueryBounds(
                    execution.meshBounds, activeMask, &packetGroupQueries);
    const std::uint16_t packetGroupOrdinalMask = usePacketGroups
            ? std::numeric_limits<std::uint16_t>::max()
            : 0u;

    struct alignas(32) TraversalMask {
        V8F value;
    };
    // The sidecar certifies each cell's DFS depth. Branch masks are written at
    // their certified depth before any descendant reads them, eliminating the
    // runtime subtree-end stack and pop loop.
    std::array<TraversalMask, PacketTraversalCapacity> traversalMasks;

    // The sidecar's topology certificate guarantees that every subtree skip
    // remains within this contiguous descriptor range.
    const OptimizedCpuStaticMeshPacketCell *cell = hierarchy.packetCells;
    const OptimizedCpuStaticMeshPacketCell *const cellEnd =
            cell + hierarchy.count;
    while (cell != cellEnd) {
        const std::size_t traversalDepth = cell->depth;
        const std::uint16_t packetGroupOrdinal =
                cell->packetGroupOrdinal & packetGroupOrdinalMask;
        if (packetGroupOrdinal != 0u) {
            const std::size_t groupIndex =
                    static_cast<std::size_t>(packetGroupOrdinal - 1u);
            const OptimizedCpuStaticMeshPacketGroup &group =
                    hierarchy.packetGroups[groupIndex];
            if (PacketGroupRejectsAll(packetGroupQueries, group)) {
                cell += group.subtreeEntryCount;
                continue;
            }
        }
        const V8F parentMask = traversalDepth == 0u
                ? execution.packetMask
                : traversalMasks[traversalDepth - 1u].value;
        V8F laneMask = BoundsMask(
                execution.meshBounds,
                cell->bounds,
                parentMask);
        std::uint32_t laneBits = Bits(laneMask);
        if (laneBits == 0u) {
            cell += cell->subtreeEntryCount;
            continue;
        }
        if (!cell->ContainsTriangle()) {
            if (traversalDepth == traversalMasks.size()) {
                return false;
            }
            traversalMasks[traversalDepth].value = laneMask;
            ++cell;
            continue;
        }

        const u32 triangleIndex = cell->triangleIndex;
        ++cell;
        const OptimizedCpuStaticMeshTriangleData &triangle =
                triangles.TriangleAt(triangleIndex);
        // BoundsMask and every parent mask use canonical all-zero/all-one
        // lanes, so converting through movemask and rebuilding the vector is
        // redundant. Preserve the exact mask produced by the bounds test.
        execution.CollideTriangle(triangle, laneMask);
    }
    *hitMask = execution.hitMask;
    return true;
}

FV_PACKET_INLINE Vec3x8 Select(
        V8F mask, const Vec3x8 &yes, const Vec3x8 &no) {
    return {
        Select(mask, yes.x, no.x),
        Select(mask, yes.y, no.y),
        Select(mask, yes.z, no.z),
    };
}

FV_PACKET_INLINE V8F PickLanes(
        const OptimizedCpuPacketFloatLanes &values, V8I lanes) {
    return V8_pick_ps(V8_load_ps(values.values.data()), lanes);
}

// Of the pairs' lanes.
struct PairLanes {
    Iso3x8 world;
    Vec3x8 radii;
    Vec3x8 inverseRadii;
};

FV_PACKET_INLINE Iso3x8 PickWorld(
        const OptimizedCpuPreparedEllipsoidMeshPacket &setup, V8I lanes) {
    return {
        {
            PickLanes(setup.worldXx, lanes),
            PickLanes(setup.worldXy, lanes),
            PickLanes(setup.worldXz, lanes),
            PickLanes(setup.worldYx, lanes),
            PickLanes(setup.worldYy, lanes),
            PickLanes(setup.worldYz, lanes),
            PickLanes(setup.worldZx, lanes),
            PickLanes(setup.worldZy, lanes),
            PickLanes(setup.worldZz, lanes),
        },
        {
            PickLanes(setup.worldTx, lanes),
            PickLanes(setup.worldTy, lanes),
            PickLanes(setup.worldTz, lanes),
        },
    };
}

FV_PACKET_INLINE Vec3x8 PickRadii(
        const OptimizedCpuPreparedEllipsoidMeshPacket &setup, V8I lanes) {
    return {
        PickLanes(setup.radiiX, lanes),
        PickLanes(setup.radiiY, lanes),
        PickLanes(setup.radiiZ, lanes),
    };
}

FV_PACKET_INLINE Vec3x8 PickInverseRadii(
        const OptimizedCpuPreparedEllipsoidMeshPacket &setup, V8I lanes) {
    return {
        PickLanes(setup.inverseRadiiX, lanes),
        PickLanes(setup.inverseRadiiY, lanes),
        PickLanes(setup.inverseRadiiZ, lanes),
    };
}

FV_PACKET_INLINE Mat3x8 ScaleColumns(
        const Mat3x8 &matrix, const Vec3x8 &scale) {
    return {
        V8_mul_ps(matrix.xx, scale.x),
        V8_mul_ps(matrix.xy, scale.y),
        V8_mul_ps(matrix.xz, scale.z),
        V8_mul_ps(matrix.yx, scale.x),
        V8_mul_ps(matrix.yy, scale.y),
        V8_mul_ps(matrix.yz, scale.z),
        V8_mul_ps(matrix.zx, scale.x),
        V8_mul_ps(matrix.zy, scale.y),
        V8_mul_ps(matrix.zz, scale.z),
    };
}

FV_PACKET_INLINE Mat3x8 Transposed(const Mat3x8 &matrix) {
    return {
        matrix.xx, matrix.yx, matrix.zx,
        matrix.xy, matrix.yy, matrix.zy,
        matrix.xz, matrix.yz, matrix.zz,
    };
}

// What of the collision depends on the way the mesh is turned.
//
// A mesh of any way takes the products of matrices as the collision always did.
struct AnyTurn {
    Iso3x8 meshWorld;
    Iso3x8 meshInverse;

    FV_PACKET_INLINE explicit AnyTurn(
            const OptimizedCpuCertifiedStaticMeshPacket &mesh) :
        meshWorld(BroadcastIso(mesh.meshIso)),
        meshInverse(BroadcastIso(mesh.meshInverse)) {}

    // Something in the mesh's own space, as ToMesh has it.
    FV_PACKET_INLINE const Vec3x8 &OfMesh(const Vec3x8 &value) const {
        return value;
    }

    FV_PACKET_INLINE Iso3x8 ToMesh(const Iso3x8 &world) const {
        return Compose(world, meshInverse);
    }

    // The contact's point, normal (not yet of unit length) and separation.
    FV_PACKET_INLINE void ToWorld(
            const Mat3x8 &toMesh,
            const Vec3x8 &unitCenterInMesh,
            const Vec3x8 &radii,
            const Vec3x8 &inverseRadii,
            Vec3x8 *point,
            Vec3x8 *normal,
            Vec3x8 *separation) const {
        const Iso3x8 contactToWorld = Compose(
                Compose(radii, Iso3x8{toMesh, unitCenterInMesh}), meshWorld);
        const Mat3x8 normalToWorld = ComposeRotation(
                ComposeRotation(inverseRadii, toMesh), meshWorld.rotation);
        *point = TransformPoint(contactToWorld, *point);
        *normal = TransformDirection(normalToWorld, *normal);
        *separation = TransformDirection(contactToWorld.rotation, *separation);
    }
};

// A matrix whose rows have two zeros and a one or its negative each: its
// products are the other factor's values, and the sums with the zeros leave
// them as they are. Only the sign of a zero could come out another way. That
// needs a zero to begin with: RotationsHaveNoZeros asks the lanes' rotations,
// and a mesh whose place has one is of no such kind. A zero in the lanes' own
// places, or a sum that happens to be zero, gets something added that is none;
// and what signs of zeros do in between shows only in those of zeros.
//
// The mesh's space here has the axes that the lanes' world has, so that no sign
// of a rotation changes: where an axis of the mesh is the negative of one, the
// triangles and the mesh's place change theirs. All products and sums stay the
// same but for their signs.
template <bool Across>
struct QuarterTurn {
    // Of the mesh's x and z.
    V8F signX;
    V8F signZ;
    Vec3x8 place;
    Vec3x8 inversePlace;

    FV_PACKET_INLINE explicit QuarterTurn(
            const OptimizedCpuCertifiedStaticMeshPacket &mesh) :
        signX(V8_castsi256_ps(V8_set1_epi32(static_cast<int>(
                Across ? mesh.turn.signZ : mesh.turn.signX)))),
        signZ(V8_castsi256_ps(V8_set1_epi32(static_cast<int>(
                Across ? mesh.turn.signX : mesh.turn.signZ)))),
        place(Broadcast(mesh.meshIso.translation)),
        inversePlace(OfMesh(Broadcast(mesh.meshInverse.translation))) {}

    // The mesh's axes in the order of the world's, or the other way.
    FV_PACKET_INLINE static Vec3x8 Ordered(const Vec3x8 &value) {
        return Across ? Vec3x8{value.z, value.y, value.x} : value;
    }

    FV_PACKET_INLINE static Mat3x8 OrderedRows(const Mat3x8 &matrix) {
        return Across ? Mat3x8{matrix.zx, matrix.zy, matrix.zz,
                               matrix.yx, matrix.yy, matrix.yz,
                               matrix.xx, matrix.xy, matrix.xz}
                      : matrix;
    }

    // Something in the mesh's own space.
    FV_PACKET_INLINE Vec3x8 OfMesh(const Vec3x8 &value) const {
        return {
            V8_xor_ps(value.x, signX), value.y, V8_xor_ps(value.z, signZ)};
    }

    FV_PACKET_INLINE Iso3x8 ToMesh(const Iso3x8 &world) const {
        return {OrderedRows(world.rotation),
                Add(Ordered(world.translation), inversePlace)};
    }

    FV_PACKET_INLINE void ToWorld(
            const Mat3x8 &toMesh,
            const Vec3x8 &unitCenterInMesh,
            const Vec3x8 &radii,
            const Vec3x8 &inverseRadii,
            Vec3x8 *point,
            Vec3x8 *normal,
            Vec3x8 *separation) const {
        const Mat3x8 rotation = OrderedRows(toMesh);
        const Mat3x8 contactToWorld = ScaleColumns(rotation, radii);
        *point = Add(TransformDirection(contactToWorld, *point),
                     Add(Ordered(unitCenterInMesh), place));
        *separation = TransformDirection(contactToWorld, *separation);
        *normal = TransformDirection(
                ScaleColumns(rotation, inverseRadii), *normal);
    }
};

FV_PACKET_INLINE V8F SizesOf(const OptimizedCpuPacketFloatLanes &values) {
    return Abs(Load(values.values));
}

// Whether the lanes allow for QuarterTurn: no zero in their rotations, and
// nothing that its products with a radius make one of.
FV_PACKET_INLINE bool RotationsHaveNoZeros(
        const OptimizedCpuPreparedEllipsoidMeshPacket &setup,
        std::uint32_t activeMask) {
    constexpr float Smallest = 1.0e-30f;
    const V8F smallest = V8_min_ps(
            V8_min_ps(
                    V8_min_ps(V8_min_ps(SizesOf(setup.worldXx),
                                        SizesOf(setup.worldXy)),
                              V8_min_ps(SizesOf(setup.worldXz),
                                        SizesOf(setup.worldYx))),
                    V8_min_ps(V8_min_ps(SizesOf(setup.worldYy),
                                        SizesOf(setup.worldYz)),
                              V8_min_ps(SizesOf(setup.worldZx),
                                        SizesOf(setup.worldZy)))),
            SizesOf(setup.worldZz));
    return (Bits(V8_cmp_ps(V8_set1_ps(Smallest), smallest, _CMP_LT_OQ)) &
            activeMask) == activeMask;
}

// Rows become columns, in each half alone.
FV_PACKET_INLINE void Transpose(V8F (&rows)[4u]) {
    const V8F low01 = V8_unpacklo_ps(rows[0u], rows[1u]);
    const V8F low23 = V8_unpacklo_ps(rows[2u], rows[3u]);
    const V8F high01 = V8_unpackhi_ps(rows[0u], rows[1u]);
    const V8F high23 = V8_unpackhi_ps(rows[2u], rows[3u]);
    rows[0u] = V8_movelh_ps(low01, low23);
    rows[1u] = V8_movehl_ps(low01, low23);
    rows[2u] = V8_movelh_ps(high01, high23);
    rows[3u] = V8_movehl_ps(high01, high23);
}

// Four values of each pair's triangle from this one on, by value.
FV_PACKET_INLINE void LoadFour(
        const PacketPairs &pairs, std::size_t first, V8F (&columns)[4u]) {
    for (std::size_t pair = 0u; pair < 4u; ++pair) {
        columns[pair] = V8_loadu2_ps(pairs.Values(pair) + first,
                                     pairs.Values(pair + 4u) + first);
    }
    Transpose(columns);
}

// Four values of each pair's contact from this one on.
FV_PACKET_INLINE void StoreFour(
        V8F column0, V8F column1, V8F column2, V8F column3,
        std::size_t first,
        OptimizedCpuPassContacts::Packet *packet) {
    V8F values[4u] = {column0, column1, column2, column3};
    Transpose(values);
    const std::size_t place = first * sizeof(float);
    for (std::size_t pair = 0u; pair < 4u; ++pair) {
        V8_storeu2_ps(
                reinterpret_cast<float *>(packet->contacts[pair] + place),
                reinterpret_cast<float *>(packet->contacts[pair + 4u] + place),
                values[pair]);
    }
}

FV_PACKET_INLINE V8F PickMaterials(
        const std::array<std::uint32_t, PacketWidth> &values, V8I lanes) {
    return V8_pick_ps(
            V8_load_ps(reinterpret_cast<const float *>(values.data())), lanes);
}

// The corners and the materials of the pairs' triangles.
FV_PACKET_INLINE void LoadTriangles(
        const PacketPairs &pairs, Vec3x8 (&vertices)[3u], V8F *materials) {
    V8F first[4u];
    V8F second[4u];
    V8F third[4u];
    LoadFour(pairs, 0u, first);
    LoadFour(pairs, 4u, second);
    LoadFour(pairs, 8u, third);
    vertices[0u] = {first[0u], first[1u], first[2u]};
    vertices[1u] = {first[3u], second[0u], second[1u]};
    vertices[2u] = {second[2u], second[3u], third[0u]};
    *materials = third[1u];
}

// What the pairs' lanes touch if some of them touch an edge or a corner of
// their triangle.
struct EdgePairs {
    Vec3x8 vertices[3u];
    Vec3x8 triangleNormal;
    Vec3x8 projectedPoint;
    V8F planeDistance;
    // The lanes to ask; then those that touch the face.
    V8F remaining;
    // Those that touch an edge or a corner.
    V8F feature;
    Vec3x8 contactPoint;
    // The point's from the center.
    V8F distance;
    Vec3x8 normalUnit;
    V8F separationAlongNormal;
};

// The lanes' contacts with an edge or one of its ends, once it is known which
// it would be.
FV_PACKET_INLINE void CollideFeatures(
        V8F startFeature,
        V8F edgeFeature,
        V8F endFeature,
        const Vec3x8 &contactPoint,
        EdgePairs &pairs) {
    const V8F one = V8_set1_ps(1.0f);
    // The start and the end of an edge and the edge itself accept different
    // distances, and the end takes a second root.
    V8F feature = Or(Or(startFeature, edgeFeature), endFeature);
    const Vec3x8 featureToCenter = Subtract(ZeroVector(), contactPoint);
    const V8F distanceSquared = Dot(featureToCenter, featureToCenter);
    const V8F startInvalid = Or(
            V8_cmp_ps(
                    V8_set1_ps(PhysicsTolerance::SurfaceDirectionLengthSquared),
                    distanceSquared,
                    _CMP_NLT_UQ),
            V8_cmp_ps(one, distanceSquared, _CMP_LT_OQ));
    const V8F edgeInvalid = V8_cmp_ps(
            V8_set1_ps(PhysicsTolerance::CollisionDistance),
            distanceSquared,
            _CMP_NLT_UQ);
    V8F distance = V8_sqrt_ps(Select(feature, distanceSquared, one));
    pairs.distance = Select(feature, distance, pairs.planeDistance);
    const V8F endInvalid = Or(
            V8_cmp_ps(one, distance, _CMP_LT_OQ),
            V8_cmp_ps(
                    V8_set1_ps(PhysicsTolerance::SurfaceDirectionLengthSquared),
                    distance,
                    _CMP_NLT_UQ));
    endFeature = AndNot(endInvalid, endFeature);
    feature = Or(Or(AndNot(startInvalid, startFeature),
                    AndNot(edgeInvalid, edgeFeature)),
                 endFeature);
    distance = Select(feature, distance, one);
    if (Bits(endFeature) != 0u) {
        distance = Select(endFeature, V8_sqrt_ps(distance), distance);
    }
    const V8F inverseDistance = V8_div_ps(one, distance);
    const Vec3x8 penetration = Scale(
            featureToCenter,
            V8_mul_ps(V8_sub_ps(distance, one), inverseDistance));
    pairs.feature = feature;
    pairs.contactPoint = contactPoint;
    pairs.normalUnit = Select(
            feature, Scale(featureToCenter, inverseDistance),
            pairs.triangleNormal);
    pairs.separationAlongNormal = Select(
            feature,
            Dot(penetration, pairs.triangleNormal),
            V8_sub_ps(pairs.planeDistance, one));
}

// The outside lanes touch, if anything, something of this one edge of their
// triangle.
FV_PACKET_TARGET __attribute__((noinline)) void CollideOneEdge(
        const Vec3x8 &edgeStart,
        const Vec3x8 &edgeEnd,
        V8F outside,
        EdgePairs &pairs) noexcept {
    const V8F zero = V8_setzero_ps();
    const Vec3x8 projectedPoint = pairs.projectedPoint;
    const Vec3x8 edgeDirection =
            Normalize(Subtract(edgeEnd, edgeStart), outside);
    const Vec3x8 edgeNormal = Cross(edgeDirection, pairs.triangleNormal);
    const Vec3x8 fromStart = Subtract(projectedPoint, edgeStart);
    const V8F edgeDistance = Dot(fromStart, edgeNormal);
    const V8F beforeStart = And(
            outside,
            V8_cmp_ps(Dot(fromStart, edgeDirection), zero, _CMP_LT_OQ));
    const V8F afterStart = AndNot(beforeStart, outside);
    const V8F beforeEnd = And(
            afterStart,
            V8_cmp_ps(
                    zero,
                    Dot(Subtract(projectedPoint, edgeEnd), edgeDirection),
                    _CMP_NLT_UQ));
    const V8F afterEnd = AndNot(beforeEnd, afterStart);
    Vec3x8 contactPoint = Select(beforeStart, edgeStart, projectedPoint);
    contactPoint = Select(
            beforeEnd,
            Add(projectedPoint,
                Scale(edgeNormal,
                      V8_xor_ps(edgeDistance, V8_set1_ps(-0.0f)))),
            contactPoint);
    contactPoint = Select(afterEnd, edgeEnd, contactPoint);
    CollideFeatures(beforeStart, beforeEnd, afterEnd, contactPoint, pairs);
}

// Asks one edge after the other, for lanes too near one to tell beforehand.
FV_PACKET_TARGET __attribute__((noinline)) void CollideEdges(
        EdgePairs &pairs) noexcept {
    const V8F zero = V8_setzero_ps();
    const V8F one = V8_set1_ps(1.0f);
    const Vec3x8 triangleNormal = pairs.triangleNormal;
    const Vec3x8 projectedPoint = pairs.projectedPoint;
    V8F remaining = pairs.remaining;
    Vec3x8 contactPoint = projectedPoint;
    const V8F edgeReach = V8_sqrt_ps(Select(
            remaining,
            V8_sub_ps(one,
                      V8_mul_ps(pairs.planeDistance, pairs.planeDistance)),
            zero));
    V8F startFeature = zero;
    V8F edgeFeature = zero;
    V8F endFeature = zero;
    // The edges do not wait for one another's roots: a lane that an edge
    // has settled takes no notice of the next.
    const V8F inReach = remaining;
    for (std::size_t edgeIndex = 0u; edgeIndex < 3u; ++edgeIndex) {
        const Vec3x8 &edgeStart = pairs.vertices[edgeIndex];
        const Vec3x8 &edgeEnd =
                pairs.vertices[edgeIndex == 2u ? 0u : edgeIndex + 1u];
        const Vec3x8 edgeDirection =
                Normalize(Subtract(edgeEnd, edgeStart), inReach);
        const Vec3x8 edgeNormal = Cross(edgeDirection, triangleNormal);
        const Vec3x8 fromStart = Subtract(projectedPoint, edgeStart);
        const V8F edgeDistance = Dot(fromStart, edgeNormal);
        remaining = AndNot(
                V8_cmp_ps(edgeReach, edgeDistance, _CMP_LT_OQ), remaining);
        // Whether a lane is outside of an edge is hard to foresee, so there
        // is no jump.
        const V8F outside = And(
                remaining, V8_cmp_ps(zero, edgeDistance, _CMP_LT_OQ));
        remaining = AndNot(outside, remaining);

        const V8F beforeStart = And(
                outside,
                V8_cmp_ps(Dot(fromStart, edgeDirection), zero, _CMP_LT_OQ));
        const V8F afterStart = AndNot(beforeStart, outside);
        const V8F beforeEnd = And(
                afterStart,
                V8_cmp_ps(
                        zero,
                        Dot(Subtract(projectedPoint, edgeEnd), edgeDirection),
                        _CMP_NLT_UQ));
        const V8F afterEnd = AndNot(beforeEnd, afterStart);
        startFeature = Or(startFeature, beforeStart);
        edgeFeature = Or(edgeFeature, beforeEnd);
        endFeature = Or(endFeature, afterEnd);
        contactPoint = Select(beforeStart, edgeStart, contactPoint);
        contactPoint = Select(
                beforeEnd,
                Add(projectedPoint,
                    Scale(edgeNormal,
                          V8_xor_ps(edgeDistance, V8_set1_ps(-0.0f)))),
                contactPoint);
        contactPoint = Select(afterEnd, edgeEnd, contactPoint);
    }
    pairs.remaining = remaining;
    CollideFeatures(
            startFeature, edgeFeature, endFeature, contactPoint, pairs);
}

// Which of these pairs' lanes meet the boxes of the triangle's cell and of all
// its parents, as RunPacket asks before it collides them.
FV_PACKET_TARGET __attribute__((noinline)) std::uint32_t PairsMeetingBoxes(
        const OptimizedCpuPreparedEllipsoidMeshPacket &setup,
        const OptimizedCpuCertifiedStaticMeshPacket &mesh,
        const PacketPairs &pairs,
        std::uint32_t asked) noexcept {
    const V8I lanes = V8_lanes_epi32(pairs.lanes);
    const Boxx8 queries = TransformEllipsoidBox(
            Compose(PickWorld(setup, lanes), BroadcastIso(mesh.meshInverse)),
            PickRadii(setup, lanes));
    const OptimizedCpuStaticMeshTriangleHierarchyView &hierarchy =
            mesh.hierarchy;
    alignas(32) float boxes[6u][PacketWidth];
    for (std::size_t pair = 0u; pair < PacketWidth; ++pair) {
        const GmBoxAligned &box =
                hierarchy.packetTriangles[pairs.cells[pair]].bounds;
        boxes[0u][pair] = box.center.x;
        boxes[1u][pair] = box.center.y;
        boxes[2u][pair] = box.center.z;
        boxes[3u][pair] = box.halfExtents.x;
        boxes[4u][pair] = box.halfExtents.y;
        boxes[5u][pair] = box.halfExtents.z;
    }
    const V8F overX = V8_add_ps(V8_load_ps(boxes[3u]), queries.halfExtents.x);
    const V8F overY = V8_add_ps(V8_load_ps(boxes[4u]), queries.halfExtents.y);
    const V8F overZ = V8_add_ps(V8_load_ps(boxes[5u]), queries.halfExtents.z);
    const V8F wayX = Abs(V8_sub_ps(V8_load_ps(boxes[0u]), queries.center.x));
    const V8F wayY = Abs(V8_sub_ps(V8_load_ps(boxes[1u]), queries.center.y));
    const V8F wayZ = Abs(V8_sub_ps(V8_load_ps(boxes[2u]), queries.center.z));
    const V8F apart = Or(
            Or(V8_cmp_ps(overX, wayX, _CMP_LT_OQ),
               V8_cmp_ps(overY, wayY, _CMP_LT_OQ)),
            V8_cmp_ps(overZ, wayZ, _CMP_LT_OQ));
    std::uint32_t meeting = asked & ~Bits(apart);
    // A lane that only just meets the box may miss a parent's.
    const V8F sure = V8_cmp_ps(
            V8_set1_ps(hierarchy.parentMargin),
            V8_min_ps(V8_min_ps(V8_sub_ps(overX, wayX), V8_sub_ps(overY, wayY)),
                      V8_sub_ps(overZ, wayZ)),
            _CMP_LT_OQ);
    for (std::uint32_t left = meeting & ~Bits(sure); left != 0u;
         left &= left - 1u) {
        const std::uint32_t bit = left & (0u - left);
        const V8F mask = MaskForBits(bit);
        for (u32 child = pairs.cells[__builtin_ctz(left)],
                 parent = hierarchy.parents[child];
             parent != child;
             child = parent, parent = hierarchy.parents[child]) {
            if (Bits(BoundsMask(queries, hierarchy.packetCells[parent].bounds,
                                mask)) == 0u) {
                meeting &= ~bit;
                break;
            }
        }
    }
    return meeting;
}

FV_PACKET_INLINE Vec3x8 Stretched(const Vec3x8 &value, const Vec3x8 &scale) {
    return {
        V8_mul_ps(value.x, scale.x),
        V8_mul_ps(value.y, scale.y),
        V8_mul_ps(value.z, scale.z),
    };
}

// The one edge that a lane may touch besides the face, if it touches anything.
struct FirstEdge {
    // The foot of the lane's center on the plane, from the edge's start.
    Vec3x8 footFromStart;
    Vec3x8 along;
    V8F squaredLength;
    // How far the foot is over the edge, times the length.
    V8F over;
    // What these products may be off by.
    V8F margin;
};

// Which of the outside pairs, whose lanes can only touch an edge or a corner,
// merging would leave out in any case: those whose lane also touches the face of
// a triangle that lies in nearly the same plane. That is how a wheel stands on a
// side that two triangles share.
//
// Merging asks for less than 30 degrees between the contacts' normals in the
// world. With n the triangle's normal, d its distance and N the way of normals
// to the world, such a contact's is that of N (d n + t), where t leads from what
// the lane touches to the foot. So it is off N n by no more than the angle whose
// sine is |N t| / (d |N n|), here at most 0.44, or 26.2 degrees; and N n is off
// the face's by at most 3.5 degrees, if their difference is no more than 0.06 of
// its length. The cosine of the two, 0.8696, is far enough from 0.8660254 for
// all rounding and for rotations that are not quite.
//
// N only turns what the inverse radii have scaled. t is no longer than what of
// the unit is left beside d. If the foot surely lies between the ends of the
// edge e, t is the way straight to it: e x n times over / |e|^2.
FV_PACKET_INLINE std::uint32_t PairsBesideFaces(
        const PacketPairs &pairs,
        const Vec3x8 &triangleNormal,
        V8F planeDistance,
        V8F squaredReach,
        const Vec3x8 &inverseRadii,
        V8F largestInverse,
        const FirstEdge &edge,
        std::uint32_t outside,
        std::uint32_t faces) {
    constexpr float SquaredSine = 0.44f * 0.44f;
    constexpr float SquaredOffset = 0.06f * 0.06f;
    // A normal has to be longer for merging to see its direction.
    constexpr float SmallestSquare = 1.0e-4f;
    static_assert(PhysicsTolerance::SurfaceDirectionLengthSquared < 1.0e-6f);
    const Vec3x8 scaled = Stretched(triangleNormal, inverseRadii);
    const V8F squaredLength = Dot(scaled, scaled);
    // The square of the longest N t.
    const V8F allowed = V8_mul_ps(
            V8_mul_ps(planeDistance, planeDistance),
            V8_mul_ps(squaredLength, V8_set1_ps(SquaredSine)));
    const V8F anyWay = V8_mul_ps(
            squaredReach, V8_mul_ps(largestInverse, largestInverse));
    const Vec3x8 straight =
            Stretched(Cross(edge.along, triangleNormal), inverseRadii);
    const V8F farthestOver = V8_add_ps(edge.over, edge.margin);
    const V8F along = Dot(edge.footFromStart, edge.along);
    const V8F isStraight = And(
            V8_cmp_ps(edge.margin, along, _CMP_LT_OQ),
            V8_cmp_ps(V8_add_ps(along, edge.margin), edge.squaredLength,
                      _CMP_LT_OQ));
    const V8F isNearNormal = Or(
            V8_cmp_ps(anyWay, allowed, _CMP_LT_OQ),
            And(isStraight,
                V8_cmp_ps(
                        V8_mul_ps(V8_mul_ps(farthestOver, farthestOver),
                                  Dot(straight, straight)),
                        V8_mul_ps(allowed,
                                  V8_mul_ps(edge.squaredLength,
                                            edge.squaredLength)),
                        _CMP_LT_OQ)));
    outside &= Bits(And(
            isNearNormal,
            V8_cmp_ps(V8_set1_ps(SmallestSquare), squaredLength, _CMP_LT_OQ)));
    if (outside == 0u || faces == 0u) {
        return 0u;
    }
    alignas(32) float normals[3u][PacketWidth];
    alignas(32) float offsets[PacketWidth];
    V8_store_ps(normals[0u], scaled.x);
    V8_store_ps(normals[1u], scaled.y);
    V8_store_ps(normals[2u], scaled.z);
    V8_store_ps(offsets, V8_mul_ps(squaredLength, V8_set1_ps(SquaredOffset)));
    const __m128i lanes = _mm_loadl_epi64(
            reinterpret_cast<const __m128i *>(&pairs.lanes));
    std::uint32_t found = 0u;
    for (std::uint32_t left = outside; left != 0u; left &= left - 1u) {
        const std::size_t pair = static_cast<std::size_t>(__builtin_ctz(left));
        const __m128i lane = _mm_set1_epi8(static_cast<char>(pairs.Lane(pair)));
        std::uint32_t same = faces & static_cast<std::uint32_t>(
                _mm_movemask_epi8(_mm_cmpeq_epi8(lanes, lane)));
        for (; same != 0u; same &= same - 1u) {
            const std::size_t face =
                    static_cast<std::size_t>(__builtin_ctz(same));
            const float x = normals[0u][face] - normals[0u][pair];
            const float y = normals[1u][face] - normals[1u][pair];
            const float z = normals[2u][face] - normals[2u][pair];
            if (x * x + y * y + z * z < offsets[pair]) {
                found |= 1u << pair;
                break;
            }
        }
    }
    return found;
}

// Whether the way over an edge, given times its length, is farther than the
// reach by more than the margin.
FV_PACKET_INLINE V8F IsBeyond(
        V8F over, V8F margin, V8F squaredReach, V8F squaredLength) {
    const V8F outside = V8_max_ps(V8_sub_ps(over, margin), V8_setzero_ps());
    return V8_cmp_ps(V8_mul_ps(squaredReach, squaredLength),
                     V8_mul_ps(outside, outside),
                     _CMP_LT_OQ);
}

// PacketExecution::CollideTriangle with another triangle in every lane, and all
// that comes before and after it. A lane makes at most one contact with a
// triangle, so the cases are told apart first and what they have in common is
// computed once.
template <typename Turn>
FV_PACKET_INLINE void CollidePairs(
        const OptimizedCpuPreparedEllipsoidMeshPacket &setup,
        const OptimizedCpuCertifiedStaticMeshPacket &mesh,
        const PacketPairs &pairs,
        std::uint32_t pairMask,
        const OptimizedCpuPacketContactOwners &owners,
        OptimizedCpuPassContacts::Packet *packet) {
    const Turn turn(mesh);
    const V8I lanes = V8_lanes_epi32(pairs.lanes);
    const V8F zero = V8_setzero_ps();
    const V8F one = V8_set1_ps(1.0f);
    const V8F sign = V8_set1_ps(-0.0f);
    const Vec3x8 radii = PickRadii(setup, lanes);
    const Vec3x8 inverseRadii = PickInverseRadii(setup, lanes);
    const Iso3x8 toMesh = turn.ToMesh(PickWorld(setup, lanes));
    const Mat3x8 toEllipsoid = Transposed(toMesh.rotation);
    const Vec3x8 meshPlace = TransformDirection(
            toEllipsoid, Negate(toMesh.translation));
    const Iso3x8 meshToUnit =
            ScaleRows({toEllipsoid, meshPlace}, inverseRadii);

    Vec3x8 vertices[3u];
    V8F materials;
    LoadTriangles(pairs, vertices, &materials);
    for (Vec3x8 &vertex : vertices) {
        vertex = TransformPoint(meshToUnit, turn.OfMesh(vertex));
    }
    const Vec3x8 edge01 = Subtract(vertices[1u], vertices[0u]);
    const Vec3x8 edge02 = Subtract(vertices[2u], vertices[0u]);
    Vec3x8 triangleNormal = {
        V8_sub_ps(V8_mul_ps(edge02.z, edge01.y),
                      V8_mul_ps(edge02.y, edge01.z)),
        V8_sub_ps(V8_mul_ps(edge01.z, edge02.x),
                      V8_mul_ps(edge02.z, edge01.x)),
        V8_sub_ps(V8_mul_ps(edge01.x, edge02.y),
                      V8_mul_ps(edge02.x, edge01.y)),
    };
    const V8F normalLengthSquared = V8_add_ps(
            V8_add_ps(
                    V8_mul_ps(triangleNormal.y, triangleNormal.y),
                    V8_mul_ps(triangleNormal.x, triangleNormal.x)),
            V8_mul_ps(triangleNormal.z, triangleNormal.z));
    const V8F usableNormal = V8_cmp_ps(
            V8_set1_ps(PhysicsTolerance::SurfaceDirectionLengthSquared),
            normalLengthSquared,
            _CMP_LT_OQ);
    const V8F inverseNormalLength = V8_div_ps(
            one,
            V8_sqrt_ps(Select(usableNormal, normalLengthSquared, one)));
    triangleNormal = Scale(triangleNormal, inverseNormalLength);

    const Vec3x8 &corner = vertices[0u];
    const V8F planeDistance = Dot(Negate(corner), triangleNormal);
    const V8F remaining = And(
            usableNormal,
            And(V8_cmp_ps(one, planeDistance, _CMP_NLT_UQ),
                V8_cmp_ps(planeDistance, zero, _CMP_NLT_UQ)));

    // Most lanes are well inside of all edges, or farther outside of one than
    // they reach, which takes no root and no division.
    //
    // With n the normal, a and b the edges from the corner c, and the origin
    // for the lane's center, the way of the center's foot on the plane over an
    // edge e with the start s, times the edge's length, is
    // Dot(-s, Cross(e, n)): a.(c x n) for the first edge, -b.(c x n) for the
    // third, and as the three add up to -Dot(Cross(a, b), n), that is minus
    // the length of Cross(a, b), the second is what the others leave of it.
    // This holds for any n, whatever its own rounding.
    //
    // With u = 2^-24, |n| = 1 and L = |a| + |b|, the three here are off by less
    // than 16 u (|c| + L) L, and those of the collision, times the length, by
    // less than 32 u (1 + |c| + L) L: there, too, all sizes are those of the
    // corners and of the foot, which is no farther than 1. Together that is
    // less than 48 u ((1 + |c|)^2 / 2 + 3 L^2 / 2), and so than
    // 144 u (1 + |c|^2 + |a|^2 + |b|^2). The margin is 256 u of these.
    constexpr float Roundings = 128.0f;
    constexpr float ReachTolerance = 1.0001f;
    const V8F squared01 = Dot(edge01, edge01);
    const V8F squared02 = Dot(edge02, edge02);
    const Vec3x8 edge12 = Subtract(vertices[2u], vertices[1u]);
    const V8F squared12 = Dot(edge12, edge12);
    const V8F margin = V8_mul_ps(
            V8_add_ps(V8_add_ps(one, Dot(corner, corner)),
                      V8_add_ps(squared01, squared02)),
            V8_set1_ps(Roundings * std::numeric_limits<float>::epsilon()));
    const Vec3x8 across = Cross(corner, triangleNormal);
    const V8F over01 = Dot(edge01, across);
    const V8F under20 = Dot(edge02, across);
    const V8F over20 = V8_xor_ps(under20, sign);
    const V8F over12 = V8_sub_ps(
            V8_sub_ps(under20, over01),
            V8_mul_ps(normalLengthSquared, inverseNormalLength));
    const V8F lowest = V8_xor_ps(margin, sign);
    const V8F inside01 = V8_cmp_ps(over01, lowest, _CMP_LT_OQ);
    const V8F inside12 = V8_cmp_ps(over12, lowest, _CMP_LT_OQ);
    const V8F inside20 = V8_cmp_ps(over20, lowest, _CMP_LT_OQ);
    const V8F squaredReach =
            V8_sub_ps(one, V8_mul_ps(planeDistance, planeDistance));
    const V8F fartherReach =
            V8_mul_ps(squaredReach, V8_set1_ps(ReachTolerance));
    // The collision takes shorter edges as they are, and says so itself.
    const V8F haveDirections = V8_cmp_ps(
            V8_set1_ps(PhysicsTolerance::SurfaceDirectionLengthSquared),
            V8_min_ps(V8_min_ps(squared01, squared12), squared02),
            _CMP_LT_OQ);
    // The first edge that a lane is not inside of settles it.
    const V8F insideAll = And(And(inside01, inside12), inside20);
    const V8F settledBeyond = Or(
            IsBeyond(over01, margin, fartherReach, squared01),
            And(inside01,
                Or(IsBeyond(over12, margin, fartherReach, squared12),
                   And(inside12,
                       IsBeyond(over20, margin, fartherReach, squared02)))));
    const V8F settled = And(haveDirections, Or(insideAll, settledBeyond));

    const Vec3x8 projectedPoint = Add(
            ZeroVector(),
            Scale(triangleNormal, V8_xor_ps(planeDistance, sign)));
    Vec3x8 contactPoint = projectedPoint;
    Vec3x8 normalUnit = triangleNormal;
    V8F separationAlongNormal = V8_sub_ps(planeDistance, one);
    // Whether a lane that touches the triangle meets its box, and all around it,
    // follows from how deep it does. The foot F of the center on the plane is
    // behind every edge by more than the margin, so its weights as a mean of
    // the corners are positive: that mean P is a point of the triangle, and
    // along the normal, in which alone it differs from F, by no more than the
    // corners do from each other (the tilt). The same goes for the foot on an
    // edge, between its ends; and a corner is P itself. So |P| is no more than
    // the distance and the tilt here. The box of the turned ellipsoid reaches,
    // on each axis, the sum of |R_ij| r_j over j, and P only that of
    // R_ij r_j P_j, which is less by (1 - |P|) times the shortest radius at
    // least. The point margin has room for the rounding of P's place in the
    // mesh, too, and the lane's for a rotation whose inverse is not quite its
    // transpose. No lane that is more than turned is ever sure.
    const V8F tilt = V8_max_ps(Abs(Dot(triangleNormal, edge01)),
                               Abs(Dot(triangleNormal, edge02)));
    const V8F largestInverse = PickLanes(setup.largestInverse, lanes);
    const V8F room = V8_add_ps(
            PickLanes(setup.turnRoom, lanes),
            V8_mul_ps(V8_set1_ps(mesh.hierarchy.pointMargin), largestInverse));
    const V8F farthest = V8_sub_ps(one, V8_add_ps(tilt, room));

    std::uint32_t asked = Bits(remaining) & pairMask;
    std::uint32_t faceBits = asked &
            Bits(And(And(insideAll, haveDirections),
                     V8_cmp_ps(zero, planeDistance, _CMP_LT_OQ)));
    std::uint32_t hitBits = faceBits;
    std::uint32_t sureBits =
            Bits(V8_cmp_ps(planeDistance, farthest, _CMP_LT_OQ));
    asked &= ~Bits(settled);
    if (asked != 0u) {
        // Of these, most are outside of the first edge that they are not inside
        // of, and in reach of it.
        const V8F first12 = AndNot(inside12, inside01);
        const V8F first20 = AndNot(inside20, And(inside01, inside12));
        const V8F over = Select(first20, over20, Select(first12, over12, over01));
        const V8F squaredLength = Select(
                first20, squared02, Select(first12, squared12, squared01));
        const V8F farther = V8_add_ps(over, margin);
        const std::uint32_t outside = asked &
                Bits(And(And(haveDirections,
                             V8_cmp_ps(margin, over, _CMP_LT_OQ)),
                         V8_cmp_ps(
                                 V8_mul_ps(farther, farther),
                                 V8_mul_ps(
                                         V8_mul_ps(squaredReach,
                                                   V8_set1_ps(2.0f -
                                                              ReachTolerance)),
                                         squaredLength),
                                 _CMP_LT_OQ)));
        const Vec3x8 edgeStart = Select(
                first20, vertices[2u],
                Select(first12, vertices[1u], vertices[0u]));
        const FirstEdge firstEdge = {
            Subtract(projectedPoint, edgeStart),
            Select(first20, Negate(edge02), Select(first12, edge12, edge01)),
            squaredLength,
            over,
            margin,
        };
        asked &= ~PairsBesideFaces(
                pairs, triangleNormal, planeDistance, squaredReach,
                inverseRadii, largestInverse, firstEdge, outside,
                faceBits & sureBits);
        if (asked != 0u) {
            EdgePairs edges;
            edges.vertices[0u] = vertices[0u];
            edges.vertices[1u] = vertices[1u];
            edges.vertices[2u] = vertices[2u];
            edges.triangleNormal = triangleNormal;
            edges.projectedPoint = projectedPoint;
            edges.planeDistance = planeDistance;
            if ((asked & ~outside) == 0u) {
                CollideOneEdge(
                        edgeStart,
                        Select(first20, vertices[0u],
                               Select(first12, vertices[2u], vertices[1u])),
                        MaskForBits(asked), edges);
                sureBits = Bits(V8_cmp_ps(edges.distance, farthest,
                                          _CMP_LT_OQ));
            } else {
                edges.remaining = MaskForBits(asked | faceBits);
                CollideEdges(edges);
                faceBits = Bits(And(
                        edges.remaining,
                        V8_cmp_ps(zero, planeDistance, _CMP_LT_OQ)));
                sureBits = 0u;
            }
            contactPoint = edges.contactPoint;
            normalUnit = edges.normalUnit;
            separationAlongNormal = edges.separationAlongNormal;
            hitBits = faceBits | Bits(edges.feature);
        }
    }
    if (__builtin_expect((hitBits & ~sureBits) != 0u, 0)) {
        hitBits = (hitBits & sureBits) |
                PairsMeetingBoxes(setup, mesh, pairs, hitBits & ~sureBits);
    }
    packet->hits = hitBits;
    packet->faces = faceBits & hitBits;
    if (hitBits == 0u) {
        return;
    }

    Vec3x8 point = contactPoint;
    Vec3x8 normal = normalUnit;
    Vec3x8 separation = Scale(triangleNormal, separationAlongNormal);
    turn.ToWorld(
            toMesh.rotation,
            TransformDirection(toMesh.rotation, Negate(meshPlace)),
            radii, inverseRadii, &point, &normal, &separation);
    const V8F squaredLength = Dot(normal, normal);
    // Those too short stay as they are.
    normal = Scale(
            normal,
            V8_div_ps(
                    one,
                    V8_sqrt_ps(Select(
                            V8_cmp_ps(
                                    V8_set1_ps(PhysicsTolerance::
                                                SurfaceDirectionLengthSquared),
                                    squaredLength,
                                    _CMP_LT_OQ),
                            squaredLength,
                            one))));

    static_assert(offsetof(GmCollision, impulseNormal) == 12u &&
                  offsetof(GmCollision, contactPoint) == 24u &&
                  offsetof(GmCollision, localMaterialA) == 36u &&
                  offsetof(GmCollision, localMaterialB) == 38u &&
                  offsetof(GmCollision, materialA) == 40u &&
                  offsetof(GmCollision, sphereMergePrimary) == 42u &&
                  offsetof(GmCollision, extraNegated) == 44u);
    constexpr int IsPrimary = 1 << 16;
    const V8F localMaterials =
            Or(PickMaterials(owners.localMaterials, lanes), materials);
    const V8F surfaceMaterials = Or(
            PickMaterials(owners.surfaceMaterials, lanes),
            And(MaskForBits(packet->faces),
                V8_castsi256_ps(V8_set1_epi32(IsPrimary))));
    StoreFour(separation.x, separation.y, separation.z, normal.x, 0u, packet);
    StoreFour(normal.y, normal.z, point.x, point.y, 4u, packet);
    StoreFour(point.z, localMaterials, surfaceMaterials, triangleNormal.x, 8u,
              packet);
    StoreFour(triangleNormal.y, triangleNormal.z, zero, zero, 12u, packet);
}

// The lanes of these pairs, given each pair's as a bit in a byte.
FV_PACKET_INLINE std::uint32_t LanesOfPairs(
        std::uint32_t pairs, std::uint64_t laneBits) {
    // Every byte of the pairs, all bits set.
    std::uint64_t taken = pairs * std::uint64_t{0x0101010101010101u} &
            std::uint64_t{0x8040201008040201u};
    taken = (taken + std::uint64_t{0x7f7f7f7f7f7f7f7fu} | taken) >> 7u &
            std::uint64_t{0x0101010101010101u};
    std::uint64_t bits = laneBits & taken * 0xffu;
    bits |= bits >> 32u;
    bits |= bits >> 16u;
    bits |= bits >> 8u;
    return static_cast<std::uint32_t>(bits) & 0xffu;
}

// The packet against the triangles of these cells. A lane reaches a triangle
// as in RunPacket: if its box meets those of the cell and of all its parents.
template <typename Turn>
FV_PACKET_TARGET __attribute__((noinline)) std::uint32_t RunPairs(
        const OptimizedCpuPreparedEllipsoidMeshPacket &setup,
        std::uint32_t activeMask,
        const OptimizedCpuCertifiedStaticMeshPacket &mesh,
        const OptimizedCpuPacketTriangle *candidates,
        std::size_t candidateCount,
        const OptimizedCpuPacketContactOwners &owners,
        OptimizedCpuPassContacts *contacts) noexcept {
    // The pairs in order, up to eight of which make a packet. Each triangle
    // writes eight and moves on by those that count, some of them perhaps into
    // the next packet. The lanes stay in registers: a load of what several
    // stores have just written would wait for all of them to be done.
    const auto bytesOf = [](const std::uint8_t (&bytes)[PacketWidth]) {
        std::uint64_t value;
        std::memcpy(&value, bytes, sizeof(value));
        return value;
    };
    std::array<u32, PacketWidth * 3u> cells;
    const auto addCells = [&](std::size_t first, u32 cell) {
        for (std::size_t pair = 0u; pair < PacketWidth; ++pair) {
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
        for (; index < candidateCount && count < PacketWidth; ++index) {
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
        // Valid ones after the last pair.
        addCells(count, candidates[0u].cellIndex);
        const std::uint32_t pairMask =
                (1u << std::min(count, PacketWidth)) - 1u;
        const PacketPairs pairs = {
            lanes, cells.data(), mesh.hierarchy.packetTriangles};
        OptimizedCpuPassContacts::Packet &packet = contacts->Next(owners);
        CollidePairs<Turn>(setup, mesh, pairs, pairMask, owners, &packet);
        if (packet.hits != 0u) {
            std::memcpy(packet.lanes, &lanes, PacketWidth);
            packet.hitLanes = LanesOfPairs(packet.hits, laneBits);
            hitLanes |= packet.hitLanes;
            packet.staticCorpus = owners.staticCorpus;
            packet.staticTree = owners.staticTree;
            packet.staticSurface = owners.staticSurface;
            contacts->Keep();
        }
        if (count > PacketWidth) {
            // What the last triangle has beyond this packet.
            const std::size_t taken = (PacketWidth - countBefore) * 8u;
            lanes = bytesOf(OptimizedCpuPacketLanesOf.lanes[lastMask]) >> taken;
            laneBits =
                    bytesOf(OptimizedCpuPacketLanesOf.bits[lastMask]) >> taken;
            std::copy_n(&cells[PacketWidth], PacketWidth, &cells[0u]);
            count -= PacketWidth;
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

FV_PACKET_TARGET std::uint32_t RunPacketTriangles(
        const OptimizedCpuPreparedEllipsoidMeshPacket &setup,
        std::uint32_t activeMask,
        const OptimizedCpuCertifiedStaticMeshPacket &mesh,
        const OptimizedCpuPacketTriangle *candidates,
        std::size_t candidateCount,
        const OptimizedCpuPacketContactOwners &owners,
        OptimizedCpuPassContacts *contacts) noexcept {
    if (mesh.turn.kind != OptimizedCpuMeshTurn::Kind::Other &&
        RotationsHaveNoZeros(setup, activeMask)) {
        return mesh.turn.kind == OptimizedCpuMeshTurn::Kind::Straight
                ? RunPairs<QuarterTurn<false>>(
                          setup, activeMask, mesh, candidates, candidateCount,
                          owners, contacts)
                : RunPairs<QuarterTurn<true>>(
                          setup, activeMask, mesh, candidates, candidateCount,
                          owners, contacts);
    }
    return RunPairs<AnyTurn>(setup, activeMask, mesh, candidates,
                             candidateCount, owners, contacts);
}
