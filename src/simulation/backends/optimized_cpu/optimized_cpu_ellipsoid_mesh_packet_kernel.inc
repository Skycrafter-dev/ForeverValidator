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
    Iso3x8 result = transform;
    result.rotation.xx = V8_mul_ps(rowScale.x, transform.rotation.xx);
    result.rotation.xy = V8_mul_ps(transform.rotation.xy, rowScale.x);
    result.rotation.xz = V8_mul_ps(rowScale.x, transform.rotation.xz);
    result.translation.x =
            V8_mul_ps(transform.translation.x, rowScale.x);

    result.rotation.yx = V8_mul_ps(rowScale.y, transform.rotation.yx);
    result.rotation.yy = V8_mul_ps(transform.rotation.yy, rowScale.y);
    result.rotation.yz = V8_mul_ps(rowScale.y, transform.rotation.yz);
    result.translation.y =
            V8_mul_ps(transform.translation.y, rowScale.y);

    result.rotation.zx = V8_mul_ps(rowScale.z, transform.rotation.zx);
    result.rotation.zy = V8_mul_ps(transform.rotation.zy, rowScale.z);
    result.rotation.zz = V8_mul_ps(rowScale.z, transform.rotation.zz);
    result.translation.z =
            V8_mul_ps(transform.translation.z, rowScale.z);
    return result;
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

struct PacketExecution {
    const OptimizedCpuPreparedEllipsoidMeshPacket &setup;
    Iso3x8 meshToUnit;
    Iso3x8 meshToEllipsoid;
    Vec3x8 radii;
    Vec3x8 inverseRadii;
    const GmIso4 *meshWorldSource;
    Boxx8 meshBounds;
    V8F packetMask;
    // Set with the first contact. Cleared for GCC, which else warns of a use
    // before that.
    Iso3x8 contactToWorld;
    Mat3x8 normalToWorld;
    bool outputTransformsReady = false;
    std::uint32_t hitMask = 0u;

    FV_PACKET_INLINE PacketExecution(
            const OptimizedCpuPreparedEllipsoidMeshPacket &preparedSetup,
            const Iso3x8 &meshToEllipsoids,
            const Vec3x8 &ellipsoidRadii,
            const Vec3x8 &ellipsoidInverseRadii,
            const GmIso4 &meshIso,
            const Boxx8 &bounds,
            std::uint32_t activeMask) :
        setup(preparedSetup),
        meshToUnit(ScaleRows(meshToEllipsoids, ellipsoidInverseRadii)),
        meshToEllipsoid(meshToEllipsoids),
        radii(ellipsoidRadii),
        inverseRadii(ellipsoidInverseRadii),
        meshWorldSource(&meshIso),
        meshBounds(bounds),
        packetMask(MaskForBits(activeMask)) {
        const V8F zero = V8_setzero_ps();
        normalToWorld = {
            zero, zero, zero, zero, zero, zero, zero, zero, zero};
        contactToWorld = {normalToWorld, {zero, zero, zero}};
    }

    FV_PACKET_INLINE void EnsureOutputTransforms(void) {
        if (outputTransformsReady) {
            return;
        }
        const Iso3x8 ellipsoidToMesh = Inverse(meshToEllipsoid);
        const Iso3x8 meshWorld = BroadcastIso(*meshWorldSource);
        // A lane with a contact has a finite rotation: any other makes the
        // normal of every triangle unusable.
        contactToWorld = Compose(Compose(radii, ellipsoidToMesh), meshWorld);
        normalToWorld = ComposeRotation(
                ComposeRotation(inverseRadii, ellipsoidToMesh.rotation),
                meshWorld.rotation);
        outputTransformsReady = true;
    }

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
        EnsureOutputTransforms();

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
    const Boxx8 meshBounds =
            TransformEllipsoidBox(ellipsoidToMesh, radii);
    const Iso3x8 meshToEllipsoid = Inverse(ellipsoidToMesh);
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
                    meshBounds, activeMask, &packetGroupQueries);
    const std::uint16_t packetGroupOrdinalMask = usePacketGroups
            ? std::numeric_limits<std::uint16_t>::max()
            : 0u;
    PacketExecution execution(
            setup, meshToEllipsoid, radii, inverseRadii, meshIso, meshBounds,
            activeMask);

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

FV_PACKET_INLINE Vec3x8 Pick(const Vec3x8 &values, V8I lanes) {
    return {
        V8_pick_ps(values.x, lanes),
        V8_pick_ps(values.y, lanes),
        V8_pick_ps(values.z, lanes),
    };
}

FV_PACKET_INLINE Mat3x8 Pick(const Mat3x8 &values, V8I lanes) {
    return {
        V8_pick_ps(values.xx, lanes),
        V8_pick_ps(values.xy, lanes),
        V8_pick_ps(values.xz, lanes),
        V8_pick_ps(values.yx, lanes),
        V8_pick_ps(values.yy, lanes),
        V8_pick_ps(values.yz, lanes),
        V8_pick_ps(values.zx, lanes),
        V8_pick_ps(values.zy, lanes),
        V8_pick_ps(values.zz, lanes),
    };
}

FV_PACKET_INLINE Vec3x8 Select(
        V8F mask, const Vec3x8 &yes, const Vec3x8 &no) {
    return {
        Select(mask, yes.x, no.x),
        Select(mask, yes.y, no.y),
        Select(mask, yes.z, no.z),
    };
}

// BoundsMask, and the lanes that meet the box by more than the margin.
FV_PACKET_INLINE V8F BoundsMask(
        const Boxx8 &queries,
        const GmBoxAligned &candidate,
        V8F margin,
        V8F *sureMask) {
    const V8F reachX = V8_add_ps(
            V8_set1_ps(candidate.halfExtents.x), queries.halfExtents.x);
    const V8F reachY = V8_add_ps(
            V8_set1_ps(candidate.halfExtents.y), queries.halfExtents.y);
    const V8F reachZ = V8_add_ps(
            V8_set1_ps(candidate.halfExtents.z), queries.halfExtents.z);
    const V8F distanceX = Abs(V8_sub_ps(
            V8_set1_ps(candidate.center.x), queries.center.x));
    const V8F distanceY = Abs(V8_sub_ps(
            V8_set1_ps(candidate.center.y), queries.center.y));
    const V8F distanceZ = Abs(V8_sub_ps(
            V8_set1_ps(candidate.center.z), queries.center.z));
    *sureMask = V8_cmp_ps(
            margin,
            V8_min_ps(
                    V8_min_ps(V8_sub_ps(reachX, distanceX),
                                  V8_sub_ps(reachY, distanceY)),
                    V8_sub_ps(reachZ, distanceZ)),
            _CMP_LT_OQ);
    return And(
            And(V8_cmp_ps(reachX, distanceX, _CMP_NLT_UQ),
                V8_cmp_ps(reachY, distanceY, _CMP_NLT_UQ)),
            V8_cmp_ps(reachZ, distanceZ, _CMP_NLT_UQ));
}

FV_PACKET_INLINE void LoadVertices(
        const PacketPairs &pairs, Vec3x8 (&vertices)[3u]) {
    __m128 rows[2u][3u][4u];
    for (std::size_t half = 0u; half < 2u; ++half) {
        for (std::size_t row = 0u; row < 4u; ++row) {
            const float *const values = reinterpret_cast<const float *>(
                    pairs.Triangle(half * 4u + row).vertices.data());
            rows[half][0u][row] = _mm_loadu_ps(values);
            rows[half][1u][row] = _mm_loadu_ps(values + 4);
            rows[half][2u][row] = _mm_load_ss(values + 8);
        }
        _MM_TRANSPOSE4_PS(rows[half][0u][0u], rows[half][0u][1u],
                          rows[half][0u][2u], rows[half][0u][3u]);
        _MM_TRANSPOSE4_PS(rows[half][1u][0u], rows[half][1u][1u],
                          rows[half][1u][2u], rows[half][1u][3u]);
        rows[half][2u][0u] = _mm_movelh_ps(
                _mm_unpacklo_ps(rows[half][2u][0u], rows[half][2u][1u]),
                _mm_unpacklo_ps(rows[half][2u][2u], rows[half][2u][3u]));
    }
    vertices[0u] = {
        V8_join_ps(rows[0u][0u][0u], rows[1u][0u][0u]),
        V8_join_ps(rows[0u][0u][1u], rows[1u][0u][1u]),
        V8_join_ps(rows[0u][0u][2u], rows[1u][0u][2u]),
    };
    vertices[1u] = {
        V8_join_ps(rows[0u][0u][3u], rows[1u][0u][3u]),
        V8_join_ps(rows[0u][1u][0u], rows[1u][1u][0u]),
        V8_join_ps(rows[0u][1u][1u], rows[1u][1u][1u]),
    };
    vertices[2u] = {
        V8_join_ps(rows[0u][1u][2u], rows[1u][1u][2u]),
        V8_join_ps(rows[0u][1u][3u], rows[1u][1u][3u]),
        V8_join_ps(rows[0u][2u][0u], rows[1u][2u][0u]),
    };
}

FV_PACKET_INLINE V8F SumOfSizes(const Vec3x8 &value) {
    return V8_add_ps(V8_add_ps(Abs(value.x), Abs(value.y)), Abs(value.z));
}

// Most lanes are well inside of all edges, or farther outside of one than they
// reach, which takes no root and no division. If that holds for each of them,
// leaves those inside; else says so and leaves the lanes as they are.
//
// The edges' distances here are times the edge's length. What they and those
// of the collision can be off by is a few roundings of the way to the edge
// times its length, and the sum below is no less than either.
FV_PACKET_INLINE bool DecideEdges(
        const Vec3x8 (&vertices)[3u],
        const Vec3x8 &triangleNormal,
        V8F planeDistance,
        const Vec3x8 &projectedPoint,
        V8F *remaining) {
    constexpr float Roundings = 64.0f;
    constexpr float ReachTolerance = 1.0001f;
    const V8F zero = V8_setzero_ps();
    const V8F one = V8_set1_ps(1.0f);
    const V8F size = V8_add_ps(
            V8_add_ps(SumOfSizes(vertices[0u]), SumOfSizes(vertices[1u])),
            V8_add_ps(SumOfSizes(vertices[2u]), one));
    const V8F margin = V8_mul_ps(
            V8_mul_ps(size, size),
            V8_set1_ps(Roundings * std::numeric_limits<float>::epsilon()));
    const V8F lowest = V8_sub_ps(zero, margin);
    const V8F squaredReach = V8_mul_ps(
            V8_sub_ps(one, V8_mul_ps(planeDistance, planeDistance)),
            V8_set1_ps(ReachTolerance));
    V8F insideAll = *remaining;
    V8F undecided = zero;
    for (std::size_t edgeIndex = 0u; edgeIndex < 3u; ++edgeIndex) {
        const Vec3x8 &edgeStart = vertices[edgeIndex];
        const Vec3x8 edge = Subtract(
                vertices[edgeIndex == 2u ? 0u : edgeIndex + 1u], edgeStart);
        const V8F distance = Dot(
                Subtract(projectedPoint, edgeStart),
                Cross(edge, triangleNormal));
        const V8F lengthSquared = Dot(edge, edge);
        const V8F inside = V8_cmp_ps(distance, lowest, _CMP_LT_OQ);
        const V8F outside = V8_sub_ps(distance, margin);
        // The collision takes shorter edges as they are.
        const V8F hasDirection = V8_cmp_ps(
                V8_set1_ps(PhysicsTolerance::SurfaceDirectionLengthSquared),
                lengthSquared,
                _CMP_LT_OQ);
        const V8F beyondReach = And(
                And(hasDirection, V8_cmp_ps(zero, outside, _CMP_LT_OQ)),
                V8_cmp_ps(V8_mul_ps(squaredReach, lengthSquared),
                          V8_mul_ps(outside, outside),
                          _CMP_LT_OQ));
        // The first edge that a lane is not inside of settles it.
        undecided = Or(
                undecided, AndNot(Or(inside, beyondReach), insideAll));
        insideAll = And(insideAll, inside);
    }
    if (Bits(undecided) != 0u) {
        return false;
    }
    *remaining = insideAll;
    return true;
}

// PacketExecution::CollideTriangle with another triangle in every lane. A
// lane makes at most one contact with a triangle, so the cases are told apart
// first and what they have in common is computed once.
FV_PACKET_TARGET void CollidePairs(
        PacketExecution &execution,
        const OptimizedCpuPacketContactOwners &owners,
        const PacketPairs &pairs) noexcept {
    const std::uint32_t pairMask = pairs.count >= PacketWidth
            ? 0xffu
            : (1u << static_cast<std::uint32_t>(pairs.count)) - 1u;
    const V8I lanes = V8_setr_epi32(
            static_cast<int>(pairs.lanes[0u]),
            static_cast<int>(pairs.lanes[1u]),
            static_cast<int>(pairs.lanes[2u]),
            static_cast<int>(pairs.lanes[3u]),
            static_cast<int>(pairs.lanes[4u]),
            static_cast<int>(pairs.lanes[5u]),
            static_cast<int>(pairs.lanes[6u]),
            static_cast<int>(pairs.lanes[7u]));
    Vec3x8 vertices[3u];
    LoadVertices(pairs, vertices);
    const Iso3x8 meshToUnit = {
        Pick(execution.meshToUnit.rotation, lanes),
        Pick(execution.meshToUnit.translation, lanes),
    };
    for (Vec3x8 &vertex : vertices) {
        vertex = TransformPoint(meshToUnit, vertex);
    }
    const V8F zero = V8_setzero_ps();
    const V8F one = V8_set1_ps(1.0f);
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
    const V8F usableNormal = And(
            MaskForBits(pairMask),
            V8_cmp_ps(
                    V8_set1_ps(
                            PhysicsTolerance::SurfaceDirectionLengthSquared),
                    normalLengthSquared,
                    _CMP_LT_OQ));
    const V8F inverseNormalLength = V8_div_ps(
            one,
            V8_sqrt_ps(Select(usableNormal, normalLengthSquared, one)));
    triangleNormal = Scale(triangleNormal, inverseNormalLength);

    const V8F planeDistance = Dot(
            Subtract(ZeroVector(), vertices[0u]), triangleNormal);
    const V8F planeReject = Or(
            V8_cmp_ps(one, planeDistance, _CMP_LT_OQ),
            V8_cmp_ps(planeDistance, zero, _CMP_LT_OQ));
    V8F remaining = AndNot(planeReject, usableNormal);
    if (Bits(remaining) == 0u) {
        return;
    }
    const Vec3x8 projectedPoint = Add(
            ZeroVector(),
            Scale(triangleNormal,
                  V8_xor_ps(planeDistance, V8_set1_ps(-0.0f))));

    Vec3x8 contactPoint = projectedPoint;
    Vec3x8 normalUnit = triangleNormal;
    V8F separationAlongNormal = V8_sub_ps(planeDistance, one);
    V8F feature = zero;
    if (!DecideEdges(vertices, triangleNormal, planeDistance, projectedPoint,
                     &remaining)) {
        const V8F edgeReach = V8_sqrt_ps(Select(
                remaining,
                V8_sub_ps(one, V8_mul_ps(planeDistance, planeDistance)),
                zero));
        V8F startFeature = zero;
        V8F edgeFeature = zero;
        V8F endFeature = zero;
        // The edges do not wait for one another's roots: a lane that an edge
        // has settled takes no notice of the next.
        const V8F inReach = remaining;
        for (std::size_t edgeIndex = 0u; edgeIndex < 3u; ++edgeIndex) {
            const Vec3x8 &edgeStart = vertices[edgeIndex];
            const Vec3x8 &edgeEnd =
                    vertices[edgeIndex == 2u ? 0u : edgeIndex + 1u];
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
        // The start and the end of an edge and the edge itself accept different
        // distances, and the end takes a second root.
        feature = Or(Or(startFeature, edgeFeature), endFeature);
        if (Bits(feature) != 0u) {
            const Vec3x8 featureToCenter =
                    Subtract(ZeroVector(), contactPoint);
            const V8F distanceSquared = Dot(featureToCenter, featureToCenter);
            const V8F startInvalid = Or(
                    V8_cmp_ps(
                            V8_set1_ps(PhysicsTolerance::
                                               SurfaceDirectionLengthSquared),
                            distanceSquared,
                            _CMP_NLT_UQ),
                    V8_cmp_ps(one, distanceSquared, _CMP_LT_OQ));
            const V8F edgeInvalid = V8_cmp_ps(
                    V8_set1_ps(PhysicsTolerance::CollisionDistance),
                    distanceSquared,
                    _CMP_NLT_UQ);
            V8F distance = V8_sqrt_ps(Select(feature, distanceSquared, one));
            const V8F endInvalid = Or(
                    V8_cmp_ps(one, distance, _CMP_LT_OQ),
                    V8_cmp_ps(
                            V8_set1_ps(PhysicsTolerance::
                                               SurfaceDirectionLengthSquared),
                            distance,
                            _CMP_NLT_UQ));
            endFeature = AndNot(endInvalid, endFeature);
            feature = Or(Or(AndNot(startInvalid, startFeature),
                            AndNot(edgeInvalid, edgeFeature)),
                         endFeature);
            distance = Select(feature, distance, one);
            distance = Select(endFeature, V8_sqrt_ps(distance), distance);
            const V8F inverseDistance = V8_div_ps(one, distance);
            const Vec3x8 penetration = Scale(
                    featureToCenter,
                    V8_mul_ps(V8_sub_ps(distance, one), inverseDistance));
            normalUnit = Select(
                    feature, Scale(featureToCenter, inverseDistance), normalUnit);
            separationAlongNormal = Select(
                    feature,
                    Dot(penetration, triangleNormal),
                    separationAlongNormal);
        }
    }
    const V8F face = And(
            remaining, V8_cmp_ps(zero, planeDistance, _CMP_LT_OQ));
    const V8F hits = Or(feature, face);
    const std::uint32_t hitBits = Bits(hits);
    if (hitBits == 0u) {
        return;
    }
    const Vec3x8 separationUnit =
            Scale(triangleNormal, separationAlongNormal);

    execution.EnsureOutputTransforms();
    const Iso3x8 contactToWorld = {
        Pick(execution.contactToWorld.rotation, lanes),
        Pick(execution.contactToWorld.translation, lanes),
    };
    const Vec3x8 contactWorld = TransformPoint(contactToWorld, contactPoint);
    const Vec3x8 normalWorld = Normalize(
            TransformDirection(
                    Pick(execution.normalToWorld, lanes), normalUnit),
            hits);
    const Vec3x8 separationWorld =
            TransformDirection(contactToWorld.rotation, separationUnit);

    PacketPairContacts contacts;
    Store(normalWorld, &contacts.normal[0u], &contacts.normal[1u],
          &contacts.normal[2u]);
    Store(separationWorld, &contacts.separation[0u], &contacts.separation[1u],
          &contacts.separation[2u]);
    Store(contactWorld, &contacts.point[0u], &contacts.point[1u],
          &contacts.point[2u]);
    Store(triangleNormal, &contacts.extra[0u], &contacts.extra[1u],
          &contacts.extra[2u]);
    execution.hitMask |= WritePairContacts(
            execution.setup, owners, pairs, contacts, hitBits, Bits(face));
}

// The packet against the triangles of these cells. A lane reaches a triangle
// as in RunPacket: if its box meets those of the cell and of all its parents.
FV_PACKET_TARGET bool RunPacketTriangles(
        const OptimizedCpuPreparedEllipsoidMeshPacket &setup,
        std::uint32_t activeMask,
        const OptimizedCpuCertifiedStaticMeshPacket &mesh,
        const OptimizedCpuPacketTriangle *candidates,
        std::size_t candidateCount,
        const OptimizedCpuPacketContactOwners &owners,
        std::uint32_t *hitMask) noexcept {
    const OptimizedCpuStaticMeshTriangleHierarchyView &hierarchy =
            mesh.hierarchy;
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
            Compose(ellipsoidWorld, BroadcastIso(mesh.meshInverse));
    const Boxx8 meshBounds =
            TransformEllipsoidBox(ellipsoidToMesh, radii);
    const Iso3x8 meshToEllipsoid = Inverse(ellipsoidToMesh);
    PacketExecution execution(
            setup, meshToEllipsoid, radii, inverseRadii, mesh.meshIso,
            meshBounds, activeMask);

    const V8F parentMargin = V8_set1_ps(hierarchy.parentMargin);
    // The pairs in order. Each triangle writes eight and moves on by those
    // that count.
    constexpr std::size_t PairCapacity = 64u;
    std::array<std::uint8_t, PairCapacity + PacketWidth> pairLanes;
    std::array<u32, PairCapacity + PacketWidth> pairTriangles;
    std::size_t pairCount = 0u;
    const auto addPairs = [&](u32 triangleIndex, std::uint32_t lanes) {
        std::memcpy(&pairLanes[pairCount],
                    OptimizedCpuPacketLanesOf.lanes[lanes],
                    PacketWidth);
        for (std::size_t pair = 0u; pair < PacketWidth; ++pair) {
            pairTriangles[pairCount + pair] = triangleIndex;
        }
        pairCount += OptimizedCpuPacketLanesOf.counts[lanes];
    };
    for (std::size_t index = 0u; index < candidateCount; ++index) {
        const u32 cellIndex = candidates[index].cellIndex;
        const OptimizedCpuStaticMeshPacketCell &cell =
                hierarchy.packetCells[cellIndex];
        V8F sureMask;
        V8F laneMask = BoundsMask(
                execution.meshBounds, cell.bounds, parentMargin, &sureMask);
        const std::uint32_t wanted = activeMask & candidates[index].laneMask;
        if ((Bits(AndNot(sureMask, laneMask)) & wanted) != 0u) {
            // A lane only just meets the box: ask the parents' themselves.
            for (u32 child = cellIndex, parent = hierarchy.parents[child];
                 parent != child;
                 child = parent, parent = hierarchy.parents[child]) {
                laneMask = BoundsMask(
                        execution.meshBounds,
                        hierarchy.packetCells[parent].bounds,
                        laneMask);
            }
        }
        addPairs(cell.triangleIndex, Bits(laneMask) & wanted);
        if (pairCount > PairCapacity - PacketWidth) {
            const std::size_t left = pairCount % PacketWidth;
            const std::size_t full = pairCount - left;
            for (std::size_t first = 0u; first < full; first += PacketWidth) {
                CollidePairs(
                        execution, owners,
                        {&pairLanes[first], &pairTriangles[first],
                         PacketWidth, mesh.triangles});
            }
            std::memmove(&pairLanes[0u], &pairLanes[full], PacketWidth);
            std::memmove(&pairTriangles[0u], &pairTriangles[full],
                         PacketWidth * sizeof(u32));
            pairCount = left;
        }
    }
    if (pairCount != 0u) {
        // Valid lanes after the last pair.
        const std::size_t end = pairCount;
        addPairs(pairTriangles[0u], 0u);
        for (std::size_t first = 0u; first < end; first += PacketWidth) {
            CollidePairs(
                    execution, owners,
                    {&pairLanes[first], &pairTriangles[first], end - first,
                     mesh.triangles});
        }
    }
    *hitMask = execution.hitMask;
    return true;
}
