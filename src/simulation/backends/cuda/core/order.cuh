// The cars' contacts put in the order of the answer (nearlist::Order's result, for a warp whose cars have at most 16 each; Order takes the others).
// A car's first values and tags stay in registers; its places are ranked by all pairs at once; memory is read side by side, not one after another.
#pragma once
namespace nearlist {
// What the merging looks at: a contact's normal and the face that it was found on.
struct Facing { GmVec3 normal, face; };
__device__ __forceinline__ Facing FacingOf(const Touch *from) {
#if defined(FOREVERVALIDATOR_CUDA_CODE_ON_PROCESSOR)
    return {from->normal, from->face};
#else
    static_assert(offsetof(Touch, normal) == 0u && offsetof(Touch, face) == 36u);
    const float4 a = reinterpret_cast<const float4 *>(from)[0], b = reinterpret_cast<const float4 *>(from)[2];
    return {{a.x, a.y, a.z}, {b.y, b.z, b.w}};
#endif
}

// Two contacts of a car with the same first value. 1: the left one comes first, 0: the right one, 3: either, the answer can't tell them apart; 2: Settle has to say it.
__device__ __noinline__ static std::uint32_t BeforeOf(const Touch *left, const Touch *right, bool strict) {
    const Touch l = ReadBack(left), r = ReadBack(right);
    const float a[9] = {l.point.x, l.point.y, l.point.z, l.normal.x, l.normal.y, l.normal.z, l.separation.x, l.separation.y, l.separation.z};
    const float c[9] = {r.point.x, r.point.y, r.point.z, r.normal.x, r.normal.y, r.normal.z, r.separation.x, r.separation.y, r.separation.z};
    std::uint32_t result = 3u, bits = (l.what ^ r.what) & ~(1u << 8u);
#pragma unroll
    for (std::uint32_t k = 0u; k < 9u; ++k) {
        if (result == 3u && a[k] != c[k]) result = a[k] > c[k] ? 1u : 0u;
        bits |= __float_as_uint(a[k]) ^ __float_as_uint(c[k]);
    }
    if (result != 3u) return result;
#ifdef NEAR_SETTLED
    return 2u;   // (the test: all of them)
#endif
    // (who it belongs to is read of a turbo and of a trigger only)
    const bool named = strict || (l.what >> 12u & 1u) != 0u || cresp::TurnsOnTurbo(l.what & 0xffu);
    return bits != 0u || (named && (l.actor != r.actor || l.surface != r.surface)) ? 2u : 3u;
}

// A car's contacts as the game's sort takes them (cd::SortForResponse), by their places in 'at'.
struct Sorted {
    std::uint32_t *at;
    const Touch *touch;
    std::uint32_t collisionCount;
    bool overflow = false;
    col::OverflowReason overflowReason = col::OverflowReason::None;
    struct One { GmVec3 separation, impulseNormal, contactPoint; bool sphereMergePrimary; };
    __device__ __forceinline__ One Ordered(std::uint32_t index) const {
        const Touch t = ReadBack(touch + at[index]);
        return {t.separation, t.normal, t.point, (t.what >> 8u & 1u) != 0u};
    }
};
__device__ __forceinline__ void SwapOrdered(Sorted &s, std::uint32_t left, std::uint32_t right) { const std::uint32_t it = s.at[left]; s.at[left] = s.at[right]; s.at[right] = it; }

#ifdef NEAR_SETTLED   // (counted in a test)
inline long long settled = 0;
#endif
// Rare: contacts that the sort finds equal but the answer does not. The game's sort keeps no order among them: where they end depends on how all of the car's contacts
// were found, and on every step of the sort. Those of a shape together, first the shapes that met something of a lower rank (OrderContactBlocks); of a shape the faces' own
// first, each part as the walk through the scene comes to them. A tag of 1 << 31: gone.
__device__ __noinline__ static void Settle(const CudaPackedSceneHeader *scene, Block &b, Back *back, std::uint32_t count) {
    const std::uint32_t lane = threadIdx.x;
#ifdef NEAR_SETTLED
    ++settled;
#endif
    const auto *places = cd::SceneSection<CudaSceneSurfacePlace>(scene, scene->surfacePlaces);
    std::uint32_t least[8], rank[8], at[ContactsOfCar], kept = 0u;
    std::uint64_t key[ContactsOfCar];
    for (std::uint32_t s = 0u; s < 8u; ++s) { least[s] = 0xffffffffu; rank[s] = 0u; }
    for (std::uint32_t i = 0u; i < count; ++i) {
        const std::uint32_t tag = back->tag[i][lane].what, s = tag >> 1u & 7u;
        const Touch *const t = back->touch + (tag >> 4u & (MostContacts - 1u));
        if (t->record < least[s]) { least[s] = t->record; rank[s] = places[t->surface].contactRank; }
    }
    for (std::uint32_t i = 0u; i < count; ++i) {
        const std::uint32_t tag = back->tag[i][lane].what, s = tag >> 1u & 7u, it = tag >> 4u & (MostContacts - 1u);
        if (tag >> 31u != 0u) continue;
        const std::uint64_t its = static_cast<std::uint64_t>(rank[s]) << 16u | s << 12u | ((tag & 1u) != 0u ? 0u : 1u << 11u) | back->touch[it].record;
        std::uint32_t j = kept++;
        for (; j != 0u && key[j - 1u] > its; --j) { key[j] = key[j - 1u]; at[j] = at[j - 1u]; }
        key[j] = its; at[j] = it;
    }
    Sorted sorted{at, back->touch, kept};
    if (kept > 8u) cd::SortManyForResponse(sorted); else if (kept > 1u) cd::SortFewForResponse(sorted);
    for (std::uint32_t i = 0u; i < kept; ++i) if (i < ContactsInShared) b.touch[i][lane] = static_cast<std::uint16_t>(at[i]); else back->order[i][lane] = at[i];
}
static_assert(MostRecords <= 1u << 11u);

// 5. A contact that is no face's own goes if it belongs to one of the same shape (MergeShapeContacts); the rest in the order of the answer. Returns how many; NoList: the present way.
__device__ __noinline__ static std::uint32_t Order(const CudaPackedSceneHeader *scene, Block &b, Back *back, bool strict) {
    constexpr std::uint32_t Gone = 1u << 31u;
    const std::uint32_t lane = threadIdx.x, found = b.touches[lane], count = found <= ContactsOfCar ? found : 0u, longest = MostOf(count);
    const auto firstAt = [&](std::uint32_t i) { if (i < ContactsInShared) return b.first[i][lane]; return back->tag[i][lane].first; };
    std::uint32_t faces = 0u, others = 0u;  // the shapes that have such contacts
    for (std::uint32_t i = 0u; i < longest; ++i) {
        if (i < count) {
            const Back::Tag tag = back->tag[i][lane];
            if (i < ContactsInShared) b.first[i][lane] = tag.first;
            const std::uint32_t shape = 1u << (tag.what >> 1u & 7u);
            if ((tag.what & 1u) != 0u) faces |= shape; else others |= shape;
        }
    }
    NEAR_ROUND(8, longest); NEAR_ROUND(9, longest * longest);
    std::uint32_t kept = count;
    if (__any_sync(0xffffffffu, (faces & others) != 0u)) {
        for (std::uint32_t i = 0u; i < longest; ++i) {
            const std::uint32_t t = i < count ? back->tag[i][lane].what : 1u;
            if ((t & 1u) == 0u && (faces >> (t >> 1u & 7u) & 1u) != 0u) {
                const Touch one = ReadBack(back->touch + (t >> 4u));
                bool gone = false;
                for (std::uint32_t j = 0u; j < count && !gone; ++j) {
                    const std::uint32_t o = back->tag[j][lane].what;
                    if ((o & 1u) != 0u && ((o ^ t) & 14u) == 0u) {
                        const Touch other = ReadBack(back->touch + (o >> 4u));
                        gone = cd::NearlyEqual(one.face, other.face) || cd::SphereNormalAlignment < cd::Dot(one.normal, other.normal);
                    }
                }
                if (gone) {
                    if (i < ContactsInShared) b.first[i][lane] = -INFINITY;
                    back->tag[i][lane] = {-INFINITY, Gone | t};
                    --kept;
                }
            }
        }
    }
    const bool unknown = found > ContactsOfCar;
    bool settles = false;
    for (std::uint32_t i = 0u; i < longest; ++i) {
        const float x = i < count ? firstAt(i) : -INFINITY;
        std::uint32_t rank = 0u, equal = 0u;
        for (std::uint32_t j = 0u; j < longest; ++j) {
            if (j < count) {
                const float y = firstAt(j);
                rank += y > x ? 1u : 0u;   // (the greatest first)
                equal += y == x ? 1u : 0u;
            }
        }
        if (x != -INFINITY) {
            const std::uint32_t it = back->tag[i][lane].what >> 4u;
            if (equal > 1u) {
                for (std::uint32_t j = 0u; j < count; ++j) {
                    if (j != i && firstAt(j) == x) {
                        // (asked the same way round from both sides)
                        const std::uint32_t its = back->tag[j][lane].what >> 4u, low = i < j ? it : its, high = i < j ? its : it, said = BeforeOf(back->touch + low, back->touch + high, strict);
                        if (said == 2u) settles = true;
                        const std::uint32_t first = said == 0u ? (i < j ? 1u : 0u) : (i < j ? 0u : 1u);
                        rank += first & 1u;
                    }
                }
            }
            if (rank < ContactsInShared) b.touch[rank][lane] = static_cast<std::uint16_t>(it); else back->order[rank][lane] = it;
        }
    }
    if (__any_sync(0xffffffffu, settles)) {
        if (settles && !unknown) Settle(scene, b, back, count);
    }
    return unknown ? NoList : kept;
}

template <std::uint32_t Most>
__device__ __forceinline__ std::uint32_t OrderFew(const CudaPackedSceneHeader *scene, Block &b, Back *back, std::uint32_t count, bool strict) {
    constexpr std::uint32_t Every = 0xffffffffu, Words = (Most * (Most - 1u) / 2u + 31u) / 32u;
    const std::uint32_t lane = threadIdx.x;
    std::uint32_t (*const what)[32] = reinterpret_cast<std::uint32_t (*)[32]>(b.first);   // (the tags, for whoever needs one by its number)
    float x[Most];
    std::uint32_t shapes[2] = {0u, 0u}, faces = 0u;   // four bits each; a bit each
    {
        Back::Tag tag[Most];
#pragma unroll
        for (std::uint32_t i = 0u; i < Most; ++i) { tag[i] = {-INFINITY, 1u}; if (i < count) tag[i] = back->tag[i][lane]; }
#pragma unroll
        for (std::uint32_t i = 0u; i < Most; ++i) {
            x[i] = tag[i].first;
            what[i][lane] = tag[i].what;
            shapes[i / 8u] |= (tag[i].what >> 1u & 7u) << (4u * (i % 8u));
            faces |= (tag[i].what & 1u) << i;
        }
    }
    const std::uint32_t all = (1u << count) - 1u;
    faces &= all;
    // A contact that is no face's own goes if it belongs to one of the same shape (MergeShapeContacts).
    std::uint32_t asked = all & ~faces, gone = 0u;
    if (faces == 0u) asked = 0u;
    std::uint32_t with = 0u, one = 0u;   // the faces that 'one' has still to be held against
    for (;;) {
        while (asked != 0u && with == 0u) {
            one = cd::LowestBit(asked);
            const std::uint32_t its = shapes[one / 8u] >> (4u * (one % 8u)) & 7u, same = its * 0x11111111u;
            // (a nibble of zero: a contact of the same shape)
            const std::uint32_t low = shapes[0] ^ same, high = shapes[1] ^ same;
            const auto zeros = [](std::uint32_t v) { v = ~((v & 0x77777777u) + 0x77777777u) & 0x88888888u; v >>= 3u; v = (v | v >> 3u) & 0x03030303u; v = (v | v >> 6u) & 0x000f000fu; return (v | v >> 12u) & 0xffu; };
            with = (zeros(low) | (Most > 8u ? zeros(high) << 8u : 0u)) & faces;
            if (with == 0u) asked &= asked - 1u;
        }
        if (!__any_sync(Every, with != 0u)) break;
        if (with != 0u) {
            const Facing mine = FacingOf(back->touch + (what[one][lane] >> 4u)), other = FacingOf(back->touch + (what[cd::LowestBit(with)][lane] >> 4u));
            with &= with - 1u;
            const bool goes = cd::NearlyEqual(mine.face, other.face) || cd::SphereNormalAlignment < cd::Dot(mine.normal, other.normal);
            if (goes) { gone |= 1u << one; with = 0u; }
            if (with == 0u) asked &= asked - 1u;
        }
    }
#pragma unroll
    for (std::uint32_t i = 0u; i < Most; ++i) if ((gone >> i & 1u) != 0u) x[i] = -INFINITY;
    // How many come before each: the greater first values. Four bits each.
    std::uint32_t rank[2] = {0u, 0u}, ties[Words] = {};
#pragma unroll
    for (std::uint32_t i = 1u; i < Most; ++i) {
#pragma unroll
        for (std::uint32_t j = 0u; j < i; ++j) {
            const bool behind = x[j] > x[i], same = x[j] == x[i] && x[i] != -INFINITY;
            if (i / 8u == j / 8u) rank[i / 8u] += behind ? 1u << (4u * (i % 8u)) : 1u << (4u * (j % 8u));
            else { rank[i / 8u] += behind ? 1u << (4u * (i % 8u)) : 0u; rank[j / 8u] += behind ? 0u : 1u << (4u * (j % 8u)); }
            const std::uint32_t pair = i * (i - 1u) / 2u + j;
            if (same) ties[pair / 32u] |= 1u << (pair % 32u);
        }
    }
    // (where two were the same the earlier one was put behind; that also holds for those that are not there, which are behind all)
    bool settles = false;
#pragma unroll
    for (std::uint32_t w = 0u; w < Words; ++w) {
        for (;;) {
            const bool tied = ties[w] != 0u;
            if (!__any_sync(Every, tied)) break;
            if (tied) {
                const std::uint32_t pair = 32u * w + cd::LowestBit(ties[w]), i = static_cast<std::uint32_t>(0.5f + sqrtf(2.0f * static_cast<float>(pair) + 0.25f)), j = pair - i * (i - 1u) / 2u;
                ties[w] &= ties[w] - 1u;
                if (i < count && ((gone >> i | gone >> j) & 1u) == 0u) {
                    const std::uint32_t first = BeforeOf(back->touch + (what[j][lane] >> 4u), back->touch + (what[i][lane] >> 4u), strict);
                    settles = settles || first == 2u;
                    if (first == 1u) { rank[i / 8u] += 1u << (4u * (i % 8u)); rank[j / 8u] -= 1u << (4u * (j % 8u)); }
                }
            }
        }
    }
    __syncwarp();
#pragma unroll
    for (std::uint32_t i = 0u; i < Most; ++i) {
        const std::uint32_t at = rank[i / 8u] >> (4u * (i % 8u)) & 15u;
        if (i < count && (gone >> i & 1u) == 0u) b.touch[at][lane] = static_cast<std::uint16_t>(what[i][lane] >> 4u);
    }
    if (__any_sync(Every, settles)) {
        if (settles) {
            for (std::uint32_t bits = gone; bits != 0u; bits &= bits - 1u) back->tag[cd::LowestBit(bits)][lane].what |= 1u << 31u;
            Settle(scene, b, back, count);
        }
    }
    return count - __popc(gone);
}

// 'strict': a wheel of the car stands on a turbo.
__device__ __forceinline__ std::uint32_t OrderAll(const CudaPackedSceneHeader *scene, Block &b, Back *back, bool strict) {
    const std::uint32_t found = b.touches[threadIdx.x], longest = MostOf(found);
    if (longest > 16u) return Order(scene, b, back, strict);
    if (longest > 8u) return OrderFew<16u>(scene, b, back, found, strict);
    return OrderFew<8u>(scene, b, back, found, strict);
}
}  // namespace nearlist
