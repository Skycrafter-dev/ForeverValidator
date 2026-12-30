// Generated from src/simulation/backends/cuda/core/order.cuh by tools/hipify_backend.py. Do not edit.
#include "hip/hip_runtime.h"
// The cars' contacts put in the order of the answer, all 32 cars of a warp in step: first those go that belong to a face's own contact, then the rest are sorted by exchanges
// in registers, then equal ones are asked in turn. Shared memory: Block::touch alone.
#pragma once
#include <utility>
namespace nearlist {
// What the merging looks at: a contact's normal and the face that it was found on.
struct Facing { GmVec3 normal, face; };
__device__ __forceinline__ Facing FacingOf(const Touch *from) {
#if defined(FOREVERVALIDATOR_HIP_CODE_ON_PROCESSOR)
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
// How many contacts were found for the caller's car.
template <class B> __device__ __forceinline__ auto FoundOf(const B &b, int) -> decltype(b.touches[0]) { return b.touches[threadIdx.x]; }
template <class B> __device__ __forceinline__ std::uint32_t FoundOf(const B &b, long) { return AnyCar ? b.place[threadIdx.x].touches & 0xffffu : b.place[threadIdx.x].touches; }
constexpr std::uint32_t GoneTag = 1u << 31u;

// Rare: contacts that the sort finds equal but the answer does not. The game's sort keeps no order among them: where they end depends on how all of the car's contacts
// were found, and on every step of the sort. Those of a shape together, first the shapes that met something of a lower rank (OrderContactBlocks); of a shape the faces' own
// first, each part as the walk through the scene comes to them. Gone are those from 'stay' on, and tags with GoneTag.
__device__ __noinline__ static void Settle(const HipPackedSceneHeader *scene, Block &b, Back *back, std::uint32_t count, std::uint32_t stay) {
    const std::uint32_t lane = threadIdx.x;
#ifdef NEAR_SETTLED
    ++settled;
#endif
    const auto *places = cd::SceneSection<HipSceneSurfacePlace>(scene, scene->surfacePlaces);
    std::uint32_t least[8], rank[8], at[ContactsOfCar], kept = 0u;
    std::uint64_t key[ContactsOfCar];
    for (std::uint32_t s = 0u; s < 8u; ++s) { least[s] = 0xffffffffu; rank[s] = 0u; }
    for (std::uint32_t i = 0u; i < count; ++i) {
        const std::uint32_t tag = back->tag[i][lane].what, s = tag >> 1u & 7u;
        const Touch *const t = back->touch + (tag >> 4u & (MostContacts - 1u));
        if (t->record < least[s]) { least[s] = t->record; rank[s] = places[t->surface].contactRank; }
    }
    for (std::uint32_t i = 0u; i < stay; ++i) {
        const std::uint32_t tag = back->tag[i][lane].what, s = tag >> 1u & 7u, it = tag >> 4u & (MostContacts - 1u);
        if (tag >> 31u != 0u) continue;
        const std::uint64_t its = static_cast<std::uint64_t>(rank[s]) << 32u | s << 29u | ((tag & 1u) != 0u ? 0u : 1u << 28u) | back->touch[it].record;
        std::uint32_t j = kept++;
        for (; j != 0u && key[j - 1u] > its; --j) { key[j] = key[j - 1u]; at[j] = at[j - 1u]; }
        key[j] = its; at[j] = it;
    }
    Sorted sorted{at, back->touch, kept};
    if (kept > 8u) cd::SortManyForResponse(sorted); else if (kept > 1u) cd::SortFewForResponse(sorted);
    for (std::uint32_t i = 0u; i < kept; ++i) if (i < ContactsInShared) b.touch[i][lane] = static_cast<std::uint16_t>(at[i]); else back->order[i][lane] = at[i];
}

__device__ __forceinline__ bool Merges(const Facing &one, const Facing &other) { return cd::NearlyEqual(one.face, other.face) || cd::SphereNormalAlignment < cd::Dot(one.normal, other.normal); }

// Cars with many contacts, which is rare. 'merges': the contacts that go have still to be found; or they are those from 'stay' on. Returns how many are left.
__device__ __noinline__ static std::uint32_t OrderMany(const HipPackedSceneHeader *scene, Block &b, Back *back, bool strict, std::uint32_t found, std::uint32_t stay, bool merges) {
    const std::uint32_t lane = threadIdx.x, count = stay, longest = MostOf(count);
    std::uint32_t kept = count;
    if (merges) {
        std::uint32_t faces = 0u;  // the shapes that have contacts of a face's own
        for (std::uint32_t i = 0u; i < count; ++i) {
            const std::uint32_t t = back->tag[i][lane].what;
            if ((t & 1u) != 0u) faces |= 1u << (t >> 1u & 7u);
        }
        for (std::uint32_t i = 0u; i < longest; ++i) {
            const std::uint32_t t = i < count ? back->tag[i][lane].what : 1u;
            if ((t & 1u) == 0u && (faces >> (t >> 1u & 7u) & 1u) != 0u) {
                const Facing one = FacingOf(back->touch + (t >> 4u));
                bool gone = false;
                for (std::uint32_t j = 0u; j < count && !gone; ++j) {
                    const std::uint32_t o = back->tag[j][lane].what;
                    if ((o & 1u) != 0u && ((o ^ t) & 14u) == 0u) gone = Merges(one, FacingOf(back->touch + (o >> 4u)));
                }
                if (gone) { back->tag[i][lane] = {-INFINITY, GoneTag | t}; --kept; }
            }
        }
    }
    bool settles = false;
    for (std::uint32_t i = 0u; i < longest; ++i) {
        const float x = i < count ? back->tag[i][lane].first : -INFINITY;
        std::uint32_t rank = 0u, equal = 0u;
        for (std::uint32_t j = 0u; j < longest; ++j) {
            if (j < count) {
                const float y = back->tag[j][lane].first;
                rank += y > x ? 1u : 0u;   // (the greatest first)
                equal += y == x ? 1u : 0u;
            }
        }
        if (x != -INFINITY) {
            const std::uint32_t it = back->tag[i][lane].what >> 4u;
            if (equal > 1u) {
                for (std::uint32_t j = 0u; j < count; ++j) {
                    if (j != i && back->tag[j][lane].first == x) {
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
    if (HipCoreAny(0xffffffffu, settles)) {
        if (settles) Settle(scene, b, back, found, count);
    }
    return kept;
}

// Batcher's sort by exchanges of N = 8 or 16 values.
template <std::uint32_t N> struct Exchanges {
    std::uint8_t low[64]{}, high[64]{};
    std::uint32_t count = 0u;
    constexpr Exchanges() {
        for (std::uint32_t p = 1u; p < N; p *= 2u)
            for (std::uint32_t k = p; k >= 1u; k /= 2u)
                for (std::uint32_t j = k % p; j + k < N; j += 2u * k)
                    for (std::uint32_t i = 0u; i < k && i + j + k < N; ++i)
                        if ((i + j) / (2u * p) == (i + j + k) / (2u * p)) { low[count] = static_cast<std::uint8_t>(i + j); high[count] = static_cast<std::uint8_t>(i + j + k); ++count; }
    }
};
template <std::uint32_t N> struct Network { static constexpr Exchanges<N> of{}; };
template <std::uint32_t Low, std::uint32_t High> __device__ __forceinline__ void Exchange(float *x, std::uint32_t *at) {   // the greater one to the front
    const float a = x[Low], c = x[High];
    const std::uint32_t i = at[Low], j = at[High];
    const bool turned = c > a;
    x[Low] = turned ? c : a; x[High] = turned ? a : c;
    at[Low] = turned ? j : i; at[High] = turned ? i : j;
}
template <std::uint32_t N, std::size_t... I> __device__ __forceinline__ void ExchangeAll(float *x, std::uint32_t *at, std::index_sequence<I...>) {
    (Exchange<Network<N>::of.low[I], Network<N>::of.high[I]>(x, at), ...);
}
// The first 'stay' contacts of each car, at most Most, by their first values; then the equal ones.
template <std::uint32_t Most>
__device__ __forceinline__ void OrderFew(const HipPackedSceneHeader *scene, Block &b, Back *back, std::uint32_t found, std::uint32_t stay, bool strict) {
    static_assert(Most <= ContactsInShared);
    constexpr std::uint32_t Every = 0xffffffffu;
    const std::uint32_t lane = threadIdx.x;
    float x[Most];
    std::uint32_t at[Most];
#pragma unroll
    for (std::uint32_t i = 0u; i < Most; ++i) {
        x[i] = -INFINITY; at[i] = 0u;
        if (i < stay) { const Back::Tag tag = back->tag[i][lane]; x[i] = tag.first; at[i] = tag.what; }
    }
    ExchangeAll<Most>(x, at, std::make_index_sequence<Network<Most>::of.count>{});
    std::uint32_t equal = 0u;   // a bit: the same first value as the next one
#pragma unroll
    for (std::uint32_t i = 0u; i < Most; ++i) {
        b.touch[i][lane] = static_cast<std::uint16_t>(at[i] >> 4u);
        if (i + 1u < Most) equal |= x[i] == x[i + 1u] ? 1u << i : 0u;
    }
    equal &= stay > 1u ? (1u << (stay - 1u)) - 1u : 0u;
    if (!HipCoreAny(Every, equal != 0u)) return;
    std::uint32_t asked = equal;
    bool settles = false;
    do {
        if (asked != 0u) {
            const std::uint32_t i = cd::LowestBit(asked), left = b.touch[i][lane], right = b.touch[i + 1u][lane];
            const std::uint32_t said = BeforeOf(back->touch + left, back->touch + right, strict);
            asked &= asked - 1u;
            if (said == 0u) {
                b.touch[i][lane] = static_cast<std::uint16_t>(right); b.touch[i + 1u][lane] = static_cast<std::uint16_t>(left);
                asked |= equal & ((1u << i >> 1u) | 2u << i);   // (its neighbours have to be asked again)
            } else if (said == 2u) {
                settles = true; asked = 0u;
            }
        }
    } while (HipCoreAny(Every, asked != 0u));
    if (HipCoreAny(Every, settles)) {
        if (settles) Settle(scene, b, back, found, stay);
    }
}

// The contacts of all cars of a warp, in the order of the answer: Block::touch, the 17th and later ones in Back::order. Returns how many; NoList: too many. 'strict': see BeforeOf.
__device__ __forceinline__ std::uint32_t OrderAll(const HipPackedSceneHeader *scene, Block &b, Back *back, bool strict) {
    constexpr std::uint32_t Every = 0xffffffffu;
    const std::uint32_t lane = threadIdx.x, all = FoundOf(b, 0), found = all <= ContactsOfCar ? all : 0u, longest = MostOf(found);
    std::uint32_t stay = found;
    bool merged = longest <= 32u;
    if (merged && longest > 1u) {
        // A contact that is no face's own goes if it belongs to one of the same shape (MergeShapeContacts).
        std::uint32_t faces = 0u, bits[3] = {0u, 0u, 0u}, withFaces = 0u, withOthers = 0u;
        for (std::uint32_t from = 0u; from < longest; from += 8u) {
            std::uint32_t what[8];
#pragma unroll
            for (std::uint32_t k = 0u; k < 8u; ++k) what[k] = from + k < found ? back->tag[from + k][lane].what : 0u;
            std::uint32_t f = 0u, s0 = 0u, s1 = 0u, s2 = 0u;
#pragma unroll
            for (std::uint32_t k = 0u; k < 8u; ++k) {
                const std::uint32_t w = what[k], shape = from + k < found ? 1u << (w >> 1u & 7u) : 0u;
                f |= (w & 1u) << k; s0 |= (w >> 1u & 1u) << k; s1 |= (w >> 2u & 1u) << k; s2 |= (w >> 3u & 1u) << k;
                if ((w & 1u) != 0u) withFaces |= shape; else withOthers |= shape;
            }
            faces |= f << from; bits[0] |= s0 << from; bits[1] |= s1 << from; bits[2] |= s2 << from;
        }
        std::uint32_t shapes = withFaces & withOthers;
        if (HipCoreAny(Every, shapes != 0u)) {
            const std::uint32_t there = found >= 32u ? Every : (1u << found) - 1u;
            std::uint32_t asked = 0u, its = 0u, with = 0u, gone = 0u;   // of the shape at hand: the contacts still to be asked, the faces; the faces that the first one asked has still to be held against
            do {
                if (with == 0u && asked == 0u && shapes != 0u) {
                    const std::uint32_t s = cd::LowestBit(shapes);
                    shapes &= shapes - 1u;
                    const std::uint32_t same = there & (bits[0] ^ ((s & 1u) - 1u)) & (bits[1] ^ ((s >> 1u & 1u) - 1u)) & (bits[2] ^ ((s >> 2u) - 1u));
                    its = same & faces; asked = same & ~faces;
                    with = its;
                }
                if (with != 0u) {
                    const std::uint32_t one = cd::LowestBit(asked), face = cd::LowestBit(with);
                    const std::uint32_t mine = back->tag[one][lane].what >> 4u, other = back->tag[face][lane].what >> 4u;
                    const bool goes = Merges(FacingOf(back->touch + mine), FacingOf(back->touch + other));
                    if (goes) gone |= 1u << one;
                    with &= with - 1u;
                    if (goes || with == 0u) { asked &= asked - 1u; with = asked != 0u ? its : 0u; }
                }
            } while (HipCoreAny(Every, (with | shapes) != 0u));
            // Those that stay to the front, in the places of those that go.
            stay = found - static_cast<std::uint32_t>(__popc(gone));
            const std::uint32_t front = stay >= 32u ? Every : (1u << stay) - 1u;
            std::uint32_t holes = gone & front, movers = there & ~gone & ~front;
            while (HipCoreAny(Every, holes != 0u)) {
                if (holes != 0u) {
                    Back::Tag *const to = &back->tag[cd::LowestBit(holes)][lane], *const of = &back->tag[cd::LowestBit(movers)][lane];
                    const Back::Tag a = *to, c = *of;
                    *to = c; *of = a;
                    holes &= holes - 1u; movers &= movers - 1u;
                }
            }
        }
    }
    const std::uint32_t most = MostOf(stay);
    if (!merged || most > 16u) stay = OrderMany(scene, b, back, strict, found, stay, !merged);
    else if (most > 8u) OrderFew<16u>(scene, b, back, found, stay, strict);
    else if (most > 0u) OrderFew<8u>(scene, b, back, found, stay, strict);
    return all > ContactsOfCar ? NoList : stay;
}
}  // namespace nearlist
