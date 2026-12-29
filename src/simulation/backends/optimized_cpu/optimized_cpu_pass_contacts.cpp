#include "simulation/backends/optimized_cpu/optimized_cpu_float_rules.h"
#include "simulation/backends/optimized_cpu/optimized_cpu_pass_contacts.h"

#include <cstddef>
#include <new>

#include "engine/physics/geometry/physics_tolerances.h"
#include "simulation/backends/optimized_cpu/optimized_cpu_contact_order.h"

#if FOREVERVALIDATOR_OPTIMIZED_CPU_PASS_CONTACTS

#include <emmintrin.h>

namespace {

inline std::size_t LowestBit(std::uint32_t bits) {
    return static_cast<std::size_t>(__builtin_ctz(bits));
}

using Owners = OptimizedCpuPacketContactOwners;
using Packet = OptimizedCpuPassContacts::Packet;

inline __m128 One(const float &value) { return _mm_load_ss(&value); }
inline __m128 Four(__m128 a, __m128 b, __m128 c, __m128 d) {
    return _mm_movelh_ps(_mm_unpacklo_ps(a, b), _mm_unpacklo_ps(c, d));
}

// In fours: a copy of what has just been written value by value would wait.
inline void Add(const Packet &packet,
                std::size_t pair,
                std::size_t lane,
                const Owners &owners,
                CHmsCollisionBuffer &target) {
    if (packet.isInRows) {
        const GmCollision &contact = packet.RowOf(pair);
        target.AddPhysicalCollision(
                      contact, owners.movingCorpus, owners.trees[lane],
                      packet.staticCorpus, packet.staticTree, packet.groupPair)
                .materialB = packet.staticSurface->SurfaceMaterialIdFromLocalIndex(
                        contact.localMaterialB);
        return;
    }
    static_assert(offsetof(GmCollision, impulseNormal) == 12u &&
                  offsetof(GmCollision, contactPoint) == 24u &&
                  offsetof(GmCollision, localMaterialA) == 36u &&
                  offsetof(GmCollision, localMaterialB) == 38u &&
                  offsetof(GmCollision, materialA) == 40u &&
                  offsetof(GmCollision, sphereMergePrimary) == 42u &&
                  offsetof(GmCollision, extraNegated) == 44u &&
                  sizeof(GmCollision) <= 64u && alignof(GmCollision) <= 16u);
    const auto bits = [](std::uint32_t value) {
        return _mm_castsi128_ps(_mm_cvtsi32_si128(static_cast<int>(value)));
    };
    alignas(16) std::byte bytes[64u];
    const auto store = [&bytes](std::size_t place, __m128 values) {
        _mm_store_ps(reinterpret_cast<float *>(bytes + place), values);
    };
    store(0u, Four(One(packet.separation[0u][pair]),
                   One(packet.separation[1u][pair]),
                   One(packet.separation[2u][pair]),
                   One(packet.impulseNormal[0u][pair])));
    store(16u, Four(One(packet.impulseNormal[1u][pair]),
                    One(packet.impulseNormal[2u][pair]),
                    One(packet.contactPoint[0u][pair]),
                    One(packet.contactPoint[1u][pair])));
    store(32u, Four(One(packet.contactPoint[2u][pair]),
                    bits(packet.localMaterials[pair]),
                    bits(packet.surfaceMaterials[pair]),
                    One(packet.extraNegated[0u][pair])));
    store(48u, _mm_unpacklo_ps(One(packet.extraNegated[1u][pair]),
                               One(packet.extraNegated[2u][pair])));
    target.AddPhysicalCollision(
                  *std::launder(reinterpret_cast<const GmCollision *>(bytes)),
                  owners.movingCorpus, owners.trees[lane], packet.staticCorpus,
                  packet.staticTree, packet.groupPair)
            .materialB = packet.staticSurface->SurfaceMaterialIdFromLocalIndex(
                    packet.LocalMaterialBOf(pair));
}

inline void Add(const Packet &packet,
                std::size_t pair,
                const Owners &owners,
                CHmsCollisionBuffer &target) {
    Add(packet, pair, packet.lanes[pair], owners, target);
}

// Those of the packet's contacts that are the lane's.
inline std::uint32_t HitsOf(const Packet &packet, std::size_t lane) {
    const __m128i lanes = _mm_loadl_epi64(
            reinterpret_cast<const __m128i *>(packet.lanes));
    return packet.hits &
            static_cast<std::uint32_t>(_mm_movemask_epi8(_mm_cmpeq_epi8(
                    lanes, _mm_set1_epi8(static_cast<char>(lane)))));
}

inline GmVec3 ExtraNegatedOf(const Packet &packet, std::size_t pair) {
    return packet.isInRows ? packet.RowOf(pair).extraNegated
                           : packet.ExtraNegatedOf(pair);
}

inline GmVec3 ImpulseNormalOf(const Packet &packet, std::size_t pair) {
    return packet.isInRows ? packet.RowOf(pair).impulseNormal
                           : packet.ImpulseNormalOf(pair);
}

// Whether merging leaves the contact of an edge out for that of a face.
inline bool IsNear(const GmVec3 &extraNegated, const GmVec3 &impulseNormal,
                   const Packet &ofFace, std::size_t face) {
    return extraNegated.IsNearlyEqual(ExtraNegatedOf(ofFace, face)) != 0u ||
           PhysicsTolerance::SphereContactNormalAlignment <
                   impulseNormal.Dot(ImpulseNormalOf(ofFace, face));
}

// Those of a packet's pairs for whose contacts merging leaves the contact of an
// edge out, were they the lane's and of faces: a bit is worth something only
// where there is such a contact. As IsNear, with GmMath::NearlyEqual's
// operations in its order; its comparisons are false for a NaN, as here.
inline std::uint32_t PairsNear(const Packet &packet, std::size_t edge,
                               const Packet &ofFaces) {
    const GmVec3 extraNegated = ExtraNegatedOf(packet, edge);
    const GmVec3 impulseNormal = ImpulseNormalOf(packet, edge);
    if (ofFaces.isInRows) {
        std::uint32_t pairs = 0u;
        for (std::uint32_t left = HitsOf(ofFaces, packet.lanes[edge]) &
                                  ofFaces.faces;
             left != 0u; left &= left - 1u) {
            const std::size_t face = LowestBit(left);
            pairs |= (IsNear(extraNegated, impulseNormal, ofFaces, face)
                              ? 1u : 0u) << face;
        }
        return pairs;
    }
    const __m128 sign = _mm_set1_ps(-0.0f);
    const __m128 relative = _mm_set1_ps(1.0e-5f);
    const __m128 alignment =
            _mm_set1_ps(PhysicsTolerance::SphereContactNormalAlignment);
    const auto equal = [&](float value, const float *references) {
        const __m128 own = _mm_set1_ps(value);
        const __m128 reference = _mm_load_ps(references);
        const __m128 tolerance =
                _mm_mul_ps(_mm_andnot_ps(sign, reference), relative);
        return _mm_and_ps(
                _mm_cmple_ps(_mm_sub_ps(reference, tolerance), own),
                _mm_cmple_ps(own, _mm_add_ps(reference, tolerance)));
    };
    std::uint32_t pairs = 0u;
    for (std::size_t from = 0u; from < 8u; from += 4u) {
        const __m128 isEqual = _mm_and_ps(
                _mm_and_ps(
                        equal(extraNegated.x, ofFaces.extraNegated[0u] + from),
                        equal(extraNegated.y, ofFaces.extraNegated[1u] + from)),
                equal(extraNegated.z, ofFaces.extraNegated[2u] + from));
        const auto product = [&](float value, const float *others) {
            return _mm_mul_ps(_mm_set1_ps(value), _mm_load_ps(others));
        };
        const __m128 dot = _mm_add_ps(
                _mm_add_ps(
                        product(impulseNormal.x,
                                ofFaces.impulseNormal[0u] + from),
                        product(impulseNormal.y,
                                ofFaces.impulseNormal[1u] + from)),
                product(impulseNormal.z, ofFaces.impulseNormal[2u] + from));
        pairs |= static_cast<std::uint32_t>(_mm_movemask_ps(
                         _mm_or_ps(isEqual, _mm_cmplt_ps(alignment, dot))))
                 << from;
    }
    return pairs;
}

// Whether merging leaves this contact out for one of the target's primaries.
bool IsNearOneOf(const Packet &packet,
                 std::size_t pair,
                 const CHmsCollisionBuffer &target,
                 u32 firstPrimary,
                 u32 primaryEnd) {
    const GmVec3 extraNegated = ExtraNegatedOf(packet, pair);
    const GmVec3 impulseNormal = ImpulseNormalOf(packet, pair);
    for (u32 index = firstPrimary; index < primaryEnd; ++index) {
        const SHmsPhysicalCollision &primary =
                *target.PhysicalCollisionAtOrNull(index);
        if (extraNegated.IsNearlyEqual(primary.extraNegated) ||
            PhysicsTolerance::SphereContactNormalAlignment <
                    impulseNormal.Dot(primary.impulseNormal)) {
            return true;
        }
    }
    return false;
}

// Bit pair of byte lane for bit lane of byte pair.
inline std::uint64_t ByLane(std::uint64_t bits) {
    std::uint64_t swap =
            (bits ^ bits >> 7u) & std::uint64_t{0x00aa00aa00aa00aau};
    bits ^= swap ^ swap << 7u;
    swap = (bits ^ bits >> 14u) & std::uint64_t{0x0000cccc0000ccccu};
    bits ^= swap ^ swap << 14u;
    swap = (bits ^ bits >> 28u) & std::uint64_t{0x00000000f0f0f0f0u};
    return bits ^ swap ^ swap << 28u;
}

// The packet's contacts in the order of their lanes and then of the pairs, if no
// lane touches both a face and an edge: then there is nothing to leave out.
inline bool AddByLane(const Packet &packet,
                      const Owners &owners,
                      CHmsCollisionBuffer &target) {
    constexpr std::uint64_t EveryLane = 0x0101010101010101u;
    const std::uint64_t byLane = ByLane(packet.laneBits);
    const std::uint32_t edges = packet.hits & ~packet.faces;
    if (edges != 0u) {
        // The highest bit of each byte that is not zero.
        const auto isAny = [](std::uint64_t bytes) {
            constexpr std::uint64_t Low = EveryLane * 0x7fu;
            return (((bytes & Low) + Low) | bytes) & ~Low;
        };
        if ((isAny(byLane & packet.faces * EveryLane) &
             isAny(byLane & edges * EveryLane)) != 0u) {
            return false;
        }
    }
    for (std::uint64_t left = byLane & packet.hits * EveryLane; left != 0u;
         left &= left - 1u) {
        const unsigned int place =
                static_cast<unsigned int>(__builtin_ctzll(left));
        Add(packet, place & 7u, place >> 3u, owners, target);
    }
    return true;
}

}  // namespace

SHmsPhysicalCollision OptimizedCpuPassContacts::Packet::CollisionOf(
        std::size_t pair, const Owners &owners) const {
    SHmsPhysicalCollision collision;
    if (isInRows) {
        static_cast<GmCollision &>(collision) = RowOf(pair);
        collision.materialB = staticSurface->SurfaceMaterialIdFromLocalIndex(
                collision.localMaterialB);
        collision.BindCollisionActors(
                owners.movingCorpus, owners.trees[lanes[pair]], staticCorpus,
                staticTree, groupPair);
        return collision;
    }
    collision.separation = SeparationOf(pair);
    collision.impulseNormal = ImpulseNormalOf(pair);
    collision.contactPoint = ContactPointOf(pair);
    collision.localMaterialA = GmLocalMaterialIndex::FromIndex(
            static_cast<std::uint16_t>(localMaterials[pair]));
    collision.localMaterialB = LocalMaterialBOf(pair);
    collision.materialA = static_cast<EPlugSurfaceMaterialId>(
            surfaceMaterials[pair] & 0xffu);
    collision.materialB = staticSurface->SurfaceMaterialIdFromLocalIndex(
            LocalMaterialBOf(pair));
    collision.sphereMergePrimary = (surfaceMaterials[pair] & IsPrimary) != 0u;
    collision.extraNegated = ExtraNegatedOf(pair);
    collision.BindCollisionActors(
            owners.movingCorpus, owners.trees[lanes[pair]], staticCorpus,
            staticTree, groupPair);
    return collision;
}

// Each edge's contact is compared with all of a packet's pairs at once.
__attribute__((noinline))
std::uint32_t OptimizedCpuPassContacts::HitsLeft(
        std::size_t index) const noexcept {
    const Packet &packet = packets_[index];
    std::uint32_t hits = packet.hits;
    for (std::uint32_t edges = hits & ~packet.faces; edges != 0u;
         edges &= edges - 1u) {
        const std::size_t edge = LowestBit(edges);
        std::uint32_t near = 0u;
        for (std::size_t other = 0u; other < count_; ++other) {
            const Packet &ofFaces = packets_[other];
            near |= HitsOf(ofFaces, packet.lanes[edge]) & ofFaces.faces &
                    PairsNear(packet, edge, ofFaces);
        }
        hits &= ~((near != 0u ? 1u : 0u) << edge);
    }
    return hits;
}

// What SortForCollisionResponse does. Up to its cutoff of contacts it looks for
// the last one again and again and exchanges it with the one that stands there. So two alike do not keep the order in which
// merging would write them; it is where all this begins. ranks: how many contacts
// go before each by the values. After its like comes also the one that is looked
// at later, but for an edge's after a face's.
const unsigned char *OptimizedCpuPassContacts::OrderOfAlike(
        const List &list,
        const std::array<std::uint32_t, MaximumListed> &ranks,
        Order &order) const noexcept {
    using namespace forevervalidator::simulation;
    std::array<std::uint32_t, MaximumListed> turns{};
    TurnsOf(list, turns);
    // The place in the list below the number by which it is compared.
    constexpr std::uint32_t Places = 15u;
    std::array<std::uint32_t, MaximumListed> items{};
    for (std::size_t index = 0u; index < list.count; ++index) {
        const Entry &entry = list.entries[index];
        std::uint32_t turn = 0u;
        for (std::size_t other = 0u; other < list.count; ++other) {
            turn += turns[other] < turns[index] ? 1u : 0u;
        }
        const std::uint32_t isOfFace = entry.packet->faces >> entry.pair & 1u;
        items[turn] = (ranks[index] * 2u + isOfFace) * (Places + 1u) +
                static_cast<std::uint32_t>(index);
    }
    if (list.count > MaximumShortSort) {
        for (std::size_t place = 0u; place < list.count; ++place) {
            order[place] = static_cast<unsigned char>(place);
        }
        SortPlacesAsResponse(
                order.data(), list.count,
                [&items](std::size_t left, std::size_t right) {
                    return (items[left] | Places) >= items[right];
                });
        for (std::size_t place = 0u; place < list.count; ++place) {
            order[place] = static_cast<unsigned char>(
                    items[order[place]] & Places);
        }
        return order.data();
    }
    for (std::size_t high = list.count - 1u; high != 0u; --high) {
        std::uint32_t last = items[0u];
        std::size_t selected = 0u;
        for (std::size_t cursor = 1u; cursor <= high; ++cursor) {
            const bool isAfter = (items[cursor] | Places) >= last;
            last = isAfter ? items[cursor] : last;
            selected = isAfter ? cursor : selected;
        }
        items[selected] = items[high];
        items[high] = last;
    }
    for (std::size_t place = 0u; place < list.count; ++place) {
        order[place] = static_cast<unsigned char>(items[place] & Places);
    }
    return order.data();
}

// As MergeInto: by the lanes, those first that the first group of static surfaces
// touches; then the contacts of faces; then by the packets and their pairs, which
// is the list's own order.
void OptimizedCpuPassContacts::TurnsOf(
        const List &list,
        std::array<std::uint32_t, MaximumListed> &turns) const noexcept {
    std::array<std::uint32_t, 8u> lanes{};
    std::uint32_t lanesBefore = 0u;
    std::uint32_t group = 0u;
    for (std::size_t index = 0u; index < count_; ++index) {
        const Packet &packet = packets_[index];
        group += index != 0u &&
                                 packet.groupPair != packets_[index - 1u].groupPair
                         ? 1u : 0u;
        for (std::uint32_t left = packet.hitLanes & ~lanesBefore; left != 0u;
             left &= left - 1u) {
            const std::size_t lane = LowestBit(left);
            lanes[lane] = group * 8u + static_cast<std::uint32_t>(lane);
        }
        lanesBefore |= packet.hitLanes;
    }
    for (std::size_t index = 0u; index < list.count; ++index) {
        const Entry &entry = list.entries[index];
        const std::uint32_t isOfEdge = ~(entry.packet->faces >> entry.pair) & 1u;
        turns[index] = (lanes[entry.lane] * 2u + isOfEdge) * 32u +
                static_cast<std::uint32_t>(index);
    }
}

__attribute__((noinline))
const unsigned char *OptimizedCpuPassContacts::OrderOf(
        const List &list, Order &order) noexcept {
    struct Keys {
        __m128 first;
        __m128 second;
        __m128 third;
    };
    std::array<Keys, MaximumListed> keys;
    __m128 unordered = _mm_setzero_ps();
    for (std::size_t index = 0u; index < list.count; ++index) {
        const Entry &entry = list.entries[index];
        const Packet &packet = *entry.packet;
        const std::size_t pair = entry.pair;
        if (packet.isInRows) {
            const GmCollision &row = packet.RowOf(pair);
            keys[index] = {
                Four(One(row.contactPoint.x), One(row.contactPoint.y),
                     One(row.contactPoint.z), One(row.impulseNormal.x)),
                Four(One(row.impulseNormal.y), One(row.impulseNormal.z),
                     One(row.separation.x), One(row.separation.y)),
                One(row.separation.z)};
        } else {
            keys[index] = {
                Four(One(packet.contactPoint[0u][pair]),
                     One(packet.contactPoint[1u][pair]),
                     One(packet.contactPoint[2u][pair]),
                     One(packet.impulseNormal[0u][pair])),
                Four(One(packet.impulseNormal[1u][pair]),
                     One(packet.impulseNormal[2u][pair]),
                     One(packet.separation[0u][pair]),
                     One(packet.separation[1u][pair])),
                One(packet.separation[2u][pair])};
        }
        const Keys &own = keys[index];
        unordered = _mm_or_ps(
                unordered,
                _mm_or_ps(_mm_cmpunord_ps(own.first, own.second),
                          _mm_cmpunord_ps(own.third, own.third)));
    }
    // The larger one goes first, at the first value that differs. Which one that
    // is follows from nothing before, so there is no branch for it.
    std::array<std::uint32_t, MaximumListed> places{};
    std::array<std::uint32_t, MaximumListed> alikeBefore{};
    std::uint32_t areAlike = 0u;
    for (std::size_t index = 1u; index < list.count; ++index) {
        const Keys &own = keys[index];
        for (std::size_t before = 0u; before < index; ++before) {
            const Keys &other = keys[before];
            const auto bits = [](__m128 first, __m128 second, __m128 third) {
                return static_cast<std::uint32_t>(
                        _mm_movemask_ps(first) | _mm_movemask_ps(second) << 4 |
                        _mm_movemask_ps(third) << 8);
            };
            const std::uint32_t larger =
                    bits(_mm_cmplt_ps(other.first, own.first),
                         _mm_cmplt_ps(other.second, own.second),
                         _mm_cmplt_ss(other.third, own.third));
            const std::uint32_t different =
                    bits(_mm_cmpneq_ps(other.first, own.first),
                         _mm_cmpneq_ps(other.second, own.second),
                         _mm_cmpneq_ss(other.third, own.third));
            const std::uint32_t isBefore =
                    (larger & different & (0u - different)) != 0u ? 1u : 0u;
            places[before] += isBefore;
            places[index] += 1u - isBefore;
            const std::uint32_t isAlike = different == 0u ? 1u : 0u;
            alikeBefore[index] += isAlike;
            areAlike |= isAlike;
        }
    }
    if (_mm_movemask_ps(unordered) != 0) {
        return nullptr;
    }
    if (areAlike != 0u) {
        for (std::size_t index = 0u; index < list.count; ++index) {
            places[index] -= alikeBefore[index];
        }
        return list.of->OrderOfAlike(list, places, order);
    }
    for (std::size_t index = 0u; index < list.count; ++index) {
        order[places[index]] = static_cast<unsigned char>(index);
    }
    return order.data();
}

void OptimizedCpuPassContacts::Move(const Owners &owners) {
    for (std::size_t index = 0u; index < count_; ++index) {
        const Packet &packet = packets_[index];
        for (std::uint32_t left = packet.hits; left != 0u; left &= left - 1u) {
            const std::size_t pair = LowestBit(left);
            Add(packet, pair, owners, *owners.buffers[packet.lanes[pair]]);
        }
        movedLanes_ |= packet.hitLanes;
    }
    count_ = 0u;
}

void OptimizedCpuPassContacts::MergeInto(
        const Owners &owners, CHmsCollisionBuffer &target) {
    if (count_ == 1u && AddByLane(packets_[0u], owners, target)) {
        count_ = 0u;
        return;
    }
    // The lanes that the first group of static surfaces touches, then those that
    // only the next one does: so their buffers would be queued.
    std::uint32_t lanesBefore = 0u;
    for (std::size_t first = 0u, last = 0u; first < count_; first = last) {
        std::uint32_t lanes = 0u;
        for (; last < count_ &&
               packets_[last].groupPair == packets_[first].groupPair; ++last) {
            lanes |= packets_[last].hitLanes;
        }
        lanes &= ~lanesBefore;
        lanesBefore |= lanes;
        for (; lanes != 0u; lanes &= lanes - 1u) {
            const std::size_t lane = LowestBit(lanes);
            const std::uint32_t hits = HitsOf(packets_[0u], lane);
            if (count_ == 1u && (hits & (hits - 1u)) == 0u) {
                Add(packets_[0u], LowestBit(hits), owners, target);
                continue;
            }
            const u32 firstPrimary = target.PhysicalCollisionCount();
            u32 primaryEnd = firstPrimary;
            for (const bool primary : {true, false}) {
                for (std::size_t index = 0u; index < count_; ++index) {
                    const Packet &packet = packets_[index];
                    std::uint32_t left = HitsOf(packet, lane) &
                            (primary ? packet.faces : ~packet.faces);
                    for (; left != 0u; left &= left - 1u) {
                        const std::size_t pair = LowestBit(left);
                        if (primary || !IsNearOneOf(packet, pair, target,
                                                    firstPrimary, primaryEnd)) {
                            Add(packet, pair, owners, target);
                        }
                    }
                }
                if (primary) {
                    primaryEnd = target.PhysicalCollisionCount();
                }
            }
        }
    }
    count_ = 0u;
}

#endif
