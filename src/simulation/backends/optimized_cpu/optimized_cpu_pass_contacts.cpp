#include "simulation/backends/optimized_cpu/optimized_cpu_pass_contacts.h"

#include <cstddef>
#include <new>

#include "engine/physics/geometry/physics_tolerances.h"

#if FOREVERVALIDATOR_OPTIMIZED_CPU_PASS_CONTACTS

#include <emmintrin.h>

namespace {

inline std::size_t LowestBit(std::uint32_t bits) {
    return static_cast<std::size_t>(__builtin_ctz(bits));
}

using Owners = OptimizedCpuPacketContactOwners;
using Packet = OptimizedCpuPassContacts::Packet;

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
    const auto four = [](__m128 a, __m128 b, __m128 c, __m128 d) {
        return _mm_movelh_ps(_mm_unpacklo_ps(a, b), _mm_unpacklo_ps(c, d));
    };
    const auto one = [](const float &value) { return _mm_load_ss(&value); };
    const auto bits = [](std::uint32_t value) {
        return _mm_castsi128_ps(_mm_cvtsi32_si128(static_cast<int>(value)));
    };
    alignas(16) std::byte bytes[64u];
    const auto store = [&bytes](std::size_t place, __m128 values) {
        _mm_store_ps(reinterpret_cast<float *>(bytes + place), values);
    };
    store(0u, four(one(packet.separation[0u][pair]),
                   one(packet.separation[1u][pair]),
                   one(packet.separation[2u][pair]),
                   one(packet.impulseNormal[0u][pair])));
    store(16u, four(one(packet.impulseNormal[1u][pair]),
                    one(packet.impulseNormal[2u][pair]),
                    one(packet.contactPoint[0u][pair]),
                    one(packet.contactPoint[1u][pair])));
    store(32u, four(one(packet.contactPoint[2u][pair]),
                    bits(packet.localMaterials[pair]),
                    bits(packet.surfaceMaterials[pair]),
                    one(packet.extraNegated[0u][pair])));
    store(48u, _mm_unpacklo_ps(one(packet.extraNegated[1u][pair]),
                               one(packet.extraNegated[2u][pair])));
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
inline bool IsNear(const Packet &packet, std::size_t pair,
                   const Packet &ofFace, std::size_t face) {
    return ExtraNegatedOf(packet, pair).IsNearlyEqual(
                   ExtraNegatedOf(ofFace, face)) != 0u ||
           PhysicsTolerance::SphereContactNormalAlignment <
                   ImpulseNormalOf(packet, pair).Dot(
                           ImpulseNormalOf(ofFace, face));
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

__attribute__((noinline))
void OptimizedCpuPassContacts::LeaveOutEdgesNearFaces(List *list) noexcept {
    const auto isFace = [](const Entry &entry) {
        return ((entry.packet->faces >> entry.pair) & 1u) != 0u;
    };
    const List all = *list;
    std::size_t count = 0u;
    for (std::size_t index = 0u; index < all.count; ++index) {
        const Entry &entry = all.entries[index];
        bool stays = true;
        for (std::size_t other = 0u;
             other < all.count && !isFace(entry) && stays; ++other) {
            const Entry &face = all.entries[other];
            stays = face.lane != entry.lane || !isFace(face) ||
                    !IsNear(*entry.packet, entry.pair, *face.packet,
                            face.pair);
        }
        if (stays) {
            list->entries[count++] = entry;
        }
    }
    list->count = count;
}

__attribute__((noinline))
const unsigned char *OptimizedCpuPassContacts::OrderOf(
        const List &list, Order &order) noexcept {
    struct Keys {
        std::array<GmVec3, 3u> values;
    };
    std::array<Keys, MaximumListed> keys;
    for (std::size_t index = 0u; index < list.count; ++index) {
        const Entry &entry = list.entries[index];
        const Packet &packet = *entry.packet;
        const std::size_t pair = entry.pair;
        keys[index].values = {
            packet.isInRows ? packet.RowOf(pair).contactPoint
                            : packet.ContactPointOf(pair),
            ImpulseNormalOf(packet, pair),
            packet.isInRows ? packet.RowOf(pair).separation
                            : packet.SeparationOf(pair)};
    }
    // The larger one goes first, at the first value that differs.
    const auto compare = [](const Keys &left, const Keys &right) {
        for (std::size_t vector = 0u; vector < 3u; ++vector) {
            for (float GmVec3::*axis : {&GmVec3::x, &GmVec3::y, &GmVec3::z}) {
                const float a = left.values[vector].*axis;
                const float b = right.values[vector].*axis;
                if (a != b) {
                    return b < a ? -1 : 1;
                }
            }
        }
        return 0;
    };
    for (std::size_t index = 0u; index < list.count; ++index) {
        std::size_t place = 0u;
        for (std::size_t other = 0u; other < list.count; ++other) {
            if (other == index) {
                continue;
            }
            const int which = compare(keys[index], keys[other]);
            if (which == 0) {
                return nullptr;
            }
            place += which > 0 ? 1u : 0u;
        }
        order[place] = static_cast<unsigned char>(index);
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
