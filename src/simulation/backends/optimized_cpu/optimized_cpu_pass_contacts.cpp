#include "simulation/backends/optimized_cpu/optimized_cpu_pass_contacts.h"

#include <cstring>

#include "engine/physics/geometry/physics_tolerances.h"

#if (defined(__i386__) || defined(__x86_64__)) && \
        (defined(__GNUC__) || defined(__clang__))

#include <emmintrin.h>

namespace {

inline std::size_t LowestBit(std::uint32_t bits) {
    return static_cast<std::size_t>(__builtin_ctz(bits));
}

using Owners = OptimizedCpuPacketContactOwners;
using Packet = OptimizedCpuPassContacts::Packet;

inline void Add(const Packet &packet,
                std::size_t pair,
                std::size_t lane,
                const Owners &owners,
                CHmsCollisionBuffer &target) {
    const GmCollision &contact = packet.Contact(pair);
    target.AddPhysicalCollision(
                  contact, owners.movingCorpus,
                  owners.trees[lane], packet.staticCorpus,
                  packet.staticTree, owners.groupPair)
            .materialB = packet.staticSurface->SurfaceMaterialIdFromLocalIndex(
                    contact.localMaterialB);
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

// Whether merging leaves this contact out for one of the target's primaries.
bool IsNearOneOf(const Packet &packet,
                 std::size_t pair,
                 const CHmsCollisionBuffer &target,
                 u32 firstPrimary,
                 u32 primaryEnd) {
    const GmCollision &contact = packet.Contact(pair);
    for (u32 index = firstPrimary; index < primaryEnd; ++index) {
        const SHmsPhysicalCollision &primary =
                *target.PhysicalCollisionAtOrNull(index);
        if (contact.extraNegated.IsNearlyEqual(primary.extraNegated) ||
            PhysicsTolerance::SphereContactNormalAlignment <
                    contact.impulseNormal.Dot(primary.impulseNormal)) {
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
    std::uint32_t lanes = 0u;
    for (std::size_t index = 0u; index < count_; ++index) {
        lanes |= packets_[index].hitLanes;
    }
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
    count_ = 0u;
}

#endif
