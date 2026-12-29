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
                const Owners &owners,
                CHmsCollisionBuffer &target) {
    const GmCollision &contact = packet.Contact(pair);
    target.AddPhysicalCollision(
                  contact, owners.movingCorpus,
                  owners.trees[packet.lanes[pair]], packet.staticCorpus,
                  packet.staticTree, owners.groupPair)
            .materialB = packet.staticSurface->SurfaceMaterialIdFromLocalIndex(
                    contact.localMaterialB);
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
    std::uint32_t lanes = 0u;
    for (std::size_t index = 0u; index < count_; ++index) {
        lanes |= packets_[index].hitLanes;
    }
    for (; lanes != 0u; lanes &= lanes - 1u) {
        const std::size_t lane = LowestBit(lanes);
        const std::uint32_t hits = HitsOf(packets_[0u], lane);
        if (count_ == 1u && (hits & (hits - 1u)) == 0u) {
            // Mostly it is the lane's only one.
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
