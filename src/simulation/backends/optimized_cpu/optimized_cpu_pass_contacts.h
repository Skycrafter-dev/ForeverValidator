#ifndef FOREVERVALIDATOR_OPTIMIZED_CPU_PASS_CONTACTS_H
#define FOREVERVALIDATOR_OPTIMIZED_CPU_PASS_CONTACTS_H

#include <array>
#include <cstddef>
#include <cstdint>
#include <new>

#include "engine/physics/collision/hms_collision.h"
#include "engine/physics/geometry/plug_surface.h"
#include "simulation/backends/optimized_cpu/optimized_cpu_branch_hints.h"

// Whether there are packets that make any.
#if (defined(__i386__) || defined(__x86_64__)) && \
        (defined(__GNUC__) || defined(__clang__))
#define FOREVERVALIDATOR_OPTIMIZED_CPU_PASS_CONTACTS 1
#else
#define FOREVERVALIDATOR_OPTIMIZED_CPU_PASS_CONTACTS 0
#endif

// Whose contacts the packet makes, to write each of them once.
struct OptimizedCpuPacketContactOwners {
    CHmsCorpus *movingCorpus = nullptr;
    const CHmsItem::SHmsCollisionGroupPair *groupPair = nullptr;
    CHmsCorpus *staticCorpus = nullptr;
    CPlugTree *staticTree = nullptr;
    const CPlugSurface *staticSurface = nullptr;
    // Those of the active lanes are set.
    std::array<SHmsSphereBufferContact *, 8u> buffers;
    std::array<CPlugTree *, 8u> trees;
    std::array<const CPlugSurface *, 8u> surfaces;
    // Of their packet, and what these stand for on the surfaces.
    alignas(32) std::array<std::uint32_t, 8u> localMaterials;
    alignas(32) std::array<std::uint32_t, 8u> surfaceMaterials;
    // The latter with what makes a contact of a face from it (IsPrimary).
    alignas(32) std::array<std::uint32_t, 8u> faceMaterials;

    void SetMaterial(std::size_t lane, GmLocalMaterialIndex material) {
        localMaterials[lane] = material.Index();
        surfaceMaterials[lane] = static_cast<std::uint32_t>(
                surfaces[lane]->SurfaceMaterialIdFromLocalIndex(material));
        faceMaterials[lane] = surfaceMaterials[lane] | 1u << 16u;
    }
};

// The contacts of a pass as the packets make them. Reference collects those of
// each lane in a buffer of its own and then merges the buffers, one after the
// other, into the pass's. Where these are all contacts of a pass, they go there
// at once; else to the lanes' buffers, in the same order.
class OptimizedCpuPassContacts {
public:
    static constexpr std::size_t Capacity = 6u;

    // Of up to eight pairs of a lane and a triangle.
    struct alignas(32) Packet {
        // What a GmCollision holds but its materialB, which merging adds: by
        // axis and then by pair. Whoever answers contacts wants the axes apart.
        float separation[3u][8u];
        float impulseNormal[3u][8u];
        float contactPoint[3u][8u];
        float extraNegated[3u][8u];
        // The localMaterialA, and the localMaterialB in the upper half.
        std::uint32_t localMaterials[8u];
        // The materialA, and from bit 16 on whether it is a sphereMergePrimary.
        std::uint32_t surfaceMaterials[8u];
        std::uint8_t lanes[8u];
        // Each pair's lane once more, as a bit of the pair's byte.
        std::uint64_t laneBits;
        std::uint32_t hits;
        std::uint32_t faces;
        // Those that have hits.
        std::uint32_t hitLanes;
        CHmsCorpus *staticCorpus;
        CPlugTree *staticTree;
        const CHmsItem::SHmsCollisionGroupPair *groupPair;
        const CPlugSurface *staticSurface;
        // Whether the contacts lie in the rows instead, each as a GmCollision
        // but for its materialB: so the spheres' kernel makes them. What reads
        // the columns is not asked then.
        bool isInRows;
        alignas(32) std::byte rows[8u][64u];

        static constexpr std::uint32_t IsPrimary = 1u << 16u;

        GmVec3 SeparationOf(std::size_t pair) const {
            return {separation[0u][pair], separation[1u][pair],
                    separation[2u][pair]};
        }
        GmVec3 ImpulseNormalOf(std::size_t pair) const {
            return {impulseNormal[0u][pair], impulseNormal[1u][pair],
                    impulseNormal[2u][pair]};
        }
        GmVec3 ContactPointOf(std::size_t pair) const {
            return {contactPoint[0u][pair], contactPoint[1u][pair],
                    contactPoint[2u][pair]};
        }
        GmVec3 ExtraNegatedOf(std::size_t pair) const {
            return {extraNegated[0u][pair], extraNegated[1u][pair],
                    extraNegated[2u][pair]};
        }
        GmLocalMaterialIndex LocalMaterialBOf(std::size_t pair) const {
            return GmLocalMaterialIndex::FromIndex(static_cast<std::uint16_t>(
                    localMaterials[pair] >> 16u));
        }
        const GmCollision &RowOf(std::size_t pair) const {
            static_assert(sizeof(GmCollision) <= sizeof(rows[0u]) &&
                          alignof(GmCollision) <= 32u);
            return *std::launder(
                    reinterpret_cast<const GmCollision *>(rows[pair]));
        }
        // As merging writes it, wherever it lies.
        SHmsPhysicalCollision CollisionOf(
                std::size_t pair,
                const OptimizedCpuPacketContactOwners &owners) const;
    };

    // One of a pass's.
    struct Entry {
        const Packet *packet;
        std::uint8_t pair;
        std::uint8_t lane;
    };
    static constexpr std::size_t MaximumListed = 16u;
    // Those that merging leaves, but in the order of the packets and not in
    // that of the lanes. With room for another packet's before they are
    // counted.
    struct List {
        std::array<Entry, MaximumListed + 8u> entries;
        std::size_t count = 0u;
        // Of any of their packets.
        bool hasRows = false;
        const OptimizedCpuPassContacts *of = nullptr;

        Entry At(std::size_t index) const { return entries[index]; }
    };
    // The first pairs of a packet that has up to four hits, and how many. The
    // places after them name a pair that there is not.
    struct FewPairs {
        std::array<std::uint8_t, 7u> pairs;
        std::uint8_t count;
    };
    // The same for a pass whose contacts are up to four of one packet.
    struct ShortList {
        const Packet *packet;
        FewPairs few;
        std::size_t count;

        Entry At(std::size_t index) const {
            const std::uint8_t pair = few.pairs[index];
            return {packet, pair, packet->lanes[pair]};
        }
    };

    OptimizedCpuPassContacts(void) noexcept {}

    bool IsEmpty(void) const noexcept {
        return count_ == 0u && movedLanes_ == 0u;
    }

    // For the caller to fill and to keep, if there are any contacts. Those
    // before go to the lanes' buffers if there is no room left.
    Packet &Next(const OptimizedCpuPacketContactOwners &owners) {
        if (count_ == Capacity) {
            Move(owners);
        }
        return packets_[count_];
    }
    void Keep(void) noexcept { ++count_; }
    bool HaveMoved(void) const noexcept { return movedLanes_ != 0u; }
    // Of all that are here.
    std::uint32_t Lanes(void) const noexcept {
        std::uint32_t lanes = movedLanes_;
        for (std::size_t index = 0u; index < count_; ++index) {
            lanes |= packets_[index].hitLanes;
        }
        return lanes;
    }

    // All to the buffers of their lanes; returns the lanes.
    std::uint32_t MoveToLaneBuffers(
            const OptimizedCpuPacketContactOwners &owners) {
        Move(owners);
        const std::uint32_t lanes = movedLanes_;
        movedLanes_ = 0u;
        return lanes;
    }

    // Those that are in the lanes' buffers stay there.
    void Forget(void) noexcept {
        count_ = 0u;
        movedLanes_ = 0u;
    }

    // False if there are more than a list holds, or some are in the lanes'
    // buffers. The packets stay as they are.
    FV_TICK_CALL bool ListInto(List *list) const noexcept;
    // False if they are not up to four of one packet and in its columns.
    FV_TICK_CALL bool ListInto(ShortList *list) const noexcept;

    // The places of a list's contacts in the order of the response, by all that
    // SHmsPhysicalCollision::CompareForCollisionResponseSort looks at. Where
    // that leaves two alike, as on blocks that share a side, their order depends
    // on the one in which merging would write them. Null if a NaN is among the
    // values.
    using Order = std::array<unsigned char, MaximumListed>;
    static const unsigned char *OrderOf(const List &list,
                                        Order &order) noexcept;

    // As MergeAndAddToCollisions does with each lane's buffer, by lane.
    void MergeInto(const OptimizedCpuPacketContactOwners &owners,
                   CHmsCollisionBuffer &target);

private:
    void Move(const OptimizedCpuPacketContactOwners &owners);
    const unsigned char *OrderOfAlike(
            const List &list,
            const std::array<std::uint32_t, MaximumListed> &ranks,
            Order &order) const noexcept;
    // For each of a list's contacts a number that is larger the later merging
    // would write it.
    void TurnsOf(const List &list,
                 std::array<std::uint32_t, MaximumListed> &turns) const noexcept;
    // The hits of a packet that merging leaves.
    FV_TICK_CALL std::uint32_t HitsLeft(std::size_t index) const noexcept;

    std::size_t count_ = 0u;
    std::uint32_t movedLanes_ = 0u;
    std::array<Packet, Capacity> packets_;
};

#if FOREVERVALIDATOR_OPTIMIZED_CPU_PASS_CONTACTS
// Merging goes lane by lane, and in each first through the contacts of faces.
// Which contacts it leaves out does not depend on the order, as only those of
// edges are and all of the lane's faces are asked.
inline bool OptimizedCpuPassContacts::ListInto(List *list) const noexcept {
    if (movedLanes_ != 0u) {
        return false;
    }
    std::size_t count = 0u;
    bool hasRows = false;
    for (std::size_t index = 0u; index < count_; ++index) {
        const Packet &packet = packets_[index];
        hasRows |= packet.isInRows;
        std::uint32_t left = packet.hits;
        if ((left & ~packet.faces) != 0u) {
            left = HitsLeft(index);
        }
        for (; left != 0u; left &= left - 1u) {
            const std::size_t pair =
                    static_cast<std::size_t>(__builtin_ctz(left));
            list->entries[count++] = {
                &packet, static_cast<std::uint8_t>(pair), packet.lanes[pair]};
        }
        if (count > MaximumListed) {
            return false;
        }
    }
    list->count = count;
    list->hasRows = hasRows;
    list->of = this;
    return true;
}

namespace forevervalidator::simulation {

// By the bits of a packet's hits. More than four are counted only.
struct FewPairsTable {
    std::array<OptimizedCpuPassContacts::FewPairs, 256u> of{};

    constexpr FewPairsTable(void) {
        for (std::uint32_t hits = 0u; hits < 256u; ++hits) {
            OptimizedCpuPassContacts::FewPairs few{};
            for (std::size_t place = 0u; place < few.pairs.size(); ++place) {
                few.pairs[place] = 8u;
            }
            for (std::uint32_t pair = 0u; pair < 8u; ++pair) {
                if (((hits >> pair) & 1u) != 0u) {
                    if (few.count < 4u) {
                        few.pairs[few.count] = static_cast<std::uint8_t>(pair);
                    }
                    ++few.count;
                }
            }
            of[hits] = few;
        }
    }
};
inline constexpr FewPairsTable PairsOfHits;

}  // namespace forevervalidator::simulation

inline bool OptimizedCpuPassContacts::ListInto(
        ShortList *list) const noexcept {
    if (movedLanes_ != 0u || count_ != 1u || packets_[0u].isInRows) {
        return false;
    }
    std::uint32_t hits = packets_[0u].hits;
    if ((hits & ~packets_[0u].faces) != 0u) {
        hits = HitsLeft(0u);
    }
    list->packet = &packets_[0u];
    list->few = forevervalidator::simulation::PairsOfHits.of[hits];
    list->count = list->few.count;
    return list->count <= 4u;
}
#endif

#endif
