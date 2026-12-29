#ifndef FOREVERVALIDATOR_OPTIMIZED_CPU_PASS_CONTACTS_H
#define FOREVERVALIDATOR_OPTIMIZED_CPU_PASS_CONTACTS_H

#include <array>
#include <cstddef>
#include <cstdint>
#include <new>

#include "engine/physics/collision/hms_collision.h"
#include "engine/physics/geometry/plug_surface.h"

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
    bool ListInto(List *list) const noexcept;

    // The places of a list's contacts in the order of the response, by all that
    // SHmsPhysicalCollision::CompareForCollisionResponseSort looks at. Null
    // where that leaves two alike, whose order depends on that of the lanes.
    using Order = std::array<unsigned char, MaximumListed>;
    static const unsigned char *OrderOf(const List &list,
                                        Order &order) noexcept;

    // As MergeAndAddToCollisions does with each lane's buffer, by lane.
    void MergeInto(const OptimizedCpuPacketContactOwners &owners,
                   CHmsCollisionBuffer &target);

private:
    void Move(const OptimizedCpuPacketContactOwners &owners);
    static void LeaveOutEdgesNearFaces(List *list) noexcept;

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
    std::uint32_t lanes = 0u;
    bool hasRows = false;
    for (std::size_t index = 0u; index < count_; ++index) {
        const Packet &packet = packets_[index];
        hasRows |= packet.isInRows;
        for (std::uint32_t left = packet.hits; left != 0u; left &= left - 1u) {
            const std::size_t pair =
                    static_cast<std::size_t>(__builtin_ctz(left));
            const std::uint8_t lane = packet.lanes[pair];
            list->entries[count++] = {
                &packet, static_cast<std::uint8_t>(pair), lane};
            // Those with edges, and from bit 8 on those with faces.
            lanes |= 1u << (lane + 8u * ((packet.faces >> pair) & 1u));
        }
        if (count > MaximumListed) {
            return false;
        }
    }
    list->count = count;
    list->hasRows = hasRows;
    if ((lanes & (lanes >> 8u)) != 0u) {
        LeaveOutEdgesNearFaces(list);
    }
    return true;
}
#endif

#endif
