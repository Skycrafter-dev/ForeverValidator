#ifndef FOREVERVALIDATOR_OPTIMIZED_CPU_PASS_CONTACTS_H
#define FOREVERVALIDATOR_OPTIMIZED_CPU_PASS_CONTACTS_H

#include <array>
#include <cstddef>
#include <cstdint>
#include <new>

#include "engine/physics/collision/hms_collision.h"
#include "engine/physics/geometry/plug_surface.h"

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

    void SetMaterial(std::size_t lane, GmLocalMaterialIndex material) {
        localMaterials[lane] = material.Index();
        surfaceMaterials[lane] = static_cast<std::uint32_t>(
                surfaces[lane]->SurfaceMaterialIdFromLocalIndex(material));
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
        // Each pair's as the bytes of a GmCollision, all but its materialB.
        std::byte contacts[8u][64u];
        std::uint8_t lanes[8u];
        // Each pair's lane once more, as a bit of the pair's byte.
        std::uint64_t laneBits;
        std::uint32_t hits;
        std::uint32_t faces;
        // Those that have hits.
        std::uint32_t hitLanes;
        CHmsCorpus *staticCorpus;
        CPlugTree *staticTree;
        const CPlugSurface *staticSurface;

        const GmCollision &Contact(std::size_t pair) const {
            return *std::launder(
                    reinterpret_cast<const GmCollision *>(contacts[pair]));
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

    // As MergeAndAddToCollisions does with each lane's buffer, by lane.
    void MergeInto(const OptimizedCpuPacketContactOwners &owners,
                   CHmsCollisionBuffer &target);

private:
    void Move(const OptimizedCpuPacketContactOwners &owners);

    std::size_t count_ = 0u;
    std::uint32_t movedLanes_ = 0u;
    std::array<Packet, Capacity> packets_;
};

#endif
