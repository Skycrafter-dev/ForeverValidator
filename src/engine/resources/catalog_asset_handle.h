#pragma once

#include "engine/core/engine_types.h"
class BlockInfoAssetRegistry;

class BlockInfoAssetHandle {
public:
    constexpr BlockInfoAssetHandle() = default;

    constexpr bool IsValid() const { return value_ != 0u; }
    // Which pack the block type is from; 0 for a repository that has no number.
    constexpr u32 PackNumber() const { return value_ >> IndexBits; }

    friend constexpr bool operator==(BlockInfoAssetHandle lhs,
                                     BlockInfoAssetHandle rhs) {
        return lhs.value_ == rhs.value_;
    }

    friend constexpr bool operator!=(BlockInfoAssetHandle lhs,
                                     BlockInfoAssetHandle rhs) {
        return !(lhs == rhs);
    }

private:
    friend class BlockInfoAssetRegistry;

    // A map can use the packs of several environments: a handle says which one
    // it is from.
    static constexpr u32 IndexBits = 24u;
    static constexpr u32 IndexMask = (1u << IndexBits) - 1u;

    static constexpr BlockInfoAssetHandle FromStorageIndex(
            u32 index, u32 packNumber) {
        return BlockInfoAssetHandle(
                (packNumber << IndexBits) | (index + 1u));
    }
    constexpr u32 StorageIndex() const { return (value_ & IndexMask) - 1u; }

    explicit constexpr BlockInfoAssetHandle(u32 value) : value_(value) {}

    u32 value_ = 0u;
};

class BlockInfoAssetRegistry {
protected:
    static constexpr u32 MaximumCount = BlockInfoAssetHandle::IndexMask - 1u;

    void SetPackNumber(u32 number) { packNumber_ = number; }

    constexpr BlockInfoAssetHandle HandleForStorageIndex(u32 index) const {
        return BlockInfoAssetHandle::FromStorageIndex(index, packNumber_);
    }

    constexpr bool IsOwn(BlockInfoAssetHandle handle) const {
        return handle.IsValid() && handle.PackNumber() == packNumber_;
    }

    static constexpr u32 StorageIndex(BlockInfoAssetHandle handle) {
        return handle.StorageIndex();
    }

private:
    u32 packNumber_ = 0u;
};
