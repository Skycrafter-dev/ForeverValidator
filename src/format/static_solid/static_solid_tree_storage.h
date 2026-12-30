#pragma once

#include "engine/rendering/plug_tree.h"
#include "engine/core/engine_types.h"
#include <stdint.h>
#include <deque>
#include <memory>
#include <unordered_map>
#include <vector>

#include "format/static_solid/static_solid_archive_identity.h"
class CGameCtnReplayStaticSolidArchiveNode;

// Players' own blocks nest their parts much deeper than the game's: 182 is the
// deepest seen.
inline constexpr u32 StaticSolidMaximumTreeDepth = 512u;

enum class StaticSolidTreeConnection {
    Connected,
    // The child already has a parent, or there is no such tree or slot.
    Ignored,
    // The child contains the parent, or the tree gets too deep to walk.
    Invalid,
};

class StaticSolidTreeStorage {
public:
    ~StaticSolidTreeStorage() = default;
    void Clear();
    int Allocate(u32 treeCount);
    int ConstructTree(u32 treeIndex,
                      const CGameCtnReplayStaticSolidArchiveNode &node);
    int AllocateChildren(u32 treeIndex, u32 childCount);
    StaticSolidTreeConnection ConnectChild(
            u32 parentTreeIndex, u32 childTreeIndex);

    CPlugTree *TreeAt(u32 index);
    CPlugTree *TreeForNode(
            CGameCtnReplayStaticSolidArchiveNodeIdentity tree);
    u32 TreeIndexForNode(
            CGameCtnReplayStaticSolidArchiveNodeIdentity tree) const;
    u32 TreeCount() const;
    int HasTrees() const;

private:
    class TreeRecord {
    public:
        CPlugTree *Tree();
        const CPlugTree *Tree() const;
        int Construct(const CGameCtnReplayStaticSolidArchiveNode &node);
        CGameCtnReplayStaticSolidArchiveNodeIdentity Node() const;
        std::unique_ptr<CPlugTree> TakeOwnership();

        // Levels of trees below this one, and the tree it hangs from.
        u32 height = 0u;
        TreeRecord *parent = nullptr;

    private:
        std::unique_ptr<CPlugTree> owner;
        CPlugTree *tree = nullptr;
        CGameCtnReplayStaticSolidArchiveNodeIdentity node =
                CGameCtnReplayStaticSolidArchiveNodeIdentity::Invalid();
    };

    class ChildSlots {
    public:
        void Clear();
        int Allocate(u32 childCount);
        int CanConnectChild() const;
        void RecordChild();

    private:
        u32 capacity = 0u;
        u32 nextChild = 0u;
    };

    std::deque<TreeRecord> trees;
    std::vector<ChildSlots> childSlots;
    // By NumberOf: every link of the graph looks for its trees.
    std::unordered_map<std::uint64_t, u32> firstTreeOfNode;

    static std::uint64_t NumberOf(
            CGameCtnReplayStaticSolidArchiveNodeIdentity node) {
        return std::uint64_t{node.ArchiveId()} << 32u | node.ArchiveIndex();
    }
};
