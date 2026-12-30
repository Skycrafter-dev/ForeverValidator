#include "format/static_solid/static_solid_tree_storage.h"
#include "format/static_solid/static_solid_archive_graph.h"
#include <algorithm>
#include <new>
CPlugTree *StaticSolidTreeStorage::
        TreeRecord::Tree() {
    return tree;
}

const CPlugTree *StaticSolidTreeStorage::
        TreeRecord::Tree() const {
    return tree;
}

int StaticSolidTreeStorage::TreeRecord::
        Construct(const CGameCtnReplayStaticSolidArchiveNode &archiveNode) {
    try {
        owner = std::make_unique<CPlugTree>();
    } catch (const std::bad_alloc &) {
        owner.reset();
    }
    tree = owner.get();
    if (tree == nullptr) {
        node = CGameCtnReplayStaticSolidArchiveNodeIdentity::Invalid();
        return 0;
    }
    if (archiveNode.HasTreeId()) {
        tree->SetPlugId(archiveNode.TreeId());
    }
    node = archiveNode.Identity();
    return 1;
}

std::unique_ptr<CPlugTree>
StaticSolidTreeStorage::TreeRecord::
        TakeOwnership() {
    return std::move(owner);
}

CGameCtnReplayStaticSolidArchiveNodeIdentity
StaticSolidTreeStorage::TreeRecord::Node()
        const {
    return node;
}

void StaticSolidTreeStorage::ChildSlots::Clear() {
    capacity = 0u;
    nextChild = 0u;
}

int StaticSolidTreeStorage::ChildSlots::Allocate(
        u32 childCount) {
    Clear();
    capacity = childCount;
    return 1;
}

int StaticSolidTreeStorage::ChildSlots::
        CanConnectChild() const {
    return nextChild < capacity;
}

void StaticSolidTreeStorage::ChildSlots::
        RecordChild() {
    nextChild++;
}

void StaticSolidTreeStorage::Clear() {
    trees.clear();
    childSlots.clear();
    firstTreeOfNode.clear();
}

int StaticSolidTreeStorage::Allocate(
        u32 treeCount) {
    Clear();
    if (treeCount == 0u) {
        return 1;
    }
    try {
        trees.resize(treeCount);
        childSlots.resize(treeCount);
    } catch (const std::bad_alloc &) {
        Clear();
        return 0;
    }
    return 1;
}

int StaticSolidTreeStorage::ConstructTree(
        u32 treeIndex,
        const CGameCtnReplayStaticSolidArchiveNode &node) {
    if (treeIndex >= trees.size() || !trees[treeIndex].Construct(node)) {
        return 0;
    }
    try {
        const auto known = firstTreeOfNode.emplace(
                NumberOf(trees[treeIndex].Node()), treeIndex);
        if (!known.second) {
            known.first->second = std::min(known.first->second, treeIndex);
        }
    } catch (const std::bad_alloc &) {
        return 0;
    }
    return 1;
}

int StaticSolidTreeStorage::AllocateChildren(
        u32 treeIndex,
        u32 childCount) {
    return treeIndex < childSlots.size()
            ? childSlots[treeIndex].Allocate(childCount)
            : 0;
}

StaticSolidTreeConnection StaticSolidTreeStorage::ConnectChild(
        u32 parentTreeIndex,
        u32 childTreeIndex) {
    if (parentTreeIndex >= childSlots.size() ||
        childTreeIndex >= trees.size() ||
        !childSlots[parentTreeIndex].CanConnectChild()) {
        return StaticSolidTreeConnection::Ignored;
    }
    CPlugTree *parent = TreeAt(parentTreeIndex);
    CPlugTree *child = TreeAt(childTreeIndex);
    if (parent == nullptr || child == nullptr ||
        child->ParentTree() != nullptr) {
        return StaticSolidTreeConnection::Ignored;
    }
    TreeRecord &childRecord = trees[childTreeIndex];
    u32 levels = childRecord.height + 1u;
    for (const TreeRecord *ancestor = &trees[parentTreeIndex];
         ancestor != nullptr;
         ancestor = ancestor->parent) {
        if (ancestor == &childRecord || levels >= StaticSolidMaximumTreeDepth) {
            return StaticSolidTreeConnection::Invalid;
        }
        ++levels;
    }
    std::unique_ptr<CPlugTree> childOwner = childRecord.TakeOwnership();
    if (childOwner == nullptr) {
        return StaticSolidTreeConnection::Ignored;
    }
    parent->AddChild(childOwner.release());
    childRecord.parent = &trees[parentTreeIndex];
    u32 height = childRecord.height;
    for (TreeRecord *ancestor = childRecord.parent; ancestor != nullptr;
         ancestor = ancestor->parent) {
        height = std::max(height + 1u, ancestor->height);
        ancestor->height = height;
    }
    childSlots[parentTreeIndex].RecordChild();
    return StaticSolidTreeConnection::Connected;
}

CPlugTree *StaticSolidTreeStorage::TreeAt(
        u32 index) {
    return index < trees.size() ? trees[index].Tree() : nullptr;
}

CPlugTree *
StaticSolidTreeStorage::TreeForNode(
        CGameCtnReplayStaticSolidArchiveNodeIdentity tree) {
    const u32 treeIndex = TreeIndexForNode(tree);
    return treeIndex != UINT32_MAX ? TreeAt(treeIndex) : nullptr;
}

u32 StaticSolidTreeStorage::TreeIndexForNode(
        CGameCtnReplayStaticSolidArchiveNodeIdentity tree) const {
    const auto found = firstTreeOfNode.find(NumberOf(tree));
    return found != firstTreeOfNode.end() &&
                           trees[found->second].Node().Matches(tree)
            ? found->second
            : UINT32_MAX;
}

u32 StaticSolidTreeStorage::TreeCount() const {
    return static_cast<u32>(trees.size());
}

int StaticSolidTreeStorage::HasTrees() const {
    return !trees.empty();
}
