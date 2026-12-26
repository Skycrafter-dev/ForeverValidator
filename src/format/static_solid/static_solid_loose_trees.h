#pragma once

#include <cstddef>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "engine/core/engine_types.h"
#include "engine/resources/static_solid_asset.h"

class InstalledPackAssetRepository;
struct CGameCtnReplayStaticSolidDescriptorDependencyQueue;
class StaticSolidArchiveLoadSession;

// Trees of solids that stand inside another archive, one after another, such
// as those of the blocks a TMUnlimiter map brings along.
struct StaticSolidLooseTrees {
    static constexpr u32 NoNode = 0xffffffffu;

    // A file of the game, usually a material, that the trees use.
    struct File {
        u32 node = NoNode;
        std::string path;
    };
    struct Tree {
        // Where the archive has it, in `bytes`.
        std::size_t offset = 0u;
        // As many of `names` come before it.
        std::size_t nameCount = 0u;
        u32 node = NoNode;
    };

    std::vector<unsigned char> bytes;
    std::vector<File> files;
    // The names the archive has given a number, in that order.
    std::vector<std::string> names;
    std::vector<Tree> trees;
};

// Reads such trees in the order of the archive.
class StaticSolidLooseTreeReader {
public:
    // Does not copy the bytes.
    StaticSolidLooseTreeReader(
            const unsigned char *bytes,
            std::size_t byteCount,
            const std::vector<StaticSolidLooseTrees::File> &files);
    // Into this session, as the next one of its archives.
    StaticSolidLooseTreeReader(const StaticSolidLooseTrees &trees,
                               StaticSolidArchiveLoadSession &session);
    ~StaticSolidLooseTreeReader();
    StaticSolidLooseTreeReader(const StaticSolidLooseTreeReader &) = delete;
    StaticSolidLooseTreeReader &operator=(const StaticSolidLooseTreeReader &) =
            delete;

    // The node of the tree at the offset, which moves behind it, or NoNode
    // where the archive has none. `names` are those before the tree; its own
    // are added.
    std::optional<u32> Read(std::size_t *offset,
                            std::vector<std::string> *names);
    // Asks for the files the trees use, once they are read.
    int RequestFiles(
            CGameCtnReplayStaticSolidDescriptorDependencyQueue *queue) const;

private:
    struct State;
    std::unique_ptr<State> state_;
};

// The solids of all the trees, in their order and with the materials of this
// pack; an empty one where the archive has no tree. Nothing when a tree or a
// file it uses cannot be read.
std::optional<std::vector<StaticSolidAssetHandle>> LoadStaticSolidLooseTrees(
        InstalledPackAssetRepository &assets,
        const StaticSolidLooseTrees &trees);
