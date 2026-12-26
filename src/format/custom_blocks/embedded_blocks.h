#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "engine/core/gm_types.h"
#include "engine/game/block_race_role.h"
#include "format/static_solid/static_solid_loose_trees.h"

// The block types that a TMUnlimiter 2.0 map brings along itself.
struct TMUnlimiterEmbeddedBlocks {
    static constexpr std::uint32_t NoSolid = 0xffffffffu;

    // One of the models that a block of the type can have.
    struct Model {
        // Numbers in `solids.trees`.
        std::uint32_t solid = NoSolid;
        // Where a car passes the finish or the checkpoint.
        std::uint32_t trigger = NoSolid;
    };
    // The type on the ground, or in the air.
    struct Placed {
        // A road has six, by the roads next to it; other types have one.
        std::vector<std::vector<Model>> variants;
        GmVec3 spawnPosition{};
        // In degrees, about x, y and z.
        GmVec3 spawnRotation{};
        std::vector<GmNat3> cells;
    };
    struct Type {
        std::string name;
        std::string author;
        bool road = false;
        BlockRaceRole role = BlockRaceRole::None;
        Placed ground;
        Placed air;
    };

    std::vector<Type> types;
    StaticSolidLooseTrees solids;
};
