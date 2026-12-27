#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "engine/core/gm_types.h"
#include "engine/game/surface_material.h"

// A piece of a player's block that a car can touch.
struct CustomBlockSurface {
    EPlugSurfaceMaterialId material = EPlugSurfaceMaterialId_Concrete;
    std::vector<GmVec3> vertices;
    std::vector<std::array<std::uint16_t, 3>> triangles;
};

// What a race needs of a Model.Block.Gbx, the file of a block type that a
// player made for TMUnlimiter 1.1 to 1.3.
struct CustomBlockModel {
    std::string identifier;
    std::string author;
    GmVec3 spawnPosition{};
    std::vector<CustomBlockSurface> surfaces;
    // The names of the textures that the player drew for it.
    std::vector<std::string> textures;
    // Of everything in the block, also what cannot be touched.
    GmVec3 boundsMinimum{};
    GmVec3 boundsMaximum{};
};

// Nothing for another file, or one that is damaged.
std::optional<CustomBlockModel> ReadCustomBlockFile(const std::uint8_t *data,
                                                    std::size_t size);
