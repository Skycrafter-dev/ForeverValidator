// What a block over other terrain is made of: Stadium's own packs name, for
// each material, the one that replaces it over dirt and over fabric.
// FOREVERVALIDATOR_TEST_PACKS=<Packs folder>; skipped without it (77).
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <iterator>
#include <optional>
#include <string>

#include "format/materials/material_pack_repository.h"
#include "format/pack/installed/plug_file_pack.h"

namespace {

std::string Read(const std::string &path) {
    std::ifstream file(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(file),
            std::istreambuf_iterator<char>()};
}

struct Expected {
    const char *material;
    std::optional<int> overDirt;
    std::optional<int> overFabric;
};

constexpr int Dirt = 6;
constexpr int Concrete = 0;
constexpr int NotCollidable = 28;

const Expected Materials[] = {
        {"StadiumGrass", Dirt, Concrete},
        {"StadiumGrassOcc", Dirt, Concrete},
        {"StadiumSculptGrassOcc", Dirt, Concrete},
        // A fence nobody can hit stays one.
        {"StadiumGrassFence", NotCollidable, NotCollidable},
        // Only the dirt folder has a file for the floor.
        {"StadiumFabricFloor", Dirt, std::nullopt},
        {"StadiumRoad", std::nullopt, std::nullopt},
};

std::string Text(const std::optional<MaterialAssetDefinition> &material) {
    return material ? std::to_string(
                              static_cast<int>(material->surface.MaterialId()))
                    : "itself";
}

}  // namespace

int main() {
    const char *folder = std::getenv("FOREVERVALIDATOR_TEST_PACKS");
    if (folder == nullptr) return 77;
    const std::string bytes = Read(std::string(folder) + "/Stadium.pak");
    const std::string keys = Read(std::string(folder) + "/packlist.dat");
    CPlugFilePack pack;
    if (!pack.OpenFromMemory(bytes.data(), bytes.size(), keys.data(),
                             keys.size(), "Stadium")) {
        std::cerr << "Stadium.pak does not open\n";
        return 1;
    }
    MaterialPackRepository materials(pack);
    bool passed = true;
    for (const Expected &expected : Materials) {
        const auto found = materials.Resolve(std::string(expected.material) +
                                             ".Material.Gbx");
        const auto matches =
                [](const std::optional<MaterialAssetDefinition> &material,
                   const std::optional<int> &id) {
                    return id.has_value() == material.has_value() &&
                           (!id || static_cast<int>(
                                           material->surface.MaterialId()) ==
                                           *id);
                };
        if (!found ||
            !matches(found->remaps.terrainModifierDirt, expected.overDirt) ||
            !matches(found->remaps.terrainModifierCovered,
                     expected.overFabric)) {
            std::cerr << expected.material << ": "
                      << (found ? "over dirt " +
                                          Text(found->remaps
                                                       .terrainModifierDirt) +
                                          ", over fabric " +
                                          Text(found->remaps
                                                       .terrainModifierCovered)
                                : std::string("not found"))
                      << '\n';
            passed = false;
        }
    }
    if (passed) std::cout << "materials over dirt and fabric\n";
    return passed ? 0 : 1;
}
