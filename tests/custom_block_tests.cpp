// Block types that players made for TMUnlimiter: reading a Model.Block.Gbx
// (written here), damaged ones, the block type the race gets from it, and the
// folders such files and maps are looked for in.
#include "engine/game/game_ctn_block_info.h"
#include "engine/physics/geometry/gm_surface.h"
#include "engine/physics/geometry/plug_surface.h"
#include "engine/rendering/plug_tree.h"
#include "engine/scene/scene_mobil.h"
#include "engine/scene/static_scene_model.h"
#include "engine/scene/tmunlimiter_placement.h"
#include "format/custom_blocks/custom_block_assets.h"
#include "format/custom_blocks/custom_block_file.h"
#include "platform/native/player_game_files.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <system_error>
#include <vector>

namespace {

int failures = 0;

void Check(bool holds, const char *what) {
    if (holds) return;
    std::cerr << "FAILED: " << what << '\n';
    ++failures;
}

struct Piece {
    std::string material;
    std::vector<GmVec3> vertices;
    std::vector<std::array<std::uint16_t, 3>> triangles;
};

class BlockFile {
public:
    BlockFile(const std::string &name, const std::vector<Piece> &pieces) {
        for (const char letter : {'G', 'B', 'X', '\6', '\0', 'B', 'U', 'U',
                                  'R'}) {
            Byte(static_cast<unsigned char>(letter));
        }
        Numbers({BlockClass, 0u, 9u, 0u, BlockClass});
        Vector({16.0f, 2.0f, 8.0f});  // start
        Text(name);
        Text("tester");
        U32(2u);
        Byte(4u);  // can be touched
        Text("road");
        Byte(6u);  // dirt
        Byte(2u);  // a texture of the player
        Text("flag");
        Text("Flag.dds");
        Numbers({0x09005000u, 1u, 0x09005011u, 0u, 0u, 1u, 0x0904f000u,
                 0x0904f006u, 0u, static_cast<std::uint32_t>(pieces.size())});
        bool first = true;
        for (const Piece &piece : pieces) {
            Add(piece, first);
            first = false;
        }
    }

    std::vector<std::uint8_t> bytes;

private:
    static constexpr std::uint32_t BlockClass = 0x3f004000u;
    static constexpr std::uint32_t NodeEnd = 0xfacade01u;
    static constexpr std::uint32_t NoReference = 0xffffffffu;

    void Byte(std::uint8_t value) { bytes.push_back(value); }
    void U32(std::uint32_t value) {
        for (int shift = 0; shift < 32; shift += 8) {
            Byte(static_cast<std::uint8_t>(value >> shift));
        }
    }
    void Numbers(const std::vector<std::uint32_t> &values) {
        for (const std::uint32_t value : values) U32(value);
    }
    void Zeros(std::size_t count) { bytes.insert(bytes.end(), count, 0u); }
    void Vector(const GmVec3 &value) {
        for (const float axis : {value.x, value.y, value.z}) {
            std::uint32_t bits;
            std::memcpy(&bits, &axis, sizeof(bits));
            U32(bits);
        }
    }
    void Text(const std::string &text) {
        U32(static_cast<std::uint32_t>(text.size()));
        bytes.insert(bytes.end(), text.begin(), text.end());
    }
    void Add(const Piece &piece, bool first) {
        Numbers({2u, 0x0904f000u, 0x0904f00du});
        if (first) U32(3u);
        U32(0x40000000u);
        Text(piece.material);
        Numbers({NoReference, 0x0904f016u, 3u, 0x0901e000u, 0x0900600eu, 0u,
                 1u, static_cast<std::uint32_t>(piece.vertices.size()), 0u,
                 0u});
        Zeros(piece.vertices.size() * 8u + 24u);
        Numbers({0u, 0x0902c004u});
        for (const GmVec3 &vertex : piece.vertices) {
            Vector(vertex);
            Zeros(28u);
        }
        Numbers({0u, 0u, 0x0906a001u, 1u, 0x09057000u, 0u,
                 static_cast<std::uint32_t>(piece.triangles.size() * 3u)});
        for (const auto &triangle : piece.triangles) {
            for (const std::uint16_t index : triangle) {
                Byte(static_cast<std::uint8_t>(index));
                Byte(static_cast<std::uint8_t>(index >> 8u));
            }
        }
        Numbers({NodeEnd, NodeEnd, NoReference, NoReference, NoReference,
                 NodeEnd});
    }
};

// A road of 30 x 60 metres, its far half first in the file, and a pole on it
// that a car drives through.
std::vector<Piece> RoadWithPole() {
    return {{"road",
             {{0.0f, 2.0f, 0.0f}, {30.0f, 2.0f, 0.0f}, {0.0f, 2.0f, 30.0f},
              {30.0f, 2.0f, 30.0f}, {0.0f, 2.0f, 60.0f}, {30.0f, 2.0f, 60.0f}},
             {{2, 4, 3}, {3, 4, 5}, {0, 2, 1}, {1, 2, 3}}},
            {"flag",
             {{15.0f, 2.0f, 30.0f}, {16.0f, 17.0f, 30.0f},
              {15.0f, 17.0f, 30.0f}},
             {{0, 1, 2}}}};
}

std::optional<CustomBlockModel> Read(const std::vector<std::uint8_t> &bytes) {
    return ReadCustomBlockFile(bytes.data(), bytes.size());
}

void Files() {
    const std::vector<std::uint8_t> bytes =
            BlockFile("TestRoad", RoadWithPole()).bytes;
    const std::optional<CustomBlockModel> model = Read(bytes);
    Check(model.has_value(), "a block file is read");
    if (!model) return;
    Check(model->identifier == "TestRoad" && model->author == "tester",
          "its name and author");
    Check(model->textures == std::vector<std::string>{"Flag.dds"},
          "the textures that the player drew");
    Check(model->surfaces.size() == 1u &&
                  model->surfaces[0].material == EPlugSurfaceMaterialId_Dirt &&
                  model->surfaces[0].triangles.size() == 4u,
          "only pieces that can be touched stay");
    Check(model->boundsMaximum.y == 17.0f && model->boundsMaximum.z == 60.0f,
          "the size counts every piece");

    for (std::size_t size = 0u; size < bytes.size() - 4u; ++size) {
        std::vector<std::uint8_t> cut(bytes.begin(), bytes.begin() + size);
        if (Read(cut)) {
            Check(false, "a file that ends early is not read");
            break;
        }
    }
    for (std::size_t at = 0u; at < bytes.size(); ++at) {
        for (const std::uint8_t value : {0x00, 0x7f, 0xff}) {
            std::vector<std::uint8_t> damaged = bytes;
            damaged[at] = value;
            std::optional<CustomBlockModel> read = Read(damaged);
            if (!read) continue;
            // What is read can be built.
            std::vector<CustomBlockModel> models;
            models.push_back(std::move(*read));
            CustomBlockAssets assets(std::move(models));
            assets.BlockInfo(assets.Entries()[0].asset);
        }
    }
}

// The highest point of a block's part when 2.0 makes the block 5 times as high.
float HeightOfPart(const StaticSolidPrototype &prototype,
                   TMUnlimiterBlockPart part) {
    TMUnlimiterBlockChange change;
    change.version = ETMUnlimiterVersion::V20;
    change.scale = {1.0f, 5.0f, 1.0f};
    const std::unique_ptr<CPlugTree> tree =
            ChangedTMUnlimiterSolid(change, {}, part, prototype)
                    .CreateTreeInstance();
    const auto *mesh = dynamic_cast<const GmSurfMesh *>(
            tree->GetChild(0u)->Surface()->Geometry());
    float height = 0.0f;
    for (u32 i = 0u; mesh != nullptr && i < mesh->TriangleCount(); ++i) {
        for (const u32 vertex : mesh->Triangle(i).vertexIndex) {
            height = std::max(height, mesh->Vertex(vertex).y);
        }
    }
    return height;
}

void BlockTypes() {
    std::vector<CustomBlockModel> models;
    models.push_back(*Read(BlockFile("TestRoad", RoadWithPole()).bytes));
    CustomBlockAssets assets(std::move(models));
    CGameCtnBlockInfo *info = assets.BlockInfo(assets.Entries()[0].asset);
    Check(info != nullptr, "a block type is made");
    if (info == nullptr) return;
    info->OnNodLoaded();
    for (const bool ground : {true, false}) {
        const GmNat3 size = info->SizeForMobilFamily(ground);
        // 60 metres are nearest to 2 squares, 15 to 2 heights.
        Check(size.x == 1u && size.y == 2u && size.z == 2u,
              "the size stays that of the model, also in the air");
    }
    Check(info->BlockUnitInfoCount(1) == 4u && info->BlockUnitInfoCount(0) == 1u,
          "cells on the ground and in the air");
    CSceneMobil *mobil =
            info->GetMobil(CGameCtnBlockInfo::GroundMobilFamily, 0u, 0u);
    Check(mobil != nullptr, "the block type has a model");
    if (mobil == nullptr) return;
    const StaticSolidPrototype &prototype =
            mobil->StaticSolidAsset().Asset()->Prototype(
                    StaticSolidMaterialVariant::BlockMobil);
    const float height =
            HeightOfPart(prototype, TMUnlimiterBlockPart::Helper);
    Check(height > 0.0f &&
                  HeightOfPart(prototype, TMUnlimiterBlockPart::Model) ==
                          5.0f * height &&
                  HeightOfPart(prototype, TMUnlimiterBlockPart::Trigger) ==
                          5.0f * height,
          "2.0 scales a block's model and trigger, not its helper");
    const std::unique_ptr<CPlugTree> tree =
            mobil->StaticSolidAsset()
                    .Asset()
                    ->Prototype(StaticSolidMaterialVariant::BlockMobil)
                    .CreateTreeInstance();
    const auto *mesh =
            tree == nullptr || tree->GetChildCount() != 1u
                    ? nullptr
                    : dynamic_cast<const GmSurfMesh *>(
                              tree->GetChild(0u)->Surface()->Geometry());
    Check(mesh != nullptr && mesh->TriangleCount() == 4u,
          "with one mesh for its road");
    if (mesh == nullptr) return;
    const auto expected = RoadWithPole()[0].triangles;
    for (u32 i = 0u; i < expected.size(); ++i) {
        const GmSurfMeshTriangle &found = mesh->Triangle(i);
        Check(found.vertexIndex[0] == expected[i][0] &&
                      found.vertexIndex[1] == expected[i][1] &&
                      found.vertexIndex[2] == expected[i][2] &&
                      found.normal.y == 1.0f,
              "the triangles keep the order of the file");
    }
}

// 1.3 and 2.0 leave the scale in the block's location, which boosts are measured by.
void Boosts() {
    TMUnlimiterBlockChange change;
    change.version = ETMUnlimiterVersion::V13;
    change.scale = {1.0f, 1.0f, -5.0f};
    GmIso4 location;
    location.SetIdentity();
    ApplyTMUnlimiterChange(change, location);
    StaticSceneModel model({}, location, StaticScenePurpose::PlacedBlock);
    Check(model.BoostAxis().z == -1.0f, "a block's own boost");
    model.SetForwardLength(TMUnlimiterForwardLength(change));
    Check(model.BoostAxis().z == -5.0f && model.WorldIso().rotation.basisZ.z ==
                                                  -1.0f,
          "a boost five times as long is five times as strong");
    change.version = ETMUnlimiterVersion::V20;
    Check(TMUnlimiterForwardLength(change) == 5.0f,
          "2.0 leaves the scale in as well");
}

// 1.3 leaves the scale in a block's location while the game places its shapes,
// and then turns them again without it, by a rounded quarter turn.
void ScaledLocations() {
    TMUnlimiterBlockChange change;
    change.version = ETMUnlimiterVersion::V13;
    change.scale = {-2.0f, 1.0f, 4.0f};
    GmIso4 location;
    location.SetIdentity();
    location.rotation.basisX = {0.0f, 0.0f, 1.0f};
    location.rotation.basisZ = {-1.0f, 0.0f, 0.0f};
    ApplyTMUnlimiterChange(change, location);
    Check(location.rotation.basisX.x == 0.0f &&
                  location.rotation.basisX.z == -1.0f,
          "the block's location has the exact turn and no scale");
    const auto scaled =
            TMUnlimiterScaledLocation(change, ECardinalDir::West, location);
    Check(scaled.has_value() && scaled->location.rotation.basisX.z == -2.0f &&
                  scaled->location.rotation.basisZ.x == -4.0f,
          "the shapes are placed with the scale");
    Check(scaled.has_value() && scaled->rotation.basisX.x != 0.0f &&
                  scaled->sign.x == -1.0f && scaled->sign.z == 1.0f,
          "and turn by the rounded one");
    change.version = ETMUnlimiterVersion::V20;
    const auto later =
            TMUnlimiterScaledLocation(change, ECardinalDir::West, location);
    Check(later.has_value() && later->turnsAll && later->boxesAgain &&
                  later->rotation.basisX.x == 0.0f &&
                  later->rotation.basisX.z == -1.0f,
          "2.0 turns them by the exact one");
    change.version = ETMUnlimiterVersion::V13;
    Check(!scaled->boxesAgain, "1.3 keeps the boxes of the shapes it turns");
    change.placedByV20 = true;
    const auto older =
            TMUnlimiterScaledLocation(change, ECardinalDir::West, location);
    Check(older.has_value() && !older->turnsAll && older->boxesAgain &&
                  older->rotation.basisX.x != 0.0f,
          "2.0 turns a block of a 1.3 map as 1.3 does, and makes its boxes "
          "again");
    change.scale = {1.0f, 1.0f, 1.0f};
    Check(!TMUnlimiterScaledLocation(change, ECardinalDir::West, location),
          "a block of its own size has one location");
}

void Folders() {
    namespace fs = std::filesystem;
    const fs::path parent =
            fs::temp_directory_path() /
            ("forevervalidator-blocks-" +
             std::to_string(std::chrono::steady_clock::now()
                                    .time_since_epoch()
                                    .count()));
    const auto write = [&](const fs::path &path, const std::string &text) {
        fs::create_directories(path.parent_path());
        std::ofstream(path, std::ios::binary) << text;
    };
    const fs::path blocks = parent / "Blocks";
    write(blocks / "b" / "Model.Block.Gbx", "2");
    write(blocks / "A" / "Inner" / "model.block.gbx", "1");
    write(blocks / "b" / "Other.Gbx", "x");
    std::string read;
    const auto add = [&](forevervalidator::ByteView file) {
        read += std::to_integer<char>(file.data[0]);
    };
    forevervalidator::native_detail::ReadBlockFiles(
            {blocks, parent / "missing"}, add);
    Check(read == "12", "block files are read in alphabetical order");

    write(blocks / "textures" / "Flag.dds", "x");
    write(blocks / "textures" / "more" / "Inner.dds", "x");
    const auto texture = [&](const std::string &name) {
        return forevervalidator::native_detail::HasBlockTexture(
                {parent / "missing", blocks}, name);
    };
    Check(texture("Flag.dds") && !texture("flag.dds") &&
                  !texture("Inner.dds") && !texture("more"),
          "a texture is found by its exact name in the textures' own folder");

    const fs::path tracks = parent / "Tracks";
    const auto map = [](const std::string &identifier, const char *content) {
        return std::string("GBX") + content + "<header><ident uid=\"" +
               identifier + "\" name=\"x\"/></header>";
    };
    write(tracks / "Challenges" / "One.Challenge.Gbx", map("first", "1"));
    write(tracks / "Two.challenge.gbx", map("second", "2"));
    write(tracks / "Three.Challenge.Gbx", "no header");
    write(tracks / "Replays" / "First.Replay.Gbx", map("first", "3"));
    const auto maps = [&](const std::string &identifier) {
        read.clear();
        forevervalidator::native_detail::ReadMapFiles(
                {tracks, parent / "missing"}, identifier,
                [&](forevervalidator::ByteView file, const std::string &path) {
                    read += std::to_integer<char>(file.data[3]);
                    Check(fs::is_regular_file(fs::u8path(path)),
                          "a map file is given with its path");
                });
        return read;
    };
    Check(maps("first") == "1" && maps("second") == "2" &&
                  maps("third").empty() && maps("").empty(),
          "the player's file of a map is found by its identifier");
    write(tracks / "Two.challenge.gbx", map("first", "changed"));
    Check(maps("first") == "1c" && maps("second").empty(),
          "a file that changed is read again");

#ifndef _WIN32
    const fs::path prefix = parent / "prefix";
    const fs::path game = prefix / "drive_c" / "Games" / "TmForever";
    const fs::path mine = prefix / "drive_c" / "users" / "me" / "Documents" /
                          "TmMine" / "Blocks";
    write(game / "Nadeo.ini", "[TmForever]\r\nUserSubDir=TmMine\r\n");
    write(mine / "x" / "Model.Block.Gbx", "3");
    fs::create_directories(game / "Packs");
    const std::vector<fs::path> found =
            forevervalidator::native_detail::FindPlayerFolders(
                    game / "Packs", "Blocks");
    Check(!found.empty() && found[0] == fs::canonical(mine),
          "the documents folder of the game's own Wine prefix comes first");
#endif
    std::error_code error;
    fs::remove_all(parent, error);
}

}  // namespace

int main() {
    Files();
    BlockTypes();
    Boosts();
    ScaledLocations();
    Folders();
    return failures == 0 ? 0 : 1;
}
