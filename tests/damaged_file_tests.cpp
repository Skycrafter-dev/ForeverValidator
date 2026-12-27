// Damaged and hostile files: every reader refuses them, or reads what is sound, without
// overflowing the stack, writing out of bounds, or taking memory or time the file does not justify.
// Run without arguments for every check, or with the names of the ones to run.
#include <forevervalidator/experimental/challenge_content.h>

#include "engine/game/game_ctn_block.h"
#include "engine/game/game_ctn_block_info.h"
#include "engine/game/game_ctn_challenge.h"
#include "engine/game/game_ctn_utils.h"
#include "engine/game/replay_challenge_map_input.h"
#include "engine/physics/geometry/plug_surface.h"
#include "engine/physics/geometry/plug_surface_material_library.h"
#include "engine/scene/replay_scene_placements.h"
#include "engine/scene/replay_static_scene_corpuses.h"
#include "format/archive/tmnf_archive_ids.h"
#include "format/archive/tmnf_gbx_body_reader.h"
#include "format/materials/material_archive_decoder.h"
#include "format/materials/material_archive_schema.h"
#include "format/pack/block_info_catalog/blockinfo_archive_stream.h"
#include "format/pack/installed/plug_file_pack.h"
#include "format/replay/replay_file.h"
#include "format/replay/tmunlimiter_map_reader.h"
#include "format/static_solid/static_solid_archive_graph.h"
#include "format/static_solid/static_solid_archive_node_graph.h"
#include "format/static_solid/static_solid_archive_shader_chunk_ids.h"
#include "format/static_solid/static_solid_tree_storage.h"
#include "format/vehicle_tuning/archive_decoder.h"

#include <openssl/blowfish.h>
#include <openssl/evp.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <iterator>
#include <memory>
#include <new>
#include <string>
#include <utility>
#include <vector>

// The largest single allocation since the last reset: a size taken from a file shows up here even
// when the system hands out memory it does not have.
static std::atomic<std::size_t> largestAllocation{0u};

static void *Allocate(std::size_t size) {
    std::size_t seen = largestAllocation.load();
    while (size > seen && !largestAllocation.compare_exchange_weak(seen, size)) {
    }
    if (void *memory = std::malloc(size != 0u ? size : 1u)) return memory;
    throw std::bad_alloc();
}
void *operator new(std::size_t size) { return Allocate(size); }
void *operator new[](std::size_t size) { return Allocate(size); }
void operator delete(void *memory) noexcept { std::free(memory); }
void operator delete[](void *memory) noexcept { std::free(memory); }
void operator delete(void *memory, std::size_t) noexcept { std::free(memory); }
void operator delete[](void *memory, std::size_t) noexcept { std::free(memory); }

namespace {

using namespace forevervalidator::experimental;

constexpr std::uint32_t kFacade = 0xfacade01u;
constexpr std::size_t kMegabyte = 1024u * 1024u;

bool Check(bool condition, const char *message) {
    if (!condition) std::cerr << "  " << message << '\n';
    return condition;
}

struct Bytes {
    std::vector<unsigned char> data;
    void U8(unsigned value) { data.push_back(static_cast<unsigned char>(value)); }
    void U32(std::uint32_t value) {
        for (int shift = 0; shift < 32; shift += 8) U8((value >> shift) & 0xffu);
    }
    void U64(std::uint64_t value) {
        U32(static_cast<std::uint32_t>(value));
        U32(static_cast<std::uint32_t>(value >> 32u));
    }
    void Text(const std::string &value) {
        U32(static_cast<std::uint32_t>(value.size()));
        data.insert(data.end(), value.begin(), value.end());
    }
    void Zeros(std::size_t count) { data.insert(data.end(), count, 0u); }
    std::uint32_t Size() const { return static_cast<std::uint32_t>(data.size()); }
};

// An uncompressed Gbx up to its external reference count.
Bytes GbxHeader(std::uint32_t classId, std::uint32_t nodes, std::uint32_t externals) {
    Bytes file;
    for (const char character : {'G', 'B', 'X'}) file.U8(static_cast<unsigned char>(character));
    for (const char character : {'\6', '\0', 'B', 'U', 'U', 'R'}) file.U8(static_cast<unsigned char>(character));
    file.U32(classId);
    file.U32(4u);
    file.U32(0u);
    file.U32(nodes);
    file.U32(externals);
    return file;
}

ChallengeContent SmallMap() {
    ChallengeContent map;
    map.map = {"uid", "Stadium", "author"};
    map.name = "map";
    map.vehicle = {"StadiumCar", "Vehicles", "Nadeo"};
    map.decoration = {"Day", "Stadium", "Nadeo"};
    map.size = {32u, 32u, 32u};
    map.blocks.push_back({"StadiumRoadMain", 0u, 3u, 1u, 4u, 0u});
    return map;
}

ReplayFileReadError ReadMap(const ChallengeContent &map, ReplayFile *file) {
    const auto bytes = WriteChallengeGbx(map);
    return ReadChallengeBytes(reinterpret_cast<const std::uint8_t *>(bytes.data()), bytes.size(), file);
}

// --- maps and replays -------------------------------------------------------

// TMX map tmnf-6762224 has blocks with directions 4 and 8, TMUnlimiter's placeholder has 255.
bool MapBlockDirections() {
    ChallengeContent map = SmallMap();
    map.blocks.clear();
    for (const std::uint8_t direction : {0, 1, 2, 3, 4, 8, 255}) {
        map.blocks.push_back({"StadiumRoadMain", direction, 3u, 1u, 4u, 0u});
    }
    ReplayFile file;
    if (!Check(ReadMap(map, &file) == ReplayFileReadError::Success, "the map is not read")) return false;
    constexpr std::array<ECardinalDir, 7> expected{
            static_cast<ECardinalDir>(0), static_cast<ECardinalDir>(1), static_cast<ECardinalDir>(2),
            static_cast<ECardinalDir>(3), ECardinalDir::North, ECardinalDir::North, ECardinalDir::North};
    bool okay = Check(file.MapInput().BlockCount() == expected.size(), "a block is missing");
    for (u32 index = 0u; okay && index < expected.size(); ++index) {
        okay = Check(file.MapInput().BlockAt(index)->Direction() == expected[index],
                     "a block direction is not one of the four");
    }
    for (u32 lhs = 0u; lhs < 256u; ++lhs) {
        const ECardinalDir sum = CGameCtnUtils::AddDirs(static_cast<ECardinalDir>(lhs), ECardinalDir::East);
        okay &= static_cast<u32>(sum) < 4u;
    }
    return Check(okay, "adding directions leaves the four");
}

bool MapSizes() {
    const auto fits = [](GmNat3 size) {
        ChallengeContent map = SmallMap();
        map.size = {size.x, size.y, size.z};
        ReplayFile file;
        return ReadMap(map, &file) == ReplayFileReadError::Success &&
               ReplayDecorationSizeMatchesMap(file.MapInput(), size);
    };
    bool okay = Check(fits({32u, 32u, 32u}) && fits({45u, 36u, 45u}), "a stock map size is refused");
    okay &= Check(fits({400u, 400u, 100u}) && fits({300u, 300u, 300u}), "a TMUnlimiter map size is refused");
    okay &= Check(!fits({0xffffu, 1u, 0xffffu}) && !fits({0x20000u, 1u, 0x10000u}) &&
                          !fits({64u, 0xffffffffu, 64u}) && !fits({0xffffffffu, 0xffffffffu, 0xffffffffu}),
                  "a map of billions of cells is laid out");
    return okay;
}

bool ZonesOutsideTheMap() {
    CGameCtnChallenge challenge;
    challenge.SetMapSize({3u, 1u, 3u});
    const GmNat3 outside{0x10000000u, 0u, 7u};
    CMwId id;
    id.SetLocalName("Zone");
    challenge.SetZoneId(outside, id);
    challenge.SetZoneHeight(outside, 5u);
    return Check(challenge.GetZoneHeight(outside) == 0u && challenge.GetZoneId(outside) != id,
                 "a zone outside the map is stored");
}

// A replay whose body is 200 bytes and says it unpacks to declaredSize.
Bytes ReplayWithBody(std::uint32_t declaredSize) {
    Bytes file;
    for (const char character : {'G', 'B', 'X'}) file.U8(static_cast<unsigned char>(character));
    for (const char character : {'\6', '\0', 'B', 'U', 'C', 'R'}) file.U8(static_cast<unsigned char>(character));
    file.U32(0x03093000u);
    file.U32(4u);
    file.U32(0u);
    file.U32(3u);
    file.U32(0u);
    file.U32(declaredSize);
    file.U32(200u);
    file.Zeros(200u);
    return file;
}

bool ReplayBodySizes() {
    const auto read = [](std::uint32_t declaredSize) {
        const Bytes file = ReplayWithBody(declaredSize);
        ReplayFile replay;
        return ReadReplayBytes(file.data.data(), file.data.size(), &replay);
    };
    // The body is reached: only its bytes are not LZO.
    bool okay = Check(read(1000u) == ReplayFileReadError::RootBodyDecompressionFailed, "the replay does not reach its body");
    largestAllocation = 0u;
    okay &= Check(read(0x40000000u) != ReplayFileReadError::Success, "the replay is read");
    return Check(largestAllocation < 16u * kMegabyte, "200 bytes make the reader allocate a gigabyte") && okay;
}

// TMUnlimiter's map data of every version, cut short and with any value for any count.
bool TMUnlimiterChunks() {
    TMUnlimiterArchive archive;
    const auto pass = [](std::size_t *offset) {
        *offset += 4u;
        return true;
    };
    archive.readName = [&](std::size_t *offset, std::string *name) {
        *name = "Stadium";
        return pass(offset);
    };
    archive.skipNode = pass;
    std::uint32_t random = 1u;
    const auto next = [&] { return (random = random * 1664525u + 1013904223u) >> 16u; };
    bool okay = true;
    unsigned read = 0u;
    for (unsigned run = 0u; run < 40000u; ++run) {
        Bytes chunk;
        chunk.U8(run % 9u);
        for (unsigned byte = next() % 200u; byte != 0u; --byte) chunk.U8(next() % 3u == 0u ? next() & 0xffu : 0u);
        largestAllocation = 0u;
        TMUnlimiterMapData data;
        const std::uint32_t id = run % 4u == 0u ? TMUnlimiter13Chunk : TMUnlimiter20LastChunk;
        read += ReadTMUnlimiterChunk(chunk.data.data(), 0u, chunk.data.size(), id, true, archive, &data) ? 1u : 0u;
        std::size_t offset = 0u;
        read += ReadTMUnlimiterOldChunk(chunk.data.data(), chunk.data.size(), &offset, &data) ? 1u : 0u;
        okay = okay && offset <= chunk.data.size() && largestAllocation < kMegabyte;
    }
    return Check(okay, "a damaged chunk is read past its end or fills the memory") &
           Check(read != 0u, "no chunk is read");
}

bool LongIdentifiers() {
    ChallengeContent map = SmallMap();
    map.blocks.assign(2000u, {std::string(100000u, 'x'), 0u, 3u, 1u, 4u, 0u});
    ReplayFile file;
    bool okay = Check(ReadMap(map, &file) != ReplayFileReadError::Success,
                      "a 100 KB block name is copied into 2000 blocks");
    map.blocks.assign(2u, {std::string(300u, 'x'), 0u, 3u, 1u, 4u, 0u});
    okay &= Check(ReadMap(map, &file) == ReplayFileReadError::Success &&
                          file.MapInput().BlockAt(1u)->Identifier().Name().size() == 300u,
                  "a 300-character name is refused");
    return okay;
}

bool ManyExternalReferences() {
    constexpr std::uint32_t count = 0x80000u;
    Bytes file = GbxHeader(TMNF_CLASS_CPlugMaterial, count, count);
    file.U32(0u);  // ancestor level
    file.U32(0u);  // folders
    for (std::uint32_t node = 1u; node <= count; ++node) {
        file.U32(4u);  // a resource
        file.U32(node);
        file.U32(node);
        file.U32(0u);
    }
    u32 classId = 0u;
    GbxBodyReferenceTable references;
    const auto start = std::chrono::steady_clock::now();
    bool okay = Check(GbxBodyOffsetReader::TryParseWithReferences(file.data.data(), file.Size(), &classId, &references) != 0 &&
                              references.externalNodeIndices.size() == count,
                      "distinct references are refused");
    okay &= Check(std::chrono::steady_clock::now() - start < std::chrono::seconds(5),
                  "the time grows with the square of the reference count");
    // The last one names the first one's node.
    for (std::size_t index = 0u; index < 4u; ++index) file.data[file.data.size() - 8u + index] = index == 0u ? 1u : 0u;
    okay &= Check(GbxBodyOffsetReader::TryParseWithReferences(file.data.data(), file.Size(), &classId, &references) == 0,
                  "a node declared twice is accepted");
    return okay;
}

// --- packs ------------------------------------------------------------------

struct PackFolder {
    std::uint32_t parent;
    std::string name;
};

struct PackFile {
    std::uint32_t folder;
    std::string name;
    std::uint32_t uncompressed;
    std::uint32_t compressed;
    std::uint64_t flags;
};

using BlowfishBlock = std::array<unsigned char, 8>;

BlowfishBlock ReverseWords(const BlowfishBlock &in) {
    return {{in[3], in[2], in[1], in[0], in[7], in[6], in[5], in[4]}};
}

// The encrypted header of an installed pack, as LoadHeadersFromMemory reads it back.
bool LoadPack(const std::vector<PackFolder> &folders, const std::vector<PackFile> &files, CPlugFilePack *pack) {
    Bytes header;
    header.Zeros(20u);
    const std::size_t dataStartAt = header.data.size();
    header.Zeros(4u + 8u + 16u + 4u);
    header.U32(static_cast<std::uint32_t>(folders.size()));
    for (const PackFolder &folder : folders) {
        header.U32(folder.parent);
        header.Text(folder.name);
    }
    header.U32(static_cast<std::uint32_t>(files.size()));
    for (const PackFile &file : files) {
        header.U32(file.folder);
        header.Text(file.name);
        header.U32(0u);
        header.U32(file.uncompressed);
        header.U32(file.compressed);
        header.U32(0u);
        header.U32(0u);
        header.U64(file.flags);
    }
    const std::uint32_t dataStart = header.Size() + 20u;
    for (unsigned index = 0u; index < 4u; ++index) {
        header.data[dataStartAt + index] = static_cast<unsigned char>(dataStart >> (8u * index));
    }
    std::array<unsigned char, 16> digest{};
    unsigned int digestSize = 0u;
    if (EVP_Digest(header.data.data(), header.data.size(), digest.data(), &digestSize, EVP_md5(), nullptr) != 1) return false;
    std::copy(digest.begin(), digest.end(), header.data.begin());
    header.Zeros((8u - header.data.size() % 8u) % 8u);

    pack->key.words = {1u, 2u, 3u, 4u};
    std::array<unsigned char, 16> keyBytes{};
    for (std::size_t index = 0u; index < 4u; ++index) keyBytes[index * 4u] = static_cast<unsigned char>(index + 1u);
    BF_KEY key;
    BF_set_key(&key, 16, keyBytes.data());
    std::vector<unsigned char> image(20u, 0u);
    BlowfishBlock previous{};
    for (std::size_t offset = 0u; offset < header.data.size(); offset += 8u) {
        BlowfishBlock block{};
        for (std::size_t index = 0u; index < 8u; ++index) block[index] = header.data[offset + index] ^ previous[index];
        const BlowfishBlock reversed = ReverseWords(block);
        BlowfishBlock cipher{};
        BF_ecb_encrypt(reversed.data(), cipher.data(), &key, BF_ENCRYPT);
        previous = ReverseWords(cipher);
        image.insert(image.end(), previous.begin(), previous.end());
    }
    pack->bytes = InstalledPackImage::Copy(image.data(), image.size());
    return pack->LoadHeadersFromMemory() != 0;
}

constexpr std::uint32_t kNoFolder = 0xffffffffu;
constexpr std::uint64_t kCompressed = 4u;

bool PackFolders() {
    const std::vector<PackFile> file{{1u, "a.Gbx", 10u, 10u, 0u}};
    CPlugFilePack sound;
    char path[512] = "";
    bool okay = Check(LoadPack({{kNoFolder, "A\\"}, {0u, "B\\"}}, file, &sound) && sound.files.size() == 1u &&
                              sound.FileDescPlainPath(&sound.files[0], path, sizeof(path)) != 0 &&
                              std::strcmp(path, "A\\B\\a.Gbx") == 0,
                      "a sound pack is not read");
    CPlugFilePack cycle;
    okay &= Check(!LoadPack({{1u, "A\\"}, {0u, "B\\"}}, file, &cycle), "folders inside each other are accepted");
    std::vector<PackFolder> chain{{kNoFolder, "f"}};
    while (chain.size() < 4000u) chain.push_back({static_cast<std::uint32_t>(chain.size() - 1u), "f"});
    CPlugFilePack deep;
    okay &= Check(!LoadPack(chain, file, &deep), "folders 4000 deep are accepted");
    return okay;
}

bool PackEntrySizes() {
    const auto loads = [](std::uint32_t uncompressed, std::uint32_t compressed) {
        CPlugFilePack pack;
        return LoadPack({{kNoFolder, "A\\"}}, {{0u, "a.Gbx", uncompressed, compressed, kCompressed}}, &pack);
    };
    bool okay = Check(loads(0u, 8u) && loads(100u, 90u) && loads(1000000u, 1000u), "an entry zlib can produce is refused");
    okay &= Check(!loads(0xfffffff0u, 100u) && !loads(0xfffffff0u, 0x10000000u) && !loads(2000000u, 1000u),
                  "an entry no zlib stream can fill is accepted");
    return okay;
}

// Block units, each inside the one before.
Bytes NestedUnits(std::uint32_t levels) {
    Bytes units;
    for (std::uint32_t level = 0u; level < levels; ++level) {
        units.U32(TMNF_CLASS_CGameCtnBlockUnitInfo);  // chunk
        units.Zeros(6u * 4u);
        const bool last = level + 1u == levels;
        units.U32(last ? 0u : 1u);
        if (!last) {
            units.U32(level + 1u);
            units.U32(TMNF_CLASS_CGameCtnBlockUnitInfo);  // class
        }
    }
    for (std::uint32_t level = 0u; level < levels; ++level) units.U32(kFacade);
    return units;
}

bool BlockUnitNesting() {
    const auto parses = [](std::uint32_t levels) {
        const Bytes units = NestedUnits(levels);
        BlockInfoSizeParseStream stream{};
        stream.bytes = units.data.data();
        stream.byteCount = units.Size();
        u32 offset[3] = {0u, 0u, 0u};
        return stream.ParseUnitNode(offset, nullptr) != 0;
    };
    return Check(parses(1u) && parses(20u), "nested block units are refused") &
           Check(!parses(300000u), "300000 nested block units are accepted");
}

Bytes MaterialWithSurface(std::uint32_t flags) {
    Bytes file = GbxHeader(TMNF_CLASS_CPlugMaterial, 1u, 0u);
    file.U32(MaterialArchiveChunkValue(MaterialArchiveChunk::SurfaceFlags));
    file.U32(flags);
    file.U32(kFacade);
    return file;
}

bool MaterialNesting() {
    const auto decodes = [](std::uint32_t levels) {
        Bytes file = GbxHeader(TMNF_CLASS_CPlugMaterial, levels + 1u, 0u);
        file.U32(MaterialArchiveChunkValue(MaterialArchiveChunk::CustomMaterialRef));
        for (std::uint32_t level = 1u; level <= levels; ++level) {
            file.U32(level);
            file.U32(TMNF_CLASS_CPlugShaderApply);
            if (level == levels) break;
            file.U32(ArchiveChunkIdValue(CPlugShaderApplyArchiveChunkId::TextureApplyRefs));
            file.U32(1u);
        }
        for (std::uint32_t level = 0u; level <= levels; ++level) file.U32(kFacade);
        return DecodeMaterialArchive(file.data.data(), file.Size()).has_value();
    };
    return Check(decodes(10u), "a nested material is refused") &
           Check(!decodes(900000u), "900000 nested shaders are accepted");
}

bool TreeLinks() {
    constexpr u32 count = 1000u;
    StaticSolidTreeStorage trees;
    if (!trees.Allocate(count)) return false;
    for (u32 index = 0u; index < count; ++index) {
        CGameCtnReplayStaticSolidArchiveNode node;
        node.Install(CGameCtnReplayStaticSolidArchiveNodeIdentity::FromIndexAndArchiveIndex(0u, index), TMNF_CLASS_CPlugTree);
        if (!trees.ConstructTree(index, node) || !trees.AllocateChildren(index, 2u)) return false;
    }
    using Connection = StaticSolidTreeConnection;
    bool okay = Check(trees.ConnectChild(0u, 1u) == Connection::Connected &&
                              trees.ConnectChild(1u, 2u) == Connection::Connected,
                      "a tree is not connected");
    okay &= Check(trees.ConnectChild(0u, 2u) == Connection::Ignored, "a tree gets a second parent");
    okay &= Check(trees.ConnectChild(2u, 0u) == Connection::Invalid && trees.ConnectChild(5u, 5u) == Connection::Invalid,
                  "a tree is connected inside itself");
    // From the leaf up, so that every link but the refused one adds to the height.
    u32 connected = 0u;
    for (u32 index = count - 1u; index > 10u; --index) {
        if (trees.ConnectChild(index - 1u, index) != Connection::Connected) break;
        ++connected;
    }
    okay &= Check(connected >= 200u && connected < StaticSolidMaximumTreeDepth, "the depth of a tree is not limited");
    return okay;
}

bool SolidNodeIndices() {
    using Graph = CGameCtnReplayStaticSolidArchiveNodeGraph;
    Graph graph;
    largestAllocation = 0u;
    const ArchiveNodeReference mobil = ArchiveNodeReference::FromIndex(3u);
    const auto key = Graph::SceneMobilInternalRefKey::FromSceneObjectRef(0x04000000u);
    bool okay = Check(graph.RememberSceneMobilRef(key, mobil) != 0 && graph.SceneMobilRefNode(key).IsValid() &&
                              graph.SceneMobilRefNode(key).Index() == 3u,
                      "a scene mobil reference is lost");
    okay &= Check(!graph.SceneMobilRefNode(Graph::SceneMobilInternalRefKey::FromSceneObjectRef(9u)).IsValid(),
                  "an unknown scene mobil reference is found");
    graph.SetNodeIndexLimit(100u);
    okay &= Check(graph.EnsureNodeCapacity(100u) != 0, "a declared node is refused");
    okay &= Check(graph.EnsureNodeCapacity(0x04000000u) == 0, "a node above the declared count is accepted");
    return Check(largestAllocation < kMegabyte, "an index of the file sizes a table") && okay;
}

bool SurfaceMaterials() {
    const auto decodes = [](std::uint32_t flags) {
        const Bytes file = MaterialWithSurface(flags);
        return DecodeMaterialArchive(file.data.data(), file.Size()).has_value();
    };
    bool okay = Check(decodes(0u) && decodes(EPlugSurfaceMaterialId_Count - 1u), "a surface material is refused");
    okay &= Check(!decodes(EPlugSurfaceMaterialId_Count) && !decodes(0xffu), "an unknown surface material is accepted");

    const auto usable = [](std::uint16_t triangleMaterial, u32 materialCount) {
        GmSurfMeshTriangle triangle;
        triangle.vertexIndex = {0u, 1u, 2u};
        triangle.material = GmLocalMaterialIndex::FromIndex(triangleMaterial);
        auto mesh = std::make_unique<GmSurfMesh>();
        if (!mesh->SetGeometry({{0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 1.0f}, {1.0f, 0.0f, 0.0f}}, {triangle})) return false;
        CPlugSurface surface;
        auto *geometry = new CPlugSurfaceGeom();
        geometry->SetGmSurf(std::move(mesh));
        surface.SetGeometry(geometry);
        surface.SetMaterialCount(materialCount);
        for (u32 index = 0u; index < materialCount; ++index) {
            surface.SetMaterialAt(index, PlugSurfaceMaterials().Default(index));
        }
        return surface.HasMaterialsForGeometry();
    };
    okay &= Check(usable(0u, 1u) && usable(2u, 3u), "a sound surface is refused");
    okay &= Check(!usable(1u, 1u) && !usable(0xffffu, 3u) && !usable(0u, 0u), "a triangle without a material is accepted");
    return okay && Check(!CPlugSurface().HasMaterialsForGeometry(), "a surface without geometry is accepted");
}

struct TestSolidSources : StaticSolidAssetSourceRegistry {
    static StaticSolidAssetSourceHandle First() { return TestSolidSources().HandleForStorageIndex(0u); }
};

bool ClipWithoutSolid() {
    CMwNodRef<CGameCtnBlockInfoClip> info = MakeMwNod<CGameCtnBlockInfoClip>();
    info->ConfigurePlacement(EBlockType::Clip, false, BlockPlacementSource::Primary);
    CGameCtnBlock block(info.Get(), {0u, 0u, 0u}, ECardinalDir::North, BlockPlacementState(), nullptr);
    std::array<CMwNodRef<CSceneMobil>, 4> sources;
    sources[0] = MakeMwNod<CSceneMobil>();
    StaticSolidAssetReference reference = StaticSolidAssetReference::Request(TestSolidSources::First());
    reference.Resolve(std::make_shared<StaticSolidAsset>());  // its solid could not be decoded
    sources[0]->SetStaticSolidAsset(std::move(reference));
    block.SetClipSourceMobils(sources);
    ReplaySceneBlockPlacements placements;
    placements.AppendBlockMobil(block);
    StaticSceneModelCollection models;
    if (!Check(placements.InstallationStream().size() == 1u && placements.Placements()[0].IsClip(), "the clip is not placed")) return false;
    return Check(AppendBlockPlacementModels(placements, models) && !models.IsComplete(),
                 "a clip without its solid counts as complete");
}

bool GearCounts() {
    const auto applies = [](std::size_t gears) {
        std::vector<TransmissionArray> arrays;
        for (const TransmissionArrayKind kind : {TransmissionArrayKind::GearSpeedRatio, TransmissionArrayKind::UpshiftThreshold,
                                                 TransmissionArrayKind::DownshiftThreshold, TransmissionArrayKind::RpmWanted}) {
            arrays.push_back({kind, std::vector<float>(gears, 1.0f)});
        }
        ReplayVehicleTuningDefinition definition;
        definition.gearedDrive.input.engineInputMaximum = 1.0f;
        return ApplyVehicleTransmissionArrays(arrays, definition) == 0;
    };
    return Check(applies(6u) && applies(7u), "a tuning with every gear is refused") &
           Check(!applies(0u) && !applies(1u) && !applies(5u), "a tuning without all gears is accepted");
}

struct Test {
    const char *name;
    bool (*run)();
};

constexpr Test kTests[] = {
        {"map-block-directions", MapBlockDirections},
        {"map-sizes", MapSizes},
        {"zones-outside-the-map", ZonesOutsideTheMap},
        {"replay-body-sizes", ReplayBodySizes},
        {"tmunlimiter-chunks", TMUnlimiterChunks},
        {"long-identifiers", LongIdentifiers},
        {"many-external-references", ManyExternalReferences},
        {"pack-folders", PackFolders},
        {"pack-entry-sizes", PackEntrySizes},
        {"block-unit-nesting", BlockUnitNesting},
        {"material-nesting", MaterialNesting},
        {"tree-links", TreeLinks},
        {"solid-node-indices", SolidNodeIndices},
        {"surface-materials", SurfaceMaterials},
        {"clip-without-solid", ClipWithoutSolid},
        {"gear-counts", GearCounts},
};

}  // namespace

int main(int argc, char **argv) {
    int failed = 0;
    int ran = 0;
    for (const Test &test : kTests) {
        if (argc > 1 && std::none_of(argv + 1, argv + argc, [&](const char *name) { return std::strcmp(name, test.name) == 0; })) {
            continue;
        }
        ++ran;
        const bool passed = test.run();
        std::cout << (passed ? "ok   " : "FAIL ") << test.name << std::endl;
        failed += passed ? 0 : 1;
    }
    return failed == 0 && ran != 0 ? 0 : 1;
}
