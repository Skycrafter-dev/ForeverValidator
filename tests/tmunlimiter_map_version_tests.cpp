// Which version of TMUnlimiter a map is for, told from the map alone.
#include "engine/game/tmunlimiter_map_version.h"

#include <iostream>
#include <string>
#include <utility>
#include <vector>

#include "engine/game/replay_challenge_map_input.h"
#include "engine/resources/block_info_catalog.h"

namespace {

using Version = ETMUnlimiterVersion;

int failures = 0;

struct Map {
    std::string id = "abc";
    std::string author = "somebody";
    GmNat3 size{32u, 32u, 32u};
    std::vector<std::string> blocks{"StadiumRoadMain", "StadiumGrass"};
    GmNat3 firstAt{10u, 9u, 10u};
    TMUnlimiterMapSettings stored;
    std::optional<TMUnlimiterBlockChange> change;
    bool outside = false;
};

void AddType(BlockInfoCatalog &catalog, const char *name,
             const char *environment, const char *author = "") {
    BlockInfoCatalogEntry entry;
    entry.identifier = name;
    entry.collection = environment;
    entry.selectedDescriptorPath = std::string(environment) + "/" + name;
    entry.author = author;
    if (!catalog.Add(std::move(entry))) {
        std::cerr << "cannot add the block type " << name << '\n';
        ++failures;
    }
}

Version Recognize(const Map &map) {
    BlockInfoCatalog own;
    AddType(own, "StadiumRoadMain", "Stadium");
    AddType(own, "StadiumGrass", "Stadium");
    AddType(own, "PlayersBlock", "Stadium", "a player");
    BlockInfoCatalog all = own;
    AddType(all, "SnowRoadMain", "Snow");
    AddType(all, "IslandHills", "Island");

    std::vector<CGameCtnReplayMapInputBlock> blocks;
    for (const std::string &name : map.blocks) {
        const u32 index = static_cast<u32>(blocks.size());
        blocks.emplace_back(CGameCtnReplayBlockPlacementId(index),
                            CGameCtnReplayMapIdentifier(name),
                            CGameCtnReplayMapIdentifier("Stadium"),
                            ECardinalDir::North, map.firstAt,
                            BlockPlacementState{});
    }
    if (map.change.has_value()) blocks.front().SetChange(*map.change);
    CGameCtnReplayMapInput input;
    if (!CGameCtnReplayMapInput::Create(
                map.size, CGameCtnReplayMapIdentifier("Stadium"),
                CGameCtnReplayMapIdentifier("Day"),
                CGameCtnReplayMapIdentifier("Stadium"),
                CGameCtnReplayMapIdentifier("Nadeo"), std::move(blocks),
                &input)) {
        std::cerr << "cannot make a map\n";
        ++failures;
    }
    input.SetTMUnlimiter(map.stored);

    TMUnlimiterMapEvidence evidence;
    evidence.id = map.id;
    evidence.environment = "Stadium";
    evidence.author = map.author;
    evidence.ownBlocks = &own;
    evidence.allBlocks = &all;
    evidence.decorationSize = GmNat3{32u, 32u, 32u};
    evidence.blockOutsideMap = map.outside;
    return RecognizeTMUnlimiterVersion(input, evidence);
}

void Expect(const char *what, const Map &map, Version expected) {
    const Version version = Recognize(map);
    if (version != expected) {
        std::cerr << what << ": version " << static_cast<int>(version)
                  << ", expected " << static_cast<int>(expected) << '\n';
        ++failures;
    }
}

Map WithBlock(const char *name) {
    Map map;
    map.blocks.push_back(name);
    return map;
}

Map WithSize(GmNat3 size) {
    Map map;
    map.size = size;
    return map;
}

Map SavedBy(Version version) {
    Map map;
    map.stored.version = version;
    return map;
}

void MapsWithoutDataOfTheMod() {
    Expect("an ordinary map", {}, Version::None);
    Expect("a public block file", WithBlock("ESL_TransitionD03_03"),
           Version::V12);
    Expect("a block of another environment", WithBlock("SnowRoadMain"),
           Version::V07);
    Expect("hills of the island", WithBlock("IslandHills"), Version::V07);
    Expect("terrain as a block", WithBlock("StadiumGrass_Custom"),
           Version::V07);
    Expect("a variant of terrain", WithBlock("StadiumGrass_13"),
           Version::V07);
    Expect("a number that is no variant", WithBlock("StadiumGrass_14"),
           Version::V04);
    Expect("an unknown block", WithBlock("SomebodysRoad"), Version::V04);
    Expect("a player's block is no block of the game",
           WithBlock("PlayersBlock"), Version::V04);
    Expect("larger than the game allows", WithSize({300u, 32u, 32u}),
           Version::V06);
    Expect("larger than its decoration", WithSize({32u, 33u, 32u}),
           Version::V04);
    Expect("smaller than its decoration", WithSize({16u, 32u, 32u}),
           Version::None);
    Map outside;
    outside.outside = true;
    Expect("a block outside the map", outside, Version::V04);
    // The reader sees upside-down blocks itself; the newest version counts.
    Map inverted = SavedBy(Version::V07);
    inverted.outside = true;
    Expect("an upside-down block", inverted, Version::V07);
}

void MapsWithDataOfTheMod() {
    for (const Version version :
         {Version::V11, Version::V12, Version::V13}) {
        Expect("data that changes nothing", SavedBy(version), Version::None);

        Map map = SavedBy(version);
        map.change = TMUnlimiterBlockChange{};
        map.change->offset.x = 1.0f;
        Expect("a changed block", map, version);

        map = SavedBy(version);
        map.stored.contents = TMUnlimiterTriggers;
        Expect("clips", map, version);

        map = SavedBy(version);
        map.stored.decoration = ETMUnlimiterDecoration::SkyOnly;
        Expect("a hidden decoration", map, version);

        map = SavedBy(version);
        map.stored.decorationOffset.y = -8.0f;
        Expect("a moved decoration", map, version);

        map = SavedBy(version);
        map.size = {16u, 32u, 32u};
        Expect("another size than its decoration", map, version);

        map = SavedBy(version);
        map.blocks.push_back("SnowRoadMain");
        Expect("a block of another environment", map, version);

        map = SavedBy(version);
        map.firstAt.y = 256u;
        Expect("a block above 255", map, version);

        map = SavedBy(version);
        map.outside = true;
        Expect("a block outside the map", map, version);
    }
    // 2.0 stores the answer, whatever the map holds.
    Map saved;
    saved.stored.savedByVersion20 = true;
    saved.outside = true;
    Expect("a plain map saved by 2.0", saved, Version::None);
    saved.stored.version = Version::V20;
    Expect("a map of 2.0", saved, Version::V20);
}

// One of each kind of entry in the list of maps.
void ListedMaps() {
    Map map;
    map.id = "xAlyH7ctn_c8BJVIzhWNuB7n_Mh";
    map.author = "samgusta";
    Expect("a listed map of 0.7 that looks plain", map, Version::V07);
    map.author = "somebody";
    Expect("another author's map", map, Version::None);
    map.author = "samgusta";
    map.blocks.push_back("SomebodysRoad");
    Expect("a listed map with another guess", map, Version::V04);

    map = WithBlock("SnowRoadMain");
    map.id = "5TjNjZQboUdbR3x_0PW2anKgvF";
    map.author = "Carlo";
    Expect("a listed plain map that looks like 0.7", map, Version::None);

    map = SavedBy(Version::V13);
    map.id = "v7qipEyhxcXqvuP4V7GxExHwYf3";
    map.author = "-enegainte-";
    Expect("a listed map of 1.3 that changes nothing", map, Version::V13);

    map = SavedBy(Version::V13);
    map.id = "ZSu5TwyltXJdrv45CKI_naOW0rl";
    map.author = "simo_900";
    map.outside = true;
    Expect("a listed plain map with data of 1.3", map, Version::None);
}

void Worlds() {
    const std::pair<Version, EMapWorld> worlds[] = {
            {Version::None, EMapWorld::Game},
            {Version::V04, EMapWorld::TMUnlimiter},
            {Version::V07, EMapWorld::TMUnlimiter},
            {Version::V12, EMapWorld::TMUnlimiter},
            {Version::V13, EMapWorld::TMUnlimiter13},
            {Version::V20, EMapWorld::Game},
    };
    for (const auto &[version, world] : worlds) {
        if (WorldOfTMUnlimiterVersion(version) != world) {
            std::cerr << "wrong world for version "
                      << static_cast<int>(version) << '\n';
            ++failures;
        }
    }
}

}  // namespace

int main() {
    MapsWithoutDataOfTheMod();
    MapsWithDataOfTheMod();
    ListedMaps();
    Worlds();
    return failures == 0 ? 0 : 1;
}
