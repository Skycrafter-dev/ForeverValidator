#include "engine/game/tmunlimiter_map_version.h"

#include <algorithm>
#include <charconv>
#include <iterator>
#include <string_view>
#include <vector>

#include "engine/game/replay_challenge_map_input.h"
#include "engine/resources/block_info_catalog.h"

namespace {

using Version = ETMUnlimiterVersion;

// The maps that the mod's author lists because the rules below take them for
// another version than they were made with. Revision 3 of the list, which 2.0.7
// reads from UnlimiterParameters.Gbx.
struct KnownMap {
    std::string_view id;
    std::string_view environment;
    std::string_view author;
    Version guess;    // the answer that is corrected
    Version version;  // the right one
    // Only for a map with the data of 1.1 to 1.3 that changes nothing. Any
    // other entry is for the maps that are not so.
    bool changesNothing;
};

constexpr KnownMap KnownMaps[] = {
        {"v7qipEyhxcXqvuP4V7GxExHwYf3", "Stadium", "-enegainte-",
         Version::V13, Version::V13, true},
        {"ZSu5TwyltXJdrv45CKI_naOW0rl", "Stadium", "simo_900",
         Version::V13, Version::None, false},
        {"5TjNjZQboUdbR3x_0PW2anKgvF", "Stadium", "Carlo",
         Version::V07, Version::None, false},
        {"aWuvod51mcPyCM9ieTCEDBHj0F1", "Stadium", "Carlo",
         Version::V07, Version::None, false},
        {"eid2VrcLxEhA7apyXs57YeFIT3a", "Stadium", "Carlo",
         Version::V07, Version::None, false},
        {"O07RFYwExQlnNwxYJJKxGI8JfVm", "Stadium", "Carlo",
         Version::V07, Version::None, false},
        {"xAlyH7ctn_c8BJVIzhWNuB7n_Mh", "Stadium", "samgusta",
         Version::None, Version::V07, false},
        {"NuGra_NtMkgcCYyQQryS0H5HV95", "Stadium", "samgusta",
         Version::None, Version::V07, false},
        {"7ipQZJHzG_xSep0dz1nzYndSnwe", "Stadium", "niro2_1996",
         Version::None, Version::V07, false},
        {"v8yYFXI9gp_W3Y1sOJrklBgqes6", "Stadium", "niro2_1996",
         Version::None, Version::V07, false},
        {"U_IoyV7ADOZxsgvO6aYnZpWqcQ2", "Stadium", "niro2_1996",
         Version::None, Version::V07, false},
        {"SyDXjq9PAFZLPmers_dcsi9w0_g", "Stadium", "niro2_1996",
         Version::None, Version::V07, false},
        {"hgqWPOFvPrSSfKUzcSKs4U3VwSl", "Stadium", "niro2_1996",
         Version::None, Version::V07, false},
        {"45J8P5r1RfpKu_NVtn4ecdEXZEk", "Stadium", "niro2_1996",
         Version::None, Version::V07, false},
        {"EPcrIjvuJDRLM7K8H3W6sEn3_Ck", "Stadium", "lococolorado",
         Version::None, Version::V07, false},
        {"yf945V1Br8gMvYQSzHe3sBBclOe", "Stadium", "lococolorado",
         Version::None, Version::V07, false},
        {"smRjEVyHkItVwjSgjEW1sdOsvC3", "Alpine", "sute",
         Version::None, Version::V07, false},
        {"ULa85SGIDzxGPGCEtfn3lnzBwai", "Stadium", "agafonii21",
         Version::None, Version::V07, false},
        {"b1GKtyAe7qOQKU5lv1_TT7ecoKc", "Stadium", "dani_5000",
         Version::None, Version::V07, false},
        {"zfT5c9Muz9kGDKSPGGgMGeTMBNe", "Stadium", "dani_5000",
         Version::None, Version::V07, false},
        {"hRqY27klIsDuXdLPJb9Jm3SIYkg", "Stadium", "dani_5000",
         Version::None, Version::V07, false},
        {"boRe27Fywb_nWOChGOuNgU5Z1q6", "Stadium", "dani_5000",
         Version::None, Version::V07, false},
        {"eCNu1ZVb5qdwHCypSv7WqikGPn3", "Stadium", "dani_5000",
         Version::None, Version::V07, false},
        {"abXDAB7nqYv6MlCVgheto3HvjT2", "Stadium", "dani_5000",
         Version::None, Version::V07, false},
        {"BzMNejtPj3co5OgGAiwMFyq0qm7", "Stadium", "dani_5000",
         Version::None, Version::V07, false},
        {"gNRBsJ73sxxNxbqajn1nKoVWPp", "Stadium", "dani_5000",
         Version::None, Version::V07, false},
        {"bGPuuXTU8vGzsGRZllIqWXcHK1k", "Stadium", "DJ_JD",
         Version::None, Version::V07, false},
        {"fuF7rBZU4gwv1iDIhRXVX72aWo0", "Stadium", "DJ_JD",
         Version::None, Version::V07, false},
        {"i58cXxgpO7civ6QNpZoCOD24Uv2", "Stadium", "DJ_JD",
         Version::None, Version::V07, false},
        {"cVnbA0ztEWGD8p82pOotzN9G4zj", "Stadium", "DJ_JD",
         Version::None, Version::V07, false},
        {"L0LdsFMmTc_HAGT3uvYvafLvTrm", "Stadium", "DJ_JD",
         Version::None, Version::V07, false},
        {"kdW0snQ0OdkN1gLE3WA24KwOWbk", "Stadium", "DJ_JD",
         Version::None, Version::V07, false},
        {"L171dcH2PQVTnUYdWSf2SEKwcN", "Stadium", "DJ_JD",
         Version::None, Version::V07, false},
        {"coOYRaLkHsOkSEfBCKtopyFrcR8", "Stadium", "DJ_JD",
         Version::None, Version::V07, false},
        {"z_apRGypj10lGmQRP0Ar0clFDyk", "Stadium", "DJ_JD",
         Version::None, Version::V07, false},
        {"3vd9ICMB7Q5IlhL1Dw3WDrZ7e5", "Stadium", "niro2_1996",
         Version::None, Version::V07, false},
        {"WxlQ8ZM7GA4gdy3foe9fuZA2nng", "Stadium", "_-nightmare-_",
         Version::None, Version::V07, false},
        {"xr27r85QsG30WZ9WEzRwT4c9Bgi", "Stadium", "spoti321",
         Version::None, Version::V07, false},
        {"9tbeTfoX7Fu6h_tT6rU2v_j1eg3", "Stadium", "samgusta",
         Version::V04, Version::V07, false},
        {"FeHYxFNIHchqUevGnIrDNSMSOh0", "Stadium", "samgusta",
         Version::V04, Version::V07, false},
        {"IksPXpQ29_I98wH3xqIDftf4Qq6", "Stadium", "lococolorado",
         Version::V06, Version::V07, false},
        {"HbjALol_szwRO46Aytv67Yuto5a", "Stadium", "lococolorado",
         Version::V06, Version::V07, false},
        {"zyNAFNh7zTFjvMH3lP8Wj0mB2Hj", "Stadium", "lococolorado",
         Version::V06, Version::V07, false},
        {"7yeO_IOmxGoeq4NoKgBrb4zQSwe", "Stadium", "lorbiiiii",
         Version::V07, Version::None, false},
        {"lkRXTDscNUnXobgjqdhaxExYtFf", "Stadium", "youngblizzard",
         Version::V07, Version::None, false},
        {"lOuEL_Xl6eEuFpGVdlxRcegHB3i", "Stadium", "nivyo",
         Version::V04, Version::None, false},
        {"AdGzIaqB_6xs5CkpiOrDxSQuagc", "Bay", "shiney246",
         Version::V04, Version::None, false},
        {"QwECC5F9ox_j9t0ZQvk_08v8Olg", "Bay", "zipperke",
         Version::V04, Version::None, false},
        {"iIDNnRrwpbsCEVEQbU59fHE9_6k", "Stadium", "n00byzor",
         Version::V04, Version::None, false},
        {"PnCfgvl9fpUoLn8f_ejawMdgoUl", "Stadium", "igntul",
         Version::V04, Version::None, false},
        {"VbyhpdSmo8Wi8Niou_Lt5pnuFX8", "Stadium", "igntul",
         Version::V04, Version::None, false},
        {"BWDwgT8vODwd4AoqnqF11LlmRS1", "Stadium", "igntul",
         Version::V04, Version::None, false},
        {"v1FqeLZT6KfgaDYZUYWDTQpqVuc", "Stadium", "sokko3999",
         Version::V04, Version::None, false},
};

// The block types of the files that players shared most.
constexpr std::string_view SharedBlockTypes[] = {
        "Minecraft_Cobblestone", "Minecraft_Dirt", "Minecraft_Grass",
        "Minecraft_Leaves", "Minecraft_Plank", "Minecraft_Sand",
        "Minecraft_Stone", "Minecraft_Wood", "Minecraft_Cobblestone16",
        "Minecraft_Dirt16", "Minecraft_Grass16", "Minecraft_Leaves16",
        "Minecraft_Plank16", "Minecraft_Sand16", "Minecraft_Stone16",
        "Minecraft_Wood16", "ESL_Curve01_01", "ESL_Curve01_02",
        "ESL_Curve01_03", "ESL_Curve01_04", "ESL_Curve01_05",
        "ESL_TransitionR01_01", "ESL_TransitionR01_02", "ESL_TransitionR01_03",
        "ESL_TransitionR01_04", "ESL_Slope01_01", "ESL_Slope01_02",
        "ESL_Slope01_03", "ESL_Slope01_04", "ESL_Slope01_05", "ESL_Slope01_06",
        "ESL_TransitionA01_01", "ESL_TransitionA01_02", "ESL_TransitionA01_03",
        "ESL_TransitionA01_04", "ESL_TransitionA01_05", "ESL_TransitionB01_01",
        "ESL_TransitionB01_02", "ESL_TransitionB01_03", "ESL_TransitionB01_04",
        "ESL_TransitionB01_05", "ESL_TransitionC01_01", "ESL_TransitionC01_02",
        "ESL_TransitionC01_03", "ESL_TransitionD01_01", "ESL_TransitionD01_02",
        "ESL_TransitionD01_03", "ESL_Curve02_01", "ESL_Curve02_02",
        "ESL_Curve02_03", "ESL_Curve02_04", "ESL_Curve02_05",
        "ESL_TransitionR02_01", "ESL_TransitionR02_02", "ESL_TransitionR02_03",
        "ESL_TransitionR02_04", "ESL_Slope02_01", "ESL_Slope02_02",
        "ESL_Slope02_03", "ESL_Slope02_04", "ESL_Slope02_05", "ESL_Slope02_06",
        "ESL_TransitionA02_01", "ESL_TransitionA02_02", "ESL_TransitionA02_03",
        "ESL_TransitionA02_04", "ESL_TransitionA02_05", "ESL_TransitionB02_01",
        "ESL_TransitionB02_02", "ESL_TransitionB02_03", "ESL_TransitionB02_04",
        "ESL_TransitionB02_05", "ESL_TransitionC02_01", "ESL_TransitionC02_02",
        "ESL_TransitionC02_03", "ESL_TransitionD02_01", "ESL_TransitionD02_02",
        "ESL_TransitionD02_03", "ESL_Curve03_01", "ESL_Curve03_02",
        "ESL_Curve03_03", "ESL_Curve03_04", "ESL_Curve03_05",
        "ESL_TransitionR03_01", "ESL_TransitionR03_02", "ESL_TransitionR03_03",
        "ESL_TransitionR03_04", "ESL_Slope03_01", "ESL_Slope03_02",
        "ESL_Slope03_03", "ESL_Slope03_04", "ESL_Slope03_05", "ESL_Slope03_06",
        "ESL_TransitionA03_01", "ESL_TransitionA03_02", "ESL_TransitionA03_03",
        "ESL_TransitionA03_04", "ESL_TransitionA03_05", "ESL_TransitionB03_01",
        "ESL_TransitionB03_02", "ESL_TransitionB03_03", "ESL_TransitionB03_04",
        "ESL_TransitionB03_05", "ESL_TransitionC03_01", "ESL_TransitionC03_02",
        "ESL_TransitionC03_03", "ESL_TransitionD03_01", "ESL_TransitionD03_02",
        "ESL_TransitionD03_03",
};

constexpr std::string_view IslandHills = "IslandHills";
constexpr std::uint32_t HighestStoredCoordinate = 255u;
constexpr std::uint32_t LargestGameMap = 256u;

bool HasType(const BlockInfoCatalog *catalog, std::string_view name) {
    if (catalog == nullptr) return false;
    const auto &entries = catalog->Entries();
    return std::any_of(entries.begin(), entries.end(),
                       [name](const BlockInfoCatalogEntry &entry) {
                           return entry.author.empty() &&
                                  entry.identifier == name;
                       });
}

// Version 0.7 adds block types to the game, made from its terrain:
// "<type>_Custom" and "<type>_0" to "<type>_13".
std::string_view TypeOfAddedVariant(std::string_view name) {
    const std::size_t split = name.rfind('_');
    if (split == std::string_view::npos || split == 0u) return {};
    const std::string_view ending = name.substr(split + 1u);
    if (ending != "Custom") {
        unsigned number = 0u;
        const char *const end = ending.data() + ending.size();
        const auto read = std::from_chars(ending.data(), end, number);
        if (read.ec != std::errc() || read.ptr != end || number > 13u ||
            (ending.size() > 1u && ending.front() == '0')) {
            return {};
        }
    }
    return name.substr(0u, split);
}

// The names of the block types in the map, each once.
std::vector<std::string_view> TypesIn(const CGameCtnReplayMapInput &map) {
    std::vector<std::string_view> types;
    types.reserve(map.Blocks().size());
    for (const CGameCtnReplayMapInputBlock &block : map.Blocks()) {
        if (block.Identifier().HasName()) {
            types.push_back(block.Identifier().Name());
        }
    }
    std::sort(types.begin(), types.end());
    types.erase(std::unique(types.begin(), types.end()), types.end());
    return types;
}

Version VersionOfBlockType(std::string_view name,
                           const TMUnlimiterMapEvidence &evidence) {
    if (std::find(std::begin(SharedBlockTypes), std::end(SharedBlockTypes),
                  name) != std::end(SharedBlockTypes)) {
        return Version::V12;
    }
    if (name == IslandHills) return Version::V07;
    if (evidence.ownBlocks == nullptr || HasType(evidence.ownBlocks, name)) {
        return Version::None;
    }
    if (HasType(evidence.allBlocks, name)) return Version::V07;
    const std::string_view original = TypeOfAddedVariant(name);
    return !original.empty() && (HasType(evidence.ownBlocks, original) ||
                                 HasType(evidence.allBlocks, original))
                   ? Version::V07
                   : Version::V04;
}

// For a map without data of the mod: the newest version that anything in it
// takes. What the reader found in the blocks themselves counts already.
Version OldestVersionThatFits(const CGameCtnReplayMapInput &map,
                              const TMUnlimiterMapEvidence &evidence) {
    Version version = map.TMUnlimiter().version;
    const auto takes = [&version](Version needed) {
        version = std::max(version, needed);
    };
    for (const std::string_view type : TypesIn(map)) {
        takes(VersionOfBlockType(type, evidence));
    }
    const GmNat3 &size = map.Size();
    if (std::max({size.x, size.y, size.z}) > LargestGameMap) {
        takes(Version::V06);
    }
    if (evidence.decorationSize.has_value() &&
        (size.x > evidence.decorationSize->x ||
         size.y > evidence.decorationSize->y ||
         size.z > evidence.decorationSize->z)) {
        takes(Version::V04);
    }
    if (evidence.blockOutsideMap) takes(Version::V04);
    return version;
}

// Whether the game builds the map as well, although 1.1 to 1.3 stored data in
// it: they do so in every map that they save.
bool ChangesNothing(const CGameCtnReplayMapInput &map,
                    const TMUnlimiterMapEvidence &evidence) {
    const TMUnlimiterMapSettings &stored = map.TMUnlimiter();
    const GmVec3 &offset = stored.decorationOffset;
    const GmVec3 &scale = stored.decorationScale;
    if ((stored.contents & ~std::uint32_t{TMUnlimiterChangedDecoration}) !=
                0u ||
        stored.decoration != ETMUnlimiterDecoration::Everything ||
        offset.x != 0.0f || offset.y != 0.0f || offset.z != 0.0f ||
        scale.x != 1.0f || scale.y != 1.0f || scale.z != 1.0f ||
        evidence.blockOutsideMap) {
        return false;
    }
    const GmNat3 &size = map.Size();
    if (evidence.decorationSize.has_value() &&
        (size.x != evidence.decorationSize->x ||
         size.y != evidence.decorationSize->y ||
         size.z != evidence.decorationSize->z)) {
        return false;
    }
    for (const CGameCtnReplayMapInputBlock &block : map.Blocks()) {
        const GmNat3 &at = block.Coordinate();
        if (block.Change().has_value() || at.x > HighestStoredCoordinate ||
            at.y > HighestStoredCoordinate || at.z > HighestStoredCoordinate) {
            return false;
        }
    }
    const std::vector<std::string_view> types = TypesIn(map);
    return std::all_of(types.begin(), types.end(), [&](std::string_view type) {
        return (evidence.ownBlocks == nullptr ||
                HasType(evidence.ownBlocks, type)) &&
               (type != IslandHills || evidence.environment != "Island");
    });
}

}  // namespace

ETMUnlimiterVersion RecognizeTMUnlimiterVersion(
        const CGameCtnReplayMapInput &map,
        const TMUnlimiterMapEvidence &evidence) {
    const TMUnlimiterMapSettings &stored = map.TMUnlimiter();
    if (stored.savedByVersion20) return stored.version;
    const bool hasData = stored.version >= Version::V11;
    const bool plain = hasData && ChangesNothing(map, evidence);
    const Version guess =
            hasData ? stored.version : OldestVersionThatFits(map, evidence);
    for (const KnownMap &known : KnownMaps) {
        if (known.guess == guess && known.changesNothing == plain &&
            known.id == evidence.id && known.author == evidence.author &&
            known.environment == evidence.environment) {
            return known.version;
        }
    }
    return plain ? Version::None : guess;
}

EMapWorld WorldOfTMUnlimiterVersion(ETMUnlimiterVersion version) {
    switch (version) {
    case Version::None:
    case Version::V20: return EMapWorld::Game;
    case Version::V13: return EMapWorld::TMUnlimiter13;
    default: return EMapWorld::TMUnlimiter;
    }
}
