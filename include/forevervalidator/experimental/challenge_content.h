#ifndef FOREVERVALIDATOR_EXPERIMENTAL_CHALLENGE_CONTENT_H
#define FOREVERVALIDATOR_EXPERIMENTAL_CHALLENGE_CONTENT_H

// This API is experimental. It may change without compatibility guarantees.
//
// A map's content as the world build and the race read it, out of a
// Challenge.Gbx or the challenge embedded in a Replay.Gbx, and a minimal
// Challenge.Gbx written back from it. Reading a written file gives the same
// content, and a sandbox loading it builds the same world.

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include <forevervalidator/result.h>
#include <forevervalidator/validation.h>

namespace forevervalidator::experimental {

struct ChallengeIdentifier {
    std::string id;
    std::string collection;
    std::string author;
};

bool operator==(const ChallengeIdentifier &a, const ChallengeIdentifier &b) noexcept;
inline bool operator!=(const ChallengeIdentifier &a, const ChallengeIdentifier &b) noexcept {
    return !(a == b);
}

// Placement word bits the world build reads.
inline constexpr std::uint32_t kChallengeBlockVariantMask = 0x3fu;          // bits 0-5
inline constexpr std::uint32_t kChallengeBlockMobilShift = 6u;              // bits 6-11
inline constexpr std::uint32_t kChallengeBlockMobilMask = 0xfc0u;
inline constexpr std::uint32_t kChallengeBlockAutomaticMobil = 0x3fu;       // mobil value
inline constexpr std::uint32_t kChallengeBlockGroundMobilFamily = 0x1000u;  // bit 12
inline constexpr std::uint32_t kChallengeBlockCreatesMobil = 0x2000u;       // bit 13
inline constexpr std::uint32_t kChallengeBlockCustomSize = 0x4000u;         // bit 14
inline constexpr std::uint32_t kChallengeBlockSecondarySource = 0x10000u;   // bit 16
inline constexpr std::uint32_t kChallengeBlockPlacementMask = 0x17fffu;

// One block in map order (the order is part of the content: the world build
// visits blocks in it). Its collection is the map's.
struct ChallengeBlock {
    std::string name;
    std::uint8_t direction = 0u;
    std::uint8_t x = 0u;
    std::uint8_t y = 0u;
    std::uint8_t z = 0u;
    // Only the bits of kChallengeBlockPlacementMask.
    std::uint32_t placement = 0u;
};

bool operator==(const ChallengeBlock &a, const ChallengeBlock &b) noexcept;
inline bool operator!=(const ChallengeBlock &a, const ChallengeBlock &b) noexcept {
    return !(a == b);
}

// A puzzle map's block stock.
struct ChallengeStockEntry {
    ChallengeIdentifier block;
    std::uint32_t count = 0u;
};

bool operator==(const ChallengeStockEntry &a, const ChallengeStockEntry &b) noexcept;

struct ChallengeContent {
    ChallengeIdentifier map;  // unique id, collection (environment), author
    std::string name;
    ChallengeIdentifier vehicle;
    ChallengeIdentifier decoration;  // mood, collection, author
    std::array<std::uint32_t, 3> size{};
    std::optional<std::uint32_t> playMode;
    bool isLapRace = false;
    std::uint32_t lapCount = 0u;
    std::optional<std::uint32_t> stuntsTimeLimitMs;
    std::vector<ChallengeStockEntry> stock;
    std::vector<ChallengeBlock> blocks;
};

bool operator==(const ChallengeContent &a, const ChallengeContent &b) noexcept;
inline bool operator!=(const ChallengeContent &a, const ChallengeContent &b) noexcept {
    return !(a == b);
}

enum class ChallengeContentErrorCode : std::uint8_t {
    // Neither a Replay.Gbx nor a Challenge.Gbx ForeverValidator reads.
    InvalidFile,
    // Read, but holding something this content cannot describe (a block of
    // another collection, a coordinate above 255, an out-of-order block).
    UnsupportedContent,
};

struct ChallengeContentError {
    ChallengeContentErrorCode code = ChallengeContentErrorCode::InvalidFile;
    std::string diagnostic;
};

struct ScenarioContent {
    ChallengeContent challenge;
    // A replay's validation seed (the race starts from it); 0 for a map.
    std::uint32_t validationSeed = 0u;
    // A replay's recorded race time.
    std::optional<std::uint32_t> raceTimeMs;
    bool replay = false;
};

// Reads a Replay.Gbx (its embedded challenge and seed) or a Challenge.Gbx.
DiscriminatedResult<ScenarioContent, ChallengeContentError> ReadScenarioContent(
        ByteView bytes);

// A minimal Challenge.Gbx: exactly the chunks the map reader parses
// (vehicle, block stock, challenge parameters, laps, play mode, blocks).
// The game itself needs more chunks to open it. Empty on failure.
AssetBytes WriteChallengeGbx(const ChallengeContent &content);

}  // namespace forevervalidator::experimental

#endif
