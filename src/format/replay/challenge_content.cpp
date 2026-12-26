#include <forevervalidator/experimental/challenge_content.h>

#include "format/compression/lzo1x.h"
#include "format/replay/replay_file.h"

#include <initializer_list>
#include <new>
#include <string>
#include <unordered_map>
#include <utility>

namespace forevervalidator::experimental {

bool operator==(const ChallengeIdentifier &a, const ChallengeIdentifier &b) noexcept {
    return a.id == b.id && a.collection == b.collection && a.author == b.author;
}

bool operator==(const ChallengeBlock &a, const ChallengeBlock &b) noexcept {
    return a.name == b.name && a.direction == b.direction && a.x == b.x && a.y == b.y &&
           a.z == b.z && a.placement == b.placement;
}

bool operator==(const ChallengeStockEntry &a, const ChallengeStockEntry &b) noexcept {
    return a.block == b.block && a.count == b.count;
}

bool operator==(const ChallengeContent &a, const ChallengeContent &b) noexcept {
    return a.map == b.map && a.name == b.name && a.vehicle == b.vehicle &&
           a.decoration == b.decoration && a.size == b.size && a.playMode == b.playMode &&
           a.isLapRace == b.isLapRace && a.lapCount == b.lapCount &&
           a.stuntsTimeLimitMs == b.stuntsTimeLimitMs && a.stock == b.stock &&
           a.blocks == b.blocks;
}

namespace {

using ContentResult = DiscriminatedResult<ScenarioContent, ChallengeContentError>;

ContentResult Failure(ChallengeContentErrorCode code, std::string diagnostic) {
    return ContentResult::Failure({code, std::move(diagnostic)});
}

ChallengeIdentifier Identifier(const ReplayArchiveIdentifier &value) {
    return {value.id, value.collection, value.author};
}

std::uint32_t PlacementWord(const BlockPlacementState &placement) {
    std::uint32_t word = placement.VariantIndex() & kChallengeBlockVariantMask;
    word |= (placement.MobilSelection().value_or(kChallengeBlockAutomaticMobil) &
             kChallengeBlockAutomaticMobil)
            << kChallengeBlockMobilShift;
    if (placement.UsesGroundMobilFamily()) word |= kChallengeBlockGroundMobilFamily;
    if (placement.CreatesMobil()) word |= kChallengeBlockCreatesMobil;
    if (placement.UsesCustomSize()) word |= kChallengeBlockCustomSize;
    if (placement.Source() == BlockPlacementSource::Secondary) {
        word |= kChallengeBlockSecondarySource;
    }
    return word;
}

ContentResult ToContent(const ReplayFile &file, bool replay) {
    const CGameCtnReplayMapInput &input = file.MapInput();
    const ReplayChallengeMetadata &metadata = file.ChallengeMetadata();
    ScenarioContent scenario;
    scenario.replay = replay;
    if (replay) {
        scenario.validationSeed = file.InputTimeline().Metadata().validationSeed;
        const std::optional<std::int32_t> raceTimeMs = file.InputTimeline().Metadata().raceTimeMs;
        if (raceTimeMs.has_value() && *raceTimeMs >= 0) {
            scenario.raceTimeMs = static_cast<std::uint32_t>(*raceTimeMs);
        }
    }
    ChallengeContent &content = scenario.challenge;
    content.map = Identifier(metadata.mapIdentifier);
    content.name = metadata.mapName;
    content.vehicle = Identifier(file.VehicleIdentifier());
    content.decoration = {input.DecorationMood().Name(), input.DecorationCollection().Name(),
                          input.DecorationAuthor().Name()};
    content.size = {input.Size().x, input.Size().y, input.Size().z};
    if (metadata.playMode.has_value()) {
        content.playMode = static_cast<std::uint32_t>(*metadata.playMode);
    }
    content.isLapRace = metadata.isLapRace;
    content.lapCount = metadata.lapCount;
    content.stuntsTimeLimitMs = metadata.stuntsTimeLimitMs;
    for (const ReplayPuzzleBlockStockEntry &entry : metadata.puzzleBlockStock) {
        content.stock.push_back({Identifier(entry.blockModel), entry.count});
    }
    if (input.DefaultCollectionName() != content.map.collection) {
        return Failure(ChallengeContentErrorCode::UnsupportedContent,
                       "the map's collection differs from its identifier");
    }
    if (input.TMUnlimiter().contents != 0u) {
        return Failure(ChallengeContentErrorCode::UnsupportedContent,
                       "the map holds content of TMUnlimiter");
    }
    content.blocks.reserve(input.BlockCount());
    for (std::uint32_t index = 0u; index < input.BlockCount(); ++index) {
        const CGameCtnReplayMapInputBlock &block = *input.BlockAt(index);
        if (block.Id().Ordinal() != index) {
            return Failure(ChallengeContentErrorCode::UnsupportedContent,
                           "block " + std::to_string(index) + " is out of order");
        }
        if (block.Collection().Name() != content.map.collection) {
            return Failure(ChallengeContentErrorCode::UnsupportedContent,
                           "block " + std::to_string(index) + " is of another collection");
        }
        if (block.Coordinate().x > 255u || block.Coordinate().y > 255u ||
            block.Coordinate().z > 255u) {
            return Failure(ChallengeContentErrorCode::UnsupportedContent,
                           "block " + std::to_string(index) + " lies outside 256 cells");
        }
        ChallengeBlock out;
        out.name = block.Identifier().Name();
        out.direction = static_cast<std::uint8_t>(block.Direction());
        out.x = static_cast<std::uint8_t>(block.Coordinate().x);
        out.y = static_cast<std::uint8_t>(block.Coordinate().y);
        out.z = static_cast<std::uint8_t>(block.Coordinate().z);
        out.placement = PlacementWord(block.Placement());
        content.blocks.push_back(std::move(out));
    }
    return ContentResult::Success(std::move(scenario));
}

// --- writing ----------------------------------------------------------------

constexpr std::uint32_t kFacade = 0xfacade01u;
constexpr std::uint32_t kSkip = 0x534b4950u;  // "PIKS"
constexpr std::uint32_t kNullNode = 0xffffffffu;
constexpr std::uint32_t kNewLocalName = 0x40000000u;
constexpr std::uint32_t kEmptyIdentifier = 0xffffffffu;

class Writer {
public:
    void U8(std::uint8_t value) { bytes.push_back(static_cast<std::byte>(value)); }

    void U32(std::uint32_t value) {
        for (int shift = 0; shift < 32; shift += 8) {
            U8(static_cast<std::uint8_t>(value >> shift));
        }
    }

    void String(const std::string &value) {
        U32(static_cast<std::uint32_t>(value.size()));
        for (const char character : value) {
            U8(static_cast<std::uint8_t>(character));
        }
    }

    // Identifiers share one look-back table for the whole body.
    void Identifier(const std::string &value) {
        if (!identifierVersionWritten_) {
            U32(3u);
            identifierVersionWritten_ = true;
        }
        if (value.empty()) {
            U32(kEmptyIdentifier);
            return;
        }
        auto found = identifiers_.find(value);
        if (found != identifiers_.end()) {
            U32(kNewLocalName | found->second);
            return;
        }
        U32(kNewLocalName);
        String(value);
        const auto index = static_cast<std::uint32_t>(identifiers_.size() + 1u);
        identifiers_.emplace(value, index);
    }

    void Triple(const ChallengeIdentifier &value) {
        Identifier(value.id);
        Identifier(value.collection);
        Identifier(value.author);
    }

    void Wrapped(std::uint32_t chunkId, std::initializer_list<std::uint32_t> words) {
        U32(chunkId);
        U32(kSkip);
        U32(static_cast<std::uint32_t>(words.size() * 4u));
        for (const std::uint32_t word : words) {
            U32(word);
        }
    }

    AssetBytes bytes;

private:
    bool identifierVersionWritten_ = false;
    std::unordered_map<std::string, std::uint32_t> identifiers_;
};

AssetBytes Body(const ChallengeContent &content) {
    Writer body;
    body.U32(0x0304300du);
    body.Triple(content.vehicle);

    body.U32(0x03043011u);
    if (content.stock.empty()) {
        body.U32(kNullNode);
    } else {
        body.U32(1u);
        body.U32(0x0301b000u);
        body.U32(0x0301b000u);
        body.U32(static_cast<std::uint32_t>(content.stock.size()));
        for (const ChallengeStockEntry &entry : content.stock) {
            body.Triple(entry.block);
            body.U32(entry.count);
        }
        body.U32(kFacade);
    }
    if (content.stuntsTimeLimitMs.has_value()) {
        body.U32(2u);
        body.U32(0x0305b000u);
        body.U32(0x0305b008u);
        body.U32(*content.stuntsTimeLimitMs);
        body.U32(0u);  // author score
        body.U32(kFacade);
    } else {
        body.U32(kNullNode);
    }
    body.U32(0u);  // decoration version

    body.Wrapped(0x03043018u, {content.isLapRace ? 1u : 0u, content.lapCount});
    if (content.playMode.has_value()) {
        body.Wrapped(0x0304301cu, {*content.playMode});
    }

    body.U32(0x0304301fu);
    body.Triple(content.map);
    body.String(content.name);
    body.Triple(content.decoration);
    for (const std::uint32_t value : content.size) {
        body.U32(value);
    }
    body.U32(0u);  // lightmap
    body.U32(6u);  // block version
    body.U32(static_cast<std::uint32_t>(content.blocks.size()));
    for (const ChallengeBlock &block : content.blocks) {
        body.Identifier(block.name);
        body.U8(block.direction);
        body.U8(block.x);
        body.U8(block.y);
        body.U8(block.z);
        body.U32(block.placement & kChallengeBlockPlacementMask);
    }
    body.U32(0x03043021u);
    body.U32(kFacade);
    return std::move(body.bytes);
}

}  // namespace

DiscriminatedResult<ScenarioContent, ChallengeContentError> ReadScenarioContent(
        ByteView bytes) {
    try {
        if (!bytes.IsValid() || bytes.size == 0u) {
            return Failure(ChallengeContentErrorCode::InvalidFile, "no bytes");
        }
        const auto *data = reinterpret_cast<const std::uint8_t *>(bytes.data);
        ReplayFile file;
        ReplayFileReadError error = ReadReplayBytes(data, bytes.size, &file);
        if (error == ReplayFileReadError::Success) {
            return ToContent(file, true);
        }
        if (error == ReplayFileReadError::InvalidContainer) {
            error = ReadChallengeBytes(data, bytes.size, &file);
            if (error == ReplayFileReadError::Success) {
                return ToContent(file, false);
            }
        }
        return Failure(ChallengeContentErrorCode::InvalidFile, ReplayFileReadErrorName(error));
    } catch (const std::bad_alloc &) {
        return Failure(ChallengeContentErrorCode::InvalidFile, "out of memory");
    }
}

AssetBytes WriteChallengeGbx(const ChallengeContent &content) {
    try {
        const AssetBytes body = Body(content);
        std::vector<unsigned char> compressed(body.size() + body.size() / 16u + 64u + 3u);
        std::size_t compressedSize = compressed.size();
        Lzo1xDictionary dictionary;
        dictionary.Reset();
        if (lzo1x_1_compress(reinterpret_cast<const unsigned char *>(body.data()), body.size(),
                             compressed.data(), &compressedSize, dictionary) != LZO_E_OK) {
            return {};
        }
        Writer file;
        for (const char character : {'G', 'B', 'X'}) {
            file.U8(static_cast<std::uint8_t>(character));
        }
        file.U8(6u);
        for (const char character : {'\0', 'B', 'U', 'C', 'R'}) {
            file.U8(static_cast<std::uint8_t>(character));
        }
        file.U32(0x03043000u);
        file.U32(4u);  // header size: the chunk count alone
        file.U32(0u);  // header chunks
        file.U32(3u);  // nodes
        file.U32(0u);  // external nodes
        file.U32(static_cast<std::uint32_t>(body.size()));
        file.U32(static_cast<std::uint32_t>(compressedSize));
        for (std::size_t index = 0u; index < compressedSize; ++index) {
            file.U8(compressed[index]);
        }
        return std::move(file.bytes);
    } catch (const std::bad_alloc &) {
        return {};
    }
}

}  // namespace forevervalidator::experimental
