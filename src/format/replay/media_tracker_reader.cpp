#include "format/replay/media_tracker_reader.h"

#include <algorithm>
#include <cstring>
#include <map>
#include <memory>
#include <string>
#include <utility>

#include "engine/scripts/script_facts.h"
#include "format/archive/mw_deprecated.h"

namespace {

namespace scripts = forevervalidator::scripts;

constexpr std::uint32_t NodeEnd = 0xfacade01u;
constexpr std::uint32_t Skippable = 0x534b4950u;
constexpr std::uint32_t NoNode = 0xffffffffu;
constexpr std::uint32_t ListVersion = 10u;
constexpr int MaximumDepth = 16;

constexpr std::uint32_t ClipsChunk = 0x03043021u;
constexpr std::uint32_t GlobalClipChunk = 0x03043026u;

constexpr std::uint32_t TrackClass = 0x03078000u;
constexpr std::uint32_t ClipClass = 0x03079000u;
constexpr std::uint32_t ClipGroupClass = 0x0307a000u;
constexpr std::uint32_t ImageClass = 0x030a5000u;
constexpr std::uint32_t TextClass = 0x030a8000u;
constexpr std::uint32_t FadeClass = 0x030ab000u;
constexpr std::uint32_t Triangles2dClass = 0x0304b000u;
constexpr std::uint32_t Triangles3dClass = 0x0304c000u;

struct Node {
    std::uint32_t classId = 0u;
    std::vector<TMUnlimiterMediaClip> clips;  // of a group; a clip is one
    TMUnlimiterMediaTrack track;
    TMUnlimiterMediaBlock block;  // its times are also those of an effect
};
using NodePointer = std::shared_ptr<Node>;

class Reader {
public:
    Reader(const std::uint8_t *body, std::size_t size, std::size_t offset,
           const std::function<bool(std::uint32_t)> &isExternal)
        : body_(body), size_(size), offset_(offset), isExternal_(isExternal) {}

    bool Map(MediaTrackerClips *out) {
        bool clips = false;
        while (good_) {
            const std::uint32_t chunk = Wrapped(U32());
            if (chunk == NodeEnd) break;
            if (Peek() == Skippable) {
                U32();
                Skip(U32());
                continue;
            }
            switch (chunk) {
            case ClipsChunk:
                clips = true;
                Clips(&out->intro);
                Clips(&out->race);
                Clips(&out->endRace);
                break;
            case 0x03043022u: Skip(4u); break;
            case 0x03043024u: File(); break;
            case 0x03043025u: Skip(16u); break;
            case GlobalClipChunk: Clips(&out->global); return good_ && clips;
            default: return false;
            }
        }
        return good_ && clips;
    }

private:
    // ---- Values ----------------------------------------------------------

    std::uint32_t Peek() const {
        std::uint32_t value = 0u;
        if (good_ && size_ - offset_ >= 4u) {
            for (unsigned byte = 0u; byte < 4u; ++byte) {
                value |= static_cast<std::uint32_t>(body_[offset_ + byte])
                         << (8u * byte);
            }
        }
        return value;
    }
    void Skip(std::uint64_t bytes) {
        if (!good_ || bytes > size_ - offset_) {
            good_ = false;
        } else {
            offset_ += static_cast<std::size_t>(bytes);
        }
    }
    void Words(std::uint64_t count) { Skip(count * 4u); }
    std::uint32_t U32() {
        const std::uint32_t value = Peek();
        Skip(4u);
        return value;
    }
    float Real() {
        const std::uint32_t bits = U32();
        float value = 0.0f;
        std::memcpy(&value, &bits, sizeof(value));
        return value;
    }
    // Of things that take at least `bytes` each.
    std::uint32_t Count(std::uint32_t bytes) {
        const std::uint32_t count = U32();
        if (!good_ || count > (size_ - offset_) / bytes) {
            good_ = false;
            return 0u;
        }
        return count;
    }
    std::string Text() {
        const std::uint32_t length = U32();
        const std::size_t begin = offset_;
        Skip(length);
        return good_ ? std::string(reinterpret_cast<const char *>(body_) +
                                           begin,
                                   length)
                     : std::string();
    }
    // A name that is in the file once and then counted.
    void Name() {
        if (Peek() >= 1u && Peek() <= 3u) Skip(4u);
        const std::uint32_t word = U32();
        const std::uint32_t kind = word >> 30u;
        if ((kind == 1u || kind == 2u) && (word & 0x3fffffffu) == 0u) Text();
    }
    // The description of a file beside the map.
    void File() {
        if (!good_ || offset_ >= size_) {
            good_ = false;
            return;
        }
        const std::uint8_t version = body_[offset_];
        Skip(version >= 3u ? 33u : 1u);
        const bool named = !Text().empty();
        if (version >= 3u || (named && version >= 1u)) Text();
    }

    static std::uint32_t Wrapped(std::uint32_t id) {
        return id == NodeEnd ? id
                             : CMwDeprecated::WrapClassId(id & 0xfffff000u) |
                                       (id & 0xfffu);
    }

    // ---- Nodes -----------------------------------------------------------

    NodePointer Reference() {
        const std::uint32_t number = U32();
        if (!good_ || number == NoNode || isExternal_(number)) return nullptr;
        const auto known = nodes_.find(number);
        if (known != nodes_.end()) return known->second;
        const auto node = std::make_shared<Node>();
        nodes_[number] = node;
        node->classId = Wrapped(U32());
        if (++depth_ > MaximumDepth) {
            good_ = false;
        } else {
            Body(*node);
        }
        --depth_;
        return node;
    }

    void Clips(std::vector<TMUnlimiterMediaClip> *out) {
        const NodePointer node = Reference();
        if (node == nullptr) return;
        if (node->classId != ClipClass && node->classId != ClipGroupClass) {
            good_ = false;
            return;
        }
        *out = node->clips;
    }

    void Body(Node &node) {
        while (good_) {
            const std::uint32_t chunk = Wrapped(U32());
            if (chunk == NodeEnd) return;
            std::size_t next = 0u;
            if (Peek() == Skippable) {
                U32();
                const std::uint32_t bytes = U32();
                next = offset_ + bytes;
                if (!good_ || bytes > size_ - offset_) {
                    good_ = false;
                    return;
                }
                if (!Known(node, chunk)) {
                    offset_ = next;
                    continue;
                }
            }
            if (!Chunk(node, chunk)) good_ = false;
            if (next != 0u && offset_ != next) good_ = false;
        }
    }

    // Skippable chunks that say something here.
    static bool Known(const Node &node, std::uint32_t chunk) {
        return node.classId == TrackClass && chunk >= 0x03078002u &&
               chunk <= 0x03078004u;
    }

    template <class One>
    std::vector<NodePointer> List(One &&one) {
        std::vector<NodePointer> nodes;
        if (U32() != ListVersion) good_ = false;
        const std::uint32_t count = Count(4u);
        for (std::uint32_t index = 0u; index < count && good_; ++index) {
            nodes.push_back(Reference());
            if (nodes.back() != nullptr) one(*nodes.back());
        }
        return nodes;
    }

    // The times of the first and the last of a block's keys, of `words` more
    // words each.
    std::uint32_t Keys(TMUnlimiterMediaBlock &block, std::uint32_t words) {
        const std::uint32_t count = Count(4u * (words + 1u));
        for (std::uint32_t index = 0u; index < count && good_; ++index) {
            const float time = Real();
            if (index == 0u) block.start = time;
            block.end = time;
            Words(words);
        }
        return count;
    }
    void Times(TMUnlimiterMediaBlock &block) {
        block.start = Real();
        block.end = Real();
    }
    // Pictures and texts last as long as what moves them.
    void Effect(TMUnlimiterMediaBlock &block) {
        const NodePointer effect = Reference();
        if (effect == nullptr) return;
        block.start = effect->block.start;
        block.end = effect->block.end;
    }

    bool Chunk(Node &node, std::uint32_t chunk) {
        TMUnlimiterMediaBlock &block = node.block;
        switch (chunk) {
        // The groups' triggers are read with the race's clips.
        case 0x0307a000u:
        case 0x0307a001u:
        case 0x0307a002u:
        case 0x0307a003u: ClipGroup(node, chunk - 0x0307a000u); break;

        case 0x03079000u: Clip(node, false); break;
        case 0x03079001u:
        case 0x03079003u:
        case 0x03079005u: Clip(node, true); break;
        case 0x03079002u:
            Clip(node, true);
            Words(1u);
            break;
        case 0x03079004u: Reference(); break;
        case 0x03079007u: Words(1u); break;

        case 0x03078000u:
        case 0x03078001u: {
            node.track.name = Text();
            List([&](const Node &block_) {
                node.track.blocks.push_back(block_.block);
                node.track.blocks.back().type = TypeOf(block_.classId);
            });
            if (chunk == 0x03078001u) Words(1u);
            break;
        }
        case 0x03078002u: node.track.keepsPlaying = U32() != 0u; break;
        case 0x03078003u: Words(1u); break;
        case 0x03078004u:
            node.track.keepsPlaying = U32() != 0u;
            Words(1u);
            break;

        // What moves a picture or a text.
        case 0x07010001u: Keys(block, 6u); Words(1u); break;
        case 0x07010002u: Keys(block, 7u); Words(1u); break;
        case 0x07010004u: Keys(block, 11u); Words(3u); break;
        case 0x07010005u: Keys(block, 11u); Words(4u); break;

        case 0x03084003u:  // the game's camera
            Times(block);
            Name();
            Words(1u);
            break;
        case 0x030a1002u: Keys(block, 19u); break;  // a camera's path
        case 0x030a2005u: Keys(block, 23u); break;  // a camera
        case 0x030a4000u: Keys(block, 2u); break;   // a shaking camera
        case 0x030a5000u:
            Effect(block);
            File();
            break;
        case 0x030a6001u: Keys(block, 2u); break;  // music
        case 0x030a7003u: Words(4u); break;        // a sound
        case 0x030a7004u: {
            File();
            const std::uint32_t version = U32();
            Keys(block, version >= 1u ? 5u : 2u);
            break;
        }
        case 0x030a8001u:
            block.text = Text();
            Effect(block);
            break;
        case 0x030a8002u: Words(3u); break;
        case 0x030a9000u: Times(block); break;  // trails
        case 0x030ab000u:
            Keys(block, 1u);
            Words(4u);
            break;
        case 0x03080003u: Keys(block, 28u); break;  // colours
        case 0x03081001u: Keys(block, 3u); break;   // depth of field
        case 0x03082000u: Times(block); break;      // blur
        case 0x03083001u: Keys(block, 2u); break;   // bloom
        case 0x03085000u: Keys(block, 2u); break;   // time
        case 0x03024000u: Keys(block, 2u); break;   // stereo
        case 0x030e5000u:                           // a ghost
        case 0x030e5001u:
            Times(block);
            Reference();
            if (chunk == 0x030e5001u) Words(1u);
            break;
        case 0x03029000u:
        case 0x03029001u:
            Triangles(block);
            if (chunk == 0x03029001u) Words(7u);
            break;
        case 0x0307d001u: Times(block); break;  // the race's own displays
        case 0x24092000u: Words(1u); break;
        case 0x24092001u: Words(5u); break;
        case 0x24092002u: Words(1u); break;
        default: return Ghost(chunk);
        }
        return good_;
    }

    static std::uint32_t TypeOf(std::uint32_t classId) {
        switch (classId) {
        case ImageClass: return scripts::ClipBlockImage;
        case TextClass: return scripts::ClipBlockText;
        case FadeClass: return scripts::ClipBlockFade;
        case Triangles2dClass:
        case Triangles3dClass: return scripts::ClipBlockTriangles;
        default: return scripts::ClipBlockOther;
        }
    }

    void Clip(Node &node, bool named) {
        node.clips.assign(1u, {});
        TMUnlimiterMediaClip &clip = node.clips.front();
        List([&](const Node &track) { clip.tracks.push_back(track.track); });
        if (named) clip.name = Text();
    }

    void ClipGroup(Node &node, std::uint32_t version) {
        List([&](const Node &clip) {
            if (clip.clips.size() == 1u) {
                node.clips.push_back(clip.clips.front());
            } else {
                good_ = false;
            }
        });
        const std::uint32_t count = Count(12u);
        for (std::uint32_t index = 0u; index < count && good_; ++index) {
            if (version == 0u) {
                Words(3u);
                continue;
            }
            if (version <= 2u) Words(std::uint64_t{Count(12u)} * 3u);
            if (version >= 2u) Words(4u);
            if (version >= 3u) {
                Words(2u);
                Words(std::uint64_t{Count(12u)} * 3u);
            }
        }
    }

    void Triangles(TMUnlimiterMediaBlock &block) {
        const std::uint32_t keys = Count(4u);
        block.keyTimes.resize(keys);
        for (float &time : block.keyTimes) time = Real();
        if (!block.keyTimes.empty()) {
            block.start = block.keyTimes.front();
            block.end = block.keyTimes.back();
        }
        if (U32() != keys) good_ = false;
        const std::uint32_t count = U32();
        if (!good_ ||
            std::uint64_t{count} * keys > (size_ - offset_) / 12u) {
            good_ = false;
            return;
        }
        block.vertexCount = count;
        block.vertices.resize(std::size_t{count} * keys);
        for (GmVec3 &vertex : block.vertices) {
            vertex.x = Real();
            vertex.y = Real();
            vertex.z = Real();
        }
        block.colors.resize(std::size_t{Count(16u)} * 4u);
        for (float &color : block.colors) color = Real();
        Words(std::uint64_t{Count(12u)} * 3u);
    }

    // A recording inside a clip.
    bool Ghost(std::uint32_t chunk) {
        switch (chunk) {
        case 0x0303f005u:
            Words(1u);
            Skip(U32());
            break;
        case 0x0309200cu: Words(1u); break;
        case 0x0309200du:
            Name();
            Name();
            Name();
            Text();
            Words(4u);
            Text();
            break;
        case 0x0309200eu:
        case 0x03092010u:
        case 0x03092015u: Name(); break;
        case 0x0309200fu: Text(); break;
        case 0x03092012u: Words(5u); break;
        case 0x03092018u:
            Name();
            Name();
            Name();
            break;
        case 0x03092011u:
        case 0x03092019u: {
            if (U32() == 0u) break;
            Words(1u);
            const std::uint32_t names = Count(4u);
            for (std::uint32_t index = 0u; index < names && good_; ++index) {
                Name();
            }
            const std::uint32_t events = U32();
            Words(1u);
            Skip(std::uint64_t{events} * 9u);
            Text();
            Words(3u);
            Text();
            if (chunk == 0x03092019u) Words(1u);
            break;
        }
        default: return false;
        }
        return good_;
    }

    const std::uint8_t *body_;
    std::size_t size_;
    std::size_t offset_;
    const std::function<bool(std::uint32_t)> &isExternal_;
    std::map<std::uint32_t, NodePointer> nodes_;
    int depth_ = 0;
    bool good_ = true;
};

}  // namespace

bool ReadMediaTracker(
        const std::uint8_t *body, std::size_t size, std::size_t offset,
        const std::function<bool(std::uint32_t node)> &isExternal,
        MediaTrackerClips *out) {
    return offset <= size && Reader(body, size, offset, isExternal).Map(out);
}
