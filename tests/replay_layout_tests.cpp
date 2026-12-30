// The layouts in which game versions saved replays: each is made here from one replay of game 2.11.26 and must
// give the same inputs.
#include "format/replay/replay_file.h"

#include "format/compression/lzo1x.h"

#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>
#include <vector>

namespace {

using namespace forevervalidator;
using Bytes = std::vector<std::uint8_t>;

constexpr std::uint32_t kFacade = 0xfacade01u;
constexpr std::uint32_t kGhosts = 0x03093014u;
constexpr std::uint32_t kInputs = 0x03092019u;

bool Check(bool condition, const std::string &message) {
    if (!condition) std::cerr << message << '\n';
    return condition;
}

std::uint32_t U32(const Bytes &bytes, std::size_t at) {
    std::uint32_t value = 0u;
    std::memcpy(&value, bytes.data() + at, sizeof(value));
    return value;
}

void Append(Bytes &bytes, std::uint32_t value) {
    const auto *data = reinterpret_cast<const std::uint8_t *>(&value);
    bytes.insert(bytes.end(), data, data + sizeof(value));
}

std::size_t Find(const Bytes &bytes, std::uint32_t value, std::size_t from = 0u) {
    for (std::size_t at = from; at + 4u <= bytes.size(); ++at) {
        if (U32(bytes, at) == value) return at;
    }
    return bytes.size();
}

struct Parts {
    Bytes header;   // up to the body's sizes
    Bytes body;
};

bool Open(const Bytes &file, Parts *out) {
    const std::size_t sizes = 17u + U32(file, 13u) + 8u;
    out->header.assign(file.begin(), file.begin() + static_cast<std::ptrdiff_t>(sizes));
    out->body.resize(U32(file, sizes));
    std::size_t size = out->body.size();
    return lzo1x_decompress_safe(file.data() + sizes + 8u, U32(file, sizes + 4u), out->body.data(), &size) == 0 &&
           size == out->body.size();
}

// The body as one run of literals: valid LZO1X that needs no compressor.
Bytes Pack(const Parts &parts) {
    Bytes packed{0u};
    std::size_t rest = parts.body.size() - 18u;
    for (; rest > 255u; rest -= 255u) packed.push_back(0u);
    packed.push_back(static_cast<std::uint8_t>(rest));
    packed.insert(packed.end(), parts.body.begin(), parts.body.end());
    packed.insert(packed.end(), {0x11u, 0u, 0u});
    Bytes file = parts.header;
    Append(file, static_cast<std::uint32_t>(parts.body.size()));
    Append(file, static_cast<std::uint32_t>(packed.size()));
    file.insert(file.end(), packed.begin(), packed.end());
    return file;
}

ReplayFileReadError Read(const Bytes &file, ReplayFile *out) {
    return ReadReplayBytes(file.data(), file.size(), out);
}

bool Same(const ReplayInputEvent &a, const ReplayInputEvent &b) {
    return a.timeMs == b.timeMs && a.action == b.action && a.value.Kind() == b.value.Kind() &&
           a.value.IsActive() == b.value.IsActive() && a.value.AnalogValue() == b.value.AnalogValue();
}

bool SameInputs(const Bytes &file, const ReplayFile &expected, const std::string &what) {
    ReplayFile replay;
    const auto error = Read(file, &replay);
    if (!Check(error == ReplayFileReadError::Success, what + ": " + ReplayFileReadErrorName(error))) return false;
    const auto &a = replay.InputTimeline().Events();
    const auto &b = expected.InputTimeline().Events();
    bool same = a.size() == b.size() && !b.empty();
    for (std::size_t i = 0u; same && i < a.size(); ++i) same = Same(a[i], b[i]);
    return Check(same, what + ": other inputs");
}

}  // namespace

int main(int argc, char **argv) {
    if (argc != 2) return 2;
    std::ifstream stream(argv[1], std::ios::binary);
    const Bytes file{std::istreambuf_iterator<char>(stream), {}};
    Parts parts;
    ReplayFile expected;
    if (!Check(file.size() > 100u && Open(file, &parts), "the replay could not be opened") ||
        !Check(Read(file, &expected) == ReplayFileReadError::Success, "the replay could not be read"))
        return 1;
    const std::size_t ghosts = Find(parts.body, kGhosts);
    const std::size_t inputs = Find(parts.body, kInputs, ghosts);
    const std::size_t facade = Find(parts.body, kFacade, inputs);
    if (!Check(facade < parts.body.size() && U32(parts.body, ghosts + 8u) == 1u, "not the replay this test knows"))
        return 1;
    const auto at = [&](std::size_t offset) { return parts.body.begin() + static_cast<std::ptrdiff_t>(offset); };

    bool okay = SameInputs(Pack(parts), expected, "the same replay packed again");

    // Marked 'E' where most have 'R' (United's stunt medals)
    Parts marked = parts;
    marked.header[8] = 'E';
    okay &= SameInputs(Pack(marked), expected, "a replay marked E");
    marked.header[8] = 'X';
    ReplayFile ignored;
    okay &= Check(Read(Pack(marked), &ignored) == ReplayFileReadError::InvalidContainer, "an unknown mark was accepted");

    // Game 2.11.4: a null reference to events and a chunk without a body before the ghosts
    for (const std::uint32_t node : {0xffffffffu, 1u}) {
        Parts events = parts;
        Bytes chunks;
        for (const std::uint32_t value : {0x0309300eu, node, 0x03093011u}) Append(chunks, value);
        events.body.insert(events.body.begin() + static_cast<std::ptrdiff_t>(ghosts), chunks.begin(), chunks.end());
        if (node == 0xffffffffu) okay &= SameInputs(Pack(events), expected, "a replay of game 2.11.4");
        else okay &= Check(Read(Pack(events), &ignored) == ReplayFileReadError::MissingGhostBuffer,
                           "events that cannot be read were skipped");
    }

    // TMr.6 (before Forever): several ghosts, the first one the run
    Parts old = parts;
    old.body.assign(parts.body.begin(), at(ghosts));
    for (const std::uint32_t value : {0x2403f004u, 6u, 10u, 2u, 1u, 0x2401b000u}) Append(old.body, value);
    old.body.insert(old.body.end(), at(ghosts + 20u), at(facade + 4u));
    Append(old.body, 2u);
    Append(old.body, 0x2401b000u);
    old.body.insert(old.body.end(), at(ghosts + 20u), at(facade + 4u));
    Append(old.body, kFacade);
    okay &= SameInputs(Pack(old), expected, "a TMr.6 replay with two ghosts");

    // A replay without inputs says so; a damaged one does not claim it
    Parts without = parts;
    without.body.erase(without.body.begin() + static_cast<std::ptrdiff_t>(inputs),
                       without.body.begin() + static_cast<std::ptrdiff_t>(facade));
    okay &= Check(Read(Pack(without), &ignored) == ReplayFileReadError::NoRecordedInputs,
                  "a replay without inputs is not told from a damaged one");
    Parts damaged = parts;
    damaged.body.resize(inputs + 8u);
    okay &= Check(Read(Pack(damaged), &ignored) == ReplayFileReadError::MissingInputStream,
                  "a damaged replay is said to have no inputs");
    return okay ? 0 : 1;
}
