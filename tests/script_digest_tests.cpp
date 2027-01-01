// The digests of scripts' events (script_digest.h) beside the machine that runs
// their instructions: many small made-up events, each from several memories.
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "engine/scripts/script_digest_builder.h"
#include "engine/scripts/script_facts.h"
#include "engine/scripts/script_host.h"
#include "engine/scripts/script_image.h"
#include "engine/scripts/script_machine.h"

namespace {

using namespace forevervalidator::scripts;

constexpr std::uint32_t OwnWords = 12u, HostWords = 200u, StackWords = 2048u;
constexpr std::uint32_t FirstOwn = MemoryBase + ScriptMemory::HeaderWords * 4u;
constexpr std::uint32_t HostMemory = FirstOwn + OwnWords * 4u;
constexpr std::uint32_t Player = HostMemory + 640u;  // (a clip player)
constexpr std::uint32_t Race = ConstantBase + 4u;

// The words of a car's body and the contacts of its wheels.
struct Car {
    std::array<std::uint32_t, 157> body{};
    std::array<bool, 4> contact{};
    std::array<std::uint32_t, 4> damper{};
    std::array<float, 3> size{};
};

class FakeRace {
public:
    explicit FakeRace(Car &car) : car_(car) {}
    ScriptField Find(HostObject object, std::uint32_t offset) {
        ScriptField field;
        if (object == HostObject::Dyna && offset >= 448u && offset < 628u) {
            field = fields::Word(car_.body, offset - 448u, true);
        } else if (object == HostObject::Wheel) {
            const std::uint32_t wheel = offset >> HostIndexShift;
            offset &= (1u << HostIndexShift) - 1u;
            if (wheel < 4u && offset == 292u) field = fields::Flag(car_.contact[wheel], false);
            if (wheel < 4u && offset == 180u) field = fields::Word(car_.damper[wheel], 0u, false);
        }
        return field;
    }
    std::uint32_t WheelCount() const { return 4u; }
    std::uint32_t Setup() const { return 0u; }
    bool RunAction(std::uint32_t, std::uint32_t) { return false; }
    void UpdateBody(bool) {}
    geometry::Vector Gravity() const { return {}; }
    void SetGravity(const geometry::Vector &) {}
    geometry::Vector Size() const { return {}; }
    bool Block(bool) { return true; }
    ScriptWaypoint TriggerWaypoint(std::uint32_t) { return ScriptWaypoint::NotSimulated; }
    std::uint32_t TreeName(bool, std::uint32_t) const { return 0u; }
    void ChangeBlock(std::uint32_t) {}
    bool Respawn() { return false; }
    bool GiveUp() { return false; }
    bool Scale(const geometry::Vector &size) {
        if (size.x == 0.0f && size.y == 0.0f && size.z == 0.0f) return false;
        car_.size = {size.x, size.y, size.z};
        return true;
    }
    bool SetSpawnRotation(bool, const geometry::Matrix &) { return false; }
    bool SetSpawnPosition(bool, const geometry::Vector &) { return false; }

private:
    Car &car_;
};
using Host = ScriptHost<FakeRace>;
using Machine = ScriptMachine<Host>;

struct Outcome {
    ScriptResult result;
    bool unknown = false;
    std::uint32_t returned = 0u;
    std::vector<std::uint32_t> memory;
    Car car;
};

Outcome Run(const ScriptImage &image, bool digested, const std::vector<std::uint32_t> &memory,
            const Car &car, std::uint32_t given) {
    Outcome outcome{ScriptResult::Running, false, 0u, memory, car};
    ScriptProgram program = image.View();
    if (!digested) program.digestStarts = nullptr;
    std::vector<std::uint32_t> stack(StackWords, 0xa5a5a5a5u);
    ScriptFacts facts;
    facts.race = Race;
    facts.hostMemory = HostMemory;
    const ScriptMemory words(outcome.memory.data(), static_cast<std::uint32_t>(outcome.memory.size()), {});
    FakeRace race(outcome.car);
    Host host(program, facts, words, race);
    Machine machine(program, words, stack.data(), host);
    const std::uint32_t arguments[2] = {Race, given};
    outcome.result = machine.Run(0u, arguments, 2u);
    outcome.unknown = host.MetUnknown();
    outcome.returned = machine.Returned();
    return outcome;
}

bool Same(const Outcome &left, const Outcome &right, bool real) {
    if (left.result != right.result || left.unknown != right.unknown) return false;
    // (an attempt that met what is not simulated is none)
    if (left.result == ScriptResult::NotSimulated || left.unknown) return true;
    const auto number = [](std::uint32_t word) { return (word & 0x7fffffffu) > 0x7f800000u ? 0x7fc00000u : word; };
    const auto alike = [&](const std::uint32_t *some, const std::uint32_t *others, std::size_t count) {
        for (std::size_t index = 0u; index < count; ++index) {
            if (real ? number(some[index]) != number(others[index]) : some[index] != others[index]) return false;
        }
        return true;
    };
    std::array<std::uint32_t, 3> size{}, other{};
    std::memcpy(size.data(), left.car.size.data(), sizeof size);
    std::memcpy(other.data(), right.car.size.data(), sizeof other);
    return alike(&left.returned, &right.returned, 1u) && alike(left.memory.data(), right.memory.data(), left.memory.size()) &&
           alike(left.car.body.data(), right.car.body.data(), left.car.body.size()) && alike(size.data(), other.data(), size.size());
}

using Random = std::mt19937;
std::uint32_t Below(Random &random, std::uint32_t count) { return random() % count; }
std::uint32_t Number(Random &random, bool real) {
    static constexpr std::uint32_t reals[] = {0u, 0u, 0x3f800000u, 0xbf800000u, 0x80000000u, 0x40000000u, 0x3f000000u, 0x447a0000u};
    if (real) return reals[Below(random, sizeof reals / sizeof *reals)];
    static constexpr std::uint32_t some[] = {0u, 0u, 1u, 1u, 2u, 3u, 0xffffffffu, 0x100u, 0x80000000u, 0x7fffffffu,
                                             0x3f800000u, 0xbf800000u, 0x80000000u, 0x7fc00000u, 0x40000000u, 255u, 256u, 7u};
    return some[Below(random, sizeof some / sizeof *some)];
}

ScriptOp Make(Op code, int a = 0, int b = 0, int c = 0, std::uint32_t value = 0u, std::uint32_t second = 0u) {
    ScriptOp op;
    op.code = static_cast<std::uint16_t>(code);
    op.a = static_cast<std::int16_t>(a);
    op.b = static_cast<std::int16_t>(b);
    op.c = static_cast<std::int16_t>(c);
    op.value = value;
    op.second = second;
    return op;
}

ScriptImage Around(std::vector<ScriptOp> code) {
    ScriptImage image;
    image.code = std::move(code);
    ScriptFunction function;
    function.variableWords = 16u;
    function.argumentWords = 2u;
    function.stackWords = 64u;
    image.functions.push_back(function);
    image.constants.assign(16u, 0u);
    image.types.assign(4u, ScriptType{});
    image.types[1].kind = ScriptTypeKind::Host;
    image.types[2].kind = ScriptTypeKind::List;
    image.types[2].element = 0u;
    image.modules.assign(1u, ScriptModuleInfo{});
    image.mainModule = 0u;
    image.globalWords = OwnWords + HostWords;
    image.memoryWords = ScriptMemory::HeaderWords + image.globalWords + 64u;
    image.stackWords = StackWords;
    DigestScripts(image, {0u}, Race, OwnWords);
    return image;
}

// Variables 1 to 8 hold numbers, 9 an object, 10 to 12 a vector (its first
// word is the highest). The first argument is the race, the second a number.
constexpr int Numbers = 8, Object = 9, Vector = 12;

// real: with sums of reals and none of whole numbers. (Which of two that are no
// numbers a processor hands on is the compiler's choice.)
std::vector<ScriptOp> Event(Random &random, bool real) {
    std::vector<std::vector<ScriptOp>> parts;
    std::vector<ScriptOp> part;
    const auto variable = [&] { return 1 + static_cast<int>(Below(random, Numbers)); };
    const auto own = [&] { return FirstOwn + 4u * Below(random, OwnWords); };
    const auto call = [&](HostFunction function, int words, bool method, std::uint32_t type = 0u) {
        part.push_back(Make(Op::CALLSYS, words, method ? 1 : 0, 0, static_cast<std::uint32_t>(function), type));
    };
    for (int index = 1; index <= Numbers; ++index) {
        parts.push_back({Below(random, 3u) == 0u ? Make(Op::SetV4, index, 0, 0, Number(random, real))
                                                 : Make(Op::CpyGtoV4, index, 0, 0, own())});
    }
    parts.push_back({Make(Op::ClrVPtr, Object)});
    const std::uint32_t count = 6u + Below(random, 40u);
    std::vector<std::size_t> jumps;
    static constexpr Op tests[] = {Op::TZ, Op::TNZ, Op::TS, Op::TNS, Op::TP, Op::TNP};
    static constexpr Op leaps[] = {Op::JZ, Op::JNZ, Op::JS, Op::JNS, Op::JP, Op::JNP, Op::JLowZ, Op::JLowNZ};
    static constexpr Op works[2][8] = {{Op::ADDi, Op::SUBi, Op::MULi, Op::BAND, Op::BOR, Op::BXOR, Op::DIVi, Op::MODi},
                                       {Op::ADDf, Op::SUBf, Op::MULf, Op::DIVf, Op::ADDf, Op::SUBf, Op::MULf, Op::DIVf}};
    static constexpr Op values[2][3] = {{Op::ADDIi, Op::SUBIi, Op::MULIi}, {Op::ADDIf, Op::SUBIf, Op::MULIf}};
    static constexpr Op alone[2][4] = {{Op::NOT, Op::NEGi, Op::IncVi, Op::DecVi}, {Op::NOT, Op::NEGf, Op::NEGf, Op::iTOf}};
    for (std::uint32_t index = 0u; index < count; ++index) {
        part.clear();
        const auto compare = [&] {
            const Op with[] = {Op::CMPi, Op::CMPu, Op::CMPf};
            const Op to[] = {Op::CMPIi, Op::CMPIi, Op::CMPIu, Op::CMPIf};
            if (Below(random, 3u) == 0u) part.push_back(Make(with[Below(random, 3u)], variable(), variable()));
            else part.push_back(Make(to[Below(random, 4u)], variable(), 0, 0, Below(random, 2u) ? 0u : Number(random, real)));
        };
        switch (Below(random, 20u)) {
        case 0: part.push_back(Make(Op::SetV4, variable(), 0, 0, Number(random, real))); break;
        case 1: part.push_back(Make(Op::CpyGtoV4, variable(), 0, 0, own())); break;
        case 2:
        case 3: part.push_back(Make(Op::CpyVtoG4, variable(), 0, 0, own())); break;
        case 4: {
            const Op how = works[real][Below(random, 8u)];
            const int by = variable();
            // (by a number that may be 0 has no digest)
            const bool divides = how == Op::DIVf || how == Op::DIVi || how == Op::MODi;
            if (divides && Below(random, 8u) != 0u) part.push_back(Make(Op::SetV4, by, 0, 0, real ? 0x40000000u : 3u));
            part.push_back(Make(how, variable(), variable(), by));
            break;
        }
        case 5: part.push_back(Make(values[real][Below(random, 3u)], variable(), variable(), 0, Number(random, real))); break;
        case 6: part.push_back(Make(alone[real][Below(random, 4u)], variable())); break;
        case 7:
            compare();
            part.push_back(Make(tests[Below(random, 6u)]));
            part.push_back(Make(Op::CpyRtoV4, variable()));
            break;
        case 8:
        case 9:
        case 10:
            if (Below(random, 4u) == 0u) part.push_back(Make(Op::CpyVtoR4, variable()));
            else compare();
            if (Below(random, 3u) == 0u) part.push_back(Make(tests[Below(random, 6u)]));
            part.push_back(Make(leaps[Below(random, 8u)]));
            jumps.push_back(parts.size());
            break;
        case 11: {  // a byte or a word behind a pointer
            const std::uint32_t at = own();
            const bool byte = Below(random, 2u) != 0u;
            part.push_back(Make(Op::LDG, 0, 0, 0, byte ? at + Below(random, 4u) : at));
            if (Below(random, 2u) != 0u) part.push_back(Make(byte ? Op::RDR1 : Op::RDR4, variable()));
            else part.push_back(Make(byte ? Op::WRTV1 : Op::WRTV4, variable()));
            break;
        }
        case 12:
            part.push_back(Make(Op::LDG, 0, 0, 0, own()));
            part.push_back(Make(Below(random, 2u) ? Op::INCi : Op::DECi));
            break;
        case 13: {  // a wheel, or none
            part.push_back(Make(Op::PshC4, 0, 0, 0, Below(random, 5u)));
            part.push_back(Make(Op::PshC4, 0, 0, 0, HostAddress(HostObject::Car)));
            call(HostFunction::VehicleCarGetWheel, 2, true);
            part.push_back(Make(Op::STOREOBJ, Object));
            part.push_back(Make(Op::PshVPtr, Object));
            part.push_back(Make(Op::ADDSi, 180));
            part.push_back(Make(Op::ADDSi, 112));
            part.push_back(Make(Op::PopRPtr));
            part.push_back(Make(Op::RDR1, variable()));
            break;
        }
        case 14:
        case 15: {  // the body's words
            part.push_back(Make(Op::PshC4, 0, 0, 0, HostAddress(HostObject::Dyna)));
            part.push_back(Make(Op::ADDSi, 448 + 52 + 4 * static_cast<int>(Below(random, 4u))));
            part.push_back(Make(Op::PopRPtr));
            part.push_back(Make(Below(random, 2u) ? Op::RDR4 : Op::WRTV4, variable()));
            break;
        }
        case 16: {
            part.push_back(Make(Op::PshC4, 0, 0, 0, real ? 0x447a0000u : Below(random, 3u)));
            part.push_back(Make(Op::PshC4, 0, 0, 0, real ? 0xc47a0000u : 0u));
            call(real ? HostFunction::MathRandFloatFloat : HostFunction::MathRandUintUint, 2, false);
            part.push_back(Make(Op::CpyRtoV4, variable()));
            break;
        }
        case 17: {  // a clip
            part.push_back(Make(Op::PshV4, variable()));
            part.push_back(Make(Op::PshC4, 0, 0, 0, Player));
            call(HostFunction::ClipPlayerPlay, 2, true);
            break;
        }
        case 18: {  // the car's size
            for (int word = 0; word < 3; ++word) part.push_back(Make(Op::PshV4, variable()));
            part.push_back(Make(Op::PSF, Vector));
            call(HostFunction::Vec3CreateOfFloatFloatFloat, 4, true);
            part.push_back(Make(Op::VAR, Vector));
            part.push_back(Make(Op::PshC4, 0, 0, 0, HostAddress(HostObject::Player)));
            part.push_back(Make(Op::GETREF, 1));
            call(HostFunction::PlayerScaleVehicle, 2, true);
            break;
        }
        default: {  // one of a list, whose numbers lie behind the host's
            part.push_back(Make(Op::PshV4, Below(random, 2u) ? -1 : variable()));
            part.push_back(Make(Op::PshC4, 0, 0, 0, HostMemory + 720u));
            call(HostFunction::ListIndex, 2, true, 2u);
            part.push_back(Make(Op::RDR4, variable()));
            break;
        }
        }
        parts.push_back(part);
    }
    parts.push_back({Make(Op::CpyVtoR4, variable())});
    parts.push_back({Make(Op::RET)});
    std::vector<std::uint32_t> begins;
    std::uint32_t at = 0u;
    for (const auto &one : parts) {
        begins.push_back(at);
        at += static_cast<std::uint32_t>(one.size());
    }
    for (const std::size_t from : jumps) {
        const std::size_t left = parts.size() - from - 1u;
        parts[from].back().value = begins[from + 1u + Below(random, static_cast<std::uint32_t>(std::min<std::size_t>(left, 8u)))];
    }
    std::vector<ScriptOp> code;
    for (const auto &one : parts) code.insert(code.end(), one.begin(), one.end());
    return code;
}

// Runs an event from several memories. The number of differences.
int Compare(const ScriptImage &image, Random &random, const std::string &name, bool real) {
    int wrong = 0;
    for (int turn = 0; turn < 24; ++turn) {
        std::vector<std::uint32_t> memory(image.memoryWords, 0u);
        memory[ScriptMemory::HeapTop] = ScriptMemory::HeaderWords + image.globalWords;
        memory[ScriptMemory::DrawCount] = random() % 1000u;
        const std::size_t own = ScriptMemory::HeaderWords, list = own + OwnWords + 180u;
        for (std::uint32_t index = 0u; index < OwnWords; ++index) memory[own + index] = Number(random, real);
        memory[list] = 3u;
        memory[list + 1u] = HostMemory + 720u + 8u;
        for (std::uint32_t index = 0u; index < 3u; ++index) memory[list + 2u + index] = Number(random, real);
        Car car;
        for (std::uint32_t &word : car.body) word = Number(random, real);
        for (bool &contact : car.contact) contact = random() % 2u != 0u;
        for (std::uint32_t &word : car.damper) word = Number(random, real);
        const std::uint32_t given = random() % 4u;
        const Outcome machine = Run(image, false, memory, car, given), digest = Run(image, true, memory, car, given);
        if (!Same(machine, digest, real)) {
            if (wrong++ == 0) {
                std::printf("%s, memory %d: not the same: results %d %d, returned %x %x", name.c_str(), turn, static_cast<int>(machine.result),
                            static_cast<int>(digest.result), machine.returned, digest.returned);
                for (std::size_t index = 0u; index < memory.size(); ++index) {
                    if (machine.memory[index] != digest.memory[index]) std::printf(", word %zu %x %x", index, machine.memory[index], digest.memory[index]);
                }
                for (std::size_t index = 0u; index < car.body.size(); ++index) {
                    if (machine.car.body[index] != digest.car.body[index]) std::printf(", body %zu %x %x", index, machine.car.body[index], digest.car.body[index]);
                }
                std::printf("\n");
            }
        }
    }
    return wrong;
}

}  // namespace

int main() {
    int wrong = 0;
    // (w & 1) > 0 and its other way, where w & 1 is 0 and not 1
    {
        Random random(1u);
        for (const Op leap : {Op::JP, Op::JNP, Op::JZ, Op::JNZ, Op::JS, Op::JNS}) {
            const ScriptImage image = Around({Make(Op::CpyGtoV4, 1, 0, 0, FirstOwn), Make(Op::SetV4, 2, 0, 0, 1u), Make(Op::BAND, 3, 1, 2),
                                              Make(Op::CMPIi, 3, 0, 0, 0u), Make(leap, 0, 0, 0, 7u),
                                              Make(Op::ADDIi, 4, 3, 0, 5u), Make(Op::CpyVtoG4, 4, 0, 0, FirstOwn + 4u),
                                              Make(Op::CpyVtoG4, 3, 0, 0, FirstOwn + 8u), Make(Op::CpyVtoR4, 3), Make(Op::RET)});
            wrong += Compare(image, random, "a bit beside 0", false);
            if (image.digestStarts.empty() || image.digestStarts[0] == 0u) {
                std::printf("a bit beside 0: no digest\n");
                ++wrong;
            }
        }
    }
    int digested = 0, whole = 0, events = 0;
    for (std::uint32_t seed = 1u; seed <= 20000u; ++seed, ++events) {
        Random random(seed);
        const ScriptImage image = Around(Event(random, seed % 2u != 0u));
        if (!image.digestStarts.empty() && image.digestStarts[0] != 0u) {
            ++digested;
            bool all = true;
            for (std::size_t index = image.digestStarts[0]; index < image.digest.size(); ++index) {
                all = all && image.digest[index].what != ScriptDigestOp::What::GiveUp;
            }
            whole += all ? 1 : 0;
        }
        const int now = Compare(image, random, "event " + std::to_string(seed), seed % 2u != 0u);
        wrong += now;
        if (wrong > 200) break;
    }
    std::printf("%d events, %d with a digest, %d of these never give up, %d differences\n", events, digested, whole, wrong);
    // (so that the digests are what is tested)
    return wrong == 0 && digested * 5 > events ? 0 : 1;
}
