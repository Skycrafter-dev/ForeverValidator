#ifndef TMNF_RACE_CLIP_SCRIPT_H
#define TMNF_RACE_CLIP_SCRIPT_H

#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#include "engine/core/gm_types.h"

#if defined(__CUDACC__) || defined(__HIPCC__)
#define FV_CLIP_SCRIPT_HD __host__ __device__
#else
#define FV_CLIP_SCRIPT_HD
#endif

// The scripts that a clip of a TMUnlimiter 1.3 map can run, the same code for
// every engine. They are byte code of the mod's own: variables, assignments,
// conditions and calls of the mod's functions, which it knows by number.
// Version 2.0's scripts have nothing to do with them (engine/scripts).

namespace race_clip_scripts {

enum Instruction : std::uint32_t {
    Declare = 0x10u,          // type, value
    DeclareFromCall = 0x11u,  // type, function, arguments
    Call = 0x12u,             // function, arguments
    IfValues = 0x13u,         // comparison, value, value
    Assign = 0x14u,           // assignment, variable, value
    EndBlock = 0x15u,         // how many variables go
    Return = 0x16u,
    AssignFromCall = 0x17u,  // assignment, variable, function, arguments
    IfCalls = 0x18u,  // comparison, then twice 0, value or 1, function, arguments
};

// How a value is written. Numbers of four bytes have the high one first.
enum Operand : std::uint32_t {
    Byte = 0u,
    Integer = 1u,
    Real = 2u,
    Variable = 4u,  // Byte or Integer, then the variable's number
};

enum Type : std::uint32_t { Int = 0u, Float = 1u, NoType = 2u };

enum Function : std::uint32_t {
    CarX = 0u, CarY = 1u, CarZ = 2u,
    RunEffects = 11u,  // of the clip with a number
    DisplaySpeed = 12u,
    DisplayDistance = 13u,
    MouseX = 21u, MouseY = 22u,
    RoundValue = 45u, Floor = 46u, Ceiling = 47u, Absolute = 48u,
    SetSpeedX = 56u, SetSpeedY = 57u, SetSpeedZ = 58u,
    SpeedX = 59u, SpeedY = 60u, SpeedZ = 61u,
    SetSpinX = 62u, SetSpinY = 63u, SetSpinZ = 64u,
    SpinX = 65u, SpinY = 66u, SpinZ = 67u,
    SetPositionX = 68u, SetPositionY = 69u, SetPositionZ = 70u,
    OwnClip = 86u,
};

inline constexpr std::uint32_t MaximumVariables = 16u;
inline constexpr std::uint32_t MaximumBytes = 4096u;

// How many arguments a function that is simulated has, NotSimulated for the
// others. No script here has a function with more than one.
inline constexpr std::uint32_t NotSimulated = 0xffffffffu;
FV_CLIP_SCRIPT_HD inline std::uint32_t ArgumentCount(std::uint32_t function) {
    if (function <= CarZ || function == DisplaySpeed ||
        function == DisplayDistance || function == MouseX ||
        function == MouseY || (function >= SpeedX && function <= SpeedZ) ||
        (function >= SpinX && function <= SpinZ) || function == OwnClip) {
        return 0u;
    }
    if (function == RunEffects ||
        (function >= RoundValue && function <= Absolute) ||
        (function >= SetSpeedX && function <= SetSpeedZ) ||
        (function >= SetSpinX && function <= SetSpinZ) ||
        (function >= SetPositionX && function <= SetPositionZ)) {
        return 1u;
    }
    return NotSimulated;
}

struct Value {
    std::uint32_t type = NoType;
    std::int32_t integer = 0;
    float real = 0.0f;
};

FV_CLIP_SCRIPT_HD inline Value OfInt(std::int32_t value) {
    Value result;
    result.type = Int;
    result.integer = value;
    return result;
}

FV_CLIP_SCRIPT_HD inline Value OfReal(float value) {
    Value result;
    result.type = Float;
    result.real = value;
    return result;
}

// Toward 0; the low half of 64 bits outside of 32, as the mod's compiler does.
FV_CLIP_SCRIPT_HD inline std::int32_t Truncate(double value) {
    if (!(std::fabs(value) < 9.2e18)) return 0;
    return static_cast<std::int32_t>(static_cast<std::uint32_t>(
            static_cast<std::uint64_t>(static_cast<std::int64_t>(value))));
}

FV_CLIP_SCRIPT_HD inline double NumberOf(const Value &value) {
    return value.type == Float ? static_cast<double>(value.real)
                               : static_cast<double>(value.integer);
}

FV_CLIP_SCRIPT_HD inline bool Compare(const Value &a, const Value &b,
                                      std::uint32_t comparison) {
    if (a.type == NoType || b.type == NoType) return false;
    const double first = NumberOf(a);
    const double second = NumberOf(b);
    switch (comparison) {
    case 0u: return first == second;
    case 1u: return first != second;
    case 2u: return first > second;
    case 3u: return first < second;
    case 4u: return first >= second;
    case 5u: return first <= second;
    default: return false;
    }
}

// False when the mod ends the script with an error there.
FV_CLIP_SCRIPT_HD inline bool AssignValue(Value &to, const Value &from,
                                          std::uint32_t assignment) {
    if (to.type == NoType || from.type == NoType) return false;
    if (to.type == Int && from.type == Int) {
        const auto a = static_cast<std::uint32_t>(to.integer);
        const auto b = static_cast<std::uint32_t>(from.integer);
        switch (assignment) {
        case 0u: to.integer = from.integer; return true;
        case 1u: to.integer = static_cast<std::int32_t>(a + b); return true;
        case 2u: to.integer = static_cast<std::int32_t>(a - b); return true;
        case 3u: to.integer = static_cast<std::int32_t>(a * b); return true;
        case 4u:
        case 5u:
            // The game itself ends at a division by 0.
            if (from.integer == 0 || (from.integer == -1 && a == 0x80000000u)) {
                return false;
            }
            to.integer = assignment == 4u ? to.integer / from.integer
                                          : to.integer % from.integer;
            return true;
        default: return false;
        }
    }
    const double a = NumberOf(to);
    const double b = NumberOf(from);
    double result = 0.0;
    switch (assignment) {
    case 0u: result = b; break;
    case 1u: result = a + b; break;
    case 2u: result = a - b; break;
    case 3u: result = a * b; break;
    case 4u: result = a / b; break;
    default: return false;
    }
    const auto rounded = static_cast<float>(result);
    if (to.type == Float) {
        to.real = rounded;
    } else {
        to.integer = Truncate(static_cast<double>(rounded));
    }
    return true;
}

// Goes through a script byte by byte; behind its end there is nothing but 0.
struct Reader {
    const std::uint8_t *bytes = nullptr;
    std::uint32_t size = 0u;
    std::uint32_t at = 0u;
    bool good = true;

    FV_CLIP_SCRIPT_HD std::uint32_t Next() {
        if (at >= size) {
            good = false;
            return 0u;
        }
        return bytes[at++];
    }
    FV_CLIP_SCRIPT_HD std::uint32_t Word() {
        std::uint32_t word = 0u;
        for (int index = 0; index < 4; ++index) word = word << 8u | Next();
        return word;
    }
    FV_CLIP_SCRIPT_HD std::uint32_t Number() {
        const std::uint32_t written = Next();
        if (written == Byte) return Next();
        if (written == Integer) return Word();
        good = false;
        return 0u;
    }
    FV_CLIP_SCRIPT_HD Value Constant(std::uint32_t written) {
        if (written == Byte) {
            const std::uint32_t byte = Next();
            return OfInt(static_cast<std::int32_t>(byte) -
                         (byte >= 0x80u ? 0x100 : 0));
        }
        if (written == Integer) {
            return OfInt(static_cast<std::int32_t>(Word()));
        }
        if (written == Real) {
            const std::uint32_t word = Word();
            float value = 0.0f;
            // (not std::memcpy, which cards have no version of on Windows)
            memcpy(&value, &word, sizeof(value));
            return OfReal(value);
        }
        good = false;
        return {};
    }
};

// What a script does in the game. `Host` has Get(function), for those without
// an argument, and Do(function, argument), for those that give nothing back.
template <class Host>
class Machine {
public:
    FV_CLIP_SCRIPT_HD Machine(const std::uint8_t *bytes, std::uint32_t size,
                              Host &host)
        : host_(host) {
        reader_.bytes = bytes;
        reader_.size = size;
    }

    // Until its end, or to where the mod would stop it with an error.
    FV_CLIP_SCRIPT_HD void Run() {
        std::uint32_t skipped = 0u;
        while (reader_.good && reader_.at < reader_.size) {
            const std::uint32_t instruction = reader_.Next();
            if (skipped != 0u) {
                Skip(instruction, skipped);
            } else if (!Step(instruction, skipped)) {
                return;
            }
        }
    }

private:
    FV_CLIP_SCRIPT_HD Value *VariableAt(std::uint32_t number) {
        if (number >= count_) {
            reader_.good = false;
            return nullptr;
        }
        return &variables_[number];
    }

    FV_CLIP_SCRIPT_HD Value ReadValue() {
        const std::uint32_t written = reader_.Next();
        if (written != Variable) return reader_.Constant(written);
        const Value *variable = VariableAt(reader_.Number());
        return variable != nullptr ? *variable : Value{};
    }

    FV_CLIP_SCRIPT_HD Value *ReadVariable() {
        if (reader_.Next() != Variable) {
            reader_.good = false;
            return nullptr;
        }
        return VariableAt(reader_.Number());
    }

    FV_CLIP_SCRIPT_HD Value Result() {
        const std::uint32_t function = reader_.Next();
        const std::uint32_t arguments = ArgumentCount(function);
        if (arguments == NotSimulated) {
            reader_.good = false;
            return {};
        }
        if (arguments == 0u) return host_.Get(function);
        const Value argument = ReadValue();
        if (!reader_.good) return {};
        const auto value = static_cast<float>(NumberOf(argument));
        switch (function) {
        case Absolute:
            return argument.type == Float ? OfReal(std::fabs(argument.real))
                   : argument.integer < 0
                           ? OfInt(static_cast<std::int32_t>(
                                     0u - static_cast<std::uint32_t>(
                                                  argument.integer)))
                           : argument;
        case Floor: return OfInt(Truncate(std::floor(value)));
        case Ceiling: return OfInt(Truncate(std::ceil(value)));
        case RoundValue: {
            const float below = std::floor(value);
            return OfInt(Truncate(std::fabs(below - value) < 0.5f
                                          ? below
                                          : std::ceil(value)));
        }
        default: host_.Do(function, argument); return {};
        }
    }

    FV_CLIP_SCRIPT_HD Value Side() {
        const std::uint32_t kind = reader_.Next();
        if (kind == 0u) return ReadValue();
        if (kind == 1u) return Result();
        reader_.good = false;
        return {};
    }

    FV_CLIP_SCRIPT_HD bool Step(std::uint32_t instruction,
                                std::uint32_t &skipped) {
        switch (instruction) {
        case Declare:
        case DeclareFromCall: {
            Value made;
            made.type = reader_.Next();
            if (made.type > Float || count_ == MaximumVariables) return false;
            const Value value =
                    instruction == Declare ? ReadValue() : Result();
            if (!reader_.good || !AssignValue(made, value, 0u)) return false;
            variables_[count_++] = made;
            return true;
        }
        case Call: static_cast<void>(Result()); return reader_.good;
        case IfValues:
        case IfCalls: {
            const std::uint32_t comparison = reader_.Next();
            const Value first =
                    instruction == IfValues ? ReadValue() : Side();
            const Value second =
                    instruction == IfValues ? ReadValue() : Side();
            if (!Compare(first, second, comparison)) skipped = 1u;
            return reader_.good;
        }
        case Assign:
        case AssignFromCall: {
            const std::uint32_t assignment = reader_.Next();
            Value *variable = ReadVariable();
            if (variable == nullptr) return false;
            const Value value = instruction == Assign ? ReadValue() : Result();
            return reader_.good && AssignValue(*variable, value, assignment);
        }
        case EndBlock: {
            // The mod counts on while the list gets shorter, so of several it
            // forgets every other one.
            const std::uint32_t going = reader_.Next();
            for (std::uint32_t gone = 0u; gone < going; ++gone) {
                if (gone >= count_) return false;
                for (std::uint32_t index = count_ - gone - 1u;
                     index + 1u < count_; ++index) {
                    variables_[index] = variables_[index + 1u];
                }
                --count_;
            }
            return true;
        }
        case Return: return false;
        default: return true;
        }
    }

    // In a block whose condition does not hold.
    FV_CLIP_SCRIPT_HD void Skip(std::uint32_t instruction,
                                std::uint32_t &skipped) {
        switch (instruction) {
        case Declare:
            reader_.Next();
            SkipValue();
            break;
        case DeclareFromCall:
            reader_.Next();
            SkipCall();
            break;
        case Call: SkipCall(); break;
        case IfValues:
        case Assign:
            reader_.Next();
            SkipValue();
            SkipValue();
            if (instruction == IfValues) ++skipped;
            break;
        case EndBlock:
            reader_.Next();
            --skipped;
            break;
        case AssignFromCall:
            // The mod takes the variable for a type here and loses its way.
            reader_.good = false;
            break;
        case IfCalls:
            // It also forgets to count this one.
            reader_.Next();
            for (int side = 0; side < 2; ++side) {
                if (reader_.Next() == 0u) {
                    SkipValue();
                } else {
                    SkipCall();
                }
            }
            break;
        default: break;
        }
    }

    FV_CLIP_SCRIPT_HD void SkipValue() {
        const std::uint32_t written = reader_.Next();
        if (written == Variable) {
            static_cast<void>(reader_.Number());
        } else {
            static_cast<void>(reader_.Constant(written));
        }
    }

    FV_CLIP_SCRIPT_HD void SkipCall() {
        const std::uint32_t arguments = ArgumentCount(reader_.Next());
        if (arguments == NotSimulated) {
            reader_.good = false;
        } else if (arguments != 0u) {
            SkipValue();
        }
    }

    Reader reader_{};
    Host &host_;
    Value variables_[MaximumVariables]{};
    std::uint32_t count_ = 0u;
};

}  // namespace race_clip_scripts

enum class ClipScriptSupport {
    Simulated,
    // Simulated with a guess for what a recording does not tell: the pictures
    // that the player's game drew, or the mouse.
    DependsOnPlayer,
    NotSimulated,  // something in it is not
};
ClipScriptSupport CheckClipScript(const std::vector<std::uint8_t> &script);

// Whether RaceClipProgress::distance is needed for it.
bool ClipScriptAsksForDistance(const std::vector<std::uint8_t> &script);

#endif
