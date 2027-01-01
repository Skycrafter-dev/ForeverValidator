#ifndef FOREVERVALIDATOR_ENGINE_SCRIPTS_SCRIPT_DIGEST_H
#define FOREVERVALIDATOR_ENGINE_SCRIPTS_SCRIPT_DIGEST_H

#include <cstdint>

#include "engine/scripts/script_math.h"
#include "engine/scripts/script_program.h"

// What an event of a script comes to, worked out before the race: most of an
// event's instructions move words to and fro on the stack and walk to places
// that never change. What is left is a few words that it looks at, what it
// makes of them, where it parts, and what it writes at its end. So nothing is
// written before the end is sure, and an event that comes to something that is
// not here starts again from its beginning as an ordinary one.
namespace forevervalidator::scripts {

struct alignas(16) ScriptDigestOp {
    enum class What : std::uint8_t {
        GiveUp,
        End,     // x: what the function returns
        Go,      // on at "other"
        Value,   // to = value
        Given,   // to = the event's argument number "value"
        Memory,  // to = the word number "value" of the race's memory
        Look,    // to = what is at x + value: of a word (how 4) or a byte (1)
        Work,    // to = x how y
        Draw,    // to = a random number from x to y; how 1: of reals
        Part,    // on at "other" if x against y is not one of how
        Write,   // the word number "value" of the memory = x; how 1: its byte
        Store,   // the word at "value", which is the game's = x
        Play,    // the clip player x plays the clip y
        Scale,   // the car's size = x, y and what is at "to"
    };
    enum Work : std::uint8_t {
        Add, Subtract, Times, And, Or, Xor, AddReal, SubtractReal, TimesReal,
        RealOfWhole, Against,
        // (by a constant that is neither 0 nor -1)
        Quotient, Remainder, QuotientReal,
    };
    // How two words are compared; below it the results that count.
    enum Order : std::uint8_t { Whole = 0u, Unsigned = 8u, Real = 16u };
    enum Result : std::uint8_t { Less = 1u, Same = 2u, More = 4u };
    static constexpr std::uint32_t Places = 32u;
    static constexpr std::uint32_t MostSteps = 4096u;
    static constexpr std::uint32_t Wheels = 4u;  // a car with others has no digest
    static constexpr std::uint8_t Constant = 0xffu;  // x: in other, y: in value

    What what = What::GiveUp;
    std::uint8_t how = 0u;
    std::uint8_t to = 0u;
    std::uint8_t x = Constant;
    std::uint8_t y = Constant;
    std::uint8_t order = 0u;  // of Against, Quotient and Remainder
    std::uint16_t byte = 0u;  // Write: which of the word
    std::uint32_t value = 0u;
    std::uint32_t other = 0u;
};

FV_SCRIPT_HD inline std::uint32_t ScriptDigestResult(std::uint32_t order,
                                                     std::uint32_t x,
                                                     std::uint32_t y) {
    bool same = x == y, less = x < y;
    if (order == ScriptDigestOp::Real) {
        const float first = math::FloatOf(x), second = math::FloatOf(y);
        same = first == second;
        less = first < second;
    } else if (order == ScriptDigestOp::Whole) {
        less = static_cast<std::int32_t>(x) < static_cast<std::int32_t>(y);
    }
    return same ? ScriptDigestOp::Same
                : less ? ScriptDigestOp::Less : ScriptDigestOp::More;
}

FV_SCRIPT_HD inline std::uint32_t ScriptDigestWork(std::uint32_t how,
                                                   std::uint32_t order,
                                                   std::uint32_t x,
                                                   std::uint32_t y) {
    switch (how) {
    case ScriptDigestOp::Add: return x + y;
    case ScriptDigestOp::Subtract: return x - y;
    case ScriptDigestOp::Times: return x * y;
    case ScriptDigestOp::And: return x & y;
    case ScriptDigestOp::Or: return x | y;
    case ScriptDigestOp::Xor: return x ^ y;
    case ScriptDigestOp::AddReal:
        return math::BitsOf(math::FloatOf(x) + math::FloatOf(y));
    case ScriptDigestOp::SubtractReal:
        return math::BitsOf(math::FloatOf(x) - math::FloatOf(y));
    case ScriptDigestOp::TimesReal:
        return math::BitsOf(math::FloatOf(x) * math::FloatOf(y));
    case ScriptDigestOp::RealOfWhole:
        return math::BitsOf(static_cast<float>(static_cast<std::int32_t>(x)));
    case ScriptDigestOp::Quotient:
        return order == ScriptDigestOp::Unsigned ? x / y
               : static_cast<std::uint32_t>(static_cast<std::int32_t>(x) / static_cast<std::int32_t>(y));
    case ScriptDigestOp::Remainder:
        return order == ScriptDigestOp::Unsigned ? x % y
               : static_cast<std::uint32_t>(static_cast<std::int32_t>(x) % static_cast<std::int32_t>(y));
    case ScriptDigestOp::QuotientReal:
        return math::BitsOf(math::FloatOf(x) / math::FloatOf(y));
    default: {
        // (0, -1 or 1, as the scripts' comparisons leave it)
        const std::uint32_t result = ScriptDigestResult(order, x, y);
        return result == ScriptDigestOp::Same   ? 0u
               : result == ScriptDigestOp::Less ? 0xffffffffu
                                                : 1u;
    }
    }
}

}  // namespace forevervalidator::scripts

#endif
