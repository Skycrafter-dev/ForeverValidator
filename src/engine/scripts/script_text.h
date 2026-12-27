#ifndef FOREVERVALIDATOR_ENGINE_SCRIPTS_SCRIPT_TEXT_H
#define FOREVERVALIDATOR_ENGINE_SCRIPTS_SCRIPT_TEXT_H

#include <cstdint>

#include "engine/scripts/script_math.h"

// Numbers as the texts that the game's printf makes of them.
namespace forevervalidator::scripts {

class ScriptCharacters {
public:
    static constexpr std::uint32_t Room = 96u;

    FV_SCRIPT_HD void Add(char letter) {
        if (count_ < Room) letters_[count_++] = letter;
    }
    FV_SCRIPT_HD void Add(const char *text) {
        for (; *text != '\0'; ++text) Add(*text);
    }
    FV_SCRIPT_HD void AddWhole(std::uint64_t value) {
        char digits[20] = {};
        std::uint32_t count = 0u;
        do {
            digits[count++] = static_cast<char>('0' + value % 10u);
            value /= 10u;
        } while (value != 0u);
        while (count > 0u) Add(digits[--count]);
    }
    FV_SCRIPT_HD void AddSigned(std::int64_t value) {
        if (value < 0) Add('-');
        AddWhole(value < 0 ? 0u - static_cast<std::uint64_t>(value)
                           : static_cast<std::uint64_t>(value));
    }
    // "%g": six digits, halves away from zero, three digits of exponent.
    FV_SCRIPT_CALL void AddReal(double value);

    FV_SCRIPT_HD std::uint32_t Count() const { return count_; }
    FV_SCRIPT_HD char At(std::uint32_t index) const { return letters_[index]; }

private:
    char letters_[Room] = {};
    std::uint32_t count_ = 0u;
};

namespace detail {

// A whole number large enough for any double and its divider.
class LargeNumber {
public:
    static constexpr std::uint32_t Room = 38u;

    FV_SCRIPT_HD explicit LargeNumber(std::uint64_t value) {
        words_[0] = static_cast<std::uint32_t>(value);
        words_[1] = static_cast<std::uint32_t>(value >> 32u);
        count_ = 2u;
    }
    FV_SCRIPT_HD void Times(std::uint32_t factor) {
        std::uint64_t carry = 0u;
        for (std::uint32_t index = 0u; index < count_; ++index) {
            carry += std::uint64_t{words_[index]} * factor;
            words_[index] = static_cast<std::uint32_t>(carry);
            carry >>= 32u;
        }
        if (carry != 0u && count_ < Room) {
            words_[count_++] = static_cast<std::uint32_t>(carry);
        }
    }
    FV_SCRIPT_HD void TimesPower(std::uint32_t base, int power) {
        for (; power > 0; --power) Times(base);
    }
    FV_SCRIPT_HD void TimesPowerOfTwo(int power) {
        for (; power >= 16; power -= 16) Times(65536u);
        TimesPower(2u, power);
    }
    // Less, equal, greater: below 0, 0, above 0.
    FV_SCRIPT_HD int Compare(const LargeNumber &other) const {
        for (std::uint32_t index = Room; index > 0u; --index) {
            const std::uint32_t left = words_[index - 1u];
            const std::uint32_t right = other.words_[index - 1u];
            if (left != right) return left < right ? -1 : 1;
        }
        return 0;
    }
    // Of a number that is not larger.
    FV_SCRIPT_HD void Minus(const LargeNumber &other) {
        std::uint64_t borrow = 0u;
        for (std::uint32_t index = 0u; index < Room; ++index) {
            const std::uint64_t left = words_[index];
            const std::uint64_t right = other.words_[index] + borrow;
            borrow = left < right ? 1u : 0u;
            words_[index] = static_cast<std::uint32_t>(left - right);
        }
    }

private:
    std::uint32_t words_[Room] = {};
    std::uint32_t count_ = 0u;
};

}  // namespace detail

FV_SCRIPT_CALL inline void ScriptCharacters::AddReal(double value) {
    constexpr int digitCount = 6;
    if (math::IsNaN(value)) {
        // What a division of nothing by nothing gives has the sign set.
        Add(math::IsNegative(value) ? "-1.#IND" : "1.#QNAN");
        return;
    }
    if (math::IsNegative(value)) Add('-');
    const double size = math::Magnitude(value);
    if (!math::IsFinite(value)) {
        Add("1.#INF");
        return;
    }
    if (size == 0.0) {
        Add('0');
        return;
    }
    const std::uint64_t bits = math::BitsOf(size);
    const int stored = static_cast<int>(bits >> 52u);
    std::uint64_t digits = bits & ((std::uint64_t{1} << 52u) - 1u);
    if (stored != 0) digits |= std::uint64_t{1} << 52u;
    int two = (stored == 0 ? 1 : stored) - 1075;
    while ((digits & 1u) == 0u) {
        digits >>= 1u;
        ++two;
    }
    // The exponent of ten, at first at most one too small or too large.
    int leading = 63;
    while ((digits >> leading) == 0u) --leading;
    int ten = static_cast<int>(
            math::Floor(static_cast<double>(two + leading) *
                        0.30102999566398119521));
    detail::LargeNumber over(digits);
    detail::LargeNumber under(1u);
    if (two > 0) over.TimesPowerOfTwo(two);
    if (two < 0) under.TimesPowerOfTwo(-two);
    if (ten > 0) under.TimesPower(10u, ten);
    if (ten < 0) over.TimesPower(10u, -ten);
    while (over.Compare(under) < 0) {
        over.Times(10u);
        --ten;
    }
    // `over / under` is 1 to just below 20 now.
    std::uint32_t number = 0u;
    int made = 0;
    while (made < digitCount) {
        std::uint32_t digit = 0u;
        while (over.Compare(under) >= 0) {
            over.Minus(under);
            ++digit;
        }
        if (made == 0 && digit >= 10u) {
            number = digit;
            made = 2;
            ++ten;
        } else {
            number = number * 10u + digit;
            ++made;
        }
        over.Times(10u);
    }
    under.Times(5u);
    if (over.Compare(under) >= 0) ++number;
    std::uint32_t top = 100000u;  // of a number of six digits
    if (number >= top * 10u) {
        number /= 10u;
        ++ten;
    }
    int last = digitCount;
    while (last > 1 && number % 10u == 0u) {
        number /= 10u;
        top /= 10u;
        --last;
    }
    const bool scientific = ten < -4 || ten >= digitCount;
    const int whole = scientific ? 1 : ten + 1;  // digits before the point
    if (whole <= 0) {
        Add("0.");
        for (int zero = whole; zero < 0; ++zero) Add('0');
    }
    for (int place = 0; place < last; ++place) {
        if (place != 0 && place == whole) Add('.');
        Add(static_cast<char>('0' + number / top % 10u));
        top /= 10u;
    }
    if (!scientific) {
        for (int zero = last; zero < whole; ++zero) Add('0');
        return;
    }
    Add('e');
    Add(ten < 0 ? '-' : '+');
    const std::uint32_t exponent =
            static_cast<std::uint32_t>(ten < 0 ? -ten : ten);
    Add(static_cast<char>('0' + exponent / 100u));
    Add(static_cast<char>('0' + exponent / 10u % 10u));
    Add(static_cast<char>('0' + exponent % 10u));
}

}  // namespace forevervalidator::scripts

#endif
