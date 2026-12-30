#ifndef FOREVERVALIDATOR_ENGINE_SCRIPTS_SCRIPT_MEMORY_H
#define FOREVERVALIDATOR_ENGINE_SCRIPTS_SCRIPT_MEMORY_H

#include <cstdint>

#include "engine/scripts/script_program.h"

namespace forevervalidator::scripts {

// The memory of a race's scripts, which a snapshot copies up to Used().
// Words: a header, the variables of the scripts, the heap that grows up.
class ScriptMemory {
public:
    static constexpr std::uint32_t SizeClasses = 24u;
    static constexpr std::uint32_t HeapTop = 0u;
    static constexpr std::uint32_t FirstFree = 1u;
    // Not 0 once something did not fit: no block is so small as to be in
    // that list.
    static constexpr std::uint32_t Full = FirstFree;
    // How many random numbers the scripts have drawn.
    static constexpr std::uint32_t DrawCount = FirstFree + SizeClasses;
    static constexpr std::uint32_t HeaderWords = DrawCount + 1u;
    // The random numbers that are known, in the order of the draws.
    struct Draws {
        static constexpr std::uint16_t Unknown = 0xffffu;
        const std::uint16_t *numbers = nullptr;
        std::uint32_t count = 0u;
    };

    FV_SCRIPT_HD ScriptMemory(std::uint32_t *words, std::uint32_t count,
                              Draws draws)
        : words_(words), count_(count), draws_(draws) {}

    // The random numbers go on.
    FV_SCRIPT_HD void Clear(std::uint32_t variableWords) {
        const std::uint32_t begin = HeaderWords + variableWords;
        const std::uint32_t drawn = words_[DrawCount];
        for (std::uint32_t index = 0u; index < begin && index < count_;
             ++index) {
            words_[index] = 0u;
        }
        words_[HeapTop] = begin;
        words_[DrawCount] = drawn;
    }

    // 0 to 32767, as the game's rand(). The game draws from the same sequence
    // for its pictures and sounds, so the numbers that a race got are only
    // known from what they did; any others are as good.
    FV_SCRIPT_HD std::uint32_t Random() {
        const std::uint32_t draw = words_[DrawCount]++;
        if (draw < draws_.count && draws_.numbers[draw] != Draws::Unknown) {
            return draws_.numbers[draw];
        }
        return AnyNumber(draw);
    }
    FV_SCRIPT_HD static std::uint32_t AnyNumber(std::uint32_t draw) {
        std::uint32_t mixed = (draw + 1u) * 0x9e3779b1u;
        mixed ^= mixed >> 15u;
        mixed *= 0x85ebca77u;
        return (mixed >> 16u) & 0x7fffu;
    }

    FV_SCRIPT_HD std::uint32_t Used() const { return words_[HeapTop]; }
    // From the header on; what At() gives an address for lies below Used().
    FV_SCRIPT_HD std::uint32_t *Words() { return words_; }

    FV_SCRIPT_HD std::uint32_t *At(std::uint32_t address) {
        const std::uint32_t word = (address - MemoryBase) / 4u;
        return address >= MemoryBase && word >= HeaderWords && word < Used()
                       ? words_ + word
                       : nullptr;
    }

    // An address, or 0 when the memory is full. Blocks have 2^n words, the
    // first of which is n; a freed one waits in the list of its size.
    FV_SCRIPT_HD std::uint32_t Allocate(std::uint32_t bytes) {
        const std::uint64_t needed = (std::uint64_t{bytes} + 3u) / 4u + 1u;
        std::uint32_t size = 1u;
        while (size < SizeClasses && (std::uint64_t{1} << size) < needed) {
            ++size;
        }
        if (size >= SizeClasses) return 0u;
        std::uint32_t block = words_[FirstFree + size];
        if (block != 0u) {
            if (!Holds(block, size)) return 0u;
            words_[FirstFree + size] = words_[block + 1u];
        } else {
            block = words_[HeapTop];
            if (!Holds(block, size)) {
                words_[Full] = 1u;
                return 0u;
            }
            words_[HeapTop] = block + (1u << size);
        }
        words_[block] = size;
        const std::uint32_t end = block + (1u << size);
        for (std::uint32_t index = block + 1u; index < end; ++index) {
            words_[index] = 0u;
        }
        return Address(block + 1u);
    }

    FV_SCRIPT_HD std::uint32_t Capacity(std::uint32_t address) const {
        const std::uint32_t block = Block(address);
        return block == 0u ? 0u : ((1u << words_[block]) - 1u) * 4u;
    }

    // Does nothing for what Allocate did not give.
    FV_SCRIPT_HD void Free(std::uint32_t address) {
        const std::uint32_t block = Block(address);
        if (block == 0u) return;
        const std::uint32_t size = words_[block];
        words_[block + 1u] = words_[FirstFree + size];
        words_[FirstFree + size] = block;
    }

    FV_SCRIPT_HD static std::uint32_t Address(std::uint32_t word) {
        return MemoryBase + word * 4u;
    }

private:
    FV_SCRIPT_HD bool Holds(std::uint32_t block, std::uint32_t size) const {
        return block >= HeaderWords && block <= count_ &&
               count_ - block >= (1u << size);
    }
    FV_SCRIPT_HD std::uint32_t Block(std::uint32_t address) const {
        if (address < MemoryBase + (HeaderWords + 1u) * 4u ||
            (address & 3u) != 0u) {
            return 0u;
        }
        const std::uint32_t block = (address - MemoryBase) / 4u - 1u;
        if (block >= words_[HeapTop] || block >= count_) return 0u;
        const std::uint32_t size = words_[block];
        return size != 0u && size < SizeClasses && Holds(block, size) ? block
                                                                     : 0u;
    }

    std::uint32_t *words_;
    std::uint32_t count_;
    Draws draws_;
};

}  // namespace forevervalidator::scripts

#endif
