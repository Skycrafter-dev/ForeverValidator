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
    // Of the game's random numbers.
    static constexpr std::uint32_t RandomState = FirstFree + SizeClasses;
    static constexpr std::uint32_t HeaderWords = RandomState + 1u;

    FV_SCRIPT_HD ScriptMemory(std::uint32_t *words, std::uint32_t count)
        : words_(words), count_(count) {}

    // The random numbers go on.
    FV_SCRIPT_HD void Clear(std::uint32_t variableWords) {
        const std::uint32_t begin = HeaderWords + variableWords;
        const std::uint32_t random = words_[RandomState];
        for (std::uint32_t index = 0u; index < begin && index < count_;
             ++index) {
            words_[index] = 0u;
        }
        words_[HeapTop] = begin;
        words_[RandomState] = random;
    }

    FV_SCRIPT_HD void SeedRandom(std::uint32_t state) {
        words_[RandomState] = state;
    }
    // 0 to 32767, as the game's rand().
    FV_SCRIPT_HD std::uint32_t Random() {
        std::uint32_t &state = words_[RandomState];
        state = state * 214013u + 2531011u;
        return (state >> 16u) & 0x7fffu;
    }

    FV_SCRIPT_HD std::uint32_t Used() const { return words_[HeapTop]; }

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
            if (!Holds(block, size)) return 0u;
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
};

}  // namespace forevervalidator::scripts

#endif
