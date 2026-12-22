#ifndef FOREVERVALIDATOR_SEARCH_CONDITION_CONSTANTS_H
#define FOREVERVALIDATOR_SEARCH_CONDITION_CONSTANTS_H

#include <cmath>
#include <cstdint>
#include <vector>

namespace forevervalidator::simulation {

struct SearchConditionConstantUpdate {
    std::uint32_t instruction = 0u;
    double x = 0.0, y = 0.0, z = 0.0;
};

// Only the ordinary program's constants may change. The stack shape,
// previous-value slots and offsets of the windowed rules remain identical.
template <class Instruction, class Opcode>
bool StageSearchConditionConstants(
        const std::vector<Instruction> &program, std::uint32_t plainCount,
        const std::vector<SearchConditionConstantUpdate> &updates,
        Opcode scalar, Opcode vector, std::vector<Instruction> *staged) {
    if (plainCount > program.size()) return false;
    bool seen = false;
    std::uint32_t previous = 0u;
    for (const auto &update : updates) {
        if (update.instruction >= plainCount ||
            (seen && update.instruction <= previous) ||
            !std::isfinite(update.x)) return false;
        const auto opcode = program[update.instruction].opcode;
        if (opcode != scalar && opcode != vector) return false;
        if (opcode == vector) {
            if (!std::isfinite(update.y) || !std::isfinite(update.z)) return false;
        } else if (update.y != 0.0 || update.z != 0.0) {
            return false;
        }
        seen = true;
        previous = update.instruction;
    }
    *staged = program;
    for (const auto &update : updates) {
        auto &instruction = (*staged)[update.instruction];
        instruction.x = update.x;
        instruction.y = update.y;
        instruction.z = update.z;
    }
    return true;
}

}  // namespace forevervalidator::simulation

#endif
