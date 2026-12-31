// Generated from src/simulation/backends/cuda/core/map_fill_arguments.h by tools/hipify_backend.py. Do not edit.
// What the launches that fill the map table (map_fill.cuh) are given.
#pragma once
#include "simulation/backends/hip/generated/core/map_fill.h"
namespace nearlist {
struct FillSlot { std::uint64_t key, other; std::uint32_t owner, count, first, pad; };   // (a list while equal ones are looked for)
static_assert(sizeof(FillSlot) == 32u);
constexpr std::uint32_t NoFirst = 0xffffffffu, FillThreads = 256u, FillProbes = 32u;
struct FillArguments {
    // what stays
    const FillPiece *pieces; std::uint32_t *bricks, *wheelCells, *lists, *bodyLists; BodyCell *bodyCells; PieceBox *boxes;
    std::uint32_t *used;                 // [0] entries of lists[] (in fours; the first four hold nobody), [1] eights of bodyLists[] and boxes[]
    std::uint32_t most[2], nobody; std::uint32_t size[3]; float origin[3]; FillReach reach;
    // of this time
    const FillWanted *wanted; const std::uint32_t *candidates; std::uint32_t blocks;
    FillSlot *slots; std::uint32_t slotMask; std::uint64_t *others;   // others: the second half of each cell's key
    std::uint32_t crowded;               // how many of the blocks have more than FewCandidates
};
constexpr std::uint32_t CellsOfBlock = WheelCells + BodyCells;
constexpr std::uint32_t Refused = TooMany << 24u;
constexpr std::uint32_t FewCandidates = 1024u, CrowdedParts = 8u;
}  // namespace nearlist
