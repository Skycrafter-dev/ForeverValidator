// The card's part of filling the map table: for the blocks that the host names, each cell's lists. Four launches: names of the lists, lists, cells, blocks. No core kernel runs meanwhile.
#pragma once
#include "simulation/backends/cuda/core/map_fill.h"
namespace nearlist {
struct FillSlot { std::uint64_t key, other; std::uint32_t owner, count, first, pad; };   // (a list while equal ones are looked for)
static_assert(sizeof(FillSlot) == 32u);
constexpr std::uint32_t NoFirst = 0xffffffffu, FillThreads = 256u, FillProbes = 32u;
struct FillArguments {
    // what stays
    const FillPiece *pieces; std::uint32_t *bricks, *wheelCells, *bodyCells, *lists, *bodyLists; PieceBox *boxes;
    std::uint32_t *used;                 // [0] entries of lists[], [1] eights of bodyLists[] and boxes[]
    std::uint32_t most[2], nobody; std::uint32_t size[3]; FillReach reach;
    // of this time
    const FillWanted *wanted; const std::uint32_t *candidates; std::uint32_t blocks;
    FillSlot *slots; std::uint32_t slotMask; std::uint64_t *others;   // others: the second half of each cell's key
};
constexpr std::uint32_t CellsOfBlock = WheelCells + BodyCells;

__device__ __forceinline__ void PlaceOf(const FillArguments &a, std::uint32_t at, std::int32_t (&xyz)[3]) { xyz[0] = static_cast<std::int32_t>(at % a.size[0]); xyz[1] = static_cast<std::int32_t>(at / a.size[0] % a.size[1]); xyz[2] = static_cast<std::int32_t>(at / a.size[0] / a.size[1]); }
// A place for a list's key among the slots: its number, or NoFirst.
__device__ __forceinline__ std::uint32_t SlotOf(const FillArguments &a, FillKey key, std::uint32_t owner, std::uint32_t count) {
    if (key.a == 0u) key.a = 1u;
    std::uint32_t at = static_cast<std::uint32_t>(key.a >> 20u) & a.slotMask;
    for (std::uint32_t k = 0u; k < FillProbes; ++k, at = (at + 1u) & a.slotMask) {
        FillSlot &s = a.slots[at];
        const std::uint64_t was = atomicCAS(reinterpret_cast<unsigned long long *>(&s.key), 0ull, static_cast<unsigned long long>(key.a));
        if (was == 0u) { s.other = key.b; s.owner = owner; s.count = count; return at; }
        if (was == key.a) return at;
    }
    return NoFirst;
}
constexpr std::uint32_t Refused = TooMany << 24u;

__device__ __forceinline__ bool Reaches(const FillLocal &p, const FillVec &low, const FillVec &high, float reach, float aside) { return FillNear(p, 0, low, high, reach, aside) || ((p.kind & 1u) != 0u && FillNear(p, 1, low, high, reach, aside)); }
__device__ __forceinline__ std::uint32_t Entry(const FillArguments &a, std::uint32_t piece) { return piece << 1u | (a.pieces[piece].kind & 1u); }

// First: a block's cells, each with the slot of its list. (a block's words hold the number | slot until the third launch)
__global__ inline void FillNames(FillArguments a) {
    constexpr std::uint32_t Words = MostCandidates / 32u;
    __shared__ std::uint32_t wheels[CoarseCells][Words], bodies[CoarseCells][Words];   // (a bit a piece)
    const std::uint32_t b = blockIdx.x, t = threadIdx.x;
    const FillWanted w = a.wanted[b];
    if (w.count == 0u && w.number == EmptyBlock) return;
    std::uint32_t *const wheel = a.wheelCells + static_cast<std::size_t>(w.number) * WheelCells, *const body = a.bodyCells + static_cast<std::size_t>(w.number) * BodyCells;
    std::uint64_t *const others = a.others + static_cast<std::size_t>(b) * CellsOfBlock;
    if (w.count == 0u) {   // (too many)
        for (std::uint32_t c = t; c < WheelCells; c += FillThreads) wheel[c] = Refused;
        for (std::uint32_t c = t; c < BodyCells; c += FillThreads) body[c] = Refused;
        return;
    }
    for (std::uint32_t i = t; i < CoarseCells * Words; i += FillThreads) { wheels[0][i] = 0u; bodies[0][i] = 0u; }
    std::int32_t xyz[3]; PlaceOf(a, w.at, xyz);
    __syncthreads();
    {
        const std::uint32_t c = t % CoarseCells; FillVec low, high; FillCoarse(c, a.reach.slack, low, high);
        for (std::uint32_t k = t / CoarseCells; k < w.count; k += FillThreads / CoarseCells) {
            const FillLocal p = FillLocalOf(a.pieces[a.candidates[w.first + k]], xyz);
            if (!Reaches(p, low, high, a.reach.body, a.reach.aside)) continue;   // (the body reaches farther than a wheel)
            atomicOr(&bodies[c][k >> 5u], 1u << (k & 31u));
            if (Reaches(p, low, high, a.reach.wheel, 0.0f)) atomicOr(&wheels[c][k >> 5u], 1u << (k & 31u));
        }
    }
    __syncthreads();
    if (t < BodyCells) {
        FillKey key; std::uint32_t count = 0u; key.Add(0x40000000u); key.Add(w.at);   // (a body's list is no wheel's, and of one block: its boxes count from there)
        for (std::uint32_t i = 0u; i < Words; ++i) for (std::uint32_t m = bodies[t][i]; m != 0u; m &= m - 1u) { key.Add(a.candidates[w.first + i * 32u + (__ffs(static_cast<int>(m)) - 1)]); ++count; }
        std::uint32_t slot = 0u;
        if (count != 0u && count <= MostBodyPieces) slot = SlotOf(a, key, b * CellsOfBlock + WheelCells + t, count);
        others[WheelCells + t] = key.b;
        body[t] = count > MostBodyPieces || slot == NoFirst ? Refused : (count + 7u) / 8u << 24u | slot;
    }
    for (std::uint32_t c = t; c < WheelCells; c += FillThreads) {
        const std::uint32_t coarse = FillCoarseOf(c); FillVec low, high; FillFine(c, a.reach.slack, low, high);
        FillKey key; std::uint32_t count = 0u;
        for (std::uint32_t i = 0u; i < Words; ++i) for (std::uint32_t m = wheels[coarse][i]; m != 0u; m &= m - 1u) {
            const std::uint32_t piece = a.candidates[w.first + i * 32u + (__ffs(static_cast<int>(m)) - 1)];
            if (Reaches(FillLocalOf(a.pieces[piece], xyz), low, high, a.reach.wheel, 0.0f)) { key.Add(piece); ++count; }
        }
        std::uint32_t slot = 0u;
        if (count != 0u && count <= MostWheelNames) slot = SlotOf(a, key, b * CellsOfBlock + c, count);
        others[c] = key.b;
        wheel[c] = count > MostWheelNames || slot == NoFirst ? Refused : count << 24u | slot;
    }
}
// A piece's box as PieceBox has it, in steps from the block's corner less BoxAside.
__device__ __forceinline__ PieceBox BoxOf(const FillLocal &p, float slack) {
    FillVec low = p.corner[0][0], high = low;
    for (std::uint32_t half = 0u; half < 1u + (p.kind & 1u); ++half) for (std::uint32_t i = 0u; i < 3u; ++i) { const FillVec &c = p.corner[half][i]; low = {fminf(low.x, c.x), fminf(low.y, c.y), fminf(low.z, c.z)}; high = {fmaxf(high.x, c.x), fmaxf(high.y, c.y), fmaxf(high.z, c.z)}; }
    const float room = p.box + p.pad + slack, from = static_cast<float>(BoxAside), steps = static_cast<float>(StepsAMeter);
    const auto side = [](float v) { return static_cast<std::uint32_t>(fminf(fmaxf(v, 0.0f), 511.0f)); };
    const auto down = [&](float v) { return side(floorf((v - room + from) * steps) - 1.0f); };
    const auto up = [&](float v) { return side(ceilf((v + room + from) * steps) + 1.0f); };
    return {down(low.x) | down(low.y) << 10u | down(low.z) << 20u, up(high.x) | up(high.y) << 10u | up(high.z) << 20u | BoxHigh};
}
// Second: each list once, by the cell that brought it first.
__global__ inline void FillLists(FillArguments a) {
    const std::size_t at = static_cast<std::size_t>(blockIdx.x) * 64u + threadIdx.x;
    if (at > a.slotMask || a.slots[at].key == 0u) return;
    FillSlot &s = a.slots[at];
    const std::uint32_t cell = s.owner % CellsOfBlock; const bool body = cell >= WheelCells;
    const std::uint32_t room = body ? (s.count + 7u) / 8u : s.count, first = atomicAdd(a.used + (body ? 1 : 0), room);
    if (static_cast<std::uint64_t>(first) + room > a.most[body ? 1 : 0]) { s.first = NoFirst; return; }   // (full)
    const FillWanted w = a.wanted[s.owner / CellsOfBlock]; std::int32_t xyz[3]; PlaceOf(a, w.at, xyz);
    FillVec cl, ch, l, h; FillCoarse(body ? cell - WheelCells : FillCoarseOf(cell), a.reach.slack, cl, ch); FillFine(body ? 0u : cell, a.reach.slack, l, h);
    std::uint32_t to = body ? 8u * first : first; const std::uint32_t end = to + s.count;
    for (std::uint32_t k = 0u; k < w.count; ++k) {
        const std::uint32_t piece = a.candidates[w.first + k]; const FillLocal p = FillLocalOf(a.pieces[piece], xyz);
        if (!Reaches(p, cl, ch, a.reach.body, a.reach.aside)) continue;
        if (!body && !(Reaches(p, cl, ch, a.reach.wheel, 0.0f) && Reaches(p, l, h, a.reach.wheel, 0.0f))) continue;
        if (to < end) { if (body) { a.bodyLists[to] = Entry(a, piece); a.boxes[to] = BoxOf(p, a.reach.slack); } else a.lists[to] = Entry(a, piece); }
        ++to;
    }
    if (body) for (std::uint32_t k = end; k % 8u != 0u; ++k) { a.bodyLists[k] = a.nobody; a.boxes[k] = {511u | 511u << 10u | 511u << 20u, BoxHigh}; }   // (no box meets that one)
    s.first = to == end ? first : NoFirst;   // (never otherwise: the same questions as before)
}
// Third: the cells' words; then the block is there.
__global__ inline void FillCells(FillArguments a) {
    const std::uint32_t b = blockIdx.x; const std::size_t number = a.wanted[b].number;
    if (number != EmptyBlock)
    for (std::uint32_t c = threadIdx.x; c < CellsOfBlock; c += FillThreads) {
        std::uint32_t *const word = c < WheelCells ? a.wheelCells + number * WheelCells + c : a.bodyCells + number * BodyCells + (c - WheelCells);
        const std::uint32_t was = *word;
        if (was == 0u || was == Refused) continue;
        const FillSlot s = a.slots[was & 0xffffffu];
        *word = s.first < (c < WheelCells ? 1u << 24u : 1u << 21u) && s.other == a.others[static_cast<std::size_t>(b) * CellsOfBlock + c] && (c < WheelCells ? s.count : (s.count + 7u) / 8u) == was >> 24u ? was & 0xff000000u | s.first : Refused;
    }
    if (threadIdx.x == 0u) a.bricks[a.wanted[b].at] = static_cast<std::uint32_t>(number);
}
// The places that are asked for and stand in no list: they may be asked for again.
__global__ inline void FillForget(std::uint32_t *bricks, std::uint32_t count) {
    for (std::uint32_t i = blockIdx.x * FillThreads + threadIdx.x; i < count; i += gridDim.x * FillThreads) if (bricks[i] == 1u) bricks[i] = 0u;
}
}  // namespace nearlist
