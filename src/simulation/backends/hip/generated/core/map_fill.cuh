// Generated from src/simulation/backends/cuda/core/map_fill.cuh by tools/hipify_backend.py. Do not edit.
#include "hip/hip_runtime.h"
// The card's part of filling the map table: for the blocks that the host names, each cell's lists. Four launches: names of the lists, lists, cells, blocks. No core kernel runs meanwhile.
#pragma once
#include "simulation/backends/hip/generated/core/map_fill_arguments.h"
namespace nearlist {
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
__device__ __forceinline__ bool Reaches(const FillLocal &p, const FillVec &low, const FillVec &high, float reach, float aside, int body) { return FillNear(p, 0, low, high, reach, aside, body) || ((p.kind & 1u) != 0u && FillNear(p, 1, low, high, reach, aside, body)); }
__device__ __forceinline__ BodyCell NoBody(std::uint32_t word) { return {{{0.0f, 0.0f, 0.0f, 1.0f}, {0.0f, 0.0f, 0.0f, 1.0f}}, word, 0u, {}}; }

// First: a block's cells, each with the slot of its list. (a block's words hold the number | slot until the third launch)
// (the crowded blocks: FillCrowdedNames)
__global__ inline void FillNames(FillArguments a) {
    constexpr std::uint32_t Words = FewCandidates / 32u, Cells = CoarseCells;
    __shared__ std::uint32_t wheels[Cells][Words], bodies[Cells][Words];   // (a bit a piece)
    // The planes that the block's cells choose their floors from: those of its pieces, equal ones once, Planes of them evenly from first to last; and which pieces each has behind it.
#ifndef FILL_PLANES
#define FILL_PLANES 64u
#endif
    constexpr std::uint32_t Planes = FILL_PLANES;
    __shared__ std::uint32_t single[Words], behind[Planes][Words]; __shared__ float4 planes[Planes];
    const std::uint32_t b = blockIdx.x, t = threadIdx.x;
    const FillWanted w = a.wanted[b];
    if (w.count > FewCandidates) return;
    if (w.count == 0u && w.number == EmptyBlock) return;
    std::uint32_t *const wheel = a.wheelCells + static_cast<std::size_t>(w.number) * WheelCells; BodyCell *const body = a.bodyCells + static_cast<std::size_t>(w.number) * BodyCells;
    std::uint64_t *const others = a.others + static_cast<std::size_t>(b) * CellsOfBlock;
    if (w.count == 0u) {   // (too many)
        for (std::uint32_t c = t; c < WheelCells; c += FillThreads) wheel[c] = Refused;
        for (std::uint32_t c = t; c < BodyCells; c += FillThreads) body[c] = NoBody(Refused);
        return;
    }
    for (std::uint32_t i = t; i < Cells * Words; i += FillThreads) { wheels[0][i] = 0u; bodies[0][i] = 0u; }
    for (std::uint32_t i = t; i < Planes * Words; i += FillThreads) behind[0][i] = 0u;
    if (t < Words) single[t] = 0u;
    if (t < Planes) planes[t] = {0.0f, 0.0f, 0.0f, -1.0e30f};   // (nothing is behind it)
    std::int32_t xyz[3]; PlaceOf(a, w.at, xyz);
    __syncthreads();
    {
        const std::uint32_t c = t % Cells; FillVec low, high; FillCoarse(c, a.reach.slack, low, high);
        for (std::uint32_t k = t / Cells; k < w.count; k += FillThreads / Cells) {
            const FillLocal p = FillLocalOf(a.pieces[a.candidates[w.first + k]], xyz);
            if (Reaches(p, low, high, a.reach.body, a.reach.aside, 1)) atomicOr(&bodies[c][k >> 5u], 1u << (k & 31u));   // (a wheel may reach what the body doesn't)
            if (Reaches(p, low, high, a.reach.wheel, 0.0f, 0)) atomicOr(&wheels[c][k >> 5u], 1u << (k & 31u));
        }
    }
    // (a piece's plane from the block's corner, as FillLocalOf has it)
    const auto planeOf = [&](std::uint32_t k) { const FillPiece &p = a.pieces[a.candidates[w.first + k]]; const FillVec n = {p.normal[0], p.normal[1], p.normal[2]}; const FillVec by = {static_cast<float>(p.anchor[0] - xyz[0]) * BlockSize, static_cast<float>(p.anchor[1] - xyz[1]) * BlockSize, static_cast<float>(p.anchor[2] - xyz[2]) * BlockSize};
        return float4{n.x, n.y, n.z, (p.kind & 2u) != 0u && p.box[1] <= 0.1f ? p.offset + FillDot(n, by) : INFINITY}; };
    for (std::uint32_t k = t; k < w.count; k += FillThreads) {
        const float4 its = planeOf(k); bool first = its.w != INFINITY;
        for (std::uint32_t j = 0u; j < k && first; ++j) { const float4 o = planeOf(j); first = !(o.w != INFINITY && its.x * o.x + its.y * o.y + its.z * o.z > 0.9999f && fabsf(its.w - o.w) < 0.01f); }
        if (first) atomicOr(&single[k >> 5u], 1u << (k & 31u));
    }
    __syncthreads();
    std::uint32_t singles = 0u; for (std::uint32_t i = 0u; i < Words; ++i) singles += static_cast<std::uint32_t>(__popc(single[i]));
    if (t < Planes && t < singles) {
        std::uint32_t left = singles <= Planes ? t : t * singles / Planes, i = 0u, m = single[0];
        while (left >= static_cast<std::uint32_t>(__popc(m))) { left -= static_cast<std::uint32_t>(__popc(m)); m = single[++i]; }
        for (; left != 0u; --left) m &= m - 1u;
        const float4 its = planeOf(i * 32u + (__ffs(static_cast<int>(m)) - 1)); planes[t] = {its.x, its.y, its.z, its.w + static_cast<float>(TableMaker::FloorSlack)};
    }
    __syncthreads();
    for (std::uint32_t i = t; i < Planes * w.count; i += FillThreads) {
        const std::uint32_t k = i / Planes, q = i % Planes; const float4 its = planes[q];
        if (FillTop(FillLocalOf(a.pieces[a.candidates[w.first + k]], xyz), {its.x, its.y, its.z}, a.reach.slack) <= its.w) atomicOr(&behind[q][k >> 5u], 1u << (k & 31u));
    }
    __syncthreads();
    if (t < Cells) {   // (a cell of the body's is a coarse one)
        FillKey key; std::uint32_t count = 0u; key.Add(0x40000000u); key.Add(w.at);   // (a body's list is no wheel's, and of one block: its boxes count from there)
        for (std::uint32_t i = 0u; i < Words; ++i) count += static_cast<std::uint32_t>(__popc(bodies[t][i]));
        BodyCell cell = NoBody(count > MostBodyPieces ? Refused : 0u);
        if (count != 0u && count <= MostBodyPieces) {
            const auto piece = [&](std::uint32_t at, std::uint32_t m) { return a.candidates[w.first + at * 32u + (__ffs(static_cast<int>(m)) - 1)]; };
            FillVec low, high; FillCoarse(t, a.reach.slack, low, high); const FillVec middle = (low + high) * 0.5f, half = high - middle;
            FillFloor floor = {{{0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f}}, {-1.0f, -1.0f}}; std::uint32_t chosen[2] = {Planes, Planes};
            for (std::uint32_t k = 0u; k < 2u; ++k) {
                float most = 0.0f;
                for (std::uint32_t q = 0u; q < Planes && q < singles; ++q) {
                    const float4 its = planes[q]; const float portion = FillPortion({its.x, its.y, its.z}, its.w, middle, half);
                    if (portion <= 0.0f) continue;
                    std::uint32_t fresh = 0u, again = 0u;
                    for (std::uint32_t i = 0u; i < Words; ++i) { const std::uint32_t m = bodies[t][i] & behind[q][i], old = k == 1u && chosen[0] < Planes ? behind[chosen[0]][i] : 0u; fresh += static_cast<std::uint32_t>(__popc(m & ~old)); again += static_cast<std::uint32_t>(__popc(m & old)); }
                    const float worth = portion * (static_cast<float>(fresh) + 0.3f * static_cast<float>(again));
                    if (worth > most) { most = worth; chosen[k] = q; }
                }
                if (chosen[k] == Planes) break;
                // (as low as what is behind it allows)
                const float4 its = planes[chosen[k]]; float far = -1.0e30f;
                for (std::uint32_t i = 0u; i < Words; ++i) for (std::uint32_t m = bodies[t][i] & behind[chosen[k]][i]; m != 0u; m &= m - 1u) far = FillMost(far, FillTop(FillLocalOf(a.pieces[piece(i, m)], xyz), {its.x, its.y, its.z}, a.reach.slack));
                floor.normal[k] = {its.x, its.y, its.z}; floor.offset[k] = far;
            }
            std::uint32_t of[2][Words];   // (which of the cell's pieces each of the two has behind it: FillBehind, once)
            for (std::uint32_t i = 0u; i < Words; ++i) { of[0][i] = of[1][i] = 0u; for (std::uint32_t m = bodies[t][i]; m != 0u; m &= m - 1u) { const std::uint32_t is = FillBehind(FillLocalOf(a.pieces[piece(i, m)], xyz), floor, a.reach.slack), bit = m & (0u - m); if ((is & 1u) != 0u) of[0][i] |= bit; if ((is & 2u) != 0u) of[1][i] |= bit; } }
            std::uint32_t eights = 0u;
            for (std::uint32_t part = 0u; part < 4u; ++part) {
                std::uint32_t n = 0u; key.Add(0x40000001u + part);
                const std::uint32_t its = part == 0u ? 1u : part == 1u ? 0u : part;   // (FillPart)
                for (std::uint32_t i = 0u; i < Words; ++i) for (std::uint32_t m = bodies[t][i] & ((its & 1u) != 0u ? of[0][i] : ~of[0][i]) & ((its & 2u) != 0u ? of[1][i] : ~of[1][i]); m != 0u; m &= m - 1u) { key.Add(piece(i, m)); ++n; }
                n = (n + 7u) / 8u; eights += n; if (part < 3u) cell.parts |= n << 8u * part;
            }
            for (std::uint32_t k = 0u; k < 2u; ++k) {
                const FillVec &n = floor.normal[k]; const float from[3] = {a.origin[0], a.origin[1], a.origin[2]};
                const double by = static_cast<double>(n.x) * (from[0] + static_cast<double>(BlockSize) * xyz[0]) + static_cast<double>(n.y) * (from[1] + static_cast<double>(BlockSize) * xyz[1]) + static_cast<double>(n.z) * (from[2] + static_cast<double>(BlockSize) * xyz[2]);
                if (n.x != 0.0f || n.y != 0.0f || n.z != 0.0f) { cell.floor[k][0] = n.x; cell.floor[k][1] = n.y; cell.floor[k][2] = n.z; cell.floor[k][3] = static_cast<float>(by + floor.offset[k]); }
                cell.unused[k] = __float_as_uint(floor.offset[k]);   // (for the second launch)
                key.Add(__float_as_uint(n.x)); key.Add(__float_as_uint(n.y)); key.Add(__float_as_uint(n.z)); key.Add(cell.unused[k]);
            }
            const std::uint32_t slot = eights >= TooMany ? NoFirst : SlotOf(a, key, b * CellsOfBlock + WheelCells + t, eights);
            if (slot == NoFirst) cell = NoBody(Refused); else cell.all = eights << 24u | slot;
        }
        others[WheelCells + t] = key.b;
        body[t] = cell;
    }
    for (std::uint32_t c = t; c < WheelCells; c += FillThreads) {
        const std::uint32_t coarse = FillCoarseOf(c);
        FillVec low, high; FillFine(c, a.reach.slack, low, high);
        FillKey key; std::uint32_t count = 0u, last = 0u;
        for (std::uint32_t i = 0u; i < Words; ++i) for (std::uint32_t m = wheels[coarse][i]; m != 0u; m &= m - 1u) {
            const std::uint32_t piece = a.candidates[w.first + i * 32u + (__ffs(static_cast<int>(m)) - 1)];
            if (Reaches(FillLocalOf(a.pieces[piece], xyz), low, high, a.reach.wheel, 0.0f, 0)) { key.Add(piece); last = piece; ++count; }
        }
        std::uint32_t slot = count == 1u ? last : 0u;   // (a single piece stands in the cell itself)
        if (count > 1u && count <= MostWheelNames) slot = SlotOf(a, key, b * CellsOfBlock + c, count);
        others[c] = key.b;
        wheel[c] = count > MostWheelNames || slot == NoFirst ? Refused : count << 24u | slot;
    }
}
// The same for a crowded block's wheels: 256 threads a coarse cell, and the names that the host gives for it (MapFillPlan::Crowd).
__global__ inline void FillCrowdedNames(FillArguments a) {
    constexpr std::uint32_t Words = MostOfCell / 32u, Side = 1u << WheelBits - BodyBits, Few = (1u << BodyBits) - 1u;
    __shared__ std::uint32_t near[Words], names[FinePerCoarse][Words];   // (a bit a piece: near the coarse cell, and of them near each of its cells)
    const std::uint32_t b = blockIdx.x / CoarseCells, coarse = blockIdx.x % CoarseCells, t = threadIdx.x;
    const FillWanted w = a.wanted[b];
    if (w.count <= FewCandidates) return;
    std::uint32_t *const wheel = a.wheelCells + static_cast<std::size_t>(w.number) * WheelCells; std::uint64_t *const others = a.others + static_cast<std::size_t>(b) * CellsOfBlock;
    const auto cellOf = [&](std::uint32_t k) { return CellOf((coarse & Few) * Side + k % Side, (coarse >> BodyBits & Few) * Side + k / Side % Side, (coarse >> 2u * BodyBits) * Side + k / (Side * Side)); };
    const std::uint32_t *const all = a.candidates + w.first, *const mine = all + all[coarse]; const std::uint32_t count = all[coarse + 1u] - all[coarse];
    if (count > MostOfCell) { if (t < FinePerCoarse) wheel[cellOf(t)] = Refused; return; }
    std::int32_t xyz[3]; PlaceOf(a, w.at, xyz);
    for (std::uint32_t i = t; i < Words; i += FillThreads) near[i] = 0u;
    for (std::uint32_t i = t; i < FinePerCoarse * Words; i += FillThreads) names[0][i] = 0u;
    __syncthreads();
    FillVec low, high; FillCoarse(coarse, a.reach.slack, low, high);
    for (std::uint32_t k = t; k < count; k += FillThreads) if (Reaches(FillLocalOf(a.pieces[mine[k]], xyz), low, high, a.reach.wheel, 0.0f, 0)) atomicOr(&near[k >> 5u], 1u << (k & 31u));
    __syncthreads();
    const std::uint32_t cell = t % FinePerCoarse; FillFine(cellOf(cell), a.reach.slack, low, high);
    for (std::uint32_t k = t / FinePerCoarse; k < count; k += FillThreads / FinePerCoarse) {
        if ((near[k >> 5u] >> (k & 31u) & 1u) != 0u && Reaches(FillLocalOf(a.pieces[mine[k]], xyz), low, high, a.reach.wheel, 0.0f, 0)) atomicOr(&names[cell][k >> 5u], 1u << (k & 31u));
    }
    __syncthreads();
    if (t >= FinePerCoarse) return;
    const std::uint32_t c = cellOf(t);
    FillKey key; std::uint32_t its = 0u, last = 0u;
    for (std::uint32_t i = 0u; i < Words; ++i) for (std::uint32_t m = names[t][i]; m != 0u; m &= m - 1u) { last = mine[i * 32u + (__ffs(static_cast<int>(m)) - 1)]; key.Add(last); ++its; }
    const auto each = [&](const auto &its) { for (std::uint32_t i = 0u; i < Words; ++i) for (std::uint32_t m = names[t][i]; m != 0u; m &= m - 1u) its(mine[i * 32u + (__ffs(static_cast<int>(m)) - 1)]); };
    float off = 1.0e30f; const FillVec middle = (low + high) * 0.5f;
    if (its >= SplitLeast && its <= MostWheelNames) each([&](std::uint32_t piece) { off = FillLeast(off, FillFar(FillLocalOf(a.pieces[piece], xyz), middle)); });
    if (off < Sunk * Sunk * a.reach.wheel * a.reach.wheel) { wheel[c] = Refused; return; }
    if (its >= SplitLeast && its <= MostWheelNames && off > Aloft * Aloft * a.reach.wheel * a.reach.wheel) {   // (written at once: its halves' words, then their lists)
        std::uint8_t of[MostWheelNames]; std::uint32_t counts[8] = {}, k = 0u;
        constexpr float Half = BlockSize / static_cast<float>(2u << WheelBits); const FillPlace at = FillPlaceOf(c);
        each([&](std::uint32_t piece) {
            const FillLocal p = FillLocalOf(a.pieces[piece], xyz); std::uint32_t in = 0u;
            for (std::uint32_t h = 0u; h < 8u; ++h) { FillVec l, u; FillCell(2u * at.x + (h & 1u), 2u * at.y + (h >> 1u & 1u), 2u * at.z + (h >> 2u), Half, a.reach.slack, l, u); if (Reaches(p, l, u, a.reach.wheel, 0.0f, 0)) { in |= 1u << h; ++counts[h]; } }
            of[k++] = static_cast<std::uint8_t>(in);
        });
        std::uint32_t room = 8u; for (std::uint32_t h = 0u; h < 8u; ++h) room += counts[h] > 1u ? counts[h] + 3u & ~3u : 0u;
        const std::uint32_t first = atomicAdd(a.used, room);
        if (static_cast<std::uint64_t>(first) + room > a.most[0] || first + room > 1u << 26u) { wheel[c] = Refused; return; }
        std::uint32_t to = first + 8u;
        for (std::uint32_t h = 0u; h < 8u; ++h) {
            const std::uint32_t from = to; std::uint32_t only = 0u; k = 0u;
            each([&](std::uint32_t piece) { if ((of[k++] >> h & 1u) == 0u) return; only = piece; if (counts[h] > 1u) a.lists[to++] = piece; });
            for (; (to & 3u) != 0u; ++to) a.lists[to] = a.nobody;
            a.lists[first + h] = counts[h] == 0u ? 0u : counts[h] << 24u | (counts[h] == 1u ? only : from >> 2u);
        }
        wheel[c] = Split << 24u | first >> 2u;
        return;
    }
    std::uint32_t slot = its == 1u ? last : 0u;
    if (its > 1u && its <= MostWheelNames) slot = SlotOf(a, key, b * CellsOfBlock + c, its);
    others[c] = key.b;
    wheel[c] = its > MostWheelNames || slot == NoFirst ? Refused : its << 24u | slot;
}
// And its tree of the body's, which all of its body's cells name: 256 threads a block.
__global__ inline void FillTrees(FillArguments a) {
    __shared__ std::uint32_t first;
    const FillWanted w = a.wanted[blockIdx.x]; const std::uint32_t t = threadIdx.x;
    if (w.count <= FewCandidates) return;
    const std::uint32_t *const all = a.candidates + w.first, *const eights = all + all[CoarseCells]; const std::uint32_t count = all[CoarseCells + 1u];
    if (t == 0u) first = atomicAdd(a.used + 1, count);
    __syncthreads();
    const bool fits = static_cast<std::uint64_t>(first) + count <= a.most[1] && first + count < 1u << 21u;
    if (fits) for (std::uint32_t i = t; i < 8u * count; i += FillThreads) {
        const std::uint32_t *const its = eights + i / 8u * EightWords; const std::uint32_t k = i % 8u, name = its[k];
        a.bodyLists[8u * first + i] = name == NoPiece ? a.nobody : (name & KidBit) != 0u ? name + first : name;
        a.boxes[8u * first + i] = {its[8u + 2u * k], its[9u + 2u * k]};
    }
    if (t < BodyCells) {
        BodyCell cell = NoBody(Refused);
        if (fits) { cell = NoBody(1u << 24u | first); cell.parts = 1u << 8u; }   // (one eight that no plane has behind it)
        a.bodyCells[static_cast<std::size_t>(w.number) * BodyCells + t] = cell;
    }
}
// Second: each list once, by the cell that brought it first.
__global__ inline void FillLists(FillArguments a) {
    const std::size_t at = static_cast<std::size_t>(blockIdx.x) * 64u + threadIdx.x;
    if (at > a.slotMask || a.slots[at].key == 0u) return;
    FillSlot &s = a.slots[at];
    const std::uint32_t cell = s.owner % CellsOfBlock; const bool body = cell >= WheelCells;
    const std::uint32_t room = body ? s.count : s.count + 3u & ~3u, first = atomicAdd(a.used + (body ? 1 : 0), room);
    if (static_cast<std::uint64_t>(first) + room > a.most[body ? 1 : 0]) { s.first = NoFirst; return; }   // (full)
    const FillWanted w = a.wanted[s.owner / CellsOfBlock]; std::int32_t xyz[3]; PlaceOf(a, w.at, xyz);
    FillVec cl, ch, l, h; FillCoarse(body ? cell - WheelCells : FillCoarseOf(cell), a.reach.slack, cl, ch); FillFine(body ? 0u : cell, a.reach.slack, l, h);
    if (body) {   // (in four parts: BodyCell)
        const BodyCell its = a.bodyCells[static_cast<std::size_t>(w.number) * BodyCells + (cell - WheelCells)];
        const FillFloor floor = {{{its.floor[0][0], its.floor[0][1], its.floor[0][2]}, {its.floor[1][0], its.floor[1][1], its.floor[1][2]}}, {__uint_as_float(its.unused[0]), __uint_as_float(its.unused[1])}};
        std::uint32_t to[4], end[4], from = 8u * first;
        for (std::uint32_t k = 0u; k < 4u; ++k) { to[k] = from; end[k] = from += 8u * (k < 3u ? its.parts >> 8u * k & 255u : s.count - (its.parts & 255u) - (its.parts >> 8u & 255u) - (its.parts >> 16u)); }
        bool fits = true;
        for (std::uint32_t k = 0u; k < w.count; ++k) {
            const std::uint32_t piece = a.candidates[w.first + k]; const FillLocal p = FillLocalOf(a.pieces[piece], xyz);
            if (!Reaches(p, cl, ch, a.reach.body, a.reach.aside, 1)) continue;
            const std::uint32_t part = FillPart(FillBehind(p, floor, a.reach.slack)), at = to[part]++;
            if (at < end[part]) { a.bodyLists[at] = piece; a.boxes[at] = BoxOf(p, a.reach.slack); } else fits = false;
        }
        for (std::uint32_t k = 0u; k < 4u; ++k) for (std::uint32_t at = to[k]; at < end[k]; ++at) { a.bodyLists[at] = a.nobody; a.boxes[at] = {511u | 511u << 10u | 511u << 20u, BoxHigh}; }   // (no box meets that one)
        s.first = fits ? first : NoFirst;   // (never otherwise: the same questions as before)
        return;
    }
    std::uint32_t to = first; const std::uint32_t end = to + s.count;
    const std::uint32_t *its = a.candidates + w.first; std::uint32_t count = w.count;
    if (count > FewCandidates) { const std::uint32_t coarse = FillCoarseOf(cell), from = its[coarse]; count = its[coarse + 1u] - from; its += from; }
    for (std::uint32_t k = 0u; k < count; ++k) {
        const std::uint32_t piece = its[k]; const FillLocal p = FillLocalOf(a.pieces[piece], xyz);
        if (!(Reaches(p, cl, ch, a.reach.wheel, 0.0f, 0) && Reaches(p, l, h, a.reach.wheel, 0.0f, 0))) continue;
        if (to < end) a.lists[to] = piece;
        ++to;
    }
    for (std::uint32_t at = end; at < first + room; ++at) a.lists[at] = a.nobody;
    s.first = to == end ? first : NoFirst;   // (never otherwise)
}
// Third: the cells' words; then the block is there.
__global__ inline void FillCells(FillArguments a) {
    const std::uint32_t b = blockIdx.x; const std::size_t number = a.wanted[b].number;
    const std::uint32_t cells = a.wanted[b].count > FewCandidates ? WheelCells : CellsOfBlock;   // (FillTrees has said what the body's are)
    if (number != EmptyBlock)
    for (std::uint32_t c = threadIdx.x; c < cells; c += FillThreads) {
        BodyCell *const its = c < WheelCells ? nullptr : a.bodyCells + number * BodyCells + (c - WheelCells); std::uint32_t *const word = c < WheelCells ? a.wheelCells + number * WheelCells + c : &its->all;
        const std::uint32_t was = *word;
        if (was == 0u || was == Refused || (c < WheelCells && (was >> 24u == 1u || was >> 24u == Split))) continue;
        const FillSlot s = a.slots[was & 0xffffffu];
        const bool good = s.first < (c < WheelCells ? 1u << 26u : 1u << 21u) && s.other == a.others[static_cast<std::size_t>(b) * CellsOfBlock + c] && s.count == was >> 24u ;
        *word = good ? (was & 0xff000000u) | (c < WheelCells ? s.first >> 2u : s.first) : Refused;
        if (its != nullptr && its->all == Refused) *its = NoBody(Refused);
    }
    if (threadIdx.x == 0u) a.bricks[a.wanted[b].at] = static_cast<std::uint32_t>(number);
}
// The places that are asked for and stand in no list: they may be asked for again.
__global__ inline void FillForget(std::uint32_t *bricks, std::uint32_t count) {
    for (std::uint32_t i = blockIdx.x * FillThreads + threadIdx.x; i < count; i += gridDim.x * FillThreads) if (bricks[i] == 1u) bricks[i] = 0u;
}
}  // namespace nearlist
