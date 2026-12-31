// Generated from src/simulation/backends/cuda/core/cuda_car_order.h by tools/hipify_backend.py. Do not edit.
#include "hip/hip_runtime.h"
// Which cars go into a warp together: neighbours. Before a launch the cars are sorted along a curve through the map's cells, so 32 in a row stand near each other: they share
// their lists, meet the same triangles and take the same number of substeps. Exactness does not depend on it. Eight small launches and two memsets, all on the stream given.
// A round of turns is for the cars that are least far in the race ('target' of them, and those as far): the others wait until these have come up to them. So the cars that drive are at the same part
// of the track, more of them side by side, and all come to the end together: the last rounds are as full as the first.
#pragma once
#include <hip/hip_runtime.h>
#include <cstddef>
#include <cstdint>
namespace forevervalidator::simulation::hip::carorder {
constexpr std::uint32_t SideBits = 8u, HeightBits = 2u, Cells = 1u << (2u * SideBits + HeightBits), ScratchWords = Cells + 1024u + 9u, BlockSize = 256u;
struct Box { int low[3], high[3]; };   // in 1/16 m, as whole numbers: their least and most need no loop
// The records: word 0 of record r at words[r], its word w at words[lanes + r * recordWords + w] (CoreRecordAt). Word 0: 0: a car that goes on; WaitingBit | tick: it waits for the other kernel; LaterWord: not yet there; otherwise empty.
constexpr std::uint32_t WaitingBit = 0x40000000u, WaitingMask = 0xc0000000u, WaitingCell = Cells - 3u, EmptyCell = Cells - 2u, AheadCell = Cells - 1u, TicksOfBin = 20u, LaterWord = 3u;
// A round of turns, as counts on the GPU: the warps that had theirs; whether a car goes on after its turn; the cars that wait for
// the other kernel; the rounds so far; the warps that this round has.
struct Round {
    std::uint32_t *turns, *goesOn, *waiting, *rounds, *warps;
    // Begins the next one if this one is over.
    __host__ __device__ bool Next() const {
        if (*turns < *warps) return false;
        *turns = *goesOn = *waiting = 0u;
        ++*rounds;
        return true;
    }
};
struct View {
    const std::uint32_t *words;
    std::uint32_t lanes, recordWords, positionWord;
    std::uint32_t *order;
    Box *box;
    std::uint32_t *sums, *counts;
    Round round;
    std::uint32_t *again;   // there is to be a new order
    std::uint32_t *firstTick, *lastBin;   // the ticks of the round's cars: the least, and how many times TicksOfBin the greatest is behind it
    const std::uint32_t *taken, *more;   // how many of the batch's attempts have been, of 'attempts'; and of 'more[0]' that came after them, more[1]
    std::uint32_t attempts, target;
    float substeps;   // if not 0: the cars of a warp are to take the same number of substeps a tick (this times a car's two speeds, and one), whether they are neighbours or not. For the way over the map table, which shares nothing between them
    std::uint32_t speedWord, turnWord;   // where the two speeds are in a record
    __device__ __forceinline__ std::uint32_t Bin(std::uint32_t lane) const { const std::uint32_t it = (words[lanes + static_cast<std::size_t>(lane) * recordWords + 1u] - *firstTick) / TicksOfBin; return it < 1023u ? it : 1023u; }
    __device__ __forceinline__ float At(std::uint32_t axis, std::uint32_t lane) const { return __uint_as_float(words[lanes + static_cast<std::size_t>(lane) * recordWords + positionWord + axis]); }
    __device__ __forceinline__ float Length(std::uint32_t word, std::uint32_t lane) const {
        const float *const v = reinterpret_cast<const float *>(words + lanes + static_cast<std::size_t>(lane) * recordWords + word);
        return sqrtf(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
    }
};
// The launches (hip_car_order.cuh; compiled in hip_core_launches.cu).
// After a slice: *running gets what is left of the batch.
hipError_t LaunchLeft(const std::uint32_t *words, std::uint32_t lanes, const std::uint32_t *taken, const std::uint32_t *more, std::uint32_t attempts, std::uint32_t *running, hipStream_t stream = nullptr);
hipError_t LaunchCarOrder(const std::uint32_t *words, std::uint32_t lanes, std::uint32_t recordWords, std::uint32_t positionWord, std::uint32_t *order, const Round &round, const std::uint32_t *taken, const std::uint32_t *more, std::uint32_t attempts,
                           std::uint32_t target, std::uint32_t *scratch, float substeps, std::uint32_t speedWord, std::uint32_t turnWord, hipStream_t stream = nullptr);
}  // namespace forevervalidator::simulation::hip::carorder
