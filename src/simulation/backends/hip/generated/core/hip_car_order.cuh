// Generated from src/simulation/backends/cuda/core/cuda_car_order.cuh by tools/hipify_backend.py. Do not edit.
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
__device__ __forceinline__ int Sixteenths(float v) { return static_cast<int>(rintf(fminf(fmaxf(v * 16.0f, -1.0e8f), 1.0e8f))); }   // (a place that is no number: anywhere)
__global__ inline void AgainKernel(View v) {
    *v.again = v.round.Next() ? 1u : 0u;
    *v.firstTick = UINT32_MAX;
}
__global__ inline void BoxKernel(View v) {
    if (*v.again == 0u) return;
    const std::uint32_t lane = blockIdx.x * BlockSize + threadIdx.x;
    if (lane >= v.lanes || v.words[lane] != 0u) return;
    const int at[3] = {Sixteenths(v.At(0u, lane)), Sixteenths(v.At(1u, lane)), Sixteenths(v.At(2u, lane))};
    for (int a = 0; a < 3; ++a) { atomicMin(&v.box->low[a], at[a]); atomicMax(&v.box->high[a], at[a]); }
    atomicMin(v.firstTick, v.words[v.lanes + static_cast<std::size_t>(lane) * v.recordWords + 1u]);
}
// How many cars are how far (in 'sums', which is free until later), and how far those of this round are.
__global__ inline void TicksKernel(View v) {
    if (*v.again == 0u) return;
    const std::uint32_t lane = blockIdx.x * BlockSize + threadIdx.x;
    if (lane < v.lanes && v.words[lane] == 0u) atomicAdd(&v.sums[v.Bin(lane)], 1u);
}
__global__ inline void LastKernel(View v) {
    if (*v.again == 0u) return;
    __shared__ std::uint32_t part[1024], last;
    const std::uint32_t me = threadIdx.x;
    std::uint32_t sum = v.sums[me];
    part[me] = sum;
    if (me == 0u) last = 1023u;
    __syncthreads();
    for (std::uint32_t step = 1u; step < 1024u; step <<= 1u) {
        const std::uint32_t before = me >= step ? part[me - step] : 0u;
        __syncthreads();
        sum += before; part[me] = sum;
        __syncthreads();
    }
    if (sum >= v.target) atomicMin(&last, me);
    __syncthreads();
    if (me != 0u) return;
    *v.lastBin = last;
    if (part[last] < part[1023]) *v.round.goesOn = 1u;
}
// Hilbert's curve over the two widest ways, the third below it.
__device__ __forceinline__ std::uint32_t CellOf(const View &v, std::uint32_t lane) {
    if (const std::uint32_t its = v.words[lane]; its != 0u) return (its & WaitingMask) == WaitingBit ? WaitingCell : its == LaterWord ? AheadCell : EmptyCell;
    if (v.Bin(lane) > *v.lastBin) return AheadCell;
    const Box box = *v.box;
    // The narrowest way gets the few bits below the curve: the height on most maps, not on all.
    const int size[3] = {box.high[0] - box.low[0], box.high[1] - box.low[1], box.high[2] - box.low[2]};
    const std::uint32_t c = size[1] <= size[0] && size[1] <= size[2] ? 1u : size[0] <= size[2] ? 0u : 2u, a = c == 0u ? 1u : 0u, b = c == 2u ? 1u : 2u;
    const float per = 255.9f / fmaxf(static_cast<float>(size[a] > size[b] ? size[a] : size[b]), 16.0f), perHeight = 3.99f / fmaxf(static_cast<float>(size[c]), 16.0f);
    const auto step = [&](int from, std::uint32_t axis, float scale) { return static_cast<std::uint32_t>(fmaxf(static_cast<float>(from - box.low[axis]) * scale, 0.0f)); };
    std::uint32_t x = step(Sixteenths(v.At(a, lane)), a, per) & 255u, z = step(Sixteenths(v.At(b, lane)), b, per) & 255u;
    const std::uint32_t y = step(Sixteenths(v.At(c, lane)), c, perHeight) & 3u;
    std::uint32_t along = 0u;
    for (std::uint32_t side = 128u; side != 0u; side >>= 1u) {
        const std::uint32_t rx = (x & side) != 0u ? 1u : 0u, rz = (z & side) != 0u ? 1u : 0u;
        along += side * side * ((3u * rx) ^ rz);
        if (rz == 0u) { if (rx == 1u) { x = 255u - x; z = 255u - z; } const std::uint32_t t = x; x = z; z = t; }
    }
    std::uint32_t cell = along << HeightBits | y;
    if (v.substeps != 0.0f) {
        const float steps = (v.Length(v.speedWord, lane) + v.Length(v.turnWord, lane)) * v.substeps;
        cell = along | static_cast<std::uint32_t>(fminf(fmaxf(steps, 0.0f), 3.0f)) << (2u * SideBits);
    }
    return cell < WaitingCell ? cell : WaitingCell - 1u;
}
__global__ inline void CountKernel(View v) { if (*v.again == 0u) return;
    const std::uint32_t lane = blockIdx.x * BlockSize + threadIdx.x;
    if (lane < v.lanes) atomicAdd(&v.counts[CellOf(v, lane)], 1u);
}
// Each block adds up 256 cells: first its sum, then (after) every cell's first place.
template <bool After> __device__ __forceinline__ void Sum(View v) {
    __shared__ std::uint32_t part[BlockSize];
    const std::uint32_t me = threadIdx.x, at = blockIdx.x * BlockSize + me;
    std::uint32_t own = v.counts[at], sum = own;
    part[me] = sum;
    __syncthreads();
    for (std::uint32_t step = 1u; step < BlockSize; step <<= 1u) {
        const std::uint32_t before = me >= step ? part[me - step] : 0u;
        __syncthreads();
        sum += before; part[me] = sum;
        __syncthreads();
    }
    if (After) v.counts[at] = v.sums[blockIdx.x] + sum - own;
    else if (me == BlockSize - 1u) v.sums[blockIdx.x] = sum;
}
__global__ inline void SumKernel(View v) { if (*v.again == 0u) return; Sum<false>(v); }
__global__ inline void FirstsKernel(View v) { if (*v.again == 0u) return;
    Sum<true>(v);
    // (places for the batch's next attempts, if there are any)
    const std::uint32_t at = blockIdx.x * BlockSize + threadIdx.x;
    if (at == ((*v.taken < v.attempts || v.more[1] < v.more[0]) ? AheadCell : EmptyCell)) *v.round.warps = min((v.counts[at] + 31u) / 32u, v.lanes / 32u);
}
// The blocks' sums into their firsts: 1,024 of them, by one block.
__global__ inline void MiddleKernel(View v) { if (*v.again == 0u) return;
    __shared__ std::uint32_t part[1024];
    const std::uint32_t me = threadIdx.x;
    std::uint32_t own = v.sums[me], sum = own;
    part[me] = sum;
    __syncthreads();
    for (std::uint32_t step = 1u; step < 1024u; step <<= 1u) {
        const std::uint32_t before = me >= step ? part[me - step] : 0u;
        __syncthreads();
        sum += before; part[me] = sum;
        __syncthreads();
    }
    v.sums[me] = sum - own;
}
__global__ inline void PlaceKernel(View v) { if (*v.again == 0u) return;
    const std::uint32_t lane = blockIdx.x * BlockSize + threadIdx.x;
    if (lane < v.lanes) v.order[atomicAdd(&v.counts[CellOf(v, lane)], 1u)] = lane;
}
// A batch is over when no car is left (running: how many there are, about). Should a launch say so although one waits or has ticks to go, there is another launch: no attempt may be lost.
__global__ inline void LeftKernel(const std::uint32_t *words, std::uint32_t lanes, const std::uint32_t *taken, const std::uint32_t *more, std::uint32_t attempts, std::uint32_t *running) {
    const std::uint32_t lane = blockIdx.x * BlockSize + threadIdx.x;
    const std::uint32_t left = __popc(HipCoreBallot(0xffffffffu, lane < lanes && (words[lane] == 0u || (words[lane] & WaitingMask) == WaitingBit)));
    if ((threadIdx.x & 31u) == 0u && left != 0u) atomicAdd(running, left);
    if (lane == 0u) { const std::uint32_t rest = (*taken < attempts ? attempts - *taken : 0u) + (more[1] < more[0] ? more[0] - more[1] : 0u); if (rest != 0u) atomicAdd(running, rest); }
}
static_assert(Cells / BlockSize == 1024u);
#if defined(CORE_SAYS_SAMPLES)
inline hipError_t LaunchLeft(const std::uint32_t *words, std::uint32_t lanes, const std::uint32_t *taken, const std::uint32_t *more, std::uint32_t attempts, std::uint32_t *running) {
    const auto left = std::count_if(words, words + lanes, [](std::uint32_t w) { return w == 0u || (w & WaitingMask) == WaitingBit; });
    if (*running != 0u) { *running += static_cast<std::uint32_t>(left) + (*taken < attempts ? attempts - *taken : 0u) + (more[1] < more[0] ? more[0] - more[1] : 0u); return hipSuccess; }
    if (left != 0 || *taken < attempts || more[1] < more[0]) { std::fprintf(stderr, "CORE LEFT OVER: %lld cars, %u of %u attempts begun\n", static_cast<long long>(left), *taken, attempts + *more); *running = 1u; }
    return hipSuccess;
}
#else
inline hipError_t LaunchLeft(const std::uint32_t *words, std::uint32_t lanes, const std::uint32_t *taken, const std::uint32_t *more, std::uint32_t attempts, std::uint32_t *running, hipStream_t stream = nullptr) {
    LeftKernel<<<(lanes + BlockSize - 1u) / BlockSize, BlockSize, 0, stream>>>(words, lanes, taken, more, attempts, running);
    return hipGetLastError();
}
#endif
#if defined(CORE_SAYS_SAMPLES)   // (the stand-in for a card on the processor: any order will do, this one mixes the cars)
inline hipError_t LaunchCarOrder(const std::uint32_t *words, std::uint32_t lanes, std::uint32_t recordWords, std::uint32_t positionWord, std::uint32_t *order, const Round &round, const std::uint32_t *taken, const std::uint32_t *more, std::uint32_t attempts,
                                  std::uint32_t target, std::uint32_t *, float, std::uint32_t, std::uint32_t, hipStream_t = nullptr) {
    if (!round.Next()) return hipSuccess;
    std::vector<std::uint32_t> ticks;
    const auto tick = [&](std::uint32_t r) { return words[lanes + static_cast<std::size_t>(r) * recordWords + 1u]; };
    for (std::uint32_t i = 0u; i < lanes; ++i) if (words[i] == 0u) ticks.push_back(tick(i));
    std::sort(ticks.begin(), ticks.end());
    const std::uint32_t last = ticks.size() > target ? ticks[target] : UINT32_MAX, cars = static_cast<std::uint32_t>(std::count_if(ticks.begin(), ticks.end(), [&](std::uint32_t t) { return t <= last; })), waiting = static_cast<std::uint32_t>(std::count_if(words, words + lanes, [](std::uint32_t w) { return (w & WaitingMask) == WaitingBit; })),
                        later = static_cast<std::uint32_t>(std::count(words, words + lanes, LaterWord));
    *round.warps = std::min(((*taken < attempts || more[1] < more[0] ? lanes - later - (static_cast<std::uint32_t>(ticks.size()) - cars) : cars + waiting) + 31u) / 32u, lanes / 32u);
    if (cars < ticks.size()) *round.goesOn = 1u;
    static std::uint32_t turn = 0u; ++turn;
    const auto key = [&](std::uint32_t r) { const std::uint32_t w = words[r]; return w == 0u ? (tick(r) <= last ? 0u : 3u) : (w & WaitingMask) == WaitingBit ? 1u : w == LaterWord ? 3u : 2u; };
    for (std::uint32_t i = 0u; i < lanes; ++i) order[i] = i;
    std::sort(order, order + lanes, [&](std::uint32_t a, std::uint32_t b) { return key(a) != key(b) ? key(a) < key(b) : (a * 2654435761u + turn) % 1021u < (b * 2654435761u + turn) % 1021u; });
    return hipSuccess;
}
#else
// When all warps had their turn: leaves order[0 .. lanes): the records of the cars that go on in this round, neighbours side by side; then those that wait, the empty ones, and those that are too far ahead. scratch: ScratchWords words, not kept.
// Only launches on the stream: no copy to the host, no waiting. positionWord: where the car's position begins in a record.
inline hipError_t LaunchCarOrder(const std::uint32_t *words, std::uint32_t lanes, std::uint32_t recordWords, std::uint32_t positionWord, std::uint32_t *order, const Round &round, const std::uint32_t *taken, const std::uint32_t *more, std::uint32_t attempts,
                                  std::uint32_t target, std::uint32_t *scratch, float substeps, std::uint32_t speedWord, std::uint32_t turnWord, hipStream_t stream = nullptr) {
    const View v = {words, lanes, recordWords, positionWord, order, reinterpret_cast<Box *>(scratch), scratch + 8u, scratch + 8u + 1024u, round, scratch + 6u, scratch + 7u, scratch + ScratchWords - 1u, taken, more, attempts, target, substeps, speedWord, turnWord};
    const std::uint32_t blocks = (lanes + BlockSize - 1u) / BlockSize;
    static const Box Nothing = {{INT32_MAX, INT32_MAX, INT32_MAX}, {INT32_MIN, INT32_MIN, INT32_MIN}};
    hipError_t e = hipMemsetAsync(v.counts, 0, Cells * 4u, stream);
    if (e == hipSuccess) e = hipMemsetAsync(v.sums, 0, 1024u * 4u, stream);
    if (e == hipSuccess) e = hipMemcpyAsync(v.box, &Nothing, sizeof Nothing, hipMemcpyHostToDevice, stream);
    if (e != hipSuccess) return e;
    AgainKernel<<<1, 1, 0, stream>>>(v);
    BoxKernel<<<blocks, BlockSize, 0, stream>>>(v);
    TicksKernel<<<blocks, BlockSize, 0, stream>>>(v);
    LastKernel<<<1, 1024, 0, stream>>>(v);
    CountKernel<<<blocks, BlockSize, 0, stream>>>(v);
    SumKernel<<<1024, BlockSize, 0, stream>>>(v);
    MiddleKernel<<<1, 1024, 0, stream>>>(v);
    FirstsKernel<<<1024, BlockSize, 0, stream>>>(v);
    PlaceKernel<<<blocks, BlockSize, 0, stream>>>(v);
    return hipGetLastError();
}
#endif
}  // namespace forevervalidator::simulation::hip::carorder
