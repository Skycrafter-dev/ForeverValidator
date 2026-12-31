// Generated from src/simulation/backends/cuda/core/cuda_car_order.cuh by tools/hipify_backend.py. Do not edit.
#include "hip/hip_runtime.h"
// The kernels of hip_car_order.h, and their launches. (Included by hip_core_launches.cu alone.)
#pragma once
#include <algorithm>
#include <vector>
#include "simulation/backends/hip/generated/core/hip_car_order.h"
namespace forevervalidator::simulation::hip::carorder {
__device__ __forceinline__ int Sixteenths(float v) { return static_cast<int>(rintf(fminf(fmaxf(v * 16.0f, -1.0e8f), 1.0e8f))); }   // (a place that is no number: anywhere)
__global__ void AgainKernel(View v) {
    *v.again = v.round.Next() ? 1u : 0u;
    *v.firstTick = UINT32_MAX;
}
__global__ void BoxKernel(View v) {
    if (*v.again == 0u) return;
    const std::uint32_t lane = blockIdx.x * BlockSize + threadIdx.x;
    if (lane >= v.lanes || v.words[lane] != 0u) return;
    const int at[3] = {Sixteenths(v.At(0u, lane)), Sixteenths(v.At(1u, lane)), Sixteenths(v.At(2u, lane))};
    for (int a = 0; a < 3; ++a) { atomicMin(&v.box->low[a], at[a]); atomicMax(&v.box->high[a], at[a]); }
    atomicMin(v.firstTick, v.words[v.lanes + static_cast<std::size_t>(lane) * v.recordWords + 1u]);
}
// How many cars are how far (in 'sums', which is free until later), and how far those of this round are.
__global__ void TicksKernel(View v) {
    if (*v.again == 0u) return;
    const std::uint32_t lane = blockIdx.x * BlockSize + threadIdx.x;
    if (lane < v.lanes && v.words[lane] == 0u) atomicAdd(&v.sums[v.Bin(lane)], 1u);
}
__global__ void LastKernel(View v) {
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
__global__ void CountKernel(View v) { if (*v.again == 0u) return;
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
__global__ void SumKernel(View v) { if (*v.again == 0u) return; Sum<false>(v); }
__global__ void FirstsKernel(View v) { if (*v.again == 0u) return;
    Sum<true>(v);
    // (places for the batch's next attempts, if there are any)
    const std::uint32_t at = blockIdx.x * BlockSize + threadIdx.x;
    if (at == ((*v.taken < v.attempts || v.more[1] < v.more[0]) ? AheadCell : EmptyCell)) *v.round.warps = min((v.counts[at] + 31u) / 32u, v.lanes / 32u);
}
// The blocks' sums into their firsts: 1,024 of them, by one block.
__global__ void MiddleKernel(View v) { if (*v.again == 0u) return;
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
__global__ void PlaceKernel(View v) { if (*v.again == 0u) return;
    const std::uint32_t lane = blockIdx.x * BlockSize + threadIdx.x;
    if (lane < v.lanes) v.order[atomicAdd(&v.counts[CellOf(v, lane)], 1u)] = lane;
}
// A batch is over when no car is left (running: how many there are, about). Should a launch say so although one waits or has ticks to go, there is another launch: no attempt may be lost.
__global__ void LeftKernel(const std::uint32_t *words, std::uint32_t lanes, const std::uint32_t *taken, const std::uint32_t *more, std::uint32_t attempts, std::uint32_t *running) {
    const std::uint32_t lane = blockIdx.x * BlockSize + threadIdx.x;
    const std::uint32_t left = __popc(HipCoreBallot(0xffffffffu, lane < lanes && (words[lane] == 0u || (words[lane] & WaitingMask) == WaitingBit)));
    if ((threadIdx.x & 31u) == 0u && left != 0u) atomicAdd(running, left);
    if (lane == 0u) { const std::uint32_t rest = (*taken < attempts ? attempts - *taken : 0u) + (more[1] < more[0] ? more[0] - more[1] : 0u); if (rest != 0u) atomicAdd(running, rest); }
}
static_assert(Cells / BlockSize == 1024u);
#if defined(CORE_SAYS_SAMPLES)
hipError_t LaunchLeft(const std::uint32_t *words, std::uint32_t lanes, const std::uint32_t *taken, const std::uint32_t *more, std::uint32_t attempts, std::uint32_t *running, hipStream_t) {
    const auto left = std::count_if(words, words + lanes, [](std::uint32_t w) { return w == 0u || (w & WaitingMask) == WaitingBit; });
    if (*running != 0u) { *running += static_cast<std::uint32_t>(left) + (*taken < attempts ? attempts - *taken : 0u) + (more[1] < more[0] ? more[0] - more[1] : 0u); return hipSuccess; }
    if (left != 0 || *taken < attempts || more[1] < more[0]) { std::fprintf(stderr, "CORE LEFT OVER: %lld cars, %u of %u attempts begun\n", static_cast<long long>(left), *taken, attempts + *more); *running = 1u; }
    return hipSuccess;
}
#else
hipError_t LaunchLeft(const std::uint32_t *words, std::uint32_t lanes, const std::uint32_t *taken, const std::uint32_t *more, std::uint32_t attempts, std::uint32_t *running, hipStream_t stream) {
    LeftKernel<<<(lanes + BlockSize - 1u) / BlockSize, BlockSize, 0, stream>>>(words, lanes, taken, more, attempts, running);
    return hipGetLastError();
}
#endif
#if defined(CORE_SAYS_SAMPLES)   // (the stand-in for a card on the processor: any order will do, this one mixes the cars)
hipError_t LaunchCarOrder(const std::uint32_t *words, std::uint32_t lanes, std::uint32_t recordWords, std::uint32_t positionWord, std::uint32_t *order, const Round &round, const std::uint32_t *taken, const std::uint32_t *more, std::uint32_t attempts,
                                  std::uint32_t target, std::uint32_t *, float, std::uint32_t, std::uint32_t, hipStream_t) {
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
hipError_t LaunchCarOrder(const std::uint32_t *words, std::uint32_t lanes, std::uint32_t recordWords, std::uint32_t positionWord, std::uint32_t *order, const Round &round, const std::uint32_t *taken, const std::uint32_t *more, std::uint32_t attempts,
                                  std::uint32_t target, std::uint32_t *scratch, float substeps, std::uint32_t speedWord, std::uint32_t turnWord, hipStream_t stream) {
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
