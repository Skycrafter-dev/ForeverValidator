// Which cars go into a warp together: neighbours. Before a launch the cars are sorted along a curve through the map's cells, so 32 in a row stand near each other: they share
// their lists, meet the same triangles and take the same number of substeps. Exactness does not depend on it. Six small launches and a memset, all on the stream given.
#pragma once
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
namespace forevervalidator::simulation::cuda::carorder {
constexpr std::uint32_t SideBits = 8u, HeightBits = 2u, Cells = 1u << (2u * SideBits + HeightBits), ScratchWords = Cells + 1024u + 8u, BlockSize = 256u;
struct Box { int low[3], high[3]; };   // in 1/16 m, as whole numbers: their least and most need no loop
// The records: word 0 of record r at words[r], its word w at words[lanes + r * recordWords + w] (CoreRecordAt). Word 0: 0: a car that goes on; WaitingBit | tick: it waits for the other kernel; otherwise empty.
constexpr std::uint32_t WaitingBit = 0x40000000u, WaitingMask = 0xc0000000u, EmptyCell = Cells - 2u, WaitingCell = Cells - 1u;
// A round of turns, as counts on the GPU: the warps that had theirs; whether a car goes on after its turn; the cars that wait for
// the other kernel; the rounds so far.
struct Round {
    std::uint32_t *turns, *goesOn, *waiting, *rounds;
    // Begins the next one if this one is over.
    __host__ __device__ bool Next(std::uint32_t lanes) const {
        if (*turns < lanes / 32u) return false;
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
    __device__ __forceinline__ float At(std::uint32_t axis, std::uint32_t lane) const { return __uint_as_float(words[lanes + static_cast<std::size_t>(lane) * recordWords + positionWord + axis]); }
};
__device__ __forceinline__ int Sixteenths(float v) { return static_cast<int>(rintf(fminf(fmaxf(v * 16.0f, -1.0e8f), 1.0e8f))); }   // (a place that is no number: anywhere)
__global__ inline void AgainKernel(View v) {
    *v.again = v.round.Next(v.lanes) ? 1u : 0u;
}
__global__ inline void BoxKernel(View v) {
    if (*v.again == 0u) return;
    const std::uint32_t lane = blockIdx.x * BlockSize + threadIdx.x;
    if (lane >= v.lanes || v.words[lane] != 0u) return;
    const int at[3] = {Sixteenths(v.At(0u, lane)), Sixteenths(v.At(1u, lane)), Sixteenths(v.At(2u, lane))};
    for (int a = 0; a < 3; ++a) { atomicMin(&v.box->low[a], at[a]); atomicMax(&v.box->high[a], at[a]); }
}
// Hilbert's curve over the two widest ways, the third below it.
__device__ __forceinline__ std::uint32_t CellOf(const View &v, std::uint32_t lane) {
    if (const std::uint32_t its = v.words[lane]; its != 0u) return (its & WaitingMask) == WaitingBit ? WaitingCell : EmptyCell;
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
    const std::uint32_t cell = along << HeightBits | y;
    return cell < EmptyCell ? cell : EmptyCell - 1u;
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
__global__ inline void FirstsKernel(View v) { if (*v.again == 0u) return; Sum<true>(v); }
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
static_assert(Cells / BlockSize == 1024u);
#if defined(CORE_SAYS_SAMPLES)   // (the stand-in for a card on the processor: any order will do, this one mixes the cars)
inline cudaError_t LaunchCarOrder(const std::uint32_t *words, std::uint32_t lanes, std::uint32_t recordWords, std::uint32_t positionWord, std::uint32_t *order, const Round &round, std::uint32_t *, cudaStream_t = nullptr) {
    if (!round.Next(lanes)) return cudaSuccess;
    static std::uint32_t turn = 0u; ++turn;
    const auto key = [&](std::uint32_t r) { const std::uint32_t w = words[r]; return w == 0u ? 0u : (w & WaitingMask) == WaitingBit ? 2u : 1u; };
    for (std::uint32_t i = 0u; i < lanes; ++i) order[i] = i;
    std::sort(order, order + lanes, [&](std::uint32_t a, std::uint32_t b) { return key(a) != key(b) ? key(a) < key(b) : (a * 2654435761u + turn) % 1021u < (b * 2654435761u + turn) % 1021u; });
    return cudaSuccess;
}
#else
// When all warps had their turn: leaves order[0 .. lanes): the records of the cars that go on, neighbours side by side; then the empty ones; those that wait last. scratch: ScratchWords words, not kept.
// Only launches on the stream: no copy to the host, no waiting. positionWord: where the car's position begins in a record.
inline cudaError_t LaunchCarOrder(const std::uint32_t *words, std::uint32_t lanes, std::uint32_t recordWords, std::uint32_t positionWord, std::uint32_t *order, const Round &round, std::uint32_t *scratch, cudaStream_t stream = nullptr) {
    const View v = {words, lanes, recordWords, positionWord, order, reinterpret_cast<Box *>(scratch), scratch + 8u, scratch + 8u + 1024u, round, scratch + 6u};
    const std::uint32_t blocks = (lanes + BlockSize - 1u) / BlockSize;
    static const Box Nothing = {{INT32_MAX, INT32_MAX, INT32_MAX}, {INT32_MIN, INT32_MIN, INT32_MIN}};
    cudaError_t e = cudaMemsetAsync(v.counts, 0, Cells * 4u, stream);
    if (e == cudaSuccess) e = cudaMemcpyAsync(v.box, &Nothing, sizeof Nothing, cudaMemcpyHostToDevice, stream);
    if (e != cudaSuccess) return e;
    AgainKernel<<<1, 1, 0, stream>>>(v);
    BoxKernel<<<blocks, BlockSize, 0, stream>>>(v);
    CountKernel<<<blocks, BlockSize, 0, stream>>>(v);
    SumKernel<<<1024, BlockSize, 0, stream>>>(v);
    MiddleKernel<<<1, 1024, 0, stream>>>(v);
    FirstsKernel<<<1024, BlockSize, 0, stream>>>(v);
    PlaceKernel<<<blocks, BlockSize, 0, stream>>>(v);
    return cudaGetLastError();
}
#endif
}  // namespace forevervalidator::simulation::cuda::carorder
