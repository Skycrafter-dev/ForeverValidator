// See cuda_map_fill_tests.cpp.

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "cuda_map_fill_tests.h"
#include "simulation/backends/cuda/core/map_fill.cuh"

namespace {

using namespace nearlist;

bool gFailed = false;
bool Good(cudaError_t error, const char *what) {
    if (error == cudaSuccess) return true;
    if (!gFailed) std::printf("%s: %s\n", what, cudaGetErrorString(error));
    gFailed = true;
    return false;
}

struct CardMemory {
    std::vector<void *> all;
    ~CardMemory() { for (void *p : all) cudaFree(p); }
    template <class T> T *Room(std::size_t count) {
        void *p = nullptr;
        if (!Good(cudaMalloc(&p, count * sizeof(T)), "memory") || !Good(cudaMemset(p, 0, count * sizeof(T)), "zeros")) return nullptr;
        all.push_back(p);
        return static_cast<T *>(p);
    }
    template <class T> T *Up(const std::vector<T> &values) {
        T *const p = Room<T>(values.size() + 1u);
        if (p != nullptr && !values.empty()) Good(cudaMemcpy(p, values.data(), values.size() * sizeof(T), cudaMemcpyHostToDevice), "copy to the card");
        return p;
    }
};
template <class T> std::vector<T> Down(const T *from, std::size_t count) {
    std::vector<T> values(count);
    if (!gFailed && count != 0u) Good(cudaMemcpy(static_cast<void *>(values.data()), from, count * sizeof(T), cudaMemcpyDeviceToHost), "copy from the card");
    return values;
}

}  // namespace

bool CheckFilledBlocks(const void *packedScene, const void *packedConfiguration, std::uint32_t blocks, std::uint32_t seed, std::uint32_t &crowded) {
    const Built near = MakeScene(packedScene);
    Car car;
    AnyShapes any;
    if (!near.good || !MakeCar(packedConfiguration, car, &any)) { std::printf("no near scene (%s) or car\n", near.why); return false; }
    MapFillPlan plan;
    plan.Prepare(packedScene, near, car, nullptr);
    if (!plan.good) { std::printf("no table\n"); return false; }
    const MapTable &table = plan.maker.table;
    const std::uint32_t all = table.size[0] * table.size[1] * table.size[2];

    // The blocks: one in eight may be empty.
    std::mt19937 random(seed);
    std::vector<FillWanted> wanted;
    std::vector<std::uint32_t> candidates;
    std::vector<bool> taken(all, false);
    std::uint32_t made = FirstBlock;
    for (std::uint32_t tries = 0u; wanted.size() < blocks && tries < 1000000u; ++tries) {
        const std::uint32_t at = random() % all;
        if (taken[at] || plan.Rim(at)) continue;
        const std::uint32_t first = static_cast<std::uint32_t>(candidates.size());
        plan.Candidates(at, candidates);
        std::uint32_t count = static_cast<std::uint32_t>(candidates.size()) - first;
        if (count == 0u && wanted.size() % 8u != 0u) continue;
        taken[at] = true;
        const std::uint32_t number = count != 0u ? made++ : EmptyBlock;
        if (count > MostCandidates) { candidates.resize(first); count = 0u; }
        if (count > FewCandidates) {
            const std::vector<std::uint32_t> its(candidates.begin() + first, candidates.end());
            candidates.resize(first);
            plan.Crowd(at, its, candidates);
        }
        wanted.push_back({at, first, count, number});
    }

    CardMemory card;
    constexpr std::uint32_t Slots = 1u << 20u;
    FillArguments a{};
    a.pieces = card.Up(plan.pieces);
    a.bricks = card.Room<std::uint32_t>(all);
    a.wheelCells = card.Room<std::uint32_t>(std::size_t(made) * WheelCells);
    a.bodyCells = card.Room<BodyCell>(std::size_t(made) * BodyCells);
    a.most[0] = 8000000u;
    a.most[1] = 500000u;
    a.lists = card.Room<std::uint32_t>(a.most[0]);
    a.bodyLists = card.Room<std::uint32_t>(8u * std::size_t(a.most[1]));
    a.boxes = card.Room<PieceBox>(8u * std::size_t(a.most[1]));
    a.used = card.Room<std::uint32_t>(2u);
    a.nobody = static_cast<std::uint32_t>(plan.pieces.size());
    for (int k = 0; k < 3; ++k) { a.size[k] = table.size[k]; a.origin[k] = table.origin[k]; }
    a.reach = plan.reach;
    a.wanted = card.Up(wanted);
    a.candidates = card.Up(candidates);
    a.blocks = static_cast<std::uint32_t>(wanted.size());
    a.slots = card.Room<FillSlot>(Slots);
    a.slotMask = Slots - 1u;
    a.others = card.Room<std::uint64_t>(wanted.size() * CellsOfBlock);
    for (const FillWanted &one : wanted) a.crowded += one.count > FewCandidates ? 1u : 0u;
    crowded += a.crowded;
    const std::uint32_t four[4] = {a.nobody, a.nobody, a.nobody, a.nobody}, start[2] = {4u, 0u};
    if (gFailed || !Good(cudaMemcpy(a.lists, four, sizeof four, cudaMemcpyHostToDevice), "copy to the card") || !Good(cudaMemcpy(a.used, start, sizeof start, cudaMemcpyHostToDevice), "copy to the card")) return false;

    FillNames<<<a.blocks, FillThreads>>>(a);
    FillCrowdedNames<<<a.blocks * CoarseCells, FillThreads>>>(a);
    FillTrees<<<a.blocks, FillThreads>>>(a);
    FillLists<<<(a.slotMask + 64u) / 64u, 64u>>>(a);
    FillCells<<<a.blocks, FillThreads>>>(a);
    if (!Good(cudaGetLastError(), "launch") || !Good(cudaDeviceSynchronize(), "filling")) return false;

    const std::vector<std::uint32_t> used = Down(a.used, 2u), bricks = Down(a.bricks, all), wheelCells = Down(a.wheelCells, std::size_t(made) * WheelCells);
    const std::vector<BodyCell> bodyCells = Down(a.bodyCells, std::size_t(made) * BodyCells);
    if (gFailed) return false;
    if (used[0] > a.most[0] || used[1] > a.most[1]) { std::printf("the test's lists are too short: %u %u\n", used[0], used[1]); return false; }
    const std::vector<std::uint32_t> lists = Down(a.lists, used[0]), bodyLists = Down(a.bodyLists, 8u * std::size_t(used[1]));
    const std::vector<PieceBox> boxes = Down(a.boxes, 8u * std::size_t(used[1]));
    if (gFailed) return false;

    std::uint64_t split = 0u, wrong = 0u, names = 0u, bodyNames = 0u, planes = 0u, behind = 0u, refused = 0u;
    const auto fault = [&](const char *what, std::size_t block, std::uint32_t cell) { if (++wrong <= 5u) std::printf("wrong %s: block %zu cell %u\n", what, block, cell); };
    std::vector<std::uint32_t> its, list, got;
    for (std::size_t b = 0u; b < wanted.size(); ++b) {
        const FillWanted &w = wanted[b];
        std::int32_t xyz[3];
        plan.Place(w.at, xyz);
        if (bricks[w.at] != w.number) fault("number", b, 0u);
        if (w.number == EmptyBlock) continue;
        its.clear();
        plan.Candidates(w.at, its);
        const auto far = [&](std::uint32_t c) {   // (from a cell's middle to the nearest of 'list', in parts of a wheel's reach)
            FillVec low, high;
            FillFine(c, plan.reach.slack, low, high);
            float least = 1.0e30f;
            for (const std::uint32_t piece : list) least = std::min(least, FillFar(FillLocalOf(plan.pieces[piece], xyz), (low + high) * 0.5f));
            return std::sqrt(least) / plan.reach.wheel;
        };
        for (std::uint32_t c = 0u; c < WheelCells; ++c) {
            const std::uint32_t word = wheelCells[std::size_t(w.number) * WheelCells + c], count = word >> 24u, first = 4u * (word & 0xffffffu);
            if (count == TooMany) {   // (its cars ask the lists: right only when it has too many)
                ++refused;
                if (its.size() <= MostCandidates && (FillListOf(plan, its, xyz, false, c, list), list.size() <= MostWheelNames) && !(its.size() > FewCandidates && list.size() >= SplitLeast && far(c) < Sunk * 1.0001f)) fault("refusal", b, c);
                continue;
            }
            FillListOf(plan, its, xyz, false, c, list);
            names += list.size();
            if (count == Split) {   // (its halves' lists)
                ++split;
                if (its.size() <= FewCandidates || list.size() < SplitLeast || list.size() > MostWheelNames || far(c) < Aloft * 0.9999f || first + 8u > lists.size()) { fault("split", b, c); continue; }
                const FillPlace at = FillPlaceOf(c);
                for (std::uint32_t h = 0u; h < 8u; ++h) {
                    FillVec low, high;
                    FillCell(2u * at.x + (h & 1u), 2u * at.y + (h >> 1u & 1u), 2u * at.z + (h >> 2u), BlockSize / static_cast<float>(2u << WheelBits), plan.reach.slack, low, high);
                    got.clear();
                    for (const std::uint32_t piece : list) if (FillReaches(FillLocalOf(plan.pieces[piece], xyz), low, high, plan.reach.wheel, 0.0f, 0)) got.push_back(piece);
                    const std::uint32_t half = lists[first + h], of = 4u * (half & 0xffffffu);
                    bool same = half >> 24u == got.size();
                    if (got.size() == 1u) same = same && (half & 0xffffffu) == got[0];
                    else for (std::uint32_t i = 0u; same && i < (static_cast<std::uint32_t>(got.size()) + 3u & ~3u); ++i) same = of + i < lists.size() && lists[of + i] == (i < got.size() ? got[i] : a.nobody);
                    if (!same) fault("half's list", b, c);
                }
                continue;
            }
            bool same = list.size() == count;
            if (count == 1u) same = same && (word & 0xffffffu) == list[0];   // (a piece alone stands in its cell)
            else for (std::uint32_t i = 0u; same && i < (count + 3u & ~3u); ++i) same = first + i < lists.size() && lists[first + i] == (i < count ? list[i] : a.nobody);
            if (!same) fault("wheel's list", b, c);
        }
        if (its.size() > FewCandidates && its.size() <= MostCandidates) {   // (a tree: each piece once, in boxes that have its own in them)
            const BodyCell &cell = bodyCells[std::size_t(w.number) * BodyCells];
            for (std::uint32_t c = 0u; c < BodyCells; ++c) { const BodyCell &one = bodyCells[std::size_t(w.number) * BodyCells + c]; if (one.all != cell.all || one.parts != 1u << 8u || one.floor[0][0] != 0.0f || one.floor[1][0] != 0.0f) fault("cell of a tree", b, c); }
            if (cell.all >> 24u != 1u) { fault("tree", b, 0u); continue; }
            const auto inside = [](const PieceBox &a, const PieceBox &of) { for (int k = 0; k < 3; ++k) if ((a.low >> 10 * k & 511u) < (of.low >> 10 * k & 511u) || (a.high >> 10 * k & 511u) > (of.high >> 10 * k & 511u)) return false; return (of.high & BoxHigh) == BoxHigh; };
            struct Part { std::uint32_t eight; PieceBox of; };
            std::vector<Part> todo{{cell.all & 0xffffffu, {0u, 511u | 511u << 10u | 511u << 20u | BoxHigh}}};
            got.clear();
            while (!todo.empty() && got.size() <= its.size()) {
                const Part part = todo.back();
                todo.pop_back();
                if (part.eight >= used[1]) { fault("eight", b, 0u); break; }
                for (std::uint32_t k = 8u * part.eight; k < 8u * part.eight + 8u; ++k) {
                    const std::uint32_t name = bodyLists[k];
                    if (name == a.nobody) continue;
                    if (!inside(boxes[k], part.of)) fault("box in a tree", b, k);
                    if ((name & KidBit) != 0u) { todo.push_back({name & ~KidBit, boxes[k]}); continue; }
                    got.push_back(name);
                    if (name >= plan.pieces.size()) { fault("name", b, k); continue; }
                    if (!inside(BoxOf(FillLocalOf(plan.pieces[name], xyz), plan.reach.slack), boxes[k])) fault("box", b, k);
                }
            }
            bodyNames += got.size();
            std::sort(got.begin(), got.end());
            if (got != its) fault("tree's pieces", b, 0u);
            continue;
        }
        for (std::uint32_t c = 0u; c < BodyCells; ++c) {
            const BodyCell &cell = bodyCells[std::size_t(w.number) * BodyCells + c];
            const std::uint32_t eights = cell.all >> 24u, few[3] = {cell.parts & 255u, cell.parts >> 8u & 255u, cell.parts >> 16u};
            if (eights == TooMany) {
                ++refused;
                if (its.size() <= MostCandidates && (FillListOf(plan, its, xyz, true, c, list), list.size() <= MostBodyPieces)) fault("refusal of the body's", b, c);
                continue;
            }
            FillListOf(plan, its, xyz, true, c, list);
            if (list.empty()) { if (cell.all != 0u) fault("empty cell", b, c); continue; }
            std::uint32_t at = 8u * (cell.all & 0xffffffu);
            if (few[0] + few[1] + few[2] > eights || at + 8u * eights > bodyLists.size()) { fault("parts", b, c); continue; }
            FillFloor floor{};
            for (int k = 0; k < 2; ++k) {
                const float *const f = cell.floor[k];
                const bool none = f[0] == 0.0f && f[1] == 0.0f && f[2] == 0.0f;
                floor.normal[k] = {f[0], f[1], f[2]};
                floor.offset[k] = -1.0f;
                if (none) continue;
                std::memcpy(&floor.offset[k], &cell.unused[k], sizeof(float));   // (the offset from the block's corner)
                ++planes;
                double by = floor.offset[k];
                for (int e = 0; e < 3; ++e) by += double(f[e]) * (table.origin[e] + double(BlockSize) * xyz[e]);
                if (std::fabs(by - f[3]) > 1.0e-3 * (1.0 + std::fabs(by) * 1.0e-3) || std::fabs(f[0] * f[0] + f[1] * f[1] + f[2] * f[2] - 1.0f) > 1.0e-5f) fault("plane", b, c);
            }
            got.clear();
            const std::uint32_t parts[4] = {few[0], few[1], few[2], eights - few[0] - few[1] - few[2]};
            for (std::uint32_t part = 0u; part < 4u; ++part) for (const std::uint32_t end = at + 8u * parts[part]; at < end; ++at) {
                const std::uint32_t piece = bodyLists[at];
                if (piece == a.nobody) continue;
                if (piece >= plan.pieces.size()) { fault("name", b, c); continue; }
                got.push_back(piece);
                const FillLocal local = FillLocalOf(plan.pieces[piece], xyz);
                const std::uint32_t is = FillBehind(local, floor, plan.reach.slack);
                behind += is != 0u;
                const PieceBox box = BoxOf(local, plan.reach.slack);
                if (FillPart(is) != part) fault("part", b, c);
                if (box.low != boxes[at].low || box.high != boxes[at].high) fault("box", b, c);
            }
            bodyNames += got.size();
            std::sort(got.begin(), got.end());
            if (got != list) fault("body's list", b, c);
        }
    }
    std::printf("%llu cells split; ", static_cast<unsigned long long>(split));
    std::printf("%zu blocks, %u of them crowded: %llu names for wheels, %llu for the body, %llu of them behind one of %llu planes, %llu cells refused; %llu wrong\n", wanted.size(), a.crowded, static_cast<unsigned long long>(names),
                static_cast<unsigned long long>(bodyNames), static_cast<unsigned long long>(behind), static_cast<unsigned long long>(planes), static_cast<unsigned long long>(refused), static_cast<unsigned long long>(wrong));
    return wrong == 0u && names != 0u && bodyNames != 0u && behind != 0u;
}
