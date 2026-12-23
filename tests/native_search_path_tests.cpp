#include <forevervalidator/experimental/native_search_path.h>
#include "simulation/backends/cuda/cuda_search_winner_selection.cuh"

#include <array>
#include <cstdio>

namespace {
namespace path = forevervalidator::experimental::search_path;
constexpr std::array<path::Position, 3> kPoints{{{0,0,0}, {1,0,0}, {2,0,0}}};
constexpr std::array<double, 3> kArcs{{0,1,2}};
constexpr path::Reference kReference{kPoints.data(), kArcs.data(), {1,0,0}, 3u};
constexpr path::Settings kSettings{10, 40, 10, 1, 0.1};

struct Arena {
    static constexpr auto kCapacity = path::ProjectionCapacity(kSettings.band);
    std::array<path::Projection, kCapacity> first{}, second{};
    std::array<std::uint16_t, kCapacity> queue{};
    path::Workspace Read() {
        return {{first.data(), second.data()}, queue.data(), kCapacity};
    }
};

bool NormalAndReusedBuffer() {
    Arena arena;
    for (int candidate = 0; candidate < 4; ++candidate) {
        path::Judge judge{};
        const auto first = path::Advance(kReference, kSettings, arena.Read(), judge, 10, {0,0,0}, false);
        const auto middle = path::Advance(kReference, kSettings, arena.Read(), judge, 20, {1,0,0}, false);
        if (first.valid || middle.valid || judge.done) return false;
        // A logical slice may resume with new backing addresses but must
        // preserve the same projection/frontier bytes and index parity.
        Arena saved = arena;
        const auto result = path::Advance(kReference, kSettings, saved.Read(), judge, 30, {2,0,0}, false);
        if (!result.valid || !result.arrived || !judge.done || result.score != 1.01 ||
            result.timeMs != 30 || result.progressM != 2 || result.worstErrorM != 0 ||
            result.leadMs != 0) return false;
        const auto post = path::Advance(kReference, kSettings, saved.Read(), judge, 40, {2,0,0}, false);
        if (post.valid) return false;
    }
    return true;
}

bool NativeOrdering() {
    namespace win = forevervalidator::simulation::cuda_search_detail;
    win::DeviceSample a{}, b{};
    a.valid = b.valid = true;
    a.score = b.score = 1.01;
    a.detail1 = 0.02;
    b.detail1 = 0.03;
    a.eventCount = 40;
    b.eventCount = 20;
    a.candidateId = 1;
    b.candidateId = 2;
    const win::BetterSample pathOrder{true, true};
    const win::BetterSample legacyOrder{true};
    if (pathOrder(a, b).candidateId != 1 || legacyOrder(a, b).candidateId != 2 ||
        !win::StrictlyBetter(a, b, true, true) || win::StrictlyBetter(a, b, true) ||
        win::StrictlyBetter(b, a, true, true)) return false;
    b.score = 1.02;
    return pathOrder(a, b).candidateId == 2 && win::StrictlyBetter(b, a, true, true);
}

bool GapsAndMissingScratchFailClosed() {
    Arena arena;
    for (const auto next : {10, 30}) {
        path::Judge judge{};
        const auto first = path::Advance(kReference, kSettings, arena.Read(), judge, 10, {0,0,0}, false);
        if (first.valid || judge.done) return false;
        const auto invalid = path::Advance(kReference, kSettings, arena.Read(), judge, next, {2,0,0}, false);
        if (invalid.valid || !judge.done) return false;
    }
    path::Judge noScratch{};
    const auto invalid = path::Advance(kReference, kSettings, {}, noScratch, 10, {0,0,0}, false);
    return !invalid.valid && noScratch.done;
}
}

int main() {
    static_assert(path::ProjectionCapacity(0u) == 0u);
    static_assert(path::ProjectionCapacity(300u) == 604u);
    static_assert(path::ProjectionCapacity(301u) == 0u);
    // the largest batch is the last one inside the budget
    static_assert(path::MaximumBatchCandidates(0u) == 0u && path::MaximumBatchCandidates(301u) == 0u);
    for (const std::uint32_t band : {1u, 60u, 300u}) {
        const std::uint64_t most = path::MaximumBatchCandidates(band);
        if (most == 0u || most * path::WorkingSetBytesPerCandidate(band) > path::kWorkingSetByteBudget ||
            (most + 1u) * path::WorkingSetBytesPerCandidate(band) <= path::kWorkingSetByteBudget) {
            std::fprintf(stderr, "The largest native Path batch does not match its memory budget.\n");
            return 1;
        }
    }
    if (!NormalAndReusedBuffer() || !GapsAndMissingScratchFailClosed() || !NativeOrdering()) {
        std::fprintf(stderr, "The native Path judge did not preserve timing or bounded lane state.\n");
        return 1;
    }
    return 0;
}
