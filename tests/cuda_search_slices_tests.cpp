// A search whose timelines run in slices (launchTicksForTesting,
// launchMilliseconds) gives the results of one launch per batch, bit for bit:
// the baseline, mutation batches, a cancelled batch and the captured winner,
// with and without stunts.
#include "simulation/backends/cuda/cuda_scene_storage.h"
#include "simulation/backends/cuda/cuda_search_executor.h"
#include "simulation/backends/cuda/cuda_static_configuration.h"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

namespace {

using namespace forevervalidator::simulation;

// The states bit for bit, but for the unused bytes between their fields: a
// GPU leaves in those what its registers held.
bool SameState(const CudaCandidateState &left, const CudaCandidateState &right) {
#if defined(__has_builtin)
#if __has_builtin(__builtin_clear_padding)
#define FOREVERVALIDATOR_CLEARS_PADDING 1
#endif
#endif
#if defined(FOREVERVALIDATOR_CLEARS_PADDING)
    const auto a = std::make_unique<CudaCandidateState>(left);
    const auto b = std::make_unique<CudaCandidateState>(right);
    __builtin_clear_padding(a.get());
    __builtin_clear_padding(b.get());
    const auto *x = reinterpret_cast<const unsigned char *>(a.get());
    const auto *y = reinterpret_cast<const unsigned char *>(b.get());
    std::size_t different = 0u, first = 0u;
    for (std::size_t index = 0u; index < sizeof(left); ++index) {
        if (x[index] != y[index] && different++ == 0u) {
            first = index;
        }
    }
    if (different != 0u) {
        const auto offset = [&](const auto &member) {
            return reinterpret_cast<const unsigned char *>(&member) - x;
        };
        std::cerr << different << " bytes of the state differ, the first at "
                  << first << " (stunts from " << offset(a->stunts)
                  << ", their events from " << offset(a->stuntEvents) << ")\n";
    }
    return different == 0u;
#else
    // (this compiler cannot tell them: the plain search's part, which has
    // passed with them, and the stunts' results)
    return std::memcmp(static_cast<const CudaCandidatePhysicsState *>(&left),
                       static_cast<const CudaCandidatePhysicsState *>(&right),
                       sizeof(CudaCandidatePhysicsState)) == 0 &&
            left.stunts.stuntsScore == right.stunts.stuntsScore &&
            left.stunts.stuntChain == right.stunts.stuntChain &&
            left.stuntEvents.count == right.stuntEvents.count;
#endif
}

bool SameResult(const CudaSearchBatchExecution &left,
                const CudaSearchBatchExecution &right) {
    if (left.status != right.status ||
        left.evaluatedCandidateCount != right.evaluatedCandidateCount ||
        left.evaluatorCalls != right.evaluatorCalls ||
        left.totalMutationCount != right.totalMutationCount ||
        left.mutationImprovementCount != right.mutationImprovementCount ||
        left.bestChanged != right.bestChanged ||
        left.best.valid != right.best.valid ||
        left.best.mutation != right.best.mutation ||
        left.best.candidateId != right.best.candidateId ||
        left.best.mutationCount != right.best.mutationCount ||
        left.best.evaluationTick != right.best.evaluationTick ||
        std::memcmp(&left.best.score, &right.best.score,
                    sizeof(left.best.score)) != 0 ||
        std::memcmp(&left.best.timeMs, &right.best.timeMs,
                    sizeof(left.best.timeMs)) != 0 ||
        std::memcmp(&left.best.detail0, &right.best.detail0,
                    sizeof(left.best.detail0)) != 0 ||
        std::memcmp(&left.best.detail1, &right.best.detail1,
                    sizeof(left.best.detail1)) != 0 ||
        left.best.stateCaptured != right.best.stateCaptured ||
        (left.best.stateCaptured &&
         !SameState(*left.best.state, *right.best.state)) ||
        left.best.inputs.size() != right.best.inputs.size()) {
        return false;
    }
    for (std::size_t index = 0u; index < left.best.inputs.size(); ++index) {
        const auto &a = left.best.inputs[index];
        const auto &b = right.best.inputs[index];
        if (a.timeMs != b.timeMs || a.action != b.action ||
            a.valueKind != b.valueKind || a.value != b.value) {
            return false;
        }
    }
    return true;
}

struct Run {
    std::vector<CudaSearchBatchExecution> batches;
    std::uint32_t mostLaunches = 0u;
};

bool Search(const CudaSearchExecutorConfiguration &configuration,
            Run *run) {
    std::string diagnostic;
    auto executor = CudaSearchExecutor::Create(configuration, &diagnostic);
    if (!executor) {
        std::cerr << "setup failed: " << diagnostic << '\n';
        return false;
    }
    run->batches.push_back(executor->EvaluateBaseline());
    for (std::uint64_t batch = 0u; batch < 3u; ++batch) {
        run->batches.push_back(executor->RunBatch(
                1u + batch * configuration.maximumBatchSize,
                configuration.maximumBatchSize, false));
    }
    // (stopped before it starts: every candidate records that)
    run->batches.push_back(executor->RunBatch(
            1u + 3u * configuration.maximumBatchSize,
            configuration.maximumBatchSize, true));
    for (const CudaSearchBatchExecution &batch : run->batches) {
        if (batch.status != CudaSearchStatus::Success &&
            batch.status != CudaSearchStatus::Cancelled) {
            std::cerr << "batch failed: " << batch.diagnostic << '\n';
            return false;
        }
        run->mostLaunches = std::max(run->mostLaunches, batch.simulationLaunches);
    }
    return true;
}

}  // namespace

int main() {
    constexpr std::uint32_t kTicks = 600u;
    constexpr std::int32_t kEndTimeMs = static_cast<std::int32_t>(kTicks * 10u);
    CudaPackedSceneHeader scene;
    scene.totalSize = sizeof(scene);
    CudaPackedStaticConfigurationHeader staticConfiguration;
    staticConfiguration.totalSize = sizeof(staticConfiguration);
    void *deviceScene = nullptr;
    void *deviceConfiguration = nullptr;
    if (cudaMalloc(&deviceScene, sizeof(scene)) != cudaSuccess ||
        cudaMalloc(&deviceConfiguration, sizeof(staticConfiguration)) !=
                cudaSuccess ||
        cudaMemcpy(deviceScene, &scene, sizeof(scene),
                   cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(deviceConfiguration, &staticConfiguration,
                   sizeof(staticConfiguration),
                   cudaMemcpyHostToDevice) != cudaSuccess) {
        std::cerr << "search fixture allocation failed\n";
        return 1;
    }

    CudaSearchExecutorConfiguration base;
    base.deviceScene = deviceScene;
    base.deviceStaticConfiguration = deviceConfiguration;
    base.branchState.firstStep = false;
    base.branchState.vehicle.wheels.count = 4u;
    base.maximumBatchSize = 96u;
    base.maximumEventCount = 24u;
    base.tickDurationMs = 10u;
    base.evaluationStartTimeMs = 2000;
    base.evaluationEndTimeMs = kEndTimeMs;
    base.evaluator.kind = CudaSearchEvaluatorKind::Velocity;
    for (std::uint32_t time = 10u;
         time <= static_cast<std::uint32_t>(kEndTimeMs); time += 10u) {
        CudaControlTick tick;
        tick.periodMs = 10u;
        tick.timeMs = time;
        base.baselineTicks.push_back(tick);
    }
    base.baselineInputs.push_back({10, 4u, 2u, 0});
    base.baselineInputs.push_back({20, 4u, 2u, 500});
    base.baselineInputs.push_back({3000, 4u, 2u, -300});
    CudaSearchModifierConfiguration modifier;
    modifier.kind = CudaSearchModifierKind::RandomSteering;
    modifier.window.minimumTimeMs = 10;
    modifier.window.maximumTimeMs = kEndTimeMs;
    modifier.minimumCount = 1u;
    modifier.maximumCount = 6u;
    modifier.steering.enabled = 1u;
    modifier.steering.minimumCount = 1u;
    modifier.steering.maximumCount = 6u;
    modifier.analogMinimum = -65536;
    modifier.analogMaximum = 65536;
    base.modifiers.push_back(modifier);

    bool okay = true;
    for (const bool stunts : {false, true}) {
        CudaSearchExecutorConfiguration whole = base;
        whole.branchState.stuntsEnabled = stunts;
        Run reference;
        if (!Search(whole, &reference)) {
            return 1;
        }
        if (reference.mostLaunches != 1u) {
            std::cerr << "a whole batch took " << reference.mostLaunches
                      << " launches\n";
            okay = false;
        }
        struct Slicing {
            std::uint32_t ticks;
            double milliseconds;
        };
        for (const Slicing slicing : {Slicing{1u, 0.0}, Slicing{7u, 0.0},
                                      Slicing{64u, 0.0}, Slicing{0u, 0.5}}) {
            CudaSearchExecutorConfiguration sliced = whole;
            sliced.launchTicksForTesting = slicing.ticks;
            sliced.launchMilliseconds = slicing.milliseconds;
            Run run;
            if (!Search(sliced, &run)) {
                return 1;
            }
            const std::string label =
                    std::string(stunts ? "stunts, " : "") +
                    (slicing.ticks != 0u
                             ? std::to_string(slicing.ticks) + " ticks a slice"
                             : "slices of about 0.5 ms");
            for (std::size_t index = 0u; index < run.batches.size(); ++index) {
                if (!SameResult(reference.batches[index], run.batches[index])) {
                    std::cerr << label << ": batch " << index
                              << " differs from the whole timeline's\n";
                    okay = false;
                }
            }
            // (the time-sized slices: several, on any GPU)
            if (run.mostLaunches < 2u) {
                std::cerr << label << ": " << run.mostLaunches
                          << " launch for a batch\n";
                okay = false;
            }
            std::cout << label << ": " << run.batches.size()
                      << " batches the same, up to " << run.mostLaunches
                      << " launches a batch\n";
        }
        if (!reference.batches[1].best.valid ||
            reference.batches[4].status != CudaSearchStatus::Cancelled) {
            std::cerr << "the fixture found no best or did not cancel\n";
            okay = false;
        }
    }
    cudaFree(deviceScene);
    cudaFree(deviceConfiguration);
    std::cout << (okay ? "sliced searches match" : "FAILED") << '\n';
    return okay ? 0 : 1;
}
