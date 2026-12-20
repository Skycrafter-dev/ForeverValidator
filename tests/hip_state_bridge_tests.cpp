// The HIP search configuration carries everything the CUDA one does: a
// condition's plain-rule count included (the HIP kernel reads it; without it
// the search on AMD cards ignores the conditions' plain rules). CPU only.

#include "simulation/backends/hip/hip_state_bridge.h"

#include <iostream>

using namespace forevervalidator::simulation;

int main() {
    CudaSearchExecutorConfiguration source;
    CudaSearchConditionConfiguration condition;
    condition.instructions.resize(5u);
    condition.instructions[1].x = 4.0;
    condition.plainInstructionCount = 3u;
    condition.lastImprovementTimeSeconds = 12.5;
    condition.lastRestartTimeSeconds = 7.25;
    source.condition = condition;
    const HipSearchExecutorConfiguration converted = hip_bridge::ToHipConfiguration(source);
    bool okay = converted.condition.has_value();
    if (okay) {
        const HipSearchConditionConfiguration &hip = *converted.condition;
        if (hip.plainInstructionCount != 3u) {
            std::cerr << "plain-rule count " << hip.plainInstructionCount << ", expected 3\n";
            okay = false;
        }
        if (hip.instructions.size() != 5u || hip.instructions[1].x != 4.0 ||
            hip.lastImprovementTimeSeconds != 12.5 || hip.lastRestartTimeSeconds != 7.25) {
            std::cerr << "condition instructions or times not carried\n";
            okay = false;
        }
    } else {
        std::cerr << "condition dropped\n";
    }
    const HipSearchExecutorConfiguration none = hip_bridge::ToHipConfiguration(CudaSearchExecutorConfiguration{});
    if (none.condition.has_value()) {
        std::cerr << "a search without a condition got one\n";
        okay = false;
    }
    if (okay) std::cout << "HIP search configuration carries the condition, plain-rule count included\n";
    return okay ? 0 : 1;
}
