#ifndef FOREVERVALIDATOR_VULKAN_CANDIDATE_STATE_H
#define FOREVERVALIDATOR_VULKAN_CANDIDATE_STATE_H

#include <cstddef>
#include <cstring>
#include <vector>

#include "simulation/backends/cuda/cuda_state_layout.h"

namespace forevervalidator::simulation {

// CudaCandidateState as the compiled Vulkan programs know it: without
// `raceClips`, the last member of its physics part. They do not follow a map's
// race clips.
inline constexpr std::size_t VulkanPhysicsStateBytes =
        offsetof(CudaCandidatePhysicsState, raceClips);

struct VulkanCandidateState {
    alignas(CudaCandidateState) unsigned char
            bytes[sizeof(CudaCandidateState) - sizeof(CudaRaceClipState)];
};

static_assert(VulkanPhysicsStateBytes + sizeof(CudaRaceClipState) ==
              sizeof(CudaCandidatePhysicsState));
static_assert(VulkanPhysicsStateBytes % alignof(CudaCandidateState) == 0u);
static_assert(sizeof(VulkanCandidateState) ==
              sizeof(CudaCandidateState) - sizeof(CudaRaceClipState));

// The sizes the programs were compiled with (vulkan_gpu_types.slang).
static_assert(VulkanPhysicsStateBytes == 4056u);
static_assert(sizeof(VulkanCandidateState) == 62728u);

inline VulkanCandidateState ToVulkan(const CudaCandidateState &state) {
    VulkanCandidateState result;
    const auto *from = reinterpret_cast<const unsigned char *>(&state);
    std::memcpy(result.bytes, from, VulkanPhysicsStateBytes);
    std::memcpy(result.bytes + VulkanPhysicsStateBytes,
                from + sizeof(CudaCandidatePhysicsState),
                sizeof(result.bytes) - VulkanPhysicsStateBytes);
    return result;
}

inline std::vector<VulkanCandidateState> ToVulkan(
        const std::vector<CudaCandidateState> &states) {
    std::vector<VulkanCandidateState> result;
    result.reserve(states.size());
    for (const CudaCandidateState &state : states) {
        result.push_back(ToVulkan(state));
    }
    return result;
}

// Leaves the race clips of `states` as they are.
inline void FromVulkan(const std::vector<VulkanCandidateState> &from,
                       std::vector<CudaCandidateState> &states) {
    for (std::size_t index = 0u; index < states.size(); ++index) {
        auto *to = reinterpret_cast<unsigned char *>(&states[index]);
        const unsigned char *bytes = from[index].bytes;
        std::memcpy(to, bytes, VulkanPhysicsStateBytes);
        std::memcpy(to + sizeof(CudaCandidatePhysicsState),
                    bytes + VulkanPhysicsStateBytes,
                    sizeof(VulkanCandidateState) - VulkanPhysicsStateBytes);
    }
}

}  // namespace forevervalidator::simulation

#endif
